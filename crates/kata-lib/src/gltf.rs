mod morph;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
use std::sync::Arc;

use data_url::DataUrl;
use glam::Mat4;
use gltf::accessor::{Dimensions, Iter};
use gltf::binary::{Glb, Header};
use gltf::image::Source;
use gltf::json::accessor::{ComponentType, Type};
use gltf::json::mesh::Semantic;
use gltf::json::validation::Checked;
use gltf::mesh::Mode;
use gltf::{Accessor, Document, Gltf, Node};
use kata_model::{
    Attribute, AttributeExtras, Carry, Column, EXTRAS_SCHEMA, Extras, FileExtras, Image, KataExtras, KataFile, Level,
    MagFilter, Material, Mesh, MinFilter, Morph, PartTree, PathError, Relations, Report, Sampler, SemanticPath,
    Skeleton, SkinRows, Step, StoredAttribute, ValueType, Values, Wrap, recipe, registry, within,
};
use serde::{Deserialize, Serialize};

use crate::import::{Names, image_from};
use serde_json::{Value, json};

use crate::mtoon::{self, MToon};
use crate::vrm;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gltf(#[from] gltf::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Path(#[from] PathError),
    #[error("{0}")]
    Unsupported(String),
}

#[derive(Default, Serialize, Deserialize)]
struct MeshExtras {
    #[serde(rename = "targetNames", default, skip_serializing_if = "Vec::is_empty")]
    target_names: Vec<String>,
    #[serde(rename = "KATA_skin_width", default, skip_serializing_if = "Option::is_none")]
    width: Option<usize>,
}

pub const TOON: &str = "KATA_materials_toon";
pub const MTOON: &str = "VRMC_materials_mtoon";
const SPEC_GLOSS: &str = "KHR_materials_pbrSpecularGlossiness";

const fn core_attribute(name: &Semantic) -> bool {
    matches!(
        name,
        Semantic::Positions | Semantic::Normals | Semantic::TexCoords(0) | Semantic::Joints(_) | Semantic::Weights(_)
    )
}

pub fn read(bytes: &[u8], base: Option<&Path>) -> Result<(PartTree, Report), Error> {
    let Gltf { document, blob } = morph::parse(bytes)?;
    let buffers = gltf::import_buffers(&document, base, blob)?;
    let data = |buffer: gltf::Buffer| Some(&*buffers[buffer.index()]);
    let mut report = Report::default();
    let json = Glb::from_slice(bytes).map_or(Cow::Borrowed(bytes), |glb| glb.json);
    let root: Value = serde_json::from_slice(&json)?;
    let edge = vrm::Edge::of(&root);
    let library = read_library(&root, edge.as_ref(), &document, &buffers, base, &mut report)?;
    report
        .losses
        .extend(dropped_document_parts(&document, &library.kept_extensions));

    let Skins {
        skeleton,
        nodes: joints,
        named,
        remaps,
    } = read_skins(&document, data, &mut report)?;
    let mut parts = vrm::Parts {
        joints: named,
        ..vrm::Parts::default()
    };

    let mut tree = PartTree {
        skeleton,
        materials: library.materials,
        images: library.images,
        ..PartTree::default()
    };
    read_file_extras(&document, &mut tree, &mut report)?;
    vrm::constraint::read(&root, &parts.joints, &mut tree.relations.drivers, &mut report);
    for node in document.nodes() {
        let extras = read_node_extras(&node, &mut report)?;
        if joints.contains(&node.index()) {
            continue;
        }
        let Some(mesh) = node.mesh() else {
            report.losses.push(format!(
                "dropped node {} (only mesh and joint nodes are kept)",
                label(&node)
            ));
            continue;
        };
        if node.skin().is_none() && node.transform().matrix() != IDENTITY {
            report
                .losses
                .push(format!("dropped the transform of unskinned node {}", label(&node)));
        }
        let mesh_extras = target_names(mesh.extras(), &format!("mesh {:?}", mesh.name()), &mut report)?;
        let base = node_path(&node, &mesh, extras.as_ref(), &mut report)?;
        let primitives: Vec<_> = mesh.primitives().collect();
        let (node_index, mesh_index) = (node.index() as u64, mesh.index() as u64);
        parts.meshes.entry(mesh_index).or_default().insert(node_index);
        for primitive in &primitives {
            let path = primitive_path(&base, primitive, primitives.len(), &tree, &mut report)?;
            parts.nodes.entry(node_index).or_default().push(path.clone());
            if primitive.mode() != Mode::Triangles {
                report.losses.push(format!(
                    "dropped part {path}: mode {:?}, Kata reads triangles",
                    primitive.mode()
                ));
                continue;
            }
            let mut primitive_extras = target_names(primitive.extras(), &format!("primitive {path}"), &mut report)?;
            let names = if mesh_extras.target_names.is_empty() {
                primitive_extras.width = mesh_extras.width.or(primitive_extras.width);
                &primitive_extras
            } else {
                &mesh_extras
            };
            let mut part = read_primitive(primitive, &path, names, data, &mut report)?;
            let remap = node.skin().map(|skin| remaps[skin.index()].as_slice());
            remap_skin(&mut part, remap, &path, &mut report)?;
            part.material = primitive.material().index().map(|index| library.names[index].clone());
            if let Some(kata) = &extras {
                let stored = Stored {
                    document: &document,
                    buffers: &buffers,
                    materials: &library.names,
                    remap,
                };
                stored.apply(&mut part, &path, kata, &mut report)?;
            }
            tree.parts.insert(path, part);
        }
    }
    if let Some(edge) = edge {
        tree.mapping = edge.semantics(&parts, &tree, &mut report);
    }
    Ok((tree, report))
}

fn read_node_extras(node: &Node, report: &mut Report) -> Result<Option<KataExtras>, Error> {
    let extras = kata_extras(node.extras())?;
    if extras.is_none() && node.extras().is_some() {
        report
            .losses
            .push(format!("dropped non-Kata extras of node {}", label(node)));
    }
    Ok(extras)
}

fn remap_skin(part: &mut Mesh, remap: Option<&[u16]>, path: &SemanticPath, report: &mut Report) -> Result<(), Error> {
    match (remap, &part.joints) {
        (Some(remap), Some(_)) => remap_joints(part, remap, path)?,
        (None, Some(_)) => {
            (part.joints, part.weights) = (None, None);
            report.losses.push(format!(
                "dropped joints and weights of part {path}: its node has no skin"
            ));
        }
        _ => {}
    }
    Ok(())
}

fn node_path(
    node: &Node,
    mesh: &gltf::Mesh,
    extras: Option<&KataExtras>,
    report: &mut Report,
) -> Result<SemanticPath, Error> {
    if let Some(kata) = extras {
        return Ok(kata.path.clone());
    }
    let name = node.name().map_or_else(
        || {
            let name = mesh
                .name()
                .map_or_else(|| format!("node{}", node.index()), str::to_owned);
            report
                .defaults
                .push(format!("node {} has no name; named its part {name:?}", node.index()));
            name
        },
        str::to_owned,
    );
    part_path(&name, report).map_err(|error| Error::Unsupported(format!("node {}: {error}", label(node))))
}

fn primitive_path(
    base: &SemanticPath,
    primitive: &gltf::Primitive,
    count: usize,
    tree: &PartTree,
    report: &mut Report,
) -> Result<SemanticPath, Error> {
    let path = if count == 1 {
        base.clone()
    } else {
        let suffix = primitive.material().name().map_or_else(
            || {
                report.defaults.push(format!(
                    "{base}: primitive {0} has no material name; named {base}.{0}",
                    primitive.index()
                ));
                primitive.index().to_string()
            },
            str::to_owned,
        );
        part_path(&format!("{base}.{suffix}"), report)?
    };
    Ok(crate::import::uniquify(tree, &path, '.', report)?)
}

fn remap_joints(part: &mut Mesh, remap: &[u16], path: &SemanticPath) -> Result<(), Error> {
    let (Some(joints), Some(weights)) = (&mut part.joints, &part.weights) else {
        return Ok(());
    };
    for (joint, &weight) in Arc::make_mut(&mut joints.values).iter_mut().zip(weights.values.iter()) {
        let mapped = remap.get(usize::from(*joint)).ok_or_else(|| {
            Error::Unsupported(format!(
                "part {path} uses joint {joint} of a skin with {} joints",
                remap.len()
            ))
        })?;
        // Local joint zero can be a real influence or padding. Keep padding zero across skins.
        if *joint != 0 || weight != 0.0 {
            *joint = *mapped;
        }
    }
    Ok(())
}

pub fn part_path(name: &str, report: &mut Report) -> Result<SemanticPath, PathError> {
    let path = SemanticPath::from_name(name)?;
    if path.as_str() != name {
        report
            .defaults
            .push(format!("part path {path} derived from glTF name {name:?}"));
    }
    Ok(path)
}

struct Skins {
    skeleton: Option<Skeleton>,
    nodes: BTreeSet<usize>,
    named: BTreeMap<u64, String>,
    remaps: Vec<Vec<u16>>,
}

struct Joint<'a> {
    node: Node<'a>,
    bind: [[f32; 4]; 4],
    rebinds: Option<usize>,
}

fn read_skins<'s>(
    document: &Document,
    data: impl Clone + Fn(gltf::Buffer) -> Option<&'s [u8]>,
    report: &mut Report,
) -> Result<Skins, Error> {
    let (joints, names, remaps) = union_of_skins(document, data, report)?;
    if joints.is_empty() {
        return Ok(Skins {
            skeleton: None,
            nodes: BTreeSet::new(),
            named: BTreeMap::new(),
            remaps,
        });
    }
    let (parents, trs) = rest_pose(document, &joints, report)?;
    let by_node = joints
        .iter()
        .zip(&names)
        .filter(|(joint, _)| joint.rebinds.is_none())
        .map(|(joint, name)| (joint.node.index() as u64, name.clone()))
        .collect();
    let skeleton = Skeleton {
        names: names.into(),
        parents: parents
            .into_iter()
            .map(|parent| parent.map_or(-1, |slot| i32::try_from(slot).expect("joint counts fit u16")))
            .collect(),
        translations: trs.iter().map(|(t, _, _)| *t).collect(),
        rotations: trs.iter().map(|(_, r, _)| *r).collect(),
        scales: trs.iter().map(|(_, _, s)| *s).collect(),
        bind_reference: None,
        inverse_binds: joints.iter().map(|joint| joint.bind).collect(),
    };
    Ok(Skins {
        skeleton: Some(skeleton),
        nodes: joints.iter().map(|joint| joint.node.index()).collect(),
        named: by_node,
        remaps,
    })
}

type Union<'a> = (Vec<Joint<'a>>, Vec<String>, Vec<Vec<u16>>);

fn union_of_skins<'a, 's>(
    document: &'a Document,
    data: impl Clone + Fn(gltf::Buffer) -> Option<&'s [u8]>,
    report: &mut Report,
) -> Result<Union<'a>, Error> {
    let mut joints: Vec<Joint<'a>> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut taken = Names::default();
    let mut remaps = Vec::new();
    for skin in document.skins() {
        let binds: Vec<_> = skin.reader(data.clone()).read_inverse_bind_matrices().map_or_else(
            || {
                report.defaults.push(format!(
                    "skin {} has no inverseBindMatrices; used identity matrices",
                    skin.index()
                ));
                vec![IDENTITY; skin.joints().len()]
            },
            |matrices| matrices.map(kata_model::transpose).collect(),
        );
        let mut rebound = Vec::new();
        let mut remap = Vec::new();
        for (node, bind) in skin.joints().zip(binds) {
            let index = joints
                .iter()
                .position(|joint| joint.node.index() == node.index() && joint.bind == bind)
                .unwrap_or_else(|| {
                    let rebinds = joints
                        .iter()
                        .position(|joint| joint.node.index() == node.index() && joint.rebinds.is_none());
                    let name = rebinds.map_or_else(
                        || node.name().map(str::to_owned),
                        |original| {
                            rebound.push(names[original].clone());
                            Some(format!("{}@skin{}", names[original], skin.index()))
                        },
                    );
                    names.push(taken.unique(name.as_deref().unwrap_or_default(), "joint", node.index(), report));
                    joints.push(Joint { node, bind, rebinds });
                    joints.len() - 1
                });
            remap.push(u16::try_from(index).map_err(|_| Error::Unsupported("skins have over 65536 joints".into()))?);
        }
        if !rebound.is_empty() {
            report.defaults.push(format!(
                "skin {0} binds joints {rebound:?} differently from an earlier skin; its meshes use added joints \
                 <joint>@skin{0}, children of those joints with identity transforms, that keep its binds",
                skin.index()
            ));
        }
        remaps.push(remap);
    }
    Ok((joints, names, remaps))
}

type Trs = ([f32; 3], [f32; 4], [f32; 3]);

fn rest_pose(
    document: &Document,
    joints: &[Joint],
    report: &mut Report,
) -> Result<(Vec<Option<usize>>, Vec<Trs>), Error> {
    let mut parent = vec![None; document.nodes().len()];
    for node in document.nodes() {
        for child in node.children() {
            parent[child.index()] = Some(node.index());
        }
    }
    let original = |node: usize| {
        joints
            .iter()
            .position(|joint| joint.node.index() == node && joint.rebinds.is_none())
    };
    let nodes: Vec<Node> = document.nodes().collect();
    let mut parents: Vec<Option<usize>> = Vec::with_capacity(joints.len());
    let mut trs = Vec::with_capacity(joints.len());
    for joint in joints {
        if let Some(rebinds) = joint.rebinds {
            parents.push(Some(rebinds));
            trs.push(([0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]));
            continue;
        }
        let mut between = Vec::new();
        let mut above = parent[joint.node.index()];
        while let Some(node) = above.filter(|&node| original(node).is_none()) {
            if between.len() == nodes.len() {
                return Err(Error::Unsupported(format!(
                    "the nodes above joint {} form a cycle; glTF nodes form trees",
                    label(&joint.node)
                )));
            }
            between.push(&nodes[node]);
            above = parent[node];
        }
        parents.push(above.and_then(original));
        if matches!(joint.node.transform(), gltf::scene::Transform::Matrix { .. }) {
            report.losses.push(format!(
                "joint {} matrix decomposed into translation, rotation, scale",
                label(&joint.node)
            ));
        }
        if between.iter().all(|node| node.transform().matrix() == IDENTITY) {
            trs.push(joint.node.transform().decomposed());
            continue;
        }
        let folded = between
            .iter()
            .rev()
            .chain([&&joint.node])
            .fold(Mat4::IDENTITY, |world, node| {
                world * Mat4::from_cols_array_2d(&node.transform().matrix())
            });
        let (scale, rotation, translation) = folded.to_scale_rotation_translation();
        trs.push((translation.to_array(), rotation.to_array(), scale.to_array()));
        report.losses.push(format!(
            "joint {}: transforms of nodes {} between it and its parent joint folded into its own",
            label(&joint.node),
            between.iter().map(|node| label(node)).collect::<Vec<_>>().join(", ")
        ));
    }
    Ok((parents, trs))
}

struct Library {
    materials: BTreeMap<String, Material>,
    images: BTreeMap<String, Image>,
    names: Vec<String>,
    kept_extensions: BTreeSet<String>,
}

type Texture = (String, Option<Sampler>);
pub type TextureLookup<'a> = dyn Fn(&str, Option<Sampler>) -> Result<usize, Error> + 'a;

/// Turns each `{index}` texture reference into the image and sampler it names.
fn name_textures(
    value: &mut Value,
    texture: &dyn Fn(usize) -> Result<(String, Option<Sampler>), Error>,
) -> Result<(), Error> {
    match value {
        Value::Object(map) => {
            if let Some(index) = map.remove("index") {
                let (image, sampler) = texture(serde_json::from_value(index)?)?;
                map.insert("image".into(), json!(image));
                if let Some(sampler) = sampler {
                    map.insert("sampler".into(), json!(sampler));
                }
            }
            map.iter_mut()
                .filter(|(key, _)| *key != "extensions")
                .try_for_each(|(_, item)| name_textures(item, texture))
        }
        Value::Array(items) => items.iter_mut().try_for_each(|item| name_textures(item, texture)),
        _ => Ok(()),
    }
}

/// Turns each `{image, sampler}` reference into the index of the texture that pairs them.
pub fn index_textures(value: &mut Value, texture: &TextureLookup) -> Result<(), Error> {
    match value {
        Value::Object(map) => {
            if let Some(image) = map.remove("image") {
                let sampler = map.remove("sampler").map(serde_json::from_value).transpose()?;
                let image: String = serde_json::from_value(image)?;
                map.insert("index".into(), json!(texture(&image, sampler)?));
            }
            map.iter_mut()
                .filter(|(key, _)| *key != "extensions")
                .try_for_each(|(_, item)| index_textures(item, texture))
        }
        Value::Array(items) => items.iter_mut().try_for_each(|item| index_textures(item, texture)),
        _ => Ok(()),
    }
}

fn read_sampler(root: &Value, texture: usize) -> Option<Sampler> {
    let index = root.pointer(&format!("/textures/{texture}/sampler"))?.as_u64()?;
    let sampler = root.pointer(&format!("/samplers/{index}"))?;
    let code = |key: &str| sampler.get(key)?.as_u64().and_then(|code| u32::try_from(code).ok());
    Some(Sampler {
        mag_filter: code("magFilter").and_then(MagFilter::from_gl),
        min_filter: code("minFilter").and_then(MinFilter::from_gl),
        wrap_s: code("wrapS").and_then(Wrap::from_gl),
        wrap_t: code("wrapT").and_then(Wrap::from_gl),
    })
}

fn sampler_json(sampler: Sampler) -> Value {
    let mut json = serde_json::Map::new();
    for (key, code) in [
        ("magFilter", sampler.mag_filter.map(MagFilter::gl)),
        ("minFilter", sampler.min_filter.map(MinFilter::gl)),
        ("wrapS", sampler.wrap_s.map(Wrap::gl)),
        ("wrapT", sampler.wrap_t.map(Wrap::gl)),
    ] {
        if let Some(code) = code {
            json.insert(key.into(), json!(code));
        }
    }
    Value::Object(json)
}

fn clean(value: &mut Value, lost: &mut BTreeSet<&'static str>) {
    match value {
        Value::Object(map) => {
            let is_texture = map.contains_key("index");
            if map.remove("extras").is_some() {
                lost.insert("extras");
            }
            if !is_texture && map.remove("extensions").is_some() {
                lost.insert("extensions");
            }
            map.iter_mut()
                .filter(|(key, _)| *key != "extensions")
                .for_each(|(_, item)| clean(item, lost));
        }
        Value::Array(items) => items.iter_mut().for_each(|item| clean(item, lost)),
        _ => {}
    }
}

fn read_textures(document: &Document, root: &Value, image_names: &[String]) -> Vec<Texture> {
    document
        .textures()
        .map(|texture| {
            let image = image_names[texture.source().index()].clone();
            (image, read_sampler(root, texture.index()))
        })
        .collect()
}

fn read_library(
    root: &Value,
    edge: Option<&vrm::Edge>,
    document: &Document,
    buffers: &[gltf::buffer::Data],
    base: Option<&Path>,
    report: &mut Report,
) -> Result<Library, Error> {
    let (images, image_names) = read_images(document, buffers, base, report);
    let textures = read_textures(document, root, &image_names);
    let mut materials = BTreeMap::new();
    let mut names = Vec::new();
    let mut taken = Names::default();
    let mut kept_extensions = BTreeSet::new();
    let migration = edge.and_then(vrm::Edge::materials);
    let mut migrated = Vec::new();
    for (index, mut value) in root
        .get("materials")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .cloned()
        .enumerate()
    {
        let map = value.as_object_mut().expect("glTF materials are objects");
        let name = taken.unique(
            map.remove("name").as_ref().and_then(Value::as_str).unwrap_or_default(),
            "material",
            index,
            report,
        );
        lift_extensions(map, &name, report);
        let mut lost = BTreeSet::new();
        clean(&mut value, &mut lost);
        report.losses.extend(
            lost.into_iter()
                .map(|what| format!("dropped {what} inside material {name:?}")),
        );
        name_textures(&mut value, &|index| {
            textures.get(index).cloned().ok_or_else(|| {
                Error::Unsupported(format!(
                    "material {name:?} uses texture {index}; the file has {} textures",
                    textures.len()
                ))
            })
        })?;
        let mtoon = value
            .as_object_mut()
            .and_then(|map| map.remove("mtoon"))
            .map(serde_json::from_value::<MToon>)
            .transpose()
            .map_err(|error| Error::Unsupported(format!("material {name:?}: {error}")))?;
        let mut material: Material =
            serde_json::from_value(value).map_err(|error| Error::Unsupported(format!("material {name:?}: {error}")))?;
        if let Some(mtoon) = mtoon {
            if material.toon.is_some() {
                report.losses.push(format!(
                    "material {name:?}: dropped {MTOON}, as {TOON} says the same in Kata's terms"
                ));
            } else {
                material.toon = Some(mtoon.into_toon());
            }
        }
        if let Some(toon) = &material.toon {
            registry()
                .validate(toon)
                .map_err(|message| Error::Unsupported(format!("material {name:?}: {message}")))?;
            report.warnings.extend(registry().outside(&name, toon));
        }
        if let Some(migration) = &migration {
            migrate(migration, index, &mut material, &textures, report).then(|| migrated.push(name.clone()));
        }
        for (slot, texture) in material.texture_slots_mut() {
            if let Some(texture) = texture.take_if(|texture| !images.contains_key(&texture.image)) {
                report.losses.push(format!(
                    "material {name:?}: dropped {slot}, as image {:?} was not read",
                    texture.image
                ));
            }
        }
        kept_extensions.extend(extension_names(&material));
        materials.insert(name.clone(), material);
        names.push(name);
    }
    if !migrated.is_empty() {
        report.defaults.push(format!(
            "VRM 0.x material properties of {} converted to MToon 1.0 as three-vrm's V0 compat plugin does",
            migrated.join(", ")
        ));
    }
    Ok(Library {
        materials,
        images,
        names,
        kept_extensions,
    })
}

/// The material extensions Kata reads into fields: glTF extension, field, spec version. Only its own is written.
fn material_extensions() -> [(&'static str, &'static str, &'static str); 2] {
    [
        (TOON, "toon", registry().version.as_str()),
        (MTOON, "mtoon", mtoon::SPEC_VERSION),
    ]
}

fn lift_extensions(map: &mut serde_json::Map<String, Value>, name: &str, report: &mut Report) {
    let mut extensions = map.remove("extensions");
    if let Some(Value::Object(mut body)) = extensions.as_mut().and_then(|e| e.get_mut(SPEC_GLOSS).map(Value::take)) {
        lift_spec_gloss(map, &mut body, name, report);
    }
    for (extension, field, expected) in material_extensions() {
        let body = extensions
            .as_mut()
            .and_then(|extensions| extensions.get_mut(extension).map(Value::take));
        if let Some(Value::Object(mut body)) = body {
            let version = body.remove("specVersion");
            if version.as_ref().and_then(Value::as_str) != Some(expected) {
                report.losses.push(format!(
                    "material {name:?}: {extension} specVersion {} is written as {expected}",
                    version.map_or_else(|| "(absent)".into(), |version| version.to_string())
                ));
            }
            map.insert(field.into(), body.into());
        }
    }
}

/// Specular-glossiness has no metallic-roughness equivalent, so only the diffuse colour carries over as the base colour.
fn lift_spec_gloss(
    map: &mut serde_json::Map<String, Value>,
    body: &mut serde_json::Map<String, Value>,
    name: &str,
    report: &mut Report,
) {
    let pbr = map
        .entry("pbrMetallicRoughness")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .expect("glTF pbrMetallicRoughness is an object");
    pbr.clear();
    for (from, to) in [
        ("diffuseFactor", "baseColorFactor"),
        ("diffuseTexture", "baseColorTexture"),
    ] {
        if let Some(value) = body.remove(from) {
            pbr.insert(to.into(), value);
        }
    }
    let lost: Vec<_> = body.keys().collect();
    if !lost.is_empty() {
        report.losses.push(format!(
            "material {name:?}: {SPEC_GLOSS} {lost:?} dropped; only diffuse is kept, as the base colour"
        ));
    }
}

/// The image a URI gives: inline data, or a file named relative to the glTF's directory.
fn read_uri(uri: &str, base: Option<&Path>) -> Result<(Image, Option<&'static str>), String> {
    if uri.starts_with("data:") {
        let url = DataUrl::process(uri).map_err(|error| format!("{error:?}"))?;
        let (data, _) = url.decode_to_vec().map_err(|error| format!("{error:?}"))?;
        return image_from(&data);
    }
    let path = urlencoding::decode(uri).map_err(|error| error.to_string())?;
    let path = path.strip_prefix("file://").unwrap_or(&path);
    let base = base.ok_or("no directory to look in")?;
    image_from(&std::fs::read(base.join(path)).map_err(|error| error.to_string())?)
}

type Images = (BTreeMap<String, Image>, Vec<String>);

fn read_images(
    document: &Document,
    buffers: &[gltf::buffer::Data],
    base: Option<&Path>,
    report: &mut Report,
) -> Images {
    let mut images = BTreeMap::new();
    let mut taken = Names::default();
    let mut image_names = Vec::new();
    for image in document.images() {
        let name = taken.unique(image.name().unwrap_or_default(), "image", image.index(), report);
        let (view, mime_type) = match image.source() {
            Source::View { view, mime_type } => (view, mime_type),
            Source::Uri { uri, .. } => {
                match read_uri(uri, base) {
                    Ok((image, converted)) => {
                        if let Some(format) = converted {
                            report
                                .defaults
                                .push(format!("image {name:?} converted from {format} to PNG"));
                        }
                        images.insert(name.clone(), image);
                    }
                    Err(reason) => {
                        let uri = if uri.starts_with("data:") { "inline data" } else { uri };
                        report
                            .losses
                            .push(format!("image {name:?} not read from {uri}: {reason}"));
                    }
                }
                image_names.push(name);
                continue;
            }
        };
        let start = view.offset();
        let data = &buffers[view.buffer().index()][start..start + view.length()];
        images.insert(
            name.clone(),
            Image {
                mime_type: mime_type.into(),
                data: data.into(),
            },
        );
        image_names.push(name);
    }
    (images, image_names)
}

fn migrate(
    migration: &vrm::Migration,
    index: usize,
    material: &mut Material,
    textures: &[Texture],
    report: &mut Report,
) -> bool {
    let image = |texture: u64| {
        let (image, _) = textures.get(usize::try_from(texture).ok()?)?;
        Some(image.clone())
    };
    match migration.material(index, material, &image) {
        Some(Ok(converted)) => {
            *material = converted;
            true
        }
        Some(Err(reason)) => {
            report.losses.push(reason);
            false
        }
        None => false,
    }
}

fn extension_names(material: &Material) -> impl Iterator<Item = String> {
    material
        .textures()
        .filter_map(|texture| texture.extensions.as_ref()?.as_object())
        .flat_map(|extensions| extensions.keys().cloned())
}

fn skin_sets<T: Copy + Default + PartialEq>(
    sets: &[Vec<[T; 4]>],
    n: usize,
    width: Option<usize>,
) -> Result<Option<SkinRows<T>>, Error> {
    if sets.is_empty() {
        return Ok(None);
    }
    let full = sets.len() * 4;
    let width = width.unwrap_or(full);
    if width.div_ceil(4) != sets.len() || sets.iter().any(|s| s.len() != n) {
        return Err(Error::Unsupported("inconsistent skin width or vertex count".into()));
    }
    let mut values = Vec::with_capacity(n * width);
    for i in 0..n {
        for (slot, value) in sets.iter().flat_map(|set| set[i]).enumerate() {
            if slot < width {
                values.push(value);
            } else if value != T::default() {
                return Err(Error::Unsupported("nonzero skin padding".into()));
            }
        }
    }
    Ok(Some(SkinRows {
        width,
        values: values.into(),
    }))
}

fn read_primitive<'s>(
    primitive: &gltf::Primitive,
    path: &SemanticPath,
    extras: &MeshExtras,
    data: impl Clone + Fn(gltf::Buffer) -> Option<&'s [u8]>,
    report: &mut Report,
) -> Result<Mesh, Error> {
    let reader = primitive.reader(data.clone());
    let positions: Column<[f32; 3]> = reader
        .read_positions()
        .ok_or_else(|| Error::Unsupported(format!("part {path} has no POSITION")))?
        .collect();
    let flat: Vec<u32> = reader.read_indices().map_or_else(
        || (0..u32::try_from(positions.len()).expect("glTF counts fit u32")).collect(),
        |indices| indices.into_u32().collect(),
    );
    let sets: BTreeSet<_> = primitive
        .attributes()
        .filter_map(|(name, _)| match name {
            Semantic::Joints(n) | Semantic::Weights(n) => Some(n),
            _ => None,
        })
        .collect();
    let mut joints = Vec::new();
    let mut weights = Vec::new();
    for index in sets {
        let missing = || {
            Error::Unsupported(format!(
                "part {path} needs consecutive paired JOINTS_n and WEIGHTS_n sets starting at zero"
            ))
        };
        if index as usize != joints.len() {
            return Err(missing());
        }
        joints.push(reader.read_joints(index).ok_or_else(missing)?.into_u16().collect());
        weights.push(reader.read_weights(index).ok_or_else(missing)?.into_f32().collect());
    }
    let mut attributes = BTreeMap::new();
    for (semantic, accessor) in primitive.attributes() {
        if core_attribute(&semantic) {
            continue;
        }
        match float_values(&accessor, data.clone()) {
            Some(values) => {
                attributes.insert(
                    semantic.to_string(),
                    Attribute::floats(accessor.dimensions().multiplicity(), values),
                );
            }
            None => report.losses.push(format!(
                "dropped attribute {semantic:?} of part {path}: {:?} {:?}, Kata keeps float attributes",
                accessor.data_type(),
                accessor.dimensions()
            )),
        }
    }
    let mut morphs = Vec::new();
    for (index, target) in primitive.morph_targets().enumerate() {
        let name = extras.target_names.get(index).cloned().unwrap_or_else(|| {
            report
                .defaults
                .push(format!("part {path}: morph {index} named \"{index}\" (no targetNames)"));
            index.to_string()
        });
        if target.tangents().is_some() {
            report
                .losses
                .push(format!("dropped tangent deltas of morph {name} in part {path}"));
        }
        let decode = |a| morph::deltas(a, positions.len(), data.clone());
        let normals = target.normals().map(decode).transpose()?;
        let positions = if let Some(accessor) = target.positions() {
            decode(accessor)?
        } else {
            report
                .defaults
                .push(format!("part {path}: morph {name} has no POSITION deltas; used zeros"));
            vec![[0.0; 3]; positions.len()].into()
        };
        morphs.push((name, Morph { positions, normals }));
    }
    Ok(Mesh {
        indices: flat.as_chunks().0.into(),
        normals: reader.read_normals().map(Iterator::collect),
        uvs: reader.read_tex_coords(0).map(|uvs| uvs.into_f32().collect()),
        joints: skin_sets(&joints, positions.len(), extras.width)?,
        weights: skin_sets(&weights, positions.len(), extras.width)?,
        positions,
        attributes,
        morphs,
        ..Mesh::default()
    })
}

fn float_values<'s>(
    accessor: &Accessor,
    data: impl Clone + Fn(gltf::Buffer) -> Option<&'s [u8]>,
) -> Option<Column<f32>> {
    fn flat<'s, const N: usize>(
        accessor: &Accessor,
        data: impl Clone + Fn(gltf::Buffer) -> Option<&'s [u8]>,
    ) -> Option<Column<f32>>
    where
        [f32; N]: gltf::accessor::Item,
    {
        Iter::<[f32; N]>::new(accessor.clone(), data).map(|items| items.flatten().collect())
    }
    if accessor.data_type() != gltf::accessor::DataType::F32 || accessor.normalized() {
        return None;
    }
    match accessor.dimensions() {
        Dimensions::Scalar => Iter::<f32>::new(accessor.clone(), data).map(Iterator::collect),
        Dimensions::Vec2 => flat::<2>(accessor, data),
        Dimensions::Vec3 => flat::<3>(accessor, data),
        Dimensions::Vec4 => flat::<4>(accessor, data),
        _ => None,
    }
}

const IDENTITY: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d();

fn label(node: &Node) -> String {
    node.name()
        .map_or_else(|| format!("#{}", node.index()), |name| format!("{name:?}"))
}

fn target_names(raw: &gltf::json::Extras, owner: &str, report: &mut Report) -> Result<MeshExtras, Error> {
    if let Some(raw) = raw {
        let keys = serde_json::from_str::<serde_json::Map<String, Value>>(raw.get())?;
        if keys.keys().any(|key| key != "targetNames" && key != "KATA_skin_width") {
            report
                .losses
                .push(format!("dropped extras of {owner} other than targetNames"));
        }
    }
    parse_extras(raw)
}

fn parse_extras<T: for<'de> Deserialize<'de> + Default>(raw: &gltf::json::Extras) -> Result<T, Error> {
    raw.as_ref()
        .map_or_else(|| Ok(T::default()), |raw| Ok(serde_json::from_str(raw.get())?))
}

fn kata_extras(raw: &gltf::json::Extras) -> Result<Option<KataExtras>, Error> {
    Ok(parse_extras::<Extras>(raw)?.kata)
}

fn read_file_extras(document: &Document, tree: &mut PartTree, report: &mut Report) -> Result<(), Error> {
    let Some(raw) = &document.as_json().extras else {
        return Ok(());
    };
    let mut keys = serde_json::from_str::<serde_json::Map<String, Value>>(raw.get())?;
    let kata = keys
        .remove("kata")
        .map(serde_json::from_value::<KataFile>)
        .transpose()?;
    if !keys.is_empty() {
        report.losses.push("dropped file extras other than kata".into());
    }
    if let Some(file) = kata {
        if let Some(rig) = &mut tree.skeleton {
            rig.bind_reference = file.bind_reference;
        }
        tree.relations = file.relations;
        tree.mapping = file.mapping;
        tree.standard = file.standard;
    }
    Ok(())
}

fn dropped_document_parts(document: &Document, kept: &BTreeSet<String>) -> Vec<String> {
    let root = document.as_json();
    let mut warnings: Vec<String> = [("animations", root.animations.len()), ("cameras", root.cameras.len())]
        .into_iter()
        .filter(|(_, count)| *count > 0)
        .map(|(what, count)| {
            format!("dropped {count} {what} (Kata keeps geometry, skeleton, skin, morphs and materials)")
        })
        .collect();
    let extensions: Vec<_> = root
        .extensions_used
        .iter()
        .filter(|name| {
            ![TOON, MTOON, SPEC_GLOSS, vrm::VRM0, vrm::VRM1, vrm::constraint::NAME].contains(&name.as_str())
                && !kept.contains(*name)
        })
        .collect();
    if !extensions.is_empty() {
        warnings.push(format!("dropped extensions {extensions:?}"));
    }
    let extras = std::iter::once(("asset", &root.asset.extras));
    let scenes = root.scenes.iter().map(|scene| ("scene", &scene.extras));
    warnings.extend(
        extras
            .chain(scenes)
            .filter(|(_, raw)| raw.is_some())
            .map(|(what, _)| format!("dropped {what} extras")),
    );
    if let Some(copyright) = &root.asset.copyright {
        warnings.push(format!("dropped asset copyright {copyright:?}"));
    }
    warnings
}

pub struct Built {
    pub root: Value,
    textures: BTreeMap<(String, Option<Sampler>), usize>,
    pub bin: Vec<u8>,
    pub joint_nodes: Vec<usize>,
    pub part_nodes: BTreeMap<SemanticPath, usize>,
}

impl Built {
    /// The index of the texture that pairs this image with this sampler, if any material uses the pair.
    #[must_use]
    pub fn texture(&self, image: &str, sampler: Option<Sampler>) -> Option<usize> {
        self.textures.get(&(image.to_owned(), sampler)).copied()
    }

    pub fn to_glb(&self) -> Result<Vec<u8>, Error> {
        let glb = Glb {
            header: Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: serde_json::to_vec(&self.root)?.into(),
            bin: (!self.bin.is_empty()).then_some(Cow::Borrowed(self.bin.as_slice())),
        };
        let mut bytes = Vec::new();
        glb.to_writer(&mut bytes)?;
        Ok(bytes)
    }
}

pub fn write(tree: &PartTree) -> Result<Vec<u8>, Error> {
    build(tree)?.to_glb()
}

type TextureIndex<'a> = BTreeMap<(&'a str, Option<Sampler>), usize>;

fn material_json(
    name: &str,
    material: &Material,
    textures: &TextureIndex,
    images: &BTreeMap<&str, usize>,
) -> Result<Value, Error> {
    let mut value = material.to_json();
    index_textures(&mut value, &|image, sampler| {
        images
            .contains_key(image)
            .then(|| textures[&(image, sampler)])
            .ok_or_else(|| {
                let known: Vec<_> = images.keys().collect();
                Error::Unsupported(format!(
                    "material {name:?} uses image {image:?}; images: {known:?} (add it with with_image)"
                ))
            })
    })?;
    if let Some(mut body) = value.as_object_mut().and_then(|map| map.remove("toon")) {
        body["specVersion"] = json!(registry().version);
        value["extensions"][TOON] = body;
    }
    value["name"] = json!(name);
    Ok(value)
}

struct LibraryJson {
    materials: Vec<Value>,
    textures: Vec<Value>,
    images: Vec<Value>,
    samplers: Vec<Value>,
    index: BTreeMap<(String, Option<Sampler>), usize>,
}

fn library_json(tree: &PartTree, out: &mut Out) -> Result<LibraryJson, Error> {
    let images: BTreeMap<&str, usize> = tree
        .images
        .keys()
        .enumerate()
        .map(|(index, name)| (name.as_str(), index))
        .collect();
    let used: BTreeSet<(&str, Option<Sampler>)> = tree
        .materials
        .values()
        .flat_map(Material::textures)
        .map(|texture| (texture.image.as_str(), texture.sampler))
        .collect();
    let textures: TextureIndex = used
        .iter()
        .copied()
        .enumerate()
        .map(|(index, key)| (key, index))
        .collect();
    let samplers: BTreeSet<Sampler> = used.iter().filter_map(|(_, sampler)| *sampler).collect();
    let materials = tree
        .materials
        .iter()
        .map(|(name, material)| material_json(name, material, &textures, &images))
        .collect::<Result<Vec<_>, _>>()?;
    let mut image_json = Vec::new();
    for (name, image) in &tree.images {
        image_json.push(json!({"bufferView": out.view(&image.data), "mimeType": image.mime_type, "name": name}));
    }
    let mut texture_json = Vec::new();
    for (image, sampler) in textures.keys() {
        let mut texture = json!({"source": images[image]});
        if let Some(sampler) = sampler {
            texture["sampler"] = json!(samplers.iter().position(|known| known == sampler));
        }
        texture_json.push(texture);
    }
    Ok(LibraryJson {
        materials,
        textures: texture_json,
        images: image_json,
        samplers: samplers.into_iter().map(sampler_json).collect(),
        index: textures
            .into_iter()
            .map(|((image, sampler), index)| ((image.to_owned(), sampler), index))
            .collect(),
    })
}

fn used_extensions(tree: &PartTree) -> BTreeSet<String> {
    tree.materials
        .values()
        .flat_map(|material| {
            let own = material.toon.is_some().then(|| TOON.to_owned());
            own.into_iter().chain(extension_names(material))
        })
        .collect()
}

pub fn build(tree: &PartTree) -> Result<Built, Error> {
    let mut out = Out::default();
    let mut nodes = Vec::new();
    let mut scene = Vec::new();
    let mut skins = Vec::new();
    if let Some(skeleton) = tree.skeleton.as_ref().filter(|skeleton| !skeleton.names.is_empty()) {
        let mut children = vec![Vec::new(); skeleton.names.len()];
        for (child, &parent) in skeleton.parents.iter().enumerate() {
            usize::try_from(parent).map_or_else(|_| scene.push(child), |parent| children[parent].push(child));
        }
        for (index, name) in skeleton.names.iter().enumerate() {
            let mut node = json!({
                "name": name,
                "translation": skeleton.translations[index],
                "rotation": skeleton.rotations[index],
                "scale": skeleton.scales[index],
            });
            if !children[index].is_empty() {
                node["children"] = json!(children[index]);
            }
            nodes.push(node);
        }
        let matrices: Vec<_> = skeleton
            .inverse_binds
            .iter()
            .copied()
            .map(kata_model::transpose)
            .collect();
        let inverse_binds = out.push(&matrices, matrices.len(), Type::Mat4, ComponentType::F32);
        skins.push(
            json!({"joints": (0..skeleton.names.len()).collect::<Vec<_>>(), "inverseBindMatrices": inverse_binds}),
        );
    }
    let joint_nodes: Vec<usize> = (0..nodes.len()).collect();
    let mut meshes = Vec::new();
    let mut part_nodes = BTreeMap::new();
    let mut kept = Vec::new();
    for (path, mesh) in &tree.parts {
        let outputs = mesh.recipe.iter().any(|step| step.output.is_some());
        if outputs {
            out.shared = Some(HashMap::new());
        }
        let extras = node_extras(path, mesh, &mut out, &mut |out, step| {
            let index = tree.parts.len() + kept.len();
            let mut stored = out.mesh(path, step, material(tree, path, step)?);
            stored["extras"]["kata"] = serde_json::to_value(kata_extras_of(path, step, out))?;
            kept.push(stored);
            Ok(index)
        })?;
        let mut node = json!({"name": path, "mesh": meshes.len(), "extras": extras});
        if mesh.joints.is_some() && !skins.is_empty() {
            node["skin"] = json!(0);
        }
        meshes.push(out.mesh(path, mesh, material(tree, path, mesh)?));
        out.shared = None;
        scene.push(nodes.len());
        part_nodes.insert(path.clone(), nodes.len());
        nodes.push(node);
    }
    meshes.extend(kept);
    let library = library_json(tree, &mut out)?;
    let mut root = json!({
        "asset": {"version": "2.0", "generator": concat!("kata ", env!("CARGO_PKG_VERSION"))},
        "scene": 0,
        "scenes": [{"nodes": scene}],
    });
    for (key, items) in [
        ("nodes", nodes),
        ("meshes", meshes),
        ("skins", skins),
        ("materials", library.materials),
        ("samplers", library.samplers),
        ("textures", library.textures),
        ("images", library.images),
        ("accessors", out.accessors),
        ("bufferViews", out.views),
    ] {
        if !items.is_empty() {
            root[key] = Value::Array(items);
        }
    }
    if let Some(extras) = file_extras(tree) {
        root["extras"] = serde_json::to_value(extras)?;
    }
    if !out.bin.is_empty() {
        root["buffers"] = json!([{"byteLength": out.bin.len()}]);
    }
    let used = used_extensions(tree);
    if !used.is_empty() {
        root["extensionsUsed"] = json!(used);
    }
    Ok(Built {
        root,
        textures: library.index,
        bin: out.bin,
        joint_nodes,
        part_nodes,
    })
}

fn material(tree: &PartTree, path: &SemanticPath, mesh: &Mesh) -> Result<Option<usize>, Error> {
    mesh.material
        .as_ref()
        .map(|name| {
            tree.materials.keys().position(|known| known == name).ok_or_else(|| {
                let known: Vec<_> = tree.materials.keys().collect();
                Error::Unsupported(format!(
                    "part {path} uses material {name:?}; materials: {known:?} (add it with with_material)"
                ))
            })
        })
        .transpose()
}

fn file_extras(tree: &PartTree) -> Option<FileExtras> {
    let bind_reference = tree.skeleton.as_ref().and_then(|s| s.bind_reference.clone());
    if tree.relations != Relations::default()
        || !tree.mapping.is_empty()
        || tree.standard.is_some()
        || bind_reference.is_some()
    {
        Some(FileExtras {
            kata: Some(KataFile {
                schema: EXTRAS_SCHEMA,
                relations: tree.relations.clone(),
                bind_reference,
                mapping: tree.mapping.clone(),
                standard: tree.standard,
            }),
        })
    } else {
        None
    }
}

fn view_words<const N: usize>(
    document: &Document,
    buffers: &[gltf::buffer::Data],
    view: usize,
) -> Result<Vec<[u8; N]>, Error> {
    let view = document
        .views()
        .nth(view)
        .ok_or_else(|| Error::Unsupported(format!("Kata extras name buffer view {view}, which does not exist")))?;
    let bytes = &buffers[view.buffer().index()][view.offset()..view.offset() + view.length()];
    let (words, rest) = bytes.as_chunks::<N>();
    if !rest.is_empty() {
        return Err(Error::Unsupported(format!(
            "buffer view {} holds {} bytes; its values take {N} each",
            view.index(),
            bytes.len()
        )));
    }
    Ok(words.to_vec())
}

fn ids(document: &Document, buffers: &[gltf::buffer::Data], view: usize) -> Result<Column<u64>, Error> {
    Ok(view_words(document, buffers, view)?
        .into_iter()
        .map(u64::from_le_bytes)
        .collect())
}

/// What reading a part's Kata extras needs from the file.
struct Stored<'a> {
    document: &'a Document,
    buffers: &'a [gltf::buffer::Data],
    materials: &'a [String],
    remap: Option<&'a [u16]>,
}

impl Stored<'_> {
    fn apply(&self, part: &mut Mesh, path: &SemanticPath, kata: &KataExtras, report: &mut Report) -> Result<(), Error> {
        part.layer = kata.layer;
        part.smooth_grazing = kata
            .smooth_grazing
            .or_else(|| implied_smooth_grazing(kata).then_some(true));
        part.regions.clone_from(&kata.regions);
        part.landmarks.clone_from(&kata.landmarks);
        part.polygon_sizes.clone_from(&kata.polygon_sizes);
        part.point_ids = kata
            .point_ids
            .map(|view| ids(self.document, self.buffers, view))
            .transpose()?;
        part.face_ids = kata
            .face_ids
            .map(|view| ids(self.document, self.buffers, view))
            .transpose()?;
        apply_attributes(part, path, &kata.attributes, self.document, self.buffers)?;
        part.recipe = match (&kata.recipe, &kata.source) {
            (Some(steps), _) => steps
                .iter()
                .map(|step| {
                    let output = step.output.map(|mesh| self.output(mesh, path, report)).transpose()?;
                    Ok(Arc::new(Step::from_file(step.clone(), output.map(Arc::new))))
                })
                .collect::<Result<_, Error>>()?,
            (None, Some(source)) => recipe::flatten(source),
            (None, None) => Vec::new(),
        };
        Ok(())
    }

    fn output(&self, index: usize, path: &SemanticPath, report: &mut Report) -> Result<Mesh, Error> {
        let missing = || Error::Unsupported(format!("part {path}: a step keeps mesh {index}, which does not exist"));
        let mesh = self.document.meshes().nth(index).ok_or_else(missing)?;
        let primitive = mesh.primitives().next().ok_or_else(missing)?;
        let names: MeshExtras = parse_extras(mesh.extras())?;
        let data = |buffer: gltf::Buffer| Some(&*self.buffers[buffer.index()]);
        let mut part = read_primitive(&primitive, path, &names, data, report)?;
        if let Some(remap) = self.remap {
            remap_joints(&mut part, remap, path)?;
        }
        part.material = primitive.material().index().map(|index| self.materials[index].clone());
        if let Some(kata) = kata_extras(mesh.extras())? {
            self.apply(&mut part, path, &kata, report)?;
        }
        Ok(part)
    }
}

/// Before schema 2 the renderer took the setting from these names, so the file could not state it.
fn implied_smooth_grazing(kata: &KataExtras) -> bool {
    kata.schema < 2
        && ["head.face", "head.scalp"]
            .iter()
            .any(|root| within(kata.path.as_str(), root))
}

fn apply_attributes(
    part: &mut Mesh,
    path: &SemanticPath,
    extras: &BTreeMap<String, AttributeExtras>,
    document: &Document,
    buffers: &[gltf::buffer::Data],
) -> Result<(), Error> {
    for (name, kept) in extras {
        let attribute = if let Some(stored) = &kept.stored {
            Attribute {
                level: kept.level,
                carry: kept.carry,
                width: stored.width,
                values: match stored.kind {
                    ValueType::F32 => Values::F32(
                        view_words(document, buffers, stored.values)?
                            .into_iter()
                            .map(f32::from_le_bytes)
                            .collect(),
                    ),
                    ValueType::I32 => Values::I32(
                        view_words(document, buffers, stored.values)?
                            .into_iter()
                            .map(i32::from_le_bytes)
                            .collect(),
                    ),
                },
                edges: stored
                    .edges
                    .map(|view| {
                        let ids = ids(document, buffers, view)?;
                        Ok::<_, Error>(ids.as_chunks::<2>().0.into())
                    })
                    .transpose()?,
            }
        } else {
            {
                let Some(attribute) = part.attributes.get(name) else {
                    return Err(Error::Unsupported(format!(
                        "part {path}: Kata extras describe attribute {name}, which the primitive does not have"
                    )));
                };
                Attribute {
                    level: kept.level,
                    carry: kept.carry,
                    ..attribute.clone()
                }
            }
        };
        part.attributes.insert(name.clone(), attribute);
    }
    Ok(())
}

fn semantic(name: &str) -> Option<Semantic> {
    match serde_json::from_value::<Checked<Semantic>>(json!(name)) {
        Ok(Checked::Valid(semantic)) if !core_attribute(&semantic) => Some(semantic),
        _ => None,
    }
}

/// Kept as a glTF vertex attribute rather than in Kata extras.
#[must_use]
pub fn vertex_attribute(name: &str, attribute: &Attribute) -> bool {
    attribute.is_vertex_floats() && semantic(name).is_some()
}

type Keep<'a> = dyn FnMut(&mut Out, &Mesh) -> Result<usize, Error> + 'a;

fn node_extras(path: &SemanticPath, mesh: &Mesh, out: &mut Out, keep: &mut Keep<'_>) -> Result<Value, Error> {
    let (source, recipe) = match recipe::nest(&mesh.recipe) {
        Some(source) => (Some(source), None),
        None if mesh.recipe.is_empty() => (None, None),
        None => {
            let steps = mesh
                .recipe
                .iter()
                .map(|step| Ok(step.file(step.output.as_deref().map(|kept| keep(out, kept)).transpose()?)))
                .collect::<Result<_, Error>>()?;
            (None, Some(steps))
        }
    };
    let mut kata = kata_extras_of(path, mesh, out);
    kata.source = source;
    kata.recipe = recipe;
    Ok(serde_json::to_value(Extras { kata: Some(kata) })?)
}

fn kata_extras_of(path: &SemanticPath, mesh: &Mesh, out: &mut Out) -> KataExtras {
    KataExtras {
        schema: EXTRAS_SCHEMA,
        path: path.clone(),
        source: None,
        recipe: None,
        layer: mesh.layer,
        smooth_grazing: mesh.smooth_grazing,
        regions: mesh.regions.clone(),
        landmarks: mesh.landmarks.clone(),
        polygon_sizes: mesh.polygon_sizes.clone(),
        point_ids: mesh.point_ids.as_deref().map(|ids| out.ids(ids)),
        face_ids: mesh.face_ids.as_deref().map(|ids| out.ids(ids)),
        attributes: mesh
            .attributes
            .iter()
            .filter_map(|(name, attribute)| {
                let stored = (!vertex_attribute(name, attribute)).then(|| StoredAttribute {
                    kind: match attribute.values {
                        Values::F32(_) => ValueType::F32,
                        Values::I32(_) => ValueType::I32,
                    },
                    width: attribute.width,
                    values: match &attribute.values {
                        Values::F32(values) => out.words(values.iter().map(|x| x.to_le_bytes())),
                        Values::I32(values) => out.words(values.iter().map(|x| x.to_le_bytes())),
                    },
                    edges: attribute.edges.as_deref().map(|edges| out.ids(edges.as_flattened())),
                });
                let default = (attribute.level, attribute.carry) == (Level::Point, Carry::Linear);
                (stored.is_some() || !default).then(|| {
                    let kept = AttributeExtras {
                        level: attribute.level,
                        carry: attribute.carry,
                        stored,
                    };
                    (name.clone(), kept)
                })
            })
            .collect(),
    }
}

#[derive(Default)]
struct Out {
    bin: Vec<u8>,
    accessors: Vec<Value>,
    views: Vec<Value>,
    /// A step and its result may share bytes. Tightly packed vertex accessors each need their own view.
    shared: Option<HashMap<u64, Vec<usize>>>,
}

impl Out {
    fn view(&mut self, bytes: &[u8]) -> usize {
        let start = if let Some(shared) = &mut self.shared {
            let mut hasher = DefaultHasher::new();
            bytes.hash(&mut hasher);
            let offsets = shared.entry(hasher.finish()).or_default();
            offsets
                .iter()
                .copied()
                .find(|&i| self.bin.get(i..i + bytes.len()) == Some(bytes))
                .unwrap_or_else(|| {
                    let i = self.bin.len().next_multiple_of(4);
                    offsets.push(i);
                    i
                })
        } else {
            self.bin.len().next_multiple_of(4)
        };
        if start >= self.bin.len() {
            self.bin.resize(start, 0);
            self.bin.extend_from_slice(bytes);
        }
        self.views
            .push(json!({"buffer": 0, "byteOffset": start, "byteLength": bytes.len()}));
        self.views.len() - 1
    }

    fn ids(&mut self, ids: &[u64]) -> usize {
        self.words(ids.iter().map(|id| id.to_le_bytes()))
    }

    fn words<const N: usize>(&mut self, words: impl Iterator<Item = [u8; N]>) -> usize {
        let bytes: Vec<u8> = words.flatten().collect();
        self.view(&bytes)
    }

    fn push<T: bytemuck::Pod>(&mut self, items: &[T], count: usize, ty: Type, component: ComponentType) -> usize {
        let view = self.view(bytemuck::cast_slice(items));
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": component.as_gl_enum(),
            "count": count,
            "type": ty,
        }));
        self.accessors.len() - 1
    }

    fn vec3(&mut self, items: &[[f32; 3]]) -> usize {
        let index = self.push(items, items.len(), Type::Vec3, ComponentType::F32);
        let [low, high] = kata_model::bounds(items.iter().copied());
        self.accessors[index]["min"] = json!(low);
        self.accessors[index]["max"] = json!(high);
        index
    }

    fn mesh(&mut self, path: &SemanticPath, mesh: &Mesh, material: Option<usize>) -> Value {
        let mut attributes = serde_json::Map::new();
        let mut put = |semantic: &Semantic, accessor: usize| attributes.insert(semantic.to_string(), json!(accessor));
        put(&Semantic::Positions, self.vec3(&mesh.positions));
        if let Some(normals) = &mesh.normals {
            put(
                &Semantic::Normals,
                self.push(normals, normals.len(), Type::Vec3, ComponentType::F32),
            );
        }
        if let Some(uvs) = &mesh.uvs {
            put(
                &Semantic::TexCoords(0),
                self.push(uvs, uvs.len(), Type::Vec2, ComponentType::F32),
            );
        }
        if let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) {
            for set in 0..joints.width.div_ceil(4) {
                let j: Vec<_> = (0..joints.len()).map(|i| joints.quartet(i, set)).collect();
                let w: Vec<_> = (0..weights.len()).map(|i| weights.quartet(i, set)).collect();
                let slot = u32::try_from(set).expect("glTF accessor index");
                put(
                    &Semantic::Joints(slot),
                    self.push(&j, j.len(), Type::Vec4, ComponentType::U16),
                );
                put(
                    &Semantic::Weights(slot),
                    self.push(&w, w.len(), Type::Vec4, ComponentType::F32),
                );
            }
        }
        for (name, attribute) in &mesh.attributes {
            let (Some(semantic), Some(values)) = (semantic(name), attribute.as_floats()) else {
                continue;
            };
            if !vertex_attribute(name, attribute) {
                continue;
            }
            let ty = [Type::Scalar, Type::Vec2, Type::Vec3, Type::Vec4][attribute.width - 1];
            put(&semantic, self.push(values, attribute.rows(), ty, ComponentType::F32));
        }
        let mut primitive = json!({"attributes": attributes, "indices": self.push(&mesh.indices, mesh.indices.len() * 3, Type::Scalar, ComponentType::U32)});
        if let Some(material) = material {
            primitive["material"] = json!(material);
        }
        let mut mesh_json = json!({"name": path, "primitives": []});
        if !mesh.morphs.is_empty() {
            let mut targets = Vec::new();
            for (_, morph) in &mesh.morphs {
                let mut target = json!({Semantic::Positions.to_string(): self.vec3(&morph.positions)});
                if let Some(normals) = &morph.normals {
                    target[Semantic::Normals.to_string()] = json!(self.vec3(normals));
                }
                targets.push(target);
            }
            primitive["targets"] = json!(targets);
        }
        let width = mesh.joints.as_ref().map(|j| j.width).filter(|w| !w.is_multiple_of(4));
        if width.is_some() || !mesh.morphs.is_empty() {
            mesh_json["extras"] = json!(MeshExtras {
                width,
                target_names: mesh.morphs.iter().map(|(name, _)| name.clone()).collect()
            });
        }
        mesh_json["primitives"] = json!([primitive]);
        mesh_json
    }
}
