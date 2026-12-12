use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;

use gltf::accessor::{Dimensions, Iter};
use gltf::binary::{Glb, Header};
use gltf::image::Source;
use gltf::json::accessor::{ComponentType, Type};
use gltf::json::mesh::Semantic;
use gltf::json::validation::Checked;
use gltf::mesh::Mode;
use gltf::{Accessor, Document, Gltf, Node};
use kata_model::{
    Attribute, Column, EXTRAS_SCHEMA, Extras, Image, KataExtras, Material, Mesh, Morph, PartTree, PathError, Report,
    SemanticPath, Skeleton,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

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
}

const MTOON: &str = "VRMC_materials_mtoon";
const MTOON_SPEC_VERSION: &str = "1.0";

const CORE: [Semantic; 5] = [
    Semantic::Positions,
    Semantic::Normals,
    Semantic::TexCoords(0),
    Semantic::Joints(0),
    Semantic::Weights(0),
];

pub fn read(bytes: &[u8], base: Option<&Path>) -> Result<(PartTree, Report), Error> {
    let Gltf { document, blob } = Gltf::from_slice(bytes)?;
    let buffers = gltf::import_buffers(&document, base, blob)?;
    let data = |buffer: gltf::Buffer| Some(&*buffers[buffer.index()]);
    let mut report = Report {
        losses: dropped_document_parts(&document),
        ..Report::default()
    };
    let library = read_library(bytes, &document, &buffers, &mut report)?;

    let (skeleton, joints) = read_skins(&document, data, &mut report)?;

    let mut parts = BTreeMap::new();
    let mut named_by_gltf = 0;
    for node in document.nodes() {
        let extras = kata_extras(node.extras())?;
        if extras.is_none() && node.extras().is_some() {
            report
                .losses
                .push(format!("dropped non-Kata extras of node {}", label(&node)));
        }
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
        let mesh_extras = mesh_extras(&mesh, &mut report)?;
        let base = if let Some(kata) = &extras {
            kata.path.clone()
        } else {
            named_by_gltf += 1;
            node_path(&node)?
        };
        let primitives: Vec<_> = mesh.primitives().collect();
        for primitive in &primitives {
            let path = if primitives.len() == 1 {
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
                SemanticPath::from_name(&format!("{base}.{suffix}"))?
            };
            if primitive.mode() != Mode::Triangles {
                report.losses.push(format!(
                    "dropped part {path}: mode {:?}, Kata reads triangles",
                    primitive.mode()
                ));
                continue;
            }
            let mut part = read_primitive(primitive, &path, &mesh_extras, data, &mut report)?;
            part.material = primitive.material().index().map(|index| library.names[index].clone());
            if let Some(kata) = &extras {
                part.regions.clone_from(&kata.regions);
                part.landmarks.clone_from(&kata.landmarks);
            }
            if parts.insert(path.clone(), part).is_some() {
                return Err(Error::Unsupported(format!(
                    "two glTF meshes map to part path {path}; rename one so names differ in letters or digits"
                )));
            }
        }
    }
    if named_by_gltf > 0 {
        report.defaults.push(format!(
            "paths of {named_by_gltf} glTF nodes derived from their names (no Kata extras)"
        ));
    }
    let tree = PartTree {
        parts,
        skeleton,
        materials: library.materials,
        images: library.images,
    };
    Ok((tree, report))
}

fn read_skins<'s>(
    document: &Document,
    data: impl Clone + Fn(gltf::Buffer) -> Option<&'s [u8]>,
    report: &mut Report,
) -> Result<(Option<Skeleton>, Vec<usize>), Error> {
    let skins: Vec<_> = document.skins().collect();
    let skeleton = match skins.as_slice() {
        [] => None,
        [skin] => Some(read_skeleton(skin, document, data, report)?),
        _ => {
            return Err(Error::Unsupported(format!(
                "file has {} skins; Kata reads at most one",
                skins.len()
            )));
        }
    };
    let joints: Vec<usize> = skins
        .iter()
        .flat_map(|skin| skin.joints().map(|joint| joint.index()))
        .collect();
    Ok((skeleton, joints))
}

struct Library {
    materials: BTreeMap<String, Material>,
    images: BTreeMap<String, Image>,
    names: Vec<String>,
}

fn name_of(
    given: Option<&str>,
    kind: &str,
    index: usize,
    taken: &[String],
    report: &mut Report,
) -> Result<String, Error> {
    let name = given.map_or_else(
        || {
            let name = format!("{kind}{index}");
            report
                .defaults
                .push(format!("{kind} {index} has no name; named {name}"));
            name
        },
        str::to_owned,
    );
    if taken.contains(&name) {
        return Err(Error::Unsupported(format!(
            "two {kind}s are named {name:?}; rename one so names differ"
        )));
    }
    Ok(name)
}

fn swap_key(
    value: &mut Value,
    from: &str,
    to: &str,
    convert: &dyn Fn(Value) -> Result<Value, Error>,
) -> Result<(), Error> {
    match value {
        Value::Object(map) => {
            if let Some(old) = map.remove(from) {
                map.insert(to.into(), convert(old)?);
            }
            map.values_mut().try_for_each(|item| swap_key(item, from, to, convert))
        }
        Value::Array(items) => items.iter_mut().try_for_each(|item| swap_key(item, from, to, convert)),
        _ => Ok(()),
    }
}

fn read_library(
    bytes: &[u8],
    document: &Document,
    buffers: &[gltf::buffer::Data],
    report: &mut Report,
) -> Result<Library, Error> {
    let json = Glb::from_slice(bytes).map_or(Cow::Borrowed(bytes), |glb| glb.json);
    let root: Value = serde_json::from_slice(&json)?;
    let mut images = BTreeMap::new();
    let mut image_names = Vec::new();
    for image in document.images() {
        let name = name_of(image.name(), "image", image.index(), &image_names, report)?;
        let Source::View { view, mime_type } = image.source() else {
            return Err(Error::Unsupported(format!(
                "image {name:?} is stored by uri; embed it in a GLB, which Kata reads images from"
            )));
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
    let texture_names: Vec<&String> = document
        .textures()
        .map(|texture| &image_names[texture.source().index()])
        .collect();
    let mut materials = BTreeMap::new();
    let mut names = Vec::new();
    for (index, mut value) in root
        .get("materials")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .cloned()
        .enumerate()
    {
        let map = value.as_object_mut().expect("glTF materials are objects");
        let name = name_of(
            map.remove("name").as_ref().and_then(Value::as_str),
            "material",
            index,
            &names,
            report,
        )?;
        if map.remove("extras").is_some() {
            report.losses.push(format!("dropped extras of material {name:?}"));
        }
        if let Some(Value::Object(mut mtoon)) = map
            .remove("extensions")
            .and_then(|mut extensions| extensions.get_mut(MTOON).map(Value::take))
        {
            mtoon.remove("specVersion");
            map.insert("mtoon".into(), mtoon.into());
        }
        swap_key(&mut value, "index", "image", &|texture| {
            Ok(json!(texture_names[serde_json::from_value::<usize>(texture)?]))
        })?;
        let material =
            serde_json::from_value(value).map_err(|error| Error::Unsupported(format!("material {name:?}: {error}")))?;
        materials.insert(name.clone(), material);
        names.push(name);
    }
    Ok(Library {
        materials,
        images,
        names,
    })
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
    let mut attributes = BTreeMap::new();
    for (semantic, accessor) in primitive.attributes() {
        if CORE.contains(&semantic) {
            continue;
        }
        match float_values(&accessor, data.clone()) {
            Some(values) => {
                attributes.insert(
                    semantic.to_string(),
                    Attribute {
                        width: accessor.dimensions().multiplicity(),
                        values,
                    },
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
    for (index, (deltas, normals, tangents)) in reader.read_morph_targets().enumerate() {
        let name = extras.target_names.get(index).cloned().unwrap_or_else(|| {
            report
                .defaults
                .push(format!("part {path}: morph {index} named \"{index}\" (no targetNames)"));
            index.to_string()
        });
        if tangents.is_some() {
            report
                .losses
                .push(format!("dropped tangent deltas of morph {name} in part {path}"));
        }
        let positions = deltas.map_or_else(
            || {
                report
                    .defaults
                    .push(format!("part {path}: morph {name} has no POSITION deltas; used zeros"));
                vec![[0.0; 3]; positions.len()].into()
            },
            Iterator::collect,
        );
        morphs.push((
            name,
            Morph {
                positions,
                normals: normals.map(Iterator::collect),
            },
        ));
    }
    Ok(Mesh {
        indices: flat.as_chunks().0.into(),
        normals: reader.read_normals().map(Iterator::collect),
        uvs: reader.read_tex_coords(0).map(|uvs| uvs.into_f32().collect()),
        joints: reader.read_joints(0).map(|joints| joints.into_u16().collect()),
        weights: reader.read_weights(0).map(|weights| weights.into_f32().collect()),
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

fn read_skeleton<'s>(
    skin: &gltf::Skin,
    document: &Document,
    data: impl Clone + Fn(gltf::Buffer) -> Option<&'s [u8]>,
    report: &mut Report,
) -> Result<Skeleton, Error> {
    let joints: Vec<Node> = skin.joints().collect();
    let mut parent = vec![None; document.nodes().len()];
    for node in document.nodes() {
        for child in node.children() {
            parent[child.index()] = Some(node.index());
        }
    }
    let mut names: Vec<SemanticPath> = Vec::with_capacity(joints.len());
    for joint in &joints {
        let name = match kata_extras(joint.extras())? {
            Some(kata) => kata.path,
            None => node_path(joint)?,
        };
        if names.contains(&name) {
            return Err(Error::Unsupported(format!(
                "two joints map to name {name}; rename joint {} so names differ in letters or digits",
                label(joint)
            )));
        }
        names.push(name);
    }
    let inverse_binds = skin.reader(data).read_inverse_bind_matrices().map_or_else(
        || {
            report
                .defaults
                .push("skin has no inverseBindMatrices; used identity matrices".into());
            vec![IDENTITY; joints.len()].into()
        },
        |matrices| matrices.map(transpose).collect(),
    );
    for joint in &joints {
        if matches!(joint.transform(), gltf::scene::Transform::Matrix { .. }) {
            report.losses.push(format!(
                "joint {} matrix decomposed into translation, rotation, scale",
                label(joint)
            ));
        }
    }
    let trs: Vec<_> = joints.iter().map(|joint| joint.transform().decomposed()).collect();
    Ok(Skeleton {
        names: names.into(),
        parents: joints
            .iter()
            .map(|joint| {
                parent[joint.index()]
                    .and_then(|node| joints.iter().position(|other| other.index() == node))
                    .map_or(-1, |slot| i32::try_from(slot).expect("glTF joint counts fit i32"))
            })
            .collect(),
        translations: trs.iter().map(|(t, _, _)| *t).collect(),
        rotations: trs.iter().map(|(_, r, _)| *r).collect(),
        scales: trs.iter().map(|(_, _, s)| *s).collect(),
        inverse_binds,
    })
}

fn transpose(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    std::array::from_fn(|row| std::array::from_fn(|column| m[column][row]))
}

const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn label(node: &Node) -> String {
    node.name()
        .map_or_else(|| format!("#{}", node.index()), |name| format!("{name:?}"))
}

fn node_path(node: &Node) -> Result<SemanticPath, Error> {
    let name = node
        .name()
        .or_else(|| node.mesh().and_then(|mesh| mesh.name()))
        .unwrap_or_default();
    SemanticPath::from_name(name).map_err(|error| Error::Unsupported(format!("node {}: {error}", label(node))))
}

fn mesh_extras(mesh: &gltf::Mesh, report: &mut Report) -> Result<MeshExtras, Error> {
    if let Some(raw) = mesh.extras() {
        let keys = serde_json::from_str::<serde_json::Map<String, Value>>(raw.get())?;
        if keys.keys().any(|key| key != "targetNames") {
            report.losses.push(format!(
                "dropped extras of mesh {:?} other than targetNames",
                mesh.name()
            ));
        }
    }
    parse_extras(mesh.extras())
}

fn parse_extras<T: for<'de> Deserialize<'de> + Default>(raw: &gltf::json::Extras) -> Result<T, Error> {
    raw.as_ref()
        .map_or_else(|| Ok(T::default()), |raw| Ok(serde_json::from_str(raw.get())?))
}

fn kata_extras(raw: &gltf::json::Extras) -> Result<Option<KataExtras>, Error> {
    Ok(parse_extras::<Extras>(raw)?.kata)
}

fn dropped_document_parts(document: &Document) -> Vec<String> {
    let root = document.as_json();
    let mut warnings: Vec<String> = [
        ("samplers", root.samplers.len()),
        ("animations", root.animations.len()),
        ("cameras", root.cameras.len()),
    ]
    .into_iter()
    .filter(|(_, count)| *count > 0)
    .map(|(what, count)| format!("dropped {count} {what} (Kata keeps geometry, skeleton, skin, morphs and materials)"))
    .collect();
    let extensions: Vec<_> = root.extensions_used.iter().filter(|name| *name != MTOON).collect();
    if !extensions.is_empty() {
        warnings.push(format!("dropped extensions {extensions:?}"));
    }
    let extras = [("file", &root.extras), ("asset", &root.asset.extras)].into_iter();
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
    pub bin: Vec<u8>,
    pub part_nodes: BTreeMap<SemanticPath, usize>,
}

impl Built {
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

fn material_json(name: &str, material: &Material, images: &BTreeMap<&str, usize>) -> Result<Value, Error> {
    let mut value = material.to_json();
    swap_key(&mut value, "image", "index", &|image| {
        let image = image.as_str().unwrap_or_default();
        images.get(image).map(|index| json!(index)).ok_or_else(|| {
            let known: Vec<_> = images.keys().collect();
            Error::Unsupported(format!(
                "material {name:?} uses image {image:?}; images: {known:?} (add it with with_image)"
            ))
        })
    })?;
    if let Some(mtoon) = value.as_object_mut().and_then(|map| map.remove("mtoon")) {
        let mut mtoon = mtoon;
        mtoon["specVersion"] = json!(MTOON_SPEC_VERSION);
        value["extensions"] = json!({ MTOON: mtoon });
    }
    value["name"] = json!(name);
    Ok(value)
}

pub fn build(tree: &PartTree) -> Result<Built, Error> {
    let mut out = Out::default();
    let mut nodes = Vec::new();
    let mut scene = Vec::new();
    let mut skins = Vec::new();
    if let Some(skeleton) = &tree.skeleton {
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
                "extras": node_extras(name, &Mesh::default())?,
            });
            if !children[index].is_empty() {
                node["children"] = json!(children[index]);
            }
            nodes.push(node);
        }
        let matrices: Vec<_> = skeleton.inverse_binds.iter().copied().map(transpose).collect();
        let inverse_binds = out.push(&matrices, matrices.len(), Type::Mat4, ComponentType::F32);
        skins.push(
            json!({"joints": (0..skeleton.names.len()).collect::<Vec<_>>(), "inverseBindMatrices": inverse_binds}),
        );
    }
    let mut meshes = Vec::new();
    let mut part_nodes = BTreeMap::new();
    for (path, mesh) in &tree.parts {
        let mut node = json!({"name": path, "mesh": meshes.len(), "extras": node_extras(path, mesh)?});
        if mesh.joints.is_some() && !skins.is_empty() {
            node["skin"] = json!(0);
        }
        let material = mesh
            .material
            .as_ref()
            .map(|name| {
                tree.materials.keys().position(|known| known == name).ok_or_else(|| {
                    let known: Vec<_> = tree.materials.keys().collect();
                    Error::Unsupported(format!(
                        "part {path} uses material {name:?}; materials: {known:?} (add it with with_material)"
                    ))
                })
            })
            .transpose()?;
        meshes.push(out.mesh(path, mesh, material)?);
        scene.push(nodes.len());
        part_nodes.insert(path.clone(), nodes.len());
        nodes.push(node);
    }
    let image_index: BTreeMap<&str, usize> = tree
        .images
        .keys()
        .enumerate()
        .map(|(index, name)| (name.as_str(), index))
        .collect();
    let materials = tree
        .materials
        .iter()
        .map(|(name, material)| material_json(name, material, &image_index))
        .collect::<Result<Vec<_>, _>>()?;
    let mut images = Vec::new();
    let mut textures = Vec::new();
    for (name, image) in &tree.images {
        textures.push(json!({"source": images.len()}));
        images.push(json!({"bufferView": out.view(&image.data), "mimeType": image.mime_type, "name": name}));
    }
    let mut root = json!({
        "asset": {"version": "2.0", "generator": concat!("kata ", env!("CARGO_PKG_VERSION"))},
        "scene": 0,
        "scenes": [{"nodes": scene}],
    });
    for (key, items) in [
        ("nodes", nodes),
        ("meshes", meshes),
        ("skins", skins),
        ("materials", materials),
        ("textures", textures),
        ("images", images),
        ("accessors", out.accessors),
        ("bufferViews", out.views),
    ] {
        if !items.is_empty() {
            root[key] = Value::Array(items);
        }
    }
    if !out.bin.is_empty() {
        root["buffers"] = json!([{"byteLength": out.bin.len()}]);
    }
    if tree.materials.values().any(|material| material.mtoon.is_some()) {
        root["extensionsUsed"] = json!([MTOON]);
    }
    Ok(Built {
        root,
        bin: out.bin,
        part_nodes,
    })
}

fn node_extras(path: &SemanticPath, mesh: &Mesh) -> Result<Value, Error> {
    Ok(serde_json::to_value(Extras {
        kata: Some(KataExtras {
            schema: EXTRAS_SCHEMA,
            path: path.clone(),
            regions: mesh.regions.clone(),
            landmarks: mesh.landmarks.clone(),
        }),
    })?)
}

#[derive(Default)]
struct Out {
    bin: Vec<u8>,
    accessors: Vec<Value>,
    views: Vec<Value>,
}

impl Out {
    fn view(&mut self, bytes: &[u8]) -> usize {
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        self.views
            .push(json!({"buffer": 0, "byteOffset": self.bin.len(), "byteLength": bytes.len()}));
        self.bin.extend_from_slice(bytes);
        self.views.len() - 1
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
        let bound = |pick: fn(f32, f32) -> f32, start: f32| {
            items.iter().fold([start; 3], |acc, item| {
                std::array::from_fn(|axis| pick(acc[axis], item[axis]))
            })
        };
        self.accessors[index]["min"] = json!(bound(f32::min, f32::INFINITY));
        self.accessors[index]["max"] = json!(bound(f32::max, f32::NEG_INFINITY));
        index
    }

    fn mesh(&mut self, path: &SemanticPath, mesh: &Mesh, material: Option<usize>) -> Result<Value, Error> {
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
        if let Some(joints) = &mesh.joints {
            put(
                &Semantic::Joints(0),
                self.push(joints, joints.len(), Type::Vec4, ComponentType::U16),
            );
        }
        if let Some(weights) = &mesh.weights {
            put(
                &Semantic::Weights(0),
                self.push(weights, weights.len(), Type::Vec4, ComponentType::F32),
            );
        }
        for (name, attribute) in &mesh.attributes {
            let semantic = match serde_json::from_value::<Checked<Semantic>>(json!(name)) {
                Ok(Checked::Valid(semantic)) if !CORE.contains(&semantic) => semantic,
                _ => {
                    return Err(Error::Unsupported(format!(
                        "part {path}: attribute {name:?} is not a glTF attribute name; \
                         start custom names with _ (like _{name}) or use COLOR_n, TEXCOORD_n (n >= 1), TANGENT"
                    )));
                }
            };
            let ty = match attribute.width {
                1 => Type::Scalar,
                2 => Type::Vec2,
                3 => Type::Vec3,
                4 => Type::Vec4,
                width => {
                    return Err(Error::Unsupported(format!(
                        "part {path}: attribute {name} has {width} components; glTF stores 1 to 4"
                    )));
                }
            };
            let count = attribute.values.len() / attribute.width;
            put(&semantic, self.push(&attribute.values, count, ty, ComponentType::F32));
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
            mesh_json["extras"] = json!(MeshExtras {
                target_names: mesh.morphs.iter().map(|(name, _)| name.clone()).collect()
            });
        }
        mesh_json["primitives"] = json!([primitive]);
        Ok(mesh_json)
    }
}
