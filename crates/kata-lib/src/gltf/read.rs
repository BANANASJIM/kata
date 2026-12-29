use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use glam::Mat4;
use gltf::accessor::{Dimensions, Iter};
use gltf::binary::Glb;
use gltf::json::mesh::Semantic;
use gltf::mesh::Mode;
use gltf::{Accessor, Document, Gltf, Node};
use kata_model::{Attribute, Carry, Column, Level, Mesh, Morph, PartTree, PathError, Report, SemanticPath, SkinRows};
use serde_json::Value;

use crate::vrm;

use super::material::{SPEC_GLOSS, read_library};
use super::morph;
use super::skin::{Skins, read_skins};
use super::{Error, MTOON, MeshExtras, core_attribute, label, place};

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
        materials: library.names.clone(),
        images: library.image_names,
        ..vrm::Parts::default()
    };

    let mut tree = PartTree {
        skeleton,
        materials: library.materials,
        images: library.images,
        ..PartTree::default()
    };
    vrm::constraint::read(&root, &parts.joints, &mut tree.drivers, &mut report);
    vrm::spring_bone::read(&root, &parts.joints, &mut tree.spring_bones, &mut report);
    let nodes: Vec<Node> = document.nodes().collect();
    let parents = place::parents(&document);
    for node in document.nodes() {
        if node.extras().is_some() {
            report.losses.push(format!("dropped extras of node {}", label(&node)));
        }
        let Some(mesh) = node.mesh() else {
            if !joints.contains(&node.index()) {
                report.losses.push(format!(
                    "dropped node {} (only mesh and joint nodes are kept)",
                    label(&node)
                ));
            }
            continue;
        };
        // glTF ignores the node transform of a skinned mesh.
        let line = if node.skin().is_none() {
            place::lineage(&parents, node.index())?
        } else {
            Vec::new()
        };
        let world = line.iter().rev().fold(Mat4::IDENTITY, |world, &at| {
            world * Mat4::from_cols_array_2d(&nodes[at].transform().matrix())
        });
        if let Some(joint) = line.iter().find_map(|&at| parts.joints.get(&(at as u64))) {
            report.losses.push(format!(
                "node {} moves with joint {joint}; Kata places its unskinned mesh at rest, so bind it to the joint to \
                 pose it",
                label(&node)
            ));
        }
        let mesh_extras = target_names(mesh.extras(), &format!("mesh {:?}", mesh.name()), &mut report)?;
        let base = node_path(&node, &mesh, &mut report)?;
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
            place::place(&mut part, world);
            part.material = primitive.material().index().map(|index| library.names[index].clone());
            tree.parts.insert(path, part);
        }
    }
    if let Some(edge) = edge {
        let (mapping, expression_options) = edge.semantics(&parts, &tree, &mut report);
        tree.mapping = mapping;
        tree.expression_options = expression_options;
        edge.first_person(&parts, &mut tree, &mut report);
        edge.meta(&parts, &mut tree, &mut report);
        edge.look_at(&mut tree, &mut report);
    }
    Ok((tree, report))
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

fn node_path(node: &Node, mesh: &gltf::Mesh, report: &mut Report) -> Result<SemanticPath, Error> {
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
        let decoded = match semantic {
            Semantic::TexCoords(n) => reader
                .read_tex_coords(n)
                .map(|uvs| (2, uvs.into_f32().flatten().collect::<Column<f32>>())),
            Semantic::Colors(n) => reader.read_colors(n).and_then(|colors| match accessor.dimensions() {
                Dimensions::Vec3 => Some((3, colors.into_rgb_f32().flatten().collect::<Column<f32>>())),
                Dimensions::Vec4 => Some((4, colors.into_rgba_f32().flatten().collect::<Column<f32>>())),
                _ => None,
            }),
            _ => float_values(&accessor, data.clone()).map(|values| (accessor.dimensions().multiplicity(), values)),
        };
        match decoded {
            Some((width, values)) => {
                let (key, level, carry) = canonical_gltf_attribute(&semantic, width);
                let mut attr = Attribute::floats(width, values);
                attr.level = level;
                attr.carry = carry;
                attributes.insert(key, attr);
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

fn canonical_gltf_attribute(semantic: &Semantic, width: usize) -> (String, Level, Carry) {
    match semantic {
        Semantic::Tangents => ("tangent".into(), Level::Corner, Carry::Linear),
        Semantic::TexCoords(n) => (format!("uv{n}"), Level::Corner, Carry::LinearInIsland),
        Semantic::Colors(0) => ("color".into(), Level::Corner, Carry::Linear),
        Semantic::Colors(n) => (format!("color{n}"), Level::Corner, Carry::Linear),
        _ => {
            let raw = semantic.to_string();
            match (raw.as_str(), width) {
                ("_OUTLINE_NORMAL", 3) => ("outline_normal".into(), Level::Point, Carry::Linear),
                ("_OUTLINE_WIDTH", 1) => ("outline_width".into(), Level::Point, Carry::Linear),
                ("_OUTLINE_Z", 1) => ("outline_z".into(), Level::Point, Carry::Linear),
                ("_FLOW", 2) => ("flow".into(), Level::Corner, Carry::LinearInIsland),
                ("_SHADING_NORMAL", 3) => ("shading_normal".into(), Level::Corner, Carry::Linear),
                _ => (raw, Level::Point, Carry::Linear),
            }
        }
    }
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

fn target_names(raw: &gltf::json::Extras, owner: &str, report: &mut Report) -> Result<MeshExtras, Error> {
    if let Some(raw) = raw {
        let keys = serde_json::from_str::<serde_json::Map<String, Value>>(raw.get())?;
        if keys.keys().any(|key| key != "targetNames" && key != "KATA_skin_width") {
            report
                .losses
                .push(format!("dropped extras of {owner} other than targetNames"));
        }
    }
    raw.as_ref()
        .map_or_else(|| Ok(MeshExtras::default()), |raw| Ok(serde_json::from_str(raw.get())?))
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
            ![
                MTOON,
                SPEC_GLOSS,
                vrm::VRM0,
                vrm::VRM1,
                vrm::constraint::NAME,
                vrm::spring_bone::NAME,
                vrm::spring_bone::EXTENDED_COLLIDER_NAME,
                vrm::spring_bone::LIMIT_NAME,
            ]
            .contains(&name.as_str())
                && !kept.contains(*name)
        })
        .collect();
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
