//! Lossy export of a character to a target format, with a manifest of what was lost.
mod driver;
mod gaze;
mod gaze_clearance;
mod humanoid;
mod look_at;
mod mtoon;
mod profile;
mod rest;
mod spring_bone;

use humanoid::{edge, humanoid};
pub use look_at::{Gaze, LookAtMode};
use rest::{faces_backward, rest};
use std::collections::btree_map::Entry as MapEntry;
use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
pub use kata_kernel::NormalPolicy;
use kata_kernel::weights::merged_row;
use kata_lib::gltf;
use kata_lib::vrm::VRM1 as VRM;
use kata_model::{
    Attribute, Column, FirstPersonType, Level, MToon, Mapping, Mesh, Morph, OverrideType, PartTree, SemanticPath,
    TextureRef, Values, bare_name, insert_column, skin_columns, smooth_vertex_normals,
};
use serde::Serialize;
use serde_json::{Map, Value, json};

use profile::MetaType;
pub use profile::Profile;

/// How per-corner `shading_normal` is emitted into glTF / VRM vertex attributes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShadingNormalPolicy {
    /// Bake `shading_normal` into glTF `NORMAL` so standard viewers render stylized normals directly.
    #[default]
    BakeToNormal,
    /// Keep geometric `NORMAL` and export `shading_normal` as custom glTF attribute `_SHADING_NORMAL`.
    Keep,
}

const ALLOWED_CUSTOM_ATTRIBUTES: &[&str] = &[
    "_OUTLINE_NORMAL",
    "_SHADING_NORMAL",
    "_OUTLINE_WIDTH",
    "_OUTLINE_Z",
    "_FLOW",
];

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Input(String),
    #[error(transparent)]
    Gltf(#[from] gltf::Error),
    #[error("{0}")]
    Gpu(#[from] kata_gpu::Error),
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Converted,
    Defaulted,
    Dropped,
    Suspect,
}

#[derive(Debug, Serialize)]
pub struct Entry {
    pub kind: Kind,
    pub subject: String,
    pub note: String,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub location: Option<Location>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mapping: Option<Mapping>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<Value>,
}

#[derive(Debug, Serialize)]
pub struct Location {
    pub profile: String,
    pub material: String,
    pub parts: Vec<String>,
    pub semantic: String,
    pub fallback: String,
    pub reason: &'static str,
}

pub type Manifest = Vec<Entry>;

fn entry(manifest: &mut Manifest, kind: Kind, subject: impl Into<String>, note: impl Into<String>) {
    manifest.push(Entry {
        kind,
        subject: subject.into(),
        note: note.into(),
        location: None,
        mapping: None,
        diagnostics: None,
    });
}

fn drop_faceless_parts(tree: &mut PartTree, manifest: &mut Manifest) {
    let faceless: Vec<(SemanticPath, bool)> = tree
        .parts
        .iter()
        .filter(|(_, mesh)| mesh.positions.is_empty() || mesh.indices.is_empty())
        .map(|(path, mesh)| {
            let has_edges = mesh.attributes.values().any(|attr| attr.level == Level::Edge);
            (path.clone(), has_edges)
        })
        .collect();
    for (path, has_edges) in faceless {
        tree.parts.remove(&path);
        let note = if has_edges {
            "faceless edge-curve geometry skipped: mesh-only glTF/VRM does not support faceless curve primitives"
        } else {
            "faceless geometry skipped: mesh-only glTF/VRM requires at least one triangle and forbids count=0 accessors"
        };
        entry(manifest, Kind::Dropped, format!("part {path}"), note);
    }
}

const fn invalid<T>(message: String) -> Result<T, Error> {
    Err(Error::Input(message))
}

pub const CORE: &str = "gltf";

fn lost(tree: &PartTree, manifest: &mut Manifest, name: &str, profile: &str, semantic: &str, fallback: &str) {
    let parts = tree
        .parts
        .iter()
        .filter(|(_, mesh)| mesh.material.as_deref() == Some(name))
        .map(|(path, _)| path.to_string())
        .collect();
    manifest.push(Entry {
        kind: Kind::Dropped,
        subject: format!("material {name}"),
        note: format!("{semantic} unsupported in {profile}, using {fallback}"),
        mapping: None,
        diagnostics: None,
        location: Some(Location {
            profile: profile.into(),
            material: name.into(),
            semantic: semantic.into(),
            parts,
            fallback: fallback.into(),
            reason: "unsupported",
        }),
    });
}

fn distribution(
    tree: &mut PartTree,
    extra_textures: &[&TextureRef],
    extra_images: &[&str],
) -> Result<gltf::Built, Error> {
    let used: BTreeSet<String> = tree
        .materials
        .values()
        .flat_map(kata_model::Material::textures)
        .chain(extra_textures.iter().copied())
        .map(|t| t.image.clone())
        .chain(extra_images.iter().map(|&name| name.to_owned()))
        .collect();
    tree.images.retain(|key, _| used.contains(key));

    Ok(gltf::build_with_textures(tree, extra_textures)?)
}

fn unit_vec3_column(values: &[f32]) -> Column<[f32; 3]> {
    values
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&[x, y, z]| {
            let v = Vec3::new(x, y, z);
            if v.is_finite() {
                v.try_normalize().unwrap_or(Vec3::Z).to_array()
            } else {
                Vec3::Z.to_array()
            }
        })
        .collect()
}

fn unit_vec3_attribute(values: &[f32], level: Level) -> Attribute {
    let unit = unit_vec3_column(values);
    let mut attr = Attribute::floats(3, unit.as_flattened().to_vec());
    attr.level = level;
    attr
}

const VERTEX_LEVELS: [Level; 2] = [Level::Corner, Level::Point];

/// Removes the column of a name that has one row of `width` floats per vertex, a corner one before a point one.
fn take_vertex_floats(mesh: &mut Mesh, name: &str, width: usize) -> Option<Attribute> {
    let level = VERTEX_LEVELS.into_iter().find(|&level| {
        mesh.column(level, name)
            .is_some_and(|attr| attr.is_vertex_floats() && attr.width == width)
    })?;
    mesh.remove_column(level, name)
}

/// Adds a column under a name that no other per-vertex column keeps.
fn put_vertex_column(mesh: &mut Mesh, name: &str, attr: Attribute) {
    for level in VERTEX_LEVELS {
        mesh.remove_column(level, name);
    }
    insert_column(&mut mesh.attributes, name, attr);
}

fn perpendicular_unit(n: Vec3) -> Vec3 {
    let axis = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    axis.cross(n).normalize()
}

fn reorthogonalize_tangents(mesh: &mut Mesh, normals: &[[f32; 3]]) {
    let columns = ["tangent", "TANGENT"].map(|name| VERTEX_LEVELS.map(|level| (level, name)));
    for (level, name) in columns.into_iter().flatten() {
        let Some(attr) = mesh.column_mut(level, name) else {
            continue;
        };
        if !attr.is_vertex_floats() || !matches!(attr.width, 3 | 4) || attr.rows() != normals.len() {
            continue;
        }
        let width = attr.width;
        if let Values::F32(ref mut col) = attr.values {
            let mut updated = Vec::with_capacity(col.len());
            for (chunk, &n_arr) in col.chunks_exact(width).zip(normals.iter()) {
                let n = Vec3::from_array(n_arr);
                let t_raw = Vec3::new(chunk[0], chunk[1], chunk[2]);
                let orth = t_raw
                    .is_finite()
                    .then(|| t_raw.try_normalize())
                    .flatten()
                    .filter(|t| n.dot(*t).abs() <= 0.9999)
                    .and_then(|t| (t - n * n.dot(t)).try_normalize())
                    .unwrap_or_else(|| perpendicular_unit(n));
                updated.extend_from_slice(&orth.to_array());
                if width == 4 {
                    updated.push(if chunk[3] < 0.0 { -1.0 } else { 1.0 });
                }
            }
            *col = updated.into();
        }
    }
}

fn ensure_smooth_normals(path: &SemanticPath, mesh: &mut Mesh, manifest: &mut Manifest) {
    if mesh.normals.is_some() {
        return;
    }
    let smooth = smooth_vertex_normals(mesh);
    reorthogonalize_tangents(mesh, &smooth);
    mesh.normals = Some(smooth);
    entry(
        manifest,
        Kind::Defaulted,
        format!("part {path}"),
        "computed smooth unit vertex normals (absent corner['normal'])",
    );
}

fn map_part_normals(
    path: &SemanticPath,
    mesh: &mut Mesh,
    shading_normals: ShadingNormalPolicy,
    manifest: &mut Manifest,
) -> bool {
    let empty = |normals: &Column<[f32; 3]>| {
        normals
            .iter()
            .filter(|&&n| Vec3::from(n).try_normalize().is_none())
            .count()
    };
    if let Some((normals, count)) = mesh
        .normals
        .as_ref()
        .map(|n| (n, empty(n)))
        .filter(|&(_, count)| count > 0)
    {
        mesh.normals = Some(unit_vec3_column(normals.as_flattened()));
        let note = format!("{count} normals of no length, where faces have no area, point to +Z: glTF needs unit ones");
        entry(manifest, Kind::Defaulted, format!("part {path}"), note);
    }
    let Some(attr) = take_vertex_floats(mesh, "shading_normal", 3) else {
        ensure_smooth_normals(path, mesh, manifest);
        return false;
    };
    let values = attr.as_floats().expect("vertex floats");
    match shading_normals {
        ShadingNormalPolicy::BakeToNormal => {
            for level in VERTEX_LEVELS {
                mesh.remove_column(level, "_SHADING_NORMAL");
            }
            let baked = unit_vec3_column(values);
            reorthogonalize_tangents(mesh, &baked);
            mesh.normals = Some(baked);
        }
        ShadingNormalPolicy::Keep => {
            put_vertex_column(mesh, "_SHADING_NORMAL", unit_vec3_attribute(values, Level::Corner));
            ensure_smooth_normals(path, mesh, manifest);
        }
    }
    true
}

fn map_normal_and_outline_attributes(
    tree: &mut PartTree,
    shading_normals: ShadingNormalPolicy,
    manifest: &mut Manifest,
) -> Result<(), Error> {
    let mut groups: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (path, mesh) in &mut tree.parts {
        if map_part_normals(path, mesh, shading_normals, manifest) {
            groups.entry("shading_normal").or_default().push(path.as_str());
        }
        if let Some(attr) = take_vertex_floats(mesh, "outline_normal", 3) {
            let values = attr.as_floats().expect("vertex floats");
            put_vertex_column(mesh, "_OUTLINE_NORMAL", unit_vec3_attribute(values, Level::Point));
            groups.entry("_OUTLINE_NORMAL").or_default().push(path.as_str());
        }
        if let Some(mut attr) = take_vertex_floats(mesh, "outline_width", 1) {
            attr.level = Level::Point;
            if let Values::F32(ref mut col) = attr.values {
                *col = col
                    .iter()
                    .map(|&v| if v.is_finite() && v >= 0.0 { v } else { 0.0 })
                    .collect();
            }
            put_vertex_column(mesh, "_OUTLINE_WIDTH", attr);
            groups.entry("_OUTLINE_WIDTH").or_default().push(path.as_str());
        }
        if let Some(attr) = mesh.remove_column(Level::Point, "outline_z") {
            attr.validate("outline_z", mesh)
                .map_err(|err| Error::Input(format!("part {path}: {err}")))?;
            put_vertex_column(mesh, "_OUTLINE_Z", attr);
            groups.entry("_OUTLINE_Z").or_default().push(path.as_str());
        }
        if let Some(mut attr) = take_vertex_floats(mesh, "flow", 2) {
            attr.level = Level::Corner;
            if let Values::F32(ref mut col) = attr.values {
                let sanitized: Vec<f32> = col.iter().map(|&v| if v.is_finite() { v } else { 0.0 }).collect();
                *col = sanitized.into();
            }
            put_vertex_column(mesh, "_FLOW", attr);
            groups.entry("_FLOW").or_default().push(path.as_str());
        }
    }
    for (key, paths) in groups {
        let note = match (key, shading_normals) {
            ("shading_normal", ShadingNormalPolicy::BakeToNormal) => {
                "baked shading_normal into glTF NORMAL (shading_normals='bake_to_normal')".to_owned()
            }
            ("shading_normal", ShadingNormalPolicy::Keep) => {
                "exported shading_normal as custom glTF attribute _SHADING_NORMAL alongside authored or computed \
                 smooth geometric NORMAL (shading_normals='keep'). External viewers may ignore it without a custom shader"
                    .to_owned()
            }
            _ => {
                let attribute = if key == "_FLOW" { "_FLOW (VEC2)" } else { key };
                format!(
                    "exported {attribute} as a custom glTF attribute. Standard viewers such as three-vrm / MToon 1.0 \
                     may ignore it without a custom shader"
                )
            }
        };
        entry(manifest, Kind::Converted, format!("parts {}", paths.join(", ")), note);
    }
    Ok(())
}

/// Plain glTF cannot drive a joint, so skin left on a driven one would stay behind when its limb turns.
fn give_up_drivers(tree: &mut PartTree, manifest: &mut Manifest) -> Result<(), Error> {
    let drivers = std::mem::take(&mut tree.drivers);
    let Some(skeleton) = tree.skeleton.as_ref().filter(|_| !drivers.is_empty()) else {
        return Ok(());
    };
    let carriers = kata_kernel::driver::carriers(skeleton, &drivers).map_err(Error::Input)?;
    let mut moved = BTreeSet::new();
    for mesh in tree.parts.values_mut() {
        let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
            continue;
        };
        let rows = joints
            .iter()
            .zip(weights.iter())
            .map(|(joints, weights)| {
                let (mut to, mut shares) = (Vec::new(), Vec::new());
                for (&joint, &weight) in joints.iter().zip(weights).filter(|&(_, &weight)| weight != 0.0) {
                    if let Some(row) = carriers.get(&usize::from(joint)) {
                        moved.insert(joint);
                        for &(carrier, share) in row {
                            to.push(u16::try_from(carrier).expect("a joint of this skeleton"));
                            shares.push(weight * share);
                        }
                    } else {
                        to.push(joint);
                        shares.push(weight);
                    }
                }
                merged_row(&to, &shares)
            })
            .collect();
        let (joints, weights) = skin_columns(rows, 4);
        (mesh.joints, mesh.weights) = (Some(joints), Some(weights));
    }
    for name in drivers.keys() {
        let joint = skeleton.index(name).expect("checked with the carriers");
        let skin = u16::try_from(joint).is_ok_and(|joint| moved.contains(&joint));
        let to = carriers[&joint]
            .iter()
            .map(|&(carrier, share)| format!("{} {share:.2}", skeleton.names[carrier]))
            .collect::<Vec<_>>()
            .join(", ");
        entry(
            manifest,
            Kind::Dropped,
            format!("driver {name}"),
            if skin {
                format!("plain glTF stores joints without rotation constraints; its skin now follows {to}")
            } else {
                "plain glTF stores joints without rotation constraints".into()
            },
        );
    }
    Ok(())
}

/// Standard metallic-roughness GLB, in the authored rest pose.
pub fn core(tree: &PartTree, shading_normals: ShadingNormalPolicy) -> Result<(Vec<u8>, Manifest), Error> {
    let mut manifest = Manifest::new();
    let mut prepared = tree.clone();
    drop_faceless_parts(&mut prepared, &mut manifest);
    map_normal_and_outline_attributes(&mut prepared, shading_normals, &mut manifest)?;
    let mut copy = strip(&prepared, &mut manifest);
    give_up_drivers(&mut copy, &mut manifest)?;
    for (name, mat) in &mut copy.materials {
        if mat.mtoon.take().is_some() {
            lost(tree, &mut manifest, name, CORE, "mtoon", "metallic-roughness");
        }
    }
    if !copy.mapping.is_empty() || !copy.expression_options.is_empty() {
        let mapping = std::mem::take(&mut copy.mapping);
        let extra_exprs = std::mem::take(&mut copy.expression_options);
        let expr_count = mapping
            .expressions
            .keys()
            .chain(extra_exprs.keys())
            .collect::<BTreeSet<_>>()
            .len();
        manifest.push(Entry {
            kind: Kind::Dropped,
            subject: "mapping".into(),
            note: format!(
                "plain glTF keeps joints and morph targets. Bindings lost for {} bones and {expr_count} expressions",
                mapping.bones.len(),
            ),
            location: None,
            mapping: Some(mapping),
            diagnostics: None,
        });
    }
    let mut built = distribution(&mut copy, &[], &[])?;
    spring_bone::write(&copy, &mut built, &mut manifest)?;
    if !copy.spring_bones.is_empty() {
        let used = built.root["extensionsUsed"].take();
        let used: BTreeSet<&str> = used
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .chain([kata_lib::vrm::spring_bone::NAME])
            .chain(
                copy.spring_bones
                    .has_extended_colliders()
                    .then_some(kata_lib::vrm::spring_bone::EXTENDED_COLLIDER_NAME),
            )
            .chain(
                copy.spring_bones
                    .has_joint_limits()
                    .then_some(kata_lib::vrm::spring_bone::LIMIT_NAME),
            )
            .collect();
        built.root["extensionsUsed"] = json!(used);
    }
    Ok((built.to_glb()?, manifest))
}

fn mesh_annotations(
    modes: &BTreeMap<SemanticPath, FirstPersonType>,
    nodes: &BTreeMap<SemanticPath, usize>,
) -> Result<Vec<Value>, Error> {
    modes
        .iter()
        .map(|(part, mode)| {
            let node = nodes.get(part).ok_or_else(|| {
                let available = nodes.keys().map(SemanticPath::as_str).collect::<Vec<_>>();
                Error::Input(format!(
                    "first_person: no exported mesh for {part}, available parts: {available:?}"
                ))
            })?;
            Ok(json!({"node": node, "type": mode}))
        })
        .collect()
}

fn validate_thumbnail(meta: &Map<String, Value>, tree: &PartTree) -> Result<Option<String>, Error> {
    let Some(thumb) = meta.get("thumbnailImage").and_then(Value::as_str).map(str::to_owned) else {
        return Ok(None);
    };
    if !tree.images.contains_key(&thumb) {
        let known: Vec<_> = tree.images.keys().collect();
        return invalid(format!(
            "meta.thumbnailImage names unknown image {thumb:?}; images: {known:?}"
        ));
    }
    Ok(Some(thumb))
}

fn embed_thumbnail(
    thumbnail: Option<&str>,
    built: &gltf::Built,
    meta: &mut Map<String, Value>,
    manifest: &mut Manifest,
) {
    if let Some(thumb) = thumbnail {
        let index = built.image(thumb).expect("retained thumbnail image");
        meta.insert("thumbnailImage".into(), json!(index));
        entry(
            manifest,
            Kind::Converted,
            "meta.thumbnailImage",
            format!("embedded image {thumb:?} as glTF image {index}"),
        );
    }
}

pub fn export_mtoon(
    tree: &PartTree,
    profile: &Profile,
    gaze: &Gaze,
    meta: &Map<String, Value>,
    mtoons: &BTreeMap<String, MToon>,
    normals: NormalPolicy,
    shading_normals: ShadingNormalPolicy,
) -> Result<(Vec<u8>, Manifest), Error> {
    let mut manifest = Manifest::new();
    let mut humanoid = humanoid(tree, profile, &mut manifest)?;
    let mut meta = meta_with_defaults(profile, meta, &mut manifest)?;
    let thumbnail_image = validate_thumbnail(&meta, tree)?;
    let mut prepared = tree.clone();
    drop_faceless_parts(&mut prepared, &mut manifest);
    let backward = faces_backward(&prepared, profile, &humanoid, &mut manifest)?;
    let mut rested = rest(&prepared, profile, &humanoid, backward, normals, &mut manifest)?;
    map_normal_and_outline_attributes(&mut rested, shading_normals, &mut manifest)?;
    let source = gaze::Source {
        tree: prepared,
        normals,
        shading_normals,
    };
    let look_at = gaze.prepare(&mut rested, profile, &mut humanoid, &source, &mut manifest)?;
    normalize_expression_weights(&mut rested, profile, &mut manifest)?;
    gaze::complete_normals(&mut rested);
    let joints = tree.skeleton.as_ref().map_or(0, |skeleton| skeleton.names.len());
    entry(
        &mut manifest,
        Kind::Converted,
        "skeleton",
        format!(
            "{} of {joints} joints mapped to humanoid bones; the rest stay plain nodes",
            humanoid.len()
        ),
    );
    for (name, material) in &rested.materials {
        let defaulted = material.defaulted();
        if !defaulted.is_empty() {
            entry(
                &mut manifest,
                Kind::Defaulted,
                format!("material {name}"),
                format!("absent fields take the format defaults: {}", defaulted.join(", ")),
            );
        }
    }
    let mut target = strip(&rested, &mut manifest);
    let materials = mtoon::prepare_direct(&target, mtoons, profile, &mut manifest)?;
    let has_mtoon = !materials.is_empty();
    let extra: Vec<&TextureRef> = materials.iter().flat_map(|(_, _, mat)| mtoon::textures(mat)).collect();
    let extra_images: Vec<&str> = thumbnail_image.iter().map(String::as_str).collect();
    let mut built = distribution(&mut target, &extra, &extra_images)?;
    embed_thumbnail(thumbnail_image.as_deref(), &built, &mut meta, &mut manifest);
    mtoon::write_direct(materials, &mut built, &mut manifest)?;
    driver::write(&target, &mut built, &mut manifest)?;
    let (expressions, binds) = expressions(&target, &built, profile)?;
    if binds > 0 {
        entry(
            &mut manifest,
            Kind::Converted,
            "morphs",
            format!("{binds} morph binds written as expressions"),
        );
    }
    let annotations = mesh_annotations(&tree.first_person, &built.part_nodes)?;
    let not_written: Vec<&str> = annotations
        .is_empty()
        .then_some("firstPerson")
        .into_iter()
        .chain(look_at.is_none().then_some("lookAt"))
        .collect();
    if !not_written.is_empty() {
        entry(
            &mut manifest,
            Kind::Defaulted,
            "not written",
            format!("{} (consumers use their defaults)", not_written.join(", ")),
        );
    }
    let human_bones: Map<String, Value> = humanoid
        .iter()
        .map(|(bone, &joint)| (bone.clone(), json!({"node": built.joint_nodes[joint]})))
        .collect();
    let mut extension = json!({
        "specVersion": profile.spec_version,
        "meta": meta,
        "humanoid": {"humanBones": human_bones},
        "expressions": expressions,
    });
    if !annotations.is_empty() {
        extension["firstPerson"] = json!({"meshAnnotations": annotations});
    }
    if let Some(look_at) = look_at {
        extension["lookAt"] = look_at;
    }
    built
        .root
        .as_object_mut()
        .expect("root is an object")
        .entry("extensions")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .expect("extensions is an object")
        .insert(VRM.into(), extension);
    spring_bone::write(&target, &mut built, &mut manifest)?;
    vrm_extensions(&mut built.root, &target, has_mtoon);
    Ok((built.to_glb()?, manifest))
}

fn vrm_extensions(root: &mut Value, tree: &PartTree, has_mtoon: bool) {
    let used = root["extensionsUsed"].take();
    let used: BTreeSet<&str> = used
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .chain([VRM])
        .chain((!tree.drivers.is_empty()).then_some(kata_lib::vrm::constraint::NAME))
        .chain((!tree.spring_bones.is_empty()).then_some(kata_lib::vrm::spring_bone::NAME))
        .chain(
            tree.spring_bones
                .has_extended_colliders()
                .then_some(kata_lib::vrm::spring_bone::EXTENDED_COLLIDER_NAME),
        )
        .chain(
            tree.spring_bones
                .has_joint_limits()
                .then_some(kata_lib::vrm::spring_bone::LIMIT_NAME),
        )
        .chain(has_mtoon.then_some(gltf::MTOON))
        .collect();
    root["extensionsUsed"] = json!(used);
}

fn meta_with_defaults(
    profile: &Profile,
    meta: &Map<String, Value>,
    manifest: &mut Manifest,
) -> Result<Map<String, Value>, Error> {
    let mut meta = meta.clone();
    for (key, value) in &profile.meta.defaults {
        if !meta.contains_key(key) {
            entry(manifest, Kind::Defaulted, format!("meta.{key}"), value.to_string());
            meta.insert(key.clone(), value.clone());
        }
    }
    let missing: Vec<&str> = profile
        .meta
        .required
        .iter()
        .map(String::as_str)
        .filter(|key| !meta.contains_key(*key))
        .collect();
    if !missing.is_empty() {
        return invalid(format!("meta needs {}; pass them in meta", missing.join(", ")));
    }
    for (key, value) in &meta {
        let expected = profile.meta.types.get(key).and_then(|kind| match kind {
            MetaType::String => (!value.is_string()).then_some("a string"),
            MetaType::Image => (!value.is_string()).then_some("an image name"),
            MetaType::Boolean => (!value.is_boolean()).then_some("true or false"),
            MetaType::Strings => {
                let ok = value
                    .as_array()
                    .is_some_and(|items| !items.is_empty() && items.iter().all(Value::is_string));
                (!ok).then_some("a non-empty list of strings")
            }
        });
        if let Some(expected) = expected {
            return invalid(format!("meta.{key} must be {expected}; got {value}"));
        }
        if let Some(allowed) = profile.meta.enums.get(key).filter(|allowed| {
            value
                .as_str()
                .is_none_or(|text| !allowed.iter().any(|option| option == text))
        }) {
            return invalid(format!("meta.{key} must be one of {}; got {value}", allowed.join(", ")));
        }
    }
    Ok(meta)
}

/// Drops the columns that glTF vertex attributes do not hold and names them, with the level where another has the name.
fn strip_columns(mesh: &mut Mesh) -> Vec<String> {
    let kept: BTreeSet<String> = gltf::vertex_attributes(mesh)
        .into_iter()
        .map(|(semantic, key)| (semantic.to_string(), key))
        .filter(|(semantic, _)| !semantic.starts_with('_') || ALLOWED_CUSTOM_ATTRIBUTES.contains(&semantic.as_str()))
        .map(|(_, key)| key.to_owned())
        .collect();
    let names: Vec<&str> = mesh.attributes.iter().map(|(key, a)| bare_name(key, a.level)).collect();
    let dropped = mesh
        .attributes
        .iter()
        .filter(|(key, _)| !kept.contains(*key))
        .map(|(key, attribute)| {
            let name = bare_name(key, attribute.level);
            if names.iter().filter(|other| **other == name).count() > 1 {
                format!("{name} ({})", format!("{:?}", attribute.level).to_lowercase())
            } else {
                name.to_owned()
            }
        })
        .collect();
    mesh.attributes.retain(|key, _| kept.contains(key));
    dropped
}

fn strip(tree: &PartTree, manifest: &mut Manifest) -> PartTree {
    let mut tree = tree.clone();
    for (path, mesh) in &mut tree.parts {
        let regions = std::mem::take(&mut mesh.regions);
        let landmarks = std::mem::take(&mut mesh.landmarks);
        let custom = strip_columns(mesh);
        let mut notes: Vec<String> = [
            ("attributes", custom),
            ("regions", regions.into_keys().collect()),
            ("landmarks", landmarks.into_keys().collect()),
        ]
        .into_iter()
        .filter(|(_, names)| !names.is_empty())
        .map(|(what, names)| format!("{what}: {}", names.join(", ")))
        .collect();
        if let Some(sizes) = mesh.polygon_sizes.take() {
            let wider = sizes.iter().filter(|&&size| size > 3).count();
            notes.push(format!(
                "polygon_sizes: {} polygons ({wider} with over 3 corners) written as their {} triangles",
                sizes.len(),
                mesh.indices.len()
            ));
        }
        if mesh.point_ids.take().is_some() {
            notes.push("point_ids (point IDs, shared by seam copies of one point)".into());
        }
        if mesh.face_ids.take().is_some() {
            notes.push("face_ids (polygon IDs)".into());
        }
        if mesh.smooth_grazing.take() == Some(true) {
            notes.push("smooth_grazing (other viewers shade normals past grazing in their own way)".into());
        }
        if !notes.is_empty() {
            entry(manifest, Kind::Dropped, format!("part {path}"), notes.join("; "));
        }
        if let (Some(joints), Some(weights)) = (&mut mesh.joints, &mut mesh.weights) {
            let mut repeated = 0;
            let rows = joints
                .iter()
                .zip(weights.iter())
                .map(|(slots, values)| {
                    let once = merged_row(slots, values);
                    if once.len() < values.iter().filter(|&&v| v != 0.).count() {
                        repeated += 1;
                        once
                    } else {
                        slots.iter().copied().zip(values.iter().copied()).collect()
                    }
                })
                .collect();
            if repeated > 0 {
                (*joints, *weights) = kata_model::skin_columns(rows, joints.width);
                entry(
                    manifest,
                    Kind::Converted,
                    format!("part {path}"),
                    format!(
                        "{repeated} vertices name a joint in more than one slot; its weights are summed into one slot \
                         (glTF allows a joint once per vertex)"
                    ),
                );
            }
        }
    }
    tree
}

fn write_expression_options(
    name: &str,
    opts: &kata_model::ExpressionOptions,
    tree: &PartTree,
    built: &gltf::Built,
    expr_obj: &mut Map<String, Value>,
) -> Result<(), Error> {
    let mut color_binds = Vec::new();
    for bind in &opts.material_colors {
        let Some(mat_idx) = built.material(&bind.material) else {
            let known: Vec<&str> = tree.materials.keys().map(String::as_str).collect();
            return invalid(format!(
                "expression {name} materialColorBinds references unknown material {:?}; materials: {}",
                bind.material,
                known.join(", ")
            ));
        };
        if !bind.target_value.iter().all(|v| v.is_finite()) {
            return invalid(format!(
                "expression {name} materialColorBinds for {:?} has non-finite targetValue",
                bind.material
            ));
        }
        color_binds.push(json!({
            "material": mat_idx,
            "type": bind.kind,
            "targetValue": bind.target_value,
        }));
    }
    if !color_binds.is_empty() {
        expr_obj.insert("materialColorBinds".into(), Value::Array(color_binds));
    }
    let mut tx_binds = Vec::new();
    for bind in &opts.texture_transforms {
        let Some(mat_idx) = built.material(&bind.material) else {
            let known: Vec<&str> = tree.materials.keys().map(String::as_str).collect();
            return invalid(format!(
                "expression {name} textureTransformBinds references unknown material {:?}; materials: {}",
                bind.material,
                known.join(", ")
            ));
        };
        let mut row = json!({"material": mat_idx});
        if let Some(scale) = bind.scale {
            if !scale.iter().all(|v| v.is_finite()) {
                return invalid(format!(
                    "expression {name} textureTransformBinds for {:?} has non-finite scale",
                    bind.material
                ));
            }
            row["scale"] = json!(scale);
        }
        if let Some(offset) = bind.offset {
            if !offset.iter().all(|v| v.is_finite()) {
                return invalid(format!(
                    "expression {name} textureTransformBinds for {:?} has non-finite offset",
                    bind.material
                ));
            }
            row["offset"] = json!(offset);
        }
        tx_binds.push(row);
    }
    if !tx_binds.is_empty() {
        expr_obj.insert("textureTransformBinds".into(), Value::Array(tx_binds));
    }
    if opts.is_binary {
        expr_obj.insert("isBinary".into(), json!(true));
    }
    for (key, val) in [
        ("overrideBlink", opts.override_blink),
        ("overrideLookAt", opts.override_look_at),
        ("overrideMouth", opts.override_mouth),
    ] {
        if let Some(mode) = val
            && mode != OverrideType::None
        {
            expr_obj.insert(key.into(), json!(mode));
        }
    }
    Ok(())
}

fn scale_morph(source: &Morph, scale: f32) -> Option<Morph> {
    if !scale.is_finite() {
        return None;
    }
    let mut delta = source.clone();
    for column in std::iter::once(&mut delta.positions).chain(&mut delta.normals) {
        for value in Column::make_mut(column).as_flattened_mut() {
            *value *= scale;
            if !value.is_finite() {
                return None;
            }
        }
    }
    Some(delta)
}

fn ensure_morph(mesh: &mut Mesh, base: &str, delta: Morph) -> String {
    let mut candidate = base.to_owned();
    let mut suffix = 2usize;
    loop {
        match mesh.morphs.iter().find(|(key, _)| *key == candidate) {
            Some((_, existing)) if *existing == delta => return candidate,
            Some(_) => {
                candidate = format!("{base}.{suffix}");
                suffix += 1;
            }
            None => {
                mesh.morphs.push((candidate.clone(), delta));
                return candidate;
            }
        }
    }
}

fn normalize_expression_weights(tree: &mut PartTree, profile: &Profile, manifest: &mut Manifest) -> Result<(), Error> {
    let [low, high] = profile.expressions.weight_range;
    if !low.is_finite() || !high.is_finite() || low > high {
        return invalid(format!("profile expressions.weightRange {low}..={high} is invalid"));
    }
    let mut generated: BTreeMap<(SemanticPath, String, u32), String> = BTreeMap::new();
    for (name, binds) in &mut tree.mapping.expressions {
        for bind in binds {
            let weight = bind.weight;
            if !weight.is_finite() || (low..=high).contains(&weight) {
                continue;
            }
            let Some(mesh) = tree.parts.get_mut(&bind.part) else {
                continue;
            };
            let Some((_, source)) = mesh.morphs.iter().find(|(key, _)| *key == bind.morph) else {
                continue;
            };
            let (negated, scale, normalized) = if weight < 0.0 && (low..=high).contains(&-weight) {
                (true, -1.0, -weight)
            } else if high != 0.0 {
                (false, weight / high, high)
            } else if low != 0.0 {
                (false, weight / low, low)
            } else {
                return invalid(format!(
                    "expression {name} cannot normalize weight {weight} into {low}..={high}"
                ));
            };
            let scale = if scale == 0.0 { 0.0 } else { scale };
            let key = (bind.part.clone(), bind.morph.clone(), scale.to_bits());
            let target = match generated.entry(key) {
                MapEntry::Occupied(found) => found.get().clone(),
                MapEntry::Vacant(slot) => {
                    let delta = scale_morph(source, scale).ok_or_else(|| {
                        Error::Input(format!(
                            "expression {name} weight {weight} of morph {} on part {} overflows f32",
                            bind.morph, bind.part
                        ))
                    })?;
                    let base = if negated {
                        format!("_vrm.neg.{}", bind.morph)
                    } else {
                        format!("_vrm.scaled.{}", bind.morph)
                    };
                    slot.insert(ensure_morph(mesh, &base, delta)).clone()
                }
            };
            entry(
                manifest,
                Kind::Converted,
                format!("expression {name}"),
                format!(
                    "moved weight {weight} of {} on {} into {target} at weight {normalized}",
                    bind.morph, bind.part
                ),
            );
            bind.morph = target;
            bind.weight = normalized;
        }
    }
    Ok(())
}

fn expression_morph_targets(
    name: &str,
    tree: &PartTree,
    part_nodes: &BTreeMap<SemanticPath, usize>,
) -> Result<Vec<Value>, Error> {
    let mut targets = Vec::new();
    for bind in tree.mapping.expressions.get(name).into_iter().flatten() {
        let Some(mesh) = tree.parts.get(&bind.part) else {
            let known: Vec<&str> = tree.parts.keys().map(SemanticPath::as_str).collect();
            return invalid(format!(
                "expression {name} binds part {}; parts: {}",
                bind.part,
                known.join(", ")
            ));
        };
        let Some(index) = mesh.morphs.iter().position(|(morph, _)| *morph == bind.morph) else {
            let known: Vec<&str> = mesh.morphs.iter().map(|(morph, _)| morph.as_str()).collect();
            return invalid(format!(
                "expression {name} binds morph {} of part {}; morphs: {}",
                bind.morph,
                bind.part,
                known.join(", ")
            ));
        };
        if !bind.weight.is_finite() {
            return invalid(format!(
                "expression {name} has non-finite weight {} for morph {} on part {}",
                bind.weight, bind.morph, bind.part
            ));
        }
        targets.push(json!({"node": part_nodes[&bind.part], "index": index, "weight": bind.weight}));
    }
    Ok(targets)
}

fn expressions(tree: &PartTree, built: &gltf::Built, profile: &Profile) -> Result<(Value, usize), Error> {
    let edge = edge(profile)?;
    let mut preset = Map::new();
    let mut custom = Map::new();
    let mut explicit_look_at_presets = BTreeSet::new();
    let mut binds = 0;
    let names: BTreeSet<&String> = tree
        .mapping
        .expressions
        .keys()
        .chain(tree.expression_options.keys())
        .collect();
    for name in names {
        let targets = expression_morph_targets(name, tree, &built.part_nodes)?;
        binds += targets.len();
        let mut expr_obj = Map::new();
        if !targets.is_empty() {
            expr_obj.insert("morphTargetBinds".into(), Value::Array(targets));
        }
        if let Some(opts) = tree.expression_options.get(name) {
            write_expression_options(name, opts, tree, built, &mut expr_obj)?;
        }
        let vrm = edge
            .presets
            .iter()
            .find(|(vrm, kata)| *kata == name && profile.expressions.preset.contains(vrm))
            .map(|(vrm, _)| vrm.clone());
        let custom_name = edge
            .custom
            .as_ref()
            .and_then(|space| name.strip_prefix(space.as_str())?.strip_prefix('.'))
            .unwrap_or(name);
        let expression = Value::Object(expr_obj);
        if let Some(vrm) = vrm {
            if preset.contains_key(&vrm) {
                return invalid(format!("expression {name:?} maps to duplicate preset {vrm:?}"));
            }
            if tree
                .expression_options
                .get(name)
                .is_some_and(|opts| opts.override_look_at.is_some())
            {
                explicit_look_at_presets.insert(vrm.clone());
            }
            preset.insert(vrm, expression);
        } else {
            if profile.expressions.preset.iter().any(|p| p == custom_name) {
                return invalid(format!(
                    "custom expression {name:?} exports as {custom_name:?}, which collides with a {} preset",
                    profile.name
                ));
            }
            if custom.contains_key(custom_name) {
                return invalid(format!(
                    "custom expression {name:?} maps to duplicate custom key {custom_name:?}"
                ));
            }
            custom.insert(custom_name.to_owned(), expression);
        }
    }
    if profile
        .look_at
        .expressions
        .iter()
        .any(|name| preset.get(name).is_some_and(|p| p["morphTargetBinds"].is_array()))
    {
        for name in ["blink", "blinkLeft", "blinkRight"] {
            if !explicit_look_at_presets.contains(name)
                && let Some(blink) = preset.get_mut(name)
                && blink.get("overrideLookAt").is_none()
            {
                blink["overrideLookAt"] = json!("blend");
            }
        }
    }
    Ok((json!({"preset": preset, "custom": custom}), binds))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use kata_model::{Mesh, Morph, MorphBind, PartTree, SemanticPath};

    use super::{FirstPersonType, Manifest, Profile, mesh_annotations};

    #[test]
    fn first_person_uses_final_nodes_and_rejects_missing_meshes() {
        let part: SemanticPath = "item.panel".parse().expect("path");
        let nodes = BTreeMap::from([(part.clone(), 17)]);
        for mode in ["auto", "both", "thirdPersonOnly", "firstPersonOnly"] {
            let parsed: FirstPersonType = serde_json::from_value(serde_json::json!(mode)).expect("valid mode");
            let modes = BTreeMap::from([(part.clone(), parsed)]);
            let annotations = mesh_annotations(&modes, &nodes).expect("annotations");
            assert_eq!(annotations, [serde_json::json!({"node": 17, "type": mode})]);
            let err = mesh_annotations(&modes, &BTreeMap::new()).expect_err("missing node");
            assert!(err.to_string().contains("item.panel"));
        }
        for bad in [serde_json::json!("Auto"), serde_json::json!(true)] {
            assert!(serde_json::from_value::<FirstPersonType>(bad).is_err());
        }
    }

    fn mesh_with_morph() -> (PartTree, kata_lib::gltf::Built, SemanticPath) {
        let path: SemanticPath = "head".parse().expect("path");
        let mesh = Mesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
            indices: vec![[0, 1, 2]].into(),
            morphs: vec![(
                "m".into(),
                Morph {
                    positions: vec![[0.0, 0.01, 0.0]; 3].into(),
                    normals: None,
                },
            )],
            ..Mesh::default()
        };
        let mut parts = BTreeMap::new();
        parts.insert(path.clone(), mesh);
        let tree = PartTree {
            parts,
            ..PartTree::default()
        };
        let built = kata_lib::gltf::build(&tree).expect("build");
        (tree, built, path)
    }

    #[test]
    fn normalized_binds_preserve_position_and_normal_deltas_and_share_negated_targets() {
        let (mut tree, _, path) = mesh_with_morph();
        let mesh = tree.parts.get_mut(&path).expect("mesh");
        mesh.morphs[0].1.normals = Some([[0.25, 0., 0.]; 3].into());
        let cases = [
            ("left", -0.25),
            ("right", -0.5),
            ("wide", 2.),
            ("back", -3.),
            ("base", 1.),
        ];
        for (name, weight) in cases {
            tree.mapping.expressions.insert(
                name.into(),
                vec![MorphBind {
                    part: path.clone(),
                    morph: "m".into(),
                    weight,
                }],
            );
        }
        let mut manifest = Manifest::new();
        super::normalize_expression_weights(&mut tree, &Profile::builtin("vrm1").expect("profile"), &mut manifest)
            .expect("converted");
        assert_eq!(manifest.len(), 4);
        let morphs = &tree.parts[&path].morphs;
        assert_eq!(morphs.len(), 4);
        for (name, weight) in cases {
            let bind = &tree.mapping.expressions[name][0];
            assert!((0.0..=1.0).contains(&bind.weight));
            let (_, delta) = morphs.iter().find(|(key, _)| *key == bind.morph).expect("target");
            let normal = delta.normals.as_ref().expect("normals");
            assert!(delta.positions[0][1].mul_add(bind.weight, -0.01 * weight).abs() < f32::EPSILON);
            assert!(normal[0][0].mul_add(bind.weight, -0.25 * weight).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn normalized_binds_disambiguate_collisions_and_deduplicate() {
        let (mut tree, _, path) = mesh_with_morph();
        let mesh = tree.parts.get_mut(&path).expect("mesh");
        mesh.morphs = vec![
            (
                "b.c".into(),
                Morph {
                    positions: vec![[0.0, 0.01, 0.0]; 3].into(),
                    normals: None,
                },
            ),
            (
                "c".into(),
                Morph {
                    positions: vec![[0.0, 0.02, 0.0]; 3].into(),
                    normals: None,
                },
            ),
            (
                "_vrm.scaled.c".into(),
                Morph {
                    positions: vec![[0.0, 0.99, 0.0]; 3].into(),
                    normals: None,
                },
            ),
        ];
        let bind = |morph: &str, weight: f32| MorphBind {
            part: path.clone(),
            morph: morph.into(),
            weight,
        };
        tree.mapping.expressions = BTreeMap::from([
            ("a".into(), vec![bind("b.c", 2.0)]),
            ("a.b".into(), vec![bind("c", 2.0)]),
            ("same".into(), vec![bind("c", 2.0)]),
            ("dup".into(), vec![bind("c", 2.0), bind("c", 3.0)]),
        ]);
        let profile = Profile::builtin("vrm1").expect("profile");
        super::normalize_expression_weights(&mut tree, &profile, &mut Manifest::new()).expect("disambiguated");
        let morphs = &tree.parts[&path].morphs;
        assert!((morphs[2].1.positions[0][1] - 0.99).abs() < f32::EPSILON);
        let first = &tree.mapping.expressions["a"][0];
        let second = &tree.mapping.expressions["a.b"][0];
        let same = &tree.mapping.expressions["same"][0];
        let dup = &tree.mapping.expressions["dup"];
        assert_ne!(first.morph, second.morph);
        assert_eq!(second.morph, same.morph);
        assert_eq!(second.morph, dup[0].morph);
        assert_ne!(dup[0].morph, dup[1].morph);
        for (expr, expected) in [("a", 0.02_f32), ("a.b", 0.04), ("same", 0.04), ("dup", 0.10)] {
            let mut sum = 0.0_f32;
            for row in &tree.mapping.expressions[expr] {
                assert!(row.morph.starts_with("_vrm."), "{}", row.morph);
                assert!((0.0..=1.0).contains(&row.weight));
                let (_, delta) = morphs.iter().find(|(key, _)| *key == row.morph).expect("target");
                sum = delta.positions[0][1].mul_add(row.weight, sum);
            }
            assert!((sum - expected).abs() < 1e-6, "{expr}: {sum} vs {expected}");
        }
    }

    #[test]
    fn normalized_binds_honor_custom_weight_range() {
        let (mut tree, _, path) = mesh_with_morph();
        let mut custom = Profile::builtin("vrm1").expect("profile");
        custom.expressions.weight_range = [0.2, 0.5];
        let cases = [
            ("neg_in", -0.3_f32),
            ("neg_small", -0.1),
            ("pos_small", 0.1),
            ("big", 1.5),
        ];
        for (name, weight) in cases {
            tree.mapping.expressions.insert(
                name.into(),
                vec![MorphBind {
                    part: path.clone(),
                    morph: "m".into(),
                    weight,
                }],
            );
        }
        super::normalize_expression_weights(&mut tree, &custom, &mut Manifest::new()).expect("custom range");
        let morphs = &tree.parts[&path].morphs;
        for (name, weight) in cases {
            let row = &tree.mapping.expressions[name][0];
            assert!(row.morph.starts_with("_vrm."), "{}", row.morph);
            assert!((0.2..=0.5).contains(&row.weight), "{name}: {}", row.weight);
            let (_, delta) = morphs.iter().find(|(key, _)| *key == row.morph).expect("target");
            assert!(delta.positions[0][1].mul_add(row.weight, -0.01 * weight).abs() < 1e-6);
        }
        assert!(tree.mapping.expressions["neg_in"][0].morph.starts_with("_vrm.neg."));
        assert!(
            tree.mapping.expressions["neg_small"][0]
                .morph
                .starts_with("_vrm.scaled.")
        );
        assert!(
            tree.mapping.expressions["pos_small"][0]
                .morph
                .starts_with("_vrm.scaled.")
        );
    }

    #[test]
    fn normalized_binds_reject_nonfinite_overflow() {
        let profile = Profile::builtin("vrm1").expect("profile");

        let (mut pos_tree, _, path) = mesh_with_morph();
        pos_tree.parts.get_mut(&path).expect("mesh").morphs[0].1.positions = vec![[0.0, 1e38, 0.0]; 3].into();
        pos_tree.mapping.expressions.insert(
            "huge".into(),
            vec![MorphBind {
                part: path.clone(),
                morph: "m".into(),
                weight: 10.0,
            }],
        );
        let err = super::normalize_expression_weights(&mut pos_tree, &profile, &mut Manifest::new())
            .expect_err("position overflow");
        assert!(matches!(err, super::Error::Input(_)), "{err}");

        let (mut norm_tree, _, path) = mesh_with_morph();
        norm_tree.parts.get_mut(&path).expect("mesh").morphs[0].1.normals = Some(vec![[1e38, 0.0, 0.0]; 3].into());
        norm_tree.mapping.expressions.insert(
            "huge_n".into(),
            vec![MorphBind {
                part: path.clone(),
                morph: "m".into(),
                weight: 10.0,
            }],
        );
        let err = super::normalize_expression_weights(&mut norm_tree, &profile, &mut Manifest::new())
            .expect_err("normal overflow");
        assert!(matches!(err, super::Error::Input(_)), "{err}");

        let (mut scale_tree, _, path) = mesh_with_morph();
        let mut narrow = Profile::builtin("vrm1").expect("profile");
        narrow.expressions.weight_range = [0.0, 0.5];
        scale_tree.mapping.expressions.insert(
            "huge_w".into(),
            vec![MorphBind {
                part: path,
                morph: "m".into(),
                weight: f32::MAX,
            }],
        );
        let err = super::normalize_expression_weights(&mut scale_tree, &narrow, &mut Manifest::new())
            .expect_err("scale overflow");
        assert!(matches!(err, super::Error::Input(_)), "{err}");
    }

    #[test]
    fn expressions_reject_nonfinite_weights_and_duplicate_or_preset_colliding_keys() {
        let (tree, built, path) = mesh_with_morph();
        let profile = Profile::builtin("vrm1").expect("vrm1");

        let bind = |weight: f32| {
            vec![MorphBind {
                part: path.clone(),
                morph: "m".into(),
                weight,
            }]
        };

        let rejects = |expressions| {
            let mut tree = tree.clone();
            tree.mapping.expressions = expressions;
            super::expressions(&tree, &built, &profile).is_err()
        };
        assert!(rejects(BTreeMap::from([("happy".into(), bind(f32::NAN))])));
        assert!(rejects(BTreeMap::from([
            ("wink".into(), bind(1.0)),
            ("extra.wink".into(), bind(0.5))
        ])));
        for name in ["extra.happy", "blink"] {
            assert!(rejects(BTreeMap::from([(name.into(), bind(1.0))])));
        }
    }

    #[test]
    fn core_skips_faceless_parts_and_emits_no_zero_count_accessors() {
        let mut parts = BTreeMap::new();
        parts.insert(
            "mesh".parse::<SemanticPath>().expect("path"),
            Mesh {
                positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
                indices: vec![[0, 1, 2]].into(),
                ..Mesh::default()
            },
        );
        let mut curves = Mesh {
            positions: vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
            indices: vec![].into(),
            ..Mesh::default()
        };
        curves.attributes.insert(
            "point".into(),
            kata_model::Attribute {
                values: kata_model::Values::I32(vec![0, 1].into()),
                width: 2,
                level: kata_model::Level::Edge,
                carry: kata_model::Carry::Topology,
                edges: Some(vec![[0, 1]].into()),
            },
        );
        parts.insert("guides".parse::<SemanticPath>().expect("path"), curves);
        let tree = PartTree {
            parts,
            ..PartTree::default()
        };
        let (glb, manifest) = super::core(&tree, super::ShadingNormalPolicy::BakeToNormal).expect("glb");
        assert!(manifest.iter().any(|e| {
            matches!(e.kind, super::Kind::Dropped) && e.subject == "part guides" && e.note.contains("faceless")
        }));
        let json_len = usize::try_from(u32::from_le_bytes(glb[12..16].try_into().expect("len"))).expect("usize");
        let root: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).expect("json");
        for acc in root["accessors"].as_array().expect("accessors") {
            assert!(acc["count"].as_u64().unwrap_or(0) >= 1, "zero-count accessor: {acc}");
        }
        for bv in root["bufferViews"].as_array().expect("bufferViews") {
            assert!(bv["byteLength"].as_u64().unwrap_or(0) >= 1, "zero-length view: {bv}");
        }
    }
}
