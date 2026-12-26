//! Lossy export of a character to a target format, with a manifest of what was lost.
mod driver;
mod humanoid;
mod look_at;
mod mtoon;
mod profile;
mod rest;
mod spring_bone;

use humanoid::{edge, humanoid};
use look_at::look_at;
use rest::{faces_backward, rest};
use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
pub use kata_kernel::NormalPolicy;
use kata_kernel::weights::merged_row;
use kata_lib::gltf;
use kata_lib::vrm::VRM1 as VRM;
use kata_model::{
    Attribute, Column, Level, MToon, Mapping, Mesh, PartTree, SemanticPath, TextureRef, Values, bare_name,
    insert_column, smooth_vertex_normals,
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

fn distribution(tree: &mut PartTree, extra_textures: &[&TextureRef]) -> Result<gltf::Built, Error> {
    let used: BTreeSet<String> = tree
        .materials
        .values()
        .flat_map(kata_model::Material::textures)
        .chain(extra_textures.iter().copied())
        .map(|t| t.image.clone())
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

fn map_scalar_point_attr(mesh: &mut Mesh, src: &str, dst: &str, non_negative: bool) -> bool {
    let Some(mut attr) = take_vertex_floats(mesh, src, 1) else {
        return false;
    };
    attr.level = Level::Point;
    if let Values::F32(ref mut col) = attr.values {
        let sanitized: Vec<f32> = col
            .iter()
            .map(|&v| {
                if v.is_finite() && (!non_negative || v >= 0.0) {
                    v
                } else {
                    0.0
                }
            })
            .collect();
        *col = sanitized.into();
    }
    put_vertex_column(mesh, dst, attr);
    true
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

fn ensure_smooth_normals(path: &SemanticPath, mesh: &mut Mesh, manifest: &mut Manifest) -> bool {
    if mesh.normals.is_some() {
        return false;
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
    true
}

fn map_part_normals(
    path: &SemanticPath,
    mesh: &mut Mesh,
    shading_normals: ShadingNormalPolicy,
    manifest: &mut Manifest,
) {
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
        return;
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
            entry(
                manifest,
                Kind::Converted,
                format!("part {path}"),
                "baked shading_normal into glTF NORMAL (shading_normals='bake_to_normal')",
            );
        }
        ShadingNormalPolicy::Keep => {
            put_vertex_column(mesh, "_SHADING_NORMAL", unit_vec3_attribute(values, Level::Corner));
            let computed_geo = ensure_smooth_normals(path, mesh, manifest);
            let note = if computed_geo {
                "computed smooth geometric NORMAL and exported shading_normal as custom glTF attribute \
                 _SHADING_NORMAL (shading_normals='keep'); external viewers may ignore _SHADING_NORMAL without a \
                 custom shader"
            } else {
                "kept geometric NORMAL and exported shading_normal as custom glTF attribute _SHADING_NORMAL \
                 (shading_normals='keep'); external viewers may ignore _SHADING_NORMAL without a custom shader"
            };
            entry(manifest, Kind::Converted, format!("part {path}"), note);
        }
    }
}

fn map_normal_and_outline_attributes(
    tree: &mut PartTree,
    shading_normals: ShadingNormalPolicy,
    manifest: &mut Manifest,
) {
    let mut with_flow = Vec::new();
    for (path, mesh) in &mut tree.parts {
        map_part_normals(path, mesh, shading_normals, manifest);

        let mut exported_outline = Vec::new();
        if let Some(attr) = take_vertex_floats(mesh, "outline_normal", 3) {
            let values = attr.as_floats().expect("vertex floats");
            put_vertex_column(mesh, "_OUTLINE_NORMAL", unit_vec3_attribute(values, Level::Point));
            exported_outline.push("_OUTLINE_NORMAL");
        }
        if map_scalar_point_attr(mesh, "outline_width", "_OUTLINE_WIDTH", true) {
            exported_outline.push("_OUTLINE_WIDTH");
        }
        if map_scalar_point_attr(mesh, "outline_z", "_OUTLINE_Z", false) {
            exported_outline.push("_OUTLINE_Z");
        }
        if !exported_outline.is_empty() {
            entry(
                manifest,
                Kind::Converted,
                format!("part {path}"),
                format!(
                    "exported {} as custom glTF attribute(s); standard external viewers such as three-vrm / MToon 1.0 \
                     may ignore custom _OUTLINE_* vertex semantics unless read by a custom shader",
                    exported_outline.join(", ")
                ),
            );
        }

        if let Some(mut attr) = take_vertex_floats(mesh, "flow", 2) {
            attr.level = Level::Corner;
            if let Values::F32(ref mut col) = attr.values {
                let sanitized: Vec<f32> = col.iter().map(|&v| if v.is_finite() { v } else { 0.0 }).collect();
                *col = sanitized.into();
            }
            put_vertex_column(mesh, "_FLOW", attr);
            with_flow.push(path.to_string());
        }
    }
    if !with_flow.is_empty() {
        entry(
            manifest,
            Kind::Converted,
            format!("parts {}", with_flow.join(", ")),
            "exported flow as custom glTF attribute _FLOW (VEC2); standard external viewers such as three-vrm / \
             MToon 1.0 may ignore _FLOW unless read by a custom shader",
        );
    }
}

/// Standard metallic-roughness GLB, in the authored rest pose.
pub fn core(tree: &PartTree, shading_normals: ShadingNormalPolicy) -> Result<(Vec<u8>, Manifest), Error> {
    let mut manifest = Manifest::new();
    let mut prepared = tree.clone();
    drop_faceless_parts(&mut prepared, &mut manifest);
    map_normal_and_outline_attributes(&mut prepared, shading_normals, &mut manifest);
    let mut copy = strip(&prepared, &mut manifest);
    for target in std::mem::take(&mut copy.drivers).keys() {
        entry(
            &mut manifest,
            Kind::Dropped,
            format!("driver {target}"),
            "plain glTF stores joints without rotation constraints",
        );
    }
    for (name, mat) in &mut copy.materials {
        if mat.mtoon.take().is_some() {
            lost(tree, &mut manifest, name, CORE, "mtoon", "metallic-roughness");
        }
    }
    if !copy.mapping.is_empty() {
        let mapping = std::mem::take(&mut copy.mapping);
        manifest.push(Entry {
            kind: Kind::Dropped,
            subject: "mapping".into(),
            note: format!(
                "plain glTF keeps joints and morph targets. Bindings lost for {} bones and {} expressions",
                mapping.bones.len(),
                mapping.expressions.len()
            ),
            location: None,
            mapping: Some(mapping),
            diagnostics: None,
        });
    }
    let mut built = distribution(&mut copy, &[])?;
    spring_bone::write(&copy, &mut built, &mut manifest)?;
    if !copy.spring_bones.is_empty() {
        let used = built.root["extensionsUsed"].take();
        let used: BTreeSet<&str> = used
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .chain([kata_lib::vrm::spring_bone::NAME])
            .collect();
        built.root["extensionsUsed"] = json!(used);
    }
    Ok((built.to_glb()?, manifest))
}

pub fn export_mtoon(
    tree: &PartTree,
    profile: &Profile,
    mapping: &Mapping,
    meta: &Map<String, Value>,
    mtoons: &BTreeMap<String, MToon>,
    normals: NormalPolicy,
    shading_normals: ShadingNormalPolicy,
) -> Result<(Vec<u8>, Manifest), Error> {
    let mut manifest = Manifest::new();
    let humanoid = humanoid(tree, profile, mapping, &mut manifest)?;
    let meta = meta_with_defaults(profile, meta, &mut manifest)?;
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
    let absent: Vec<&str> = profile
        .humanoid
        .iter()
        .filter(|bone| !humanoid.contains_key(&bone.name))
        .map(|bone| humanoid::kata(profile, &bone.name))
        .collect();
    if !absent.is_empty() {
        entry(
            &mut manifest,
            Kind::Defaulted,
            "skeleton",
            format!("humanoid bones without a joint: {}", absent.join(", ")),
        );
    }
    let mut prepared = tree.clone();
    drop_faceless_parts(&mut prepared, &mut manifest);
    let backward = faces_backward(&prepared, profile, &humanoid, &mut manifest)?;
    let mut rested = rest(&prepared, profile, &humanoid, backward, normals, &mut manifest)?;
    map_normal_and_outline_attributes(&mut rested, shading_normals, &mut manifest);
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
    let mut built = distribution(&mut target, &extra)?;
    mtoon::write_direct(materials, &mut built, &mut manifest)?;
    driver::write(&target, &mut built, &mut manifest)?;
    let (expressions, binds) = expressions(&target, &built.part_nodes, profile, mapping, &mut manifest)?;
    if binds > 0 {
        entry(
            &mut manifest,
            Kind::Converted,
            "morphs",
            format!("{binds} morph binds written as expressions"),
        );
    }
    let look_at = look_at(&target, profile, &humanoid, &expressions, &mut manifest)?;
    let not_written: Vec<&str> = profile
        .not_written
        .iter()
        .map(String::as_str)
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

fn expressions(
    tree: &PartTree,
    part_nodes: &BTreeMap<SemanticPath, usize>,
    profile: &Profile,
    mapping: &Mapping,
    manifest: &mut Manifest,
) -> Result<(Value, usize), Error> {
    let edge = edge(profile)?;
    let mut preset = Map::new();
    let mut custom = Map::new();
    let mut binds = 0;
    for (name, expression) in &mapping.expressions {
        let mut targets = Vec::new();
        for bind in expression {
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
            let [low, high] = profile.expressions.weight_range;
            if !(low..=high).contains(&bind.weight) {
                entry(
                    manifest,
                    Kind::Suspect,
                    format!("expression {name}"),
                    format!(
                        "weight {} of morph {} on part {} is outside {low}..{high}",
                        bind.weight, bind.morph, bind.part
                    ),
                );
            }
            targets.push(json!({"node": part_nodes[&bind.part], "index": index, "weight": bind.weight}));
        }
        binds += targets.len();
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
        let expression = if targets.is_empty() {
            json!({})
        } else {
            json!({"morphTargetBinds": targets})
        };
        if let Some(vrm) = vrm {
            if preset.contains_key(&vrm) {
                return invalid(format!("expression {name:?} maps to duplicate preset {vrm:?}"));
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
    Ok((json!({"preset": preset, "custom": custom}), binds))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use kata_model::{Mapping, Mesh, Morph, MorphBind, PartTree, SemanticPath};

    use super::{Manifest, Profile, expressions};

    fn mesh_with_morph() -> (PartTree, BTreeMap<SemanticPath, usize>, SemanticPath) {
        let path: SemanticPath = "head".parse().expect("path");
        let mesh = Mesh {
            positions: vec![[0.0; 3]; 3].into(),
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
        let nodes = BTreeMap::from([(path.clone(), 0)]);
        (
            PartTree {
                parts,
                ..PartTree::default()
            },
            nodes,
            path,
        )
    }

    #[test]
    fn expressions_reject_nonfinite_weights_and_duplicate_or_preset_colliding_keys() {
        let (tree, nodes, path) = mesh_with_morph();
        let profile = Profile::builtin("vrm1").expect("vrm1");

        let bind = |weight: f32| {
            vec![MorphBind {
                part: path.clone(),
                morph: "m".into(),
                weight,
            }]
        };

        let mut mapping = Mapping::default();
        mapping.expressions.insert("happy".into(), bind(f32::NAN));
        assert!(expressions(&tree, &nodes, &profile, &mapping, &mut Manifest::new()).is_err());

        let mut dup_custom = Mapping::default();
        dup_custom.expressions.insert("wink".into(), bind(1.0));
        dup_custom.expressions.insert("extra.wink".into(), bind(0.5));
        assert!(expressions(&tree, &nodes, &profile, &dup_custom, &mut Manifest::new()).is_err());

        let mut preset_collision = Mapping::default();
        preset_collision.expressions.insert("extra.happy".into(), bind(1.0));
        assert!(expressions(&tree, &nodes, &profile, &preset_collision, &mut Manifest::new()).is_err());

        let mut direct_preset_collision = Mapping::default();
        direct_preset_collision.expressions.insert("blink".into(), bind(1.0));
        assert!(expressions(&tree, &nodes, &profile, &direct_preset_collision, &mut Manifest::new()).is_err());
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
                carry: kata_model::Carry::Derive,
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
