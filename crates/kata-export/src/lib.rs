//! Lossy export of a character to a target format, with a manifest of what was lost.
mod driver;
mod mtoon;
mod profile;

use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_kernel::weights::merged_row;
use kata_kernel::{Aimed, facing_sign, joint_positions, rest_to};
use kata_lib::gltf;
use kata_lib::mtoon::MToon;
use kata_lib::vrm::VRM1 as VRM;
use kata_model::source::{SourceMap, source, sources};
use kata_model::standard::standard;
use kata_model::{Mapping, PartTree, SemanticPath, TextureRef};
use serde::Serialize;
use serde_json::{Map, Value, json};

pub use profile::Profile;
use profile::{Aim, Bone, MetaType};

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
    });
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

    let mut built = gltf::build_with_textures(tree, extra_textures)?;
    built.root.as_object_mut().expect("GLB root").remove("extras");
    for node in built.root["nodes"].as_array_mut().into_iter().flatten() {
        node.as_object_mut().map(|map| map.remove("extras"));
    }
    Ok(built)
}

/// Standard metallic-roughness GLB, in the authored rest pose, with no Kata extras.
pub fn core(tree: &PartTree) -> Result<(Vec<u8>, Manifest), Error> {
    let mut manifest = Manifest::new();
    let mut copy = strip(tree, &mut manifest);
    for target in std::mem::take(&mut copy.relations.drivers).keys() {
        entry(
            &mut manifest,
            Kind::Dropped,
            format!("driver {target}"),
            "plain glTF stores joints without rotation constraints",
        );
    }
    for (name, mat) in &mut copy.materials {
        if let Some(toon) = mat.toon.take() {
            for semantic in toon
                .channels
                .keys()
                .map(String::as_str)
                .chain(toon.ramp.is_some().then_some("ramp"))
                .chain(toon.outline.is_some().then_some("outline"))
                .chain(toon.class.is_some().then_some("class"))
            {
                lost(tree, &mut manifest, name, CORE, semantic, "metallic-roughness");
            }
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
        });
    }
    entry(
        &mut manifest,
        Kind::Dropped,
        "Kata extras",
        "node metadata, recipes and relations",
    );
    Ok((distribution(&mut copy, &[])?.to_glb()?, manifest))
}

pub fn export(
    tree: &PartTree,
    profile: &Profile,
    mapping: &Mapping,
    meta: &Map<String, Value>,
) -> Result<(Vec<u8>, Manifest), Error> {
    export_inner(tree, profile, mapping, meta, None)
}

/// VRM 1.0 export with direct `MToon` material definitions, bypassing legacy `KATA_materials_toon`.
pub fn export_mtoon(
    tree: &PartTree,
    profile: &Profile,
    mapping: &Mapping,
    meta: &Map<String, Value>,
    mtoons: &BTreeMap<String, MToon>,
) -> Result<(Vec<u8>, Manifest), Error> {
    export_inner(tree, profile, mapping, meta, Some(mtoons))
}

fn export_inner(
    tree: &PartTree,
    profile: &Profile,
    mapping: &Mapping,
    meta: &Map<String, Value>,
    direct_mtoon: Option<&BTreeMap<String, MToon>>,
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
    let backward = faces_backward(tree, profile, &humanoid, &mut manifest)?;
    let tree = &rest(tree, profile, &humanoid, backward, &mut manifest)?;
    for (name, material) in &tree.materials {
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
    let stripped = strip(tree, &mut manifest);
    let mut target = stripped.clone();
    let (mut built, has_mtoon) = if let Some(mtoons) = direct_mtoon {
        let materials = mtoon::prepare_direct(&target, mtoons, profile, &mut manifest)?;
        let has_mtoon = !materials.is_empty();
        let extra: Vec<&TextureRef> = materials.iter().flat_map(|(_, _, mat)| mtoon::textures(mat)).collect();
        let mut built = distribution(&mut target, &extra)?;
        mtoon::write_direct(materials, &mut built, &mut manifest)?;
        (built, has_mtoon)
    } else {
        let materials = mtoon::map(&mut target, profile, &mut manifest)?;
        let has_mtoon = !materials.is_empty();
        let mut built = distribution(&mut target, &[])?;
        mtoon::write(materials, &mut built, &mut manifest)?;
        (built, has_mtoon)
    };
    entry(
        &mut manifest,
        Kind::Dropped,
        "node extras",
        "Kata paths, regions, landmarks, polygons, element IDs, layers and recipes live in node extras; node names keep \
         the part paths",
    );
    driver::write(&target, &mut built, &mut manifest)?;
    let (expressions, binds) = expressions(&stripped, &built.part_nodes, profile, mapping, &mut manifest)?;
    if binds > 0 {
        entry(
            &mut manifest,
            Kind::Converted,
            "morphs",
            format!("{binds} morph binds written as expressions"),
        );
    }
    if !profile.not_written.is_empty() {
        entry(
            &mut manifest,
            Kind::Defaulted,
            "not written",
            format!("{} (consumers use their defaults)", profile.not_written.join(", ")),
        );
    }
    let human_bones: Map<String, Value> = humanoid
        .iter()
        .map(|(bone, &joint)| (bone.clone(), json!({"node": built.joint_nodes[joint]})))
        .collect();
    built.root["extensions"] = json!({VRM: {
        "specVersion": profile.spec_version,
        "meta": meta,
        "humanoid": {"humanBones": human_bones},
        "expressions": expressions,
    }});
    vrm_extensions(&mut built.root, &stripped, has_mtoon);
    Ok((built.to_glb()?, manifest))
}

fn vrm_extensions(root: &mut Value, tree: &PartTree, has_mtoon: bool) {
    let used = root["extensionsUsed"].take();
    let used: BTreeSet<&str> = used
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|name| *name != gltf::TOON)
        .chain([VRM])
        .chain((!tree.relations.drivers.is_empty()).then_some(kata_lib::vrm::constraint::NAME))
        .chain(has_mtoon.then_some(gltf::MTOON))
        .collect();
    root["extensionsUsed"] = json!(used);
}

fn faces_backward(
    tree: &PartTree,
    profile: &Profile,
    humanoid: &BTreeMap<String, usize>,
    manifest: &mut Manifest,
) -> Result<bool, Error> {
    let edge = edge(profile)?;
    let joint = |name: &str| {
        let (bone, _) = edge.humanoid.iter().find(|(_, kata)| *kata == name)?;
        humanoid.get(bone).copied()
    };
    let pair = standard()
        .skeleton
        .facing
        .pairs
        .iter()
        .find_map(|[left, right]| Some(([left, right], [joint(left)?, joint(right)?])));
    let (Some(skeleton), Some(([left, right], joints))) = (&tree.skeleton, pair) else {
        return Ok(false);
    };
    let backward = facing_sign(&joint_positions(skeleton), joints) < 0.0;
    if backward {
        entry(
            manifest,
            Kind::Suspect,
            "skeleton",
            format!(
                "the character faces -Z: {left} lies at -X of {right}, as in VRM 0.x files; {} expects it to face +Z \
                 and export does not turn it (annotate does), so viewers show it from behind; rest-pose directions \
                 are mirrored to match",
                profile.name
            ),
        );
    }
    Ok(backward)
}

fn rest(
    tree: &PartTree,
    profile: &Profile,
    humanoid: &BTreeMap<String, usize>,
    backward: bool,
    manifest: &mut Manifest,
) -> Result<PartTree, kata_gpu::Error> {
    if tree.skeleton.is_none() {
        return Ok(tree.clone());
    }
    let rest = &profile.rest;
    let (aims, unmapped): (Vec<&Aim>, Vec<&Aim>) = rest
        .aims
        .iter()
        .filter(|aim| humanoid.contains_key(&aim.bone))
        .partition(|aim| humanoid.contains_key(&aim.toward));
    let targets: Vec<_> = aims
        .iter()
        .map(|aim| {
            (
                [humanoid[&aim.bone], humanoid[&aim.toward]],
                mirrored(aim.direction, backward),
            )
        })
        .collect();
    let rested = rest_to(tree, &targets, rest.tolerance)?;
    let results = &rested.results;
    let turned: Vec<String> = aims
        .iter()
        .zip(results)
        .filter_map(|(aim, result)| match result {
            Aimed::Turned(degrees) => Some(format!("{} {degrees:.1}", kata(profile, &aim.bone))),
            _ => None,
        })
        .collect();
    let degenerate: Vec<&str> = aims
        .iter()
        .zip(results)
        .filter(|(_, result)| **result == Aimed::Degenerate)
        .map(|(aim, _)| kata(profile, &aim.bone))
        .collect();
    let unmapped: Vec<&str> = unmapped.iter().map(|aim| kata(profile, &aim.bone)).collect();
    let mut notes = Vec::new();
    if !turned.is_empty() {
        notes.push(format!(
            "turned to the {} {} (degrees): {}; positions, normals, morph deltas and inverse binds follow, as \
             bake_rest_pose does; each bone keeps its roll",
            profile.name,
            rest.name,
            turned.join(", ")
        ));
        if !unmapped.is_empty() {
            notes.push(format!(
                "not aimed, as the mapping names no bone they point toward: {}",
                unmapped.join(", ")
            ));
        }
    }
    if !degenerate.is_empty() {
        notes.push(format!(
            "not aimed, as each sits where the bone it points toward does: {}",
            degenerate.join(", ")
        ));
    }
    if !notes.is_empty() {
        let kind = if turned.is_empty() {
            Kind::Suspect
        } else {
            Kind::Converted
        };
        entry(manifest, kind, "rest pose", notes.join("; "));
    }
    plane_notes(&rested.tree, profile, humanoid, backward, manifest);
    Ok(rested.tree)
}

const fn mirrored([x, y, z]: [f32; 3], backward: bool) -> [f32; 3] {
    if backward { [-x, y, -z] } else { [x, y, z] }
}

fn plane_notes(
    tree: &PartTree,
    profile: &Profile,
    humanoid: &BTreeMap<String, usize>,
    backward: bool,
    manifest: &mut Manifest,
) {
    let positions = joint_positions(tree.skeleton.as_ref().expect("a skeleton"));
    let at = |bone: &String| positions[humanoid[bone]];
    for plane in &profile.rest.planes {
        if !plane.bones.iter().all(|bone| humanoid.contains_key(bone)) {
            continue;
        }
        let [origin, first, second] = [0, 1, 2].map(|corner| at(&plane.bones[corner]));
        let Some(normal) = (first - origin).cross(second - origin).try_normalize() else {
            continue;
        };
        let degrees = normal
            .angle_between(Vec3::from(mirrored(plane.normal, backward)))
            .to_degrees();
        if degrees > profile.rest.plane_tolerance {
            entry(
                manifest,
                Kind::Suspect,
                format!("rest pose {}", plane.name),
                format!(
                    "the plane through {} is {degrees:.1} degrees off the {} {}; Kata does not roll bones to fix it",
                    plane
                        .bones
                        .iter()
                        .map(|bone| kata(profile, bone))
                        .collect::<Vec<_>>()
                        .join(", "),
                    profile.name,
                    profile.rest.name
                ),
            );
        }
    }
}

fn edge(profile: &Profile) -> Result<&'static SourceMap, Error> {
    source(&profile.source).ok_or_else(|| {
        let known: Vec<&str> = sources().iter().map(|map| map.name.as_str()).collect();
        Error::Input(format!(
            "profile {} names source map {}; source maps: {}",
            profile.name,
            profile.source,
            known.join(", ")
        ))
    })
}

fn kata<'a>(profile: &Profile, bone: &'a str) -> &'a str {
    source(&profile.source)
        .and_then(|edge| edge.humanoid.get(bone))
        .map_or(bone, String::as_str)
}

fn named(profile: &Profile, bone: &str) -> String {
    format!("{} ({bone})", kata(profile, bone))
}

fn humanoid(
    tree: &PartTree,
    profile: &Profile,
    mapping: &Mapping,
    manifest: &mut Manifest,
) -> Result<BTreeMap<String, usize>, Error> {
    let edge = edge(profile)?;
    let skeleton = tree.skeleton.as_ref();
    let joints: Vec<&str> =
        skeleton.map_or_else(Vec::new, |skeleton| skeleton.names.iter().map(String::as_str).collect());
    let standard = standard();
    let unknown: Vec<&str> = mapping
        .bones
        .keys()
        .map(String::as_str)
        .filter(|name| standard.joint(name).is_none() && standard.namespace(name).is_none())
        .collect();
    if !unknown.is_empty() {
        entry(
            manifest,
            Kind::Suspect,
            "mapping",
            format!(
                "not Kata standard joint names, so not exported as humanoid bones: {}",
                unknown.join(", ")
            ),
        );
    }
    let mapped: BTreeMap<&str, &str> = profile
        .humanoid
        .iter()
        .filter_map(|bone| {
            let joint = mapping.bones.get(edge.humanoid.get(&bone.name)?)?;
            Some((bone.name.as_str(), joint.as_str()))
        })
        .collect();
    let missing: Vec<String> = mapped
        .iter()
        .filter(|(_, joint)| !joints.contains(joint))
        .map(|(bone, joint)| format!("{} -> {joint}", kata(profile, bone)))
        .collect();
    if !missing.is_empty() {
        return invalid(format!(
            "mapping uses joints the skeleton does not have: {}; joints: {}",
            missing.join(", "),
            joints.join(", ")
        ));
    }
    check_mapped(profile, &mapped, &joints)?;
    let index: BTreeMap<String, usize> = mapped
        .iter()
        .map(|(bone, joint)| {
            (
                (*bone).to_owned(),
                joints
                    .iter()
                    .position(|name| name == joint)
                    .expect("mapped joints were checked"),
            )
        })
        .collect();
    check_hierarchy(tree, profile, &index)?;
    Ok(index)
}

fn check_mapped(profile: &Profile, mapped: &BTreeMap<&str, &str>, joints: &[&str]) -> Result<(), Error> {
    let mut by_joint: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (bone, joint) in mapped {
        by_joint.entry(joint).or_default().push(kata(profile, bone));
    }
    if let Some((joint, bones)) = by_joint.iter().find(|(_, bones)| bones.len() > 1) {
        return invalid(format!(
            "joint {joint} is mapped to {}; each humanoid bone needs its own joint",
            bones.join(" and ")
        ));
    }
    let absent = |bone: &str| !mapped.contains_key(bone);
    let required: Vec<String> = profile
        .humanoid
        .iter()
        .filter(|bone| bone.required && absent(&bone.name))
        .map(|bone| named(profile, &bone.name))
        .collect();
    if !required.is_empty() {
        return invalid(format!(
            "missing required {} humanoid bones: {}; map each Kata joint to a joint in mapping.bones (joints: {})",
            profile.name,
            required.join(", "),
            joints.join(", ")
        ));
    }
    if let Some((bone, parent)) = profile.humanoid.iter().find_map(|bone| {
        let parent = bone.parent.as_deref()?;
        (bone.requires_parent && !absent(&bone.name) && absent(parent)).then_some((&bone.name, parent))
    }) {
        return invalid(format!(
            "humanoid bone {} needs its parent {} mapped too",
            named(profile, bone),
            named(profile, parent)
        ));
    }
    Ok(())
}

fn check_hierarchy(tree: &PartTree, profile: &Profile, index: &BTreeMap<String, usize>) -> Result<(), Error> {
    let skeleton = tree.skeleton.as_ref();
    let joints: Vec<&str> =
        skeleton.map_or_else(Vec::new, |skeleton| skeleton.names.iter().map(String::as_str).collect());
    let by_name: BTreeMap<&str, &Bone> = profile.humanoid.iter().map(|bone| (bone.name.as_str(), bone)).collect();
    let scales = skeleton.map_or(&[][..], |skeleton| &skeleton.scales);
    for (bone, &joint) in index {
        let scale = scales[joint];
        let spread = scale
            .iter()
            .fold(0.0_f32, |spread, axis| spread.max((axis - scale[0]).abs()));
        if scale[0] <= 0.0 || spread > profile.uniform_scale_tolerance * scale[0] {
            return invalid(format!(
                "joint {} of humanoid bone {} has scale {:?}; humanoid bones need a positive uniform scale \
                 (axes within {} of each other, relative)",
                joints[joint],
                named(profile, bone),
                scales[joint],
                profile.uniform_scale_tolerance
            ));
        }
        let mut above = by_name[bone.as_str()].parent.as_deref();
        while let Some(parent) = above.filter(|parent| !index.contains_key(*parent)) {
            above = by_name[parent].parent.as_deref();
        }
        let Some(ancestor) = above else { continue };
        let below = skeleton.is_some_and(|skeleton| skeleton.ancestors(joint).any(|up| up == index[ancestor]));
        if !below {
            return invalid(format!(
                "humanoid bone {} (joint {}) must be below {} (joint {}) in the skeleton",
                named(profile, bone),
                joints[joint],
                kata(profile, ancestor),
                joints[index[ancestor]]
            ));
        }
    }
    Ok(())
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

fn strip(tree: &PartTree, manifest: &mut Manifest) -> PartTree {
    let mut tree = tree.clone();
    for (control, rule) in std::mem::take(&mut tree.relations.couplings) {
        entry(
            manifest,
            Kind::Dropped,
            format!("coupling {control}"),
            format!(
                "host must drive {} joints and {} corrective grids",
                rule.chain.len(),
                rule.shapes.len()
            ),
        );
    }
    for (path, mesh) in &mut tree.parts {
        let regions = std::mem::take(&mut mesh.regions);
        let landmarks = std::mem::take(&mut mesh.landmarks);
        let custom: Vec<String> = mesh
            .attributes
            .iter()
            .filter(|(name, attribute)| name.starts_with('_') || !gltf::vertex_attribute(name, attribute))
            .map(|(name, _)| name.clone())
            .collect();
        mesh.attributes.retain(|name, _| !custom.contains(name));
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
        mesh.recipe.clear();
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
        let (group, key) = vrm.map_or_else(|| (&mut custom, custom_name.to_owned()), |vrm| (&mut preset, vrm));
        let expression = if targets.is_empty() {
            json!({})
        } else {
            json!({"morphTargetBinds": targets})
        };
        group.insert(key, expression);
    }
    Ok((json!({"preset": preset, "custom": custom}), binds))
}
