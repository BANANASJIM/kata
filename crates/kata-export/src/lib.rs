mod profile;

use std::collections::BTreeMap;

use kata_lib::gltf;
use kata_model::{PartTree, SemanticPath};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub use profile::Profile;

const VRM: &str = "VRMC_vrm";

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Input(String),
    #[error(transparent)]
    Gltf(#[from] gltf::Error),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mapping {
    pub bones: BTreeMap<String, String>,
    #[serde(default)]
    pub expressions: BTreeMap<String, Vec<MorphBind>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MorphBind {
    pub part: SemanticPath,
    pub morph: String,
    pub weight: f32,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Converted,
    Defaulted,
    Dropped,
}

#[derive(Debug, Serialize)]
pub struct Entry {
    pub kind: Kind,
    pub subject: String,
    pub note: String,
}

pub type Manifest = Vec<Entry>;

fn entry(manifest: &mut Manifest, kind: Kind, subject: impl Into<String>, note: impl Into<String>) {
    manifest.push(Entry {
        kind,
        subject: subject.into(),
        note: note.into(),
    });
}

const fn invalid<T>(message: String) -> Result<T, Error> {
    Err(Error::Input(message))
}

pub fn export(
    tree: &PartTree,
    profile: &Profile,
    mapping: &Mapping,
    meta: &Map<String, Value>,
) -> Result<(Vec<u8>, Manifest), Error> {
    let mut manifest = Manifest::new();
    let humanoid = humanoid(tree, profile, mapping)?;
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
    let stripped = strip(tree, &mut manifest);
    let mut built = gltf::build(&stripped)?;
    for node in built.root["nodes"].as_array_mut().into_iter().flatten() {
        node.as_object_mut().map(|node| node.remove("extras"));
    }
    entry(
        &mut manifest,
        Kind::Dropped,
        "node extras",
        "Kata paths, regions and landmarks live in node extras; node names keep the part paths",
    );
    let (expressions, binds) = expressions(&stripped, &built.part_nodes, profile, mapping)?;
    if binds > 0 {
        entry(
            &mut manifest,
            Kind::Converted,
            "morphs",
            format!("{binds} morph binds written as expressions"),
        );
    }
    entry(
        &mut manifest,
        Kind::Dropped,
        "springBone",
        "VRMC_springBone is not generated yet; joints stay plain nodes",
    );
    built.root["extensions"] = json!({VRM: {
        "specVersion": profile.spec_version,
        "meta": meta,
        "humanoid": {"humanBones": humanoid},
        "expressions": expressions,
    }});
    let used = built.root["extensionsUsed"].take();
    built.root["extensionsUsed"] = used
        .as_array()
        .into_iter()
        .flatten()
        .cloned()
        .chain([json!(VRM)])
        .collect();
    Ok((built.to_glb()?, manifest))
}

fn humanoid(tree: &PartTree, profile: &Profile, mapping: &Mapping) -> Result<Map<String, Value>, Error> {
    let joints: Vec<&str> = tree.skeleton.as_ref().map_or_else(Vec::new, |skeleton| {
        skeleton.names.iter().map(SemanticPath::as_str).collect()
    });
    let known: Vec<&str> = profile.humanoid.iter().map(|bone| bone.name.as_str()).collect();
    let unknown: Vec<&str> = mapping
        .bones
        .keys()
        .map(String::as_str)
        .filter(|bone| !known.contains(bone))
        .collect();
    if !unknown.is_empty() {
        return invalid(format!(
            "unknown {} humanoid bones: {}; bones: {}",
            profile.name,
            unknown.join(", "),
            known.join(", ")
        ));
    }
    let missing: Vec<&str> = mapping
        .bones
        .values()
        .map(String::as_str)
        .filter(|joint| !joints.contains(joint))
        .collect();
    if !missing.is_empty() {
        return invalid(format!(
            "mapping uses joints the skeleton does not have: {}; joints: {}",
            missing.join(", "),
            joints.join(", ")
        ));
    }
    let mut by_joint: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (bone, joint) in &mapping.bones {
        by_joint.entry(joint).or_default().push(bone);
    }
    if let Some((joint, bones)) = by_joint.iter().find(|(_, bones)| bones.len() > 1) {
        return invalid(format!(
            "joint {joint} is mapped to {}; each humanoid bone needs its own joint",
            bones.join(" and ")
        ));
    }
    let absent = |bone: &str| !mapping.bones.contains_key(bone);
    let required: Vec<&str> = profile
        .humanoid
        .iter()
        .filter(|bone| bone.required && absent(&bone.name))
        .map(|bone| bone.name.as_str())
        .collect();
    if !required.is_empty() {
        return invalid(format!(
            "missing required {} humanoid bones: {}; map each to a joint in mapping.bones (joints: {})",
            profile.name,
            required.join(", "),
            joints.join(", ")
        ));
    }
    if let Some((bone, parent)) = profile.humanoid.iter().find_map(|bone| {
        let parent = bone.parent.as_deref()?;
        (bone.requires_parent && !absent(&bone.name) && absent(parent)).then_some((&bone.name, parent))
    }) {
        return invalid(format!("humanoid bone {bone} needs its parent {parent} mapped too"));
    }
    Ok(mapping
        .bones
        .iter()
        .map(|(bone, joint)| {
            let node = joints.iter().position(|name| name == joint);
            (bone.clone(), json!({"node": node}))
        })
        .collect())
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
        return invalid(format!(
            "meta needs {}; pass them in meta, like {{\"name\": \"Perlica\", \"authors\": [\"you\"]}}",
            missing.join(", ")
        ));
    }
    Ok(meta)
}

fn strip(tree: &PartTree, manifest: &mut Manifest) -> PartTree {
    let mut tree = tree.clone();
    for (path, mesh) in &mut tree.parts {
        let regions = std::mem::take(&mut mesh.regions);
        let landmarks = std::mem::take(&mut mesh.landmarks);
        let custom: Vec<String> = mesh
            .attributes
            .keys()
            .filter(|name| name.starts_with('_'))
            .cloned()
            .collect();
        mesh.attributes.retain(|name, _| !custom.contains(name));
        let notes: Vec<String> = [
            ("attributes", custom),
            ("regions", regions.into_keys().collect()),
            ("landmarks", landmarks.into_keys().collect()),
        ]
        .into_iter()
        .filter(|(_, names)| !names.is_empty())
        .map(|(what, names)| format!("{what}: {}", names.join(", ")))
        .collect();
        if !notes.is_empty() {
            entry(manifest, Kind::Dropped, format!("part {path}"), notes.join("; "));
        }
    }
    tree
}

fn expressions(
    tree: &PartTree,
    part_nodes: &BTreeMap<SemanticPath, usize>,
    profile: &Profile,
    mapping: &Mapping,
) -> Result<(Value, usize), Error> {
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
            targets.push(json!({"node": part_nodes[&bind.part], "index": index, "weight": bind.weight}));
        }
        binds += targets.len();
        let group = if profile.expressions.preset.contains(name) {
            &mut preset
        } else {
            &mut custom
        };
        group.insert(name.clone(), json!({"morphTargetBinds": targets}));
    }
    Ok((json!({"preset": preset, "custom": custom}), binds))
}
