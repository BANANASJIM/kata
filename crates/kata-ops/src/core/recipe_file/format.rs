//! The recipe file as JSON: the character-level data, each part's settings and steps, what it keeps, and its cache.
use std::collections::BTreeMap;
use std::sync::Arc;

use kata_lib::gltf;
use kata_model::{Image, Mapping, Material, Mesh, PartTree, Relations, SemanticPath, Skeleton, Step, StepFile};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::pack;
use crate::core::resources::asset::sha256;
use crate::{Error, input};

pub const FORMAT: &str = "kata-recipe";
pub const VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct File {
    pub format: String,
    pub version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    standard: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    skeleton: Option<Joints>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    materials: BTreeMap<String, Material>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    images: BTreeMap<String, Picture>,
    #[serde(default)]
    relations: Relations,
    #[serde(default)]
    mapping: Mapping,
    parts: BTreeMap<SemanticPath, Part>,
    /// What a rebuild from the assets alone cannot recompute, so the file keeps it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept: Vec<Kept>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<Cache>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Joints {
    names: Vec<String>,
    parents: Vec<i32>,
    translations: Vec<[f32; 3]>,
    rotations: Vec<[f32; 4]>,
    scales: Vec<[f32; 3]>,
    inverse_binds: Vec<[[f32; 4]; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bind_reference: Option<Vec<[[f64; 4]; 4]>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Picture {
    mime_type: String,
    data: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Part {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    material: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    layer: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    smooth_grazing: Option<bool>,
    recipe: Vec<Value>,
}

/// One step that keeps data a rebuild cannot recompute, why, and the size of the whole step as written.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kept {
    part: SemanticPath,
    step: String,
    what: Vec<String>,
    bytes: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cache {
    pub file: String,
    pub sha256: String,
    /// SHA-256 of each input the character is computed from, by name: each part, the skeleton, materials and so on.
    pub inputs: BTreeMap<String, String>,
}

fn kept_mesh(mesh: &Mesh, skeleton: Option<&Skeleton>) -> Result<String, Error> {
    let mut tree = PartTree {
        skeleton: skeleton.cloned(),
        ..PartTree::default()
    };
    let part: SemanticPath = "kept".parse().expect("a part path");
    tree.parts.insert(
        part,
        Mesh {
            material: None,
            ..mesh.bare()
        },
    );
    Ok(base64::encode(gltf::write(&tree)?))
}

fn step_value(step: &Step, skeleton: Option<&Skeleton>, packed_at: usize) -> Result<Value, Error> {
    let mut value = serde_json::to_value(step.file(None, None)).map_err(input)?;
    if let Some(output) = &step.output {
        value["output"] = json!(kept_mesh(output, skeleton)?);
    }
    if let Some(sample) = &step.sample {
        value["sample"] = json!(kept_mesh(sample, skeleton)?);
    }
    if let Some(stash) = value.get_mut("stash") {
        *stash = pack::pack(stash, packed_at);
    }
    Ok(value)
}

fn kept_of(value: &mut Value, key: &str) -> Result<Option<Arc<Mesh>>, Error> {
    match value.as_object_mut().and_then(|map| map.shift_remove(key)) {
        Some(Value::String(text)) => {
            let bytes = base64::decode(text).map_err(|e| input(format!("a kept {key} in the recipe file: {e}")))?;
            let (tree, _) = gltf::read(&bytes, None)?;
            let mesh = tree
                .parts
                .into_values()
                .next()
                .ok_or_else(|| input(format!("a kept {key} holds no mesh")))?;
            Ok(Some(Arc::new(mesh)))
        }
        None => Ok(None),
        Some(_) => Err(input(format!("a kept {key} in the recipe file must be base64 GLB"))),
    }
}

fn step_of(mut value: Value) -> Result<Step, Error> {
    let output = kept_of(&mut value, "output")?;
    let sample = kept_of(&mut value, "sample")?;
    if let Some(stash) = value.get_mut("stash") {
        *stash = pack::unpack(stash.take())?;
    }
    let file: StepFile = crate::typed("recipe file step", &value)?;
    Ok(Step::from_file(file, output, sample))
}

/// The file for this recipe. `kept` names, per step, why it keeps data.
pub fn encode(
    tree: &PartTree,
    kept: &BTreeMap<(SemanticPath, String), Vec<&str>>,
    packed_at: usize,
) -> Result<File, Error> {
    let skeleton = tree.skeleton.as_ref();
    let mut parts = BTreeMap::new();
    let mut sizes = BTreeMap::new();
    for (path, mesh) in &tree.parts {
        let mut steps = Vec::new();
        for (i, step) in mesh.recipe.iter().enumerate() {
            let value = step_value(step, skeleton, packed_at)?;
            sizes.insert((path.clone(), step.name(i)), value.to_string().len());
            steps.push(value);
        }
        let part = Part {
            material: mesh.material.clone(),
            layer: mesh.layer,
            smooth_grazing: mesh.smooth_grazing,
            recipe: steps,
        };
        parts.insert(path.clone(), part);
    }
    let images = tree.images.iter().map(|(name, image)| {
        let picture = Picture {
            mime_type: image.mime_type.clone(),
            data: base64::encode(&image.data),
        };
        (name.clone(), picture)
    });
    let skeleton = skeleton.map(|s| Joints {
        names: s.names.to_vec(),
        parents: s.parents.to_vec(),
        translations: s.translations.to_vec(),
        rotations: s.rotations.to_vec(),
        scales: s.scales.to_vec(),
        inverse_binds: s.inverse_binds.to_vec(),
        bind_reference: s.bind_reference.as_ref().map(|r| r.to_vec()),
    });
    Ok(File {
        format: FORMAT.into(),
        version: VERSION,
        standard: tree.standard,
        skeleton,
        materials: tree.materials.clone(),
        images: images.collect(),
        relations: tree.relations.clone(),
        mapping: tree.mapping.clone(),
        parts,
        kept: kept
            .iter()
            .map(|((part, step), what)| Kept {
                bytes: sizes.get(&(part.clone(), step.clone())).copied().unwrap_or_default(),
                part: part.clone(),
                step: step.clone(),
                what: what.iter().map(|w| (*w).to_owned()).collect(),
            })
            .collect(),
        cache: None,
    })
}

/// Whether this Kata reads the file's format version.
pub fn check_version(file: &File) -> Result<(), Error> {
    if file.version == VERSION {
        Ok(())
    } else {
        Err(input(format!(
            "recipe file version {} is not {VERSION}, the one this Kata reads",
            file.version
        )))
    }
}

/// The character the file describes, before its steps run: each part holds its steps and settings, no geometry.
pub fn decode(file: File) -> Result<PartTree, Error> {
    check_version(&file)?;
    let skeleton = file.skeleton.map(|j| Skeleton {
        names: j.names.into(),
        parents: j.parents.into(),
        translations: j.translations.into(),
        rotations: j.rotations.into(),
        scales: j.scales.into(),
        inverse_binds: j.inverse_binds.into(),
        bind_reference: j.bind_reference.map(Into::into),
    });
    skeleton
        .as_ref()
        .map(Skeleton::validate)
        .transpose()
        .map_err(|e| input(format!("recipe file skeleton: {e}")))?;
    let mut tree = PartTree {
        standard: file.standard,
        skeleton,
        materials: file.materials,
        relations: file.relations,
        mapping: file.mapping,
        ..PartTree::default()
    };
    for (name, picture) in file.images {
        let data = base64::decode(&picture.data).map_err(|e| input(format!("image {name}: {e}")))?;
        let image = Image {
            mime_type: picture.mime_type,
            data: data.into(),
        };
        tree.images.insert(name, image);
    }
    for (path, part) in file.parts {
        let recipe = part.recipe.into_iter().map(step_of).collect::<Result<Vec<_>, _>>()?;
        let mesh = Mesh {
            material: part.material,
            layer: part.layer,
            smooth_grazing: part.smooth_grazing,
            recipe: recipe.into_iter().map(Arc::new).collect(),
            ..Mesh::default()
        };
        tree.parts.insert(path, mesh);
    }
    Ok(tree)
}

fn digest<T: Serialize>(value: &T) -> Result<String, Error> {
    Ok(sha256(serde_json::to_string(value).map_err(input)?.as_bytes()))
}

/// The digest of each input the character is computed from: every part with its settings and steps, and the
/// character-level data. The cache stands for the recipe only while these all match.
pub fn inputs(file: &File) -> Result<BTreeMap<String, String>, Error> {
    let mut inputs = BTreeMap::from([
        ("standard".to_owned(), digest(&file.standard)?),
        ("skeleton".to_owned(), digest(&file.skeleton)?),
        ("materials".to_owned(), digest(&file.materials)?),
        ("images".to_owned(), digest(&file.images)?),
        ("relations".to_owned(), digest(&file.relations)?),
        ("mapping".to_owned(), digest(&file.mapping)?),
    ]);
    for (path, part) in &file.parts {
        inputs.insert(format!("parts/{path}"), digest(part)?);
    }
    Ok(inputs)
}
