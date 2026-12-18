//! A recipe file stores a character as its recipe: the steps from assets, with the parameters and bindings,
//! without the geometry they compute. A cache beside it may hold that geometry. The recipe wins.
mod pack;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use kata_lib::gltf;
use kata_model::{Image, Mapping, Material, Mesh, PartTree, Relations, Report, SemanticPath, Skeleton, Step, StepFile};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::core::resources::asset::sha256;
use crate::recipe::replay::{Replayed, available, bound, passes, timeline};
use crate::recipe::{AGENT, FREEFORM, edit, fields};
use crate::{Error, bundled, input};

const FORMAT: &str = "kata-recipe";
const VERSION: u32 = 1;
const SETTINGS: &str = include_str!("../../../../assets/recipe_file.json");
const CACHE: &str = "cache.glb";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    /// Arrays of at least this many numbers are packed.
    packed_at: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    format: String,
    version: u32,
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
    kept: Vec<Kept>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cache: Option<Cache>,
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

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Kept {
    part: SemanticPath,
    step: String,
    what: String,
    bytes: usize,
}

impl Kept {
    fn new(part: &SemanticPath, step: String, what: &str) -> Self {
        Self {
            part: part.clone(),
            step,
            what: what.into(),
            bytes: 0,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Cache {
    file: String,
    sha256: String,
    /// SHA-256 of each part's recipe as this file writes it.
    recipes: BTreeMap<SemanticPath, String>,
}

fn binds(step: &Step) -> bool {
    available(step).is_some_and(|replay| replay.bind.is_some())
}

/// A step's output the recipe needs: what it cannot compute, a freeze, or a caller's sample.
fn needs_output(step: &Step) -> bool {
    passes(step) || !step.freeze.is_off() || step.op == FREEFORM
}

fn raw_starts(tree: &PartTree) -> Result<(), Error> {
    let raw: Vec<_> = tree
        .parts
        .iter()
        .filter(|(_, mesh)| mesh.recipe.first().is_none_or(|s| s.op == AGENT || s.op == edit::BASE))
        .map(|(path, _)| path.as_str())
        .collect();
    if raw.is_empty() {
        return Ok(());
    }
    Err(input(format!(
        "{} parts start from geometry no step makes: {}. Install their originals with kata.asset, or save GLB",
        raw.len(),
        raw.iter().take(8).copied().collect::<Vec<_>>().join(", ")
    )))
}

/// A part as a recipe file holds it: its recipe and the settings a rebuild keeps, no geometry.
fn placeholder(mesh: &Mesh) -> Mesh {
    Mesh {
        material: mesh.material.clone(),
        layer: mesh.layer,
        smooth_grazing: mesh.smooth_grazing,
        recipe: mesh.recipe.clone(),
        ..Mesh::default()
    }
}

/// The character without its geometry, kept inputs or the outputs its steps compute.
fn bare(tree: &PartTree) -> PartTree {
    let mut stripped = tree.clone();
    for mesh in stripped.parts.values_mut() {
        *mesh = placeholder(mesh);
        for step in &mut mesh.recipe {
            let step = Arc::make_mut(step);
            step.before = None;
            if !needs_output(step) {
                step.output = None;
            }
        }
    }
    stripped
}

fn without(tree: &PartTree, steps: &BTreeSet<(SemanticPath, usize)>) -> PartTree {
    let mut stripped = tree.clone();
    for (path, i) in steps {
        Arc::make_mut(&mut stripped.parts.get_mut(path).expect("part").recipe[*i]).stash = Value::Null;
    }
    stripped
}

/// The binding steps whose capture a rebuild makes again exactly.
fn regenerated(tree: &PartTree) -> Result<BTreeSet<(SemanticPath, usize)>, Error> {
    let mut report = Replayed {
        captures: Some(BTreeMap::new()),
        ..Replayed::scratch()
    };
    timeline::from_empty(tree, &mut report)?;
    let made = report.captures.unwrap_or_default();
    let mut same = BTreeSet::new();
    let mut earlier = BTreeSet::new();
    for (path, mesh) in &tree.parts {
        for (i, step) in mesh.recipe.iter().enumerate().filter(|(_, s)| binds(s)) {
            if step.bound.get("earlier").is_some() {
                earlier.insert((path.clone(), i));
            } else if made.get(&format!("{path}:{}", step.name(i))) == Some(&step.stash) {
                same.insert((path.clone(), i));
            }
        }
    }
    // A capture taken before a later revision comes from the character rebuilt as it was then.
    if let Ok(restored) = bound::restore(&without(tree, &earlier)) {
        same.extend(
            earlier
                .into_iter()
                .filter(|(path, i)| restored.parts[path].recipe[*i].stash == tree.parts[path].recipe[*i].stash),
        );
    }
    Ok(same)
}

/// The character computed from its recipe alone.
fn rebuild(tree: &PartTree, report: &mut Replayed) -> Result<PartTree, Error> {
    timeline::from_empty(&bound::restore(tree)?, report)
}

fn same_shape(a: &Mesh, b: &Mesh) -> bool {
    a.positions == b.positions
        && a.indices == b.indices
        && a.point_keys() == b.point_keys()
        && a.face_keys() == b.face_keys()
}

fn deviation(a: &Mesh, b: &Mesh) -> String {
    if a.positions.len() != b.positions.len() || a.indices != b.indices {
        return format!(
            "{} points and {} triangles instead of {} and {}",
            a.positions.len(),
            a.indices.len(),
            b.positions.len(),
            b.indices.len()
        );
    }
    let peak = a
        .positions
        .iter()
        .zip(b.positions.iter())
        .map(|(p, q)| glam::Vec3::from(*p).distance(glam::Vec3::from(*q)))
        .fold(0., f32::max);
    format!("up to {peak:e} m from the saved positions")
}

/// The local columns of `saved` that the rebuild did not make, as an explicit step.
fn outside(rebuilt: &Mesh, saved: &Mesh) -> Option<Step> {
    let columns = [
        ("joints", rebuilt.joints == saved.joints),
        ("weights", rebuilt.weights == saved.weights),
        ("uvs", rebuilt.uvs == saved.uvs),
        ("attributes", rebuilt.attributes == saved.attributes),
        ("morphs", rebuilt.morphs == saved.morphs),
        ("regions", rebuilt.regions == saved.regions),
        ("landmarks", rebuilt.landmarks == saved.landmarks),
    ];
    let changed: Vec<&str> = columns
        .iter()
        .filter(|(_, same)| !same)
        .map(|(name, _)| *name)
        .collect();
    (!changed.is_empty()).then(|| fields::record(rebuilt, saved, &changed))
}

/// The recipe the file keeps: the steps from the assets, without the captures a rebuild makes again,
/// with the columns it does not make. Refuses a character the recipe does not rebuild.
fn recipe(tree: &PartTree) -> Result<(PartTree, Vec<Kept>), Error> {
    raw_starts(tree)?;
    let kept_inputs = bare(tree);
    let dropped = regenerated(&kept_inputs)?;
    let mut stripped = without(&kept_inputs, &dropped);
    let rebuilt = rebuild(&stripped, &mut Replayed::scratch())?;
    let wrong: Vec<String> = tree
        .parts
        .iter()
        .filter(|(path, mesh)| !same_shape(&rebuilt.parts[*path], mesh))
        .map(|(path, mesh)| format!("{path}: {}", deviation(&rebuilt.parts[path], mesh)))
        .collect();
    if !wrong.is_empty() {
        return Err(input(format!(
            "the recipe does not rebuild {} parts as they are: {}. Save GLB to keep this character",
            wrong.len(),
            wrong.iter().take(5).cloned().collect::<Vec<_>>().join("; ")
        )));
    }
    let mut kept = Vec::new();
    for (path, mesh) in &tree.parts {
        for (i, step) in mesh.recipe.iter().enumerate() {
            if binds(step) && !dropped.contains(&(path.clone(), i)) {
                kept.push(Kept::new(path, step.name(i), "capture"));
            }
            if needs_output(step) && step.output.is_some() {
                kept.push(Kept::new(path, step.name(i), "output"));
            }
        }
        if let Some(step) = outside(&rebuilt.parts[path], mesh) {
            let steps = &mut stripped.parts.get_mut(path).expect("part").recipe;
            kept.push(Kept::new(
                path,
                step.name(steps.len()),
                "columns set outside the recipe",
            ));
            steps.push(Arc::new(step));
        }
    }
    Ok((stripped, kept))
}

fn kept_mesh(mesh: &Mesh, skeleton: Option<&Skeleton>) -> Result<String, Error> {
    let part: SemanticPath = "kept".parse().expect("a part path");
    let mut tree = PartTree {
        skeleton: skeleton.cloned(),
        ..PartTree::default()
    };
    tree.parts.insert(
        part,
        Mesh {
            material: None,
            ..mesh.bare()
        },
    );
    Ok(base64::encode(gltf::write(&tree)?))
}

fn step_value(step: &Step, skeleton: Option<&Skeleton>, at: usize) -> Result<Value, Error> {
    let mut value = serde_json::to_value(step.file(None)).map_err(input)?;
    if let Some(output) = &step.output {
        value["output"] = json!(kept_mesh(output, skeleton)?);
    }
    if let Some(stash) = value.get_mut("stash") {
        *stash = pack::pack(stash, at);
    }
    Ok(value)
}

fn step_of(mut value: Value) -> Result<Step, Error> {
    let output = match value.as_object_mut().and_then(|map| map.shift_remove("output")) {
        Some(Value::String(text)) => {
            let bytes = base64::decode(text).map_err(|e| input(format!("a kept output in the recipe file: {e}")))?;
            let (tree, _) = gltf::read(&bytes, None)?;
            Some(Arc::new(
                tree.parts
                    .into_values()
                    .next()
                    .ok_or_else(|| input("a kept output holds no mesh"))?,
            ))
        }
        None => None,
        Some(_) => return Err(input("a kept output in the recipe file must be base64 GLB")),
    };
    if let Some(stash) = value.get_mut("stash") {
        *stash = pack::unpack(stash.take())?;
    }
    let file: StepFile = crate::typed("recipe file step", &value)?;
    Ok(Step::from_file(file, output))
}

fn joints(s: &Skeleton) -> Joints {
    Joints {
        names: s.names.to_vec(),
        parents: s.parents.to_vec(),
        translations: s.translations.to_vec(),
        rotations: s.rotations.to_vec(),
        scales: s.scales.to_vec(),
        inverse_binds: s.inverse_binds.to_vec(),
        bind_reference: s.bind_reference.as_ref().map(|r| r.to_vec()),
    }
}

fn skeleton(j: Joints) -> Skeleton {
    Skeleton {
        names: j.names.into(),
        parents: j.parents.into(),
        translations: j.translations.into(),
        rotations: j.rotations.into(),
        scales: j.scales.into(),
        inverse_binds: j.inverse_binds.into(),
        bind_reference: j.bind_reference.map(Into::into),
    }
}

/// Writes the recipe to `file` and the character beside it as a cache. Refuses a character its recipe does not rebuild.
pub fn save(tree: &PartTree, file: &Path) -> Result<(), Error> {
    let settings: Settings = bundled("bundled recipe file settings", SETTINGS)?;
    let (stripped, mut kept) = recipe(tree)?;
    let skeleton = tree.skeleton.as_ref();
    let mut parts = BTreeMap::new();
    let mut sizes = BTreeMap::new();
    let mut recipes = BTreeMap::new();
    for (path, mesh) in &stripped.parts {
        let steps = mesh
            .recipe
            .iter()
            .map(|step| step_value(step, skeleton, settings.packed_at))
            .collect::<Result<Vec<_>, Error>>()?;
        for (i, (step, value)) in mesh.recipe.iter().zip(&steps).enumerate() {
            sizes.insert((path.clone(), step.name(i)), value.to_string().len());
        }
        recipes.insert(
            path.clone(),
            sha256(serde_json::to_string(&steps).map_err(input)?.as_bytes()),
        );
        parts.insert(
            path.clone(),
            Part {
                material: mesh.material.clone(),
                layer: mesh.layer,
                smooth_grazing: mesh.smooth_grazing,
                recipe: steps,
            },
        );
    }
    let io = |file: &Path| {
        let name = file.display().to_string();
        move |source| Error::Io { file: name, source }
    };
    for row in &mut kept {
        row.bytes = sizes
            .get(&(row.part.clone(), row.step.clone()))
            .copied()
            .unwrap_or_default();
    }
    let cache = file.with_extension(CACHE);
    let glb = gltf::write(tree)?;
    std::fs::write(&cache, &glb).map_err(io(&cache))?;
    let recipe = File {
        format: FORMAT.into(),
        version: VERSION,
        standard: tree.standard,
        skeleton: skeleton.map(joints),
        materials: tree.materials.clone(),
        images: tree
            .images
            .iter()
            .map(|(name, image)| {
                let picture = Picture {
                    mime_type: image.mime_type.clone(),
                    data: base64::encode(&image.data),
                };
                (name.clone(), picture)
            })
            .collect(),
        relations: tree.relations.clone(),
        mapping: tree.mapping.clone(),
        parts,
        kept,
        cache: Some(Cache {
            file: cache.file_name().expect("a file name").to_string_lossy().into_owned(),
            sha256: sha256(&glb),
            recipes,
        }),
    };
    std::fs::write(file, serde_json::to_vec(&recipe).map_err(input)?).map_err(io(file))
}

/// Whether this JSON is a recipe file rather than glTF.
#[must_use]
pub fn is_recipe_file(value: &Value) -> bool {
    value["format"] == FORMAT
}

/// The character of a recipe file: from its cache when the cache matches the recipe, else rebuilt from the assets.
pub fn load(value: &Value, file: &Path) -> Result<(PartTree, Report), Error> {
    let recipe: File = crate::typed("recipe file", value)?;
    if recipe.version != VERSION {
        return Err(input(format!(
            "recipe file version {} is not {VERSION}",
            recipe.version
        )));
    }
    let mut report = Report::default();
    let recipes: BTreeMap<SemanticPath, String> = recipe
        .parts
        .iter()
        .map(|(path, part)| {
            Ok((
                path.clone(),
                sha256(serde_json::to_string(&part.recipe).map_err(input)?.as_bytes()),
            ))
        })
        .collect::<Result<_, Error>>()?;
    if let Some(cache) = &recipe.cache {
        let beside = file.parent().unwrap_or_else(|| Path::new(".")).join(&cache.file);
        match std::fs::read(&beside) {
            Ok(bytes) if sha256(&bytes) == cache.sha256 && recipes == cache.recipes => {
                return Ok(gltf::read(&bytes, beside.parent())?);
            }
            Ok(bytes) if sha256(&bytes) == cache.sha256 => {
                let stale: Vec<_> = recipes
                    .iter()
                    .filter(|(path, hash)| cache.recipes.get(*path) != Some(*hash))
                    .map(|(path, _)| path.as_str())
                    .collect();
                report.warnings.push(format!(
                    "the recipe changed since the cache was written ({}); rebuilt from the recipe",
                    stale.join(", ")
                ));
            }
            Ok(_) => report.warnings.push(format!(
                "{} does not match the recipe; rebuilt from the recipe",
                cache.file
            )),
            Err(_) => {}
        }
    }
    let mut tree = PartTree {
        standard: recipe.standard,
        skeleton: recipe.skeleton.map(skeleton),
        materials: recipe.materials,
        relations: recipe.relations,
        mapping: recipe.mapping,
        ..PartTree::default()
    };
    for (name, picture) in recipe.images {
        let data = base64::decode(&picture.data).map_err(|e| input(format!("image {name}: {e}")))?;
        tree.images.insert(
            name,
            Image {
                mime_type: picture.mime_type,
                data: data.into(),
            },
        );
    }
    for (path, part) in recipe.parts {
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
    let mut replayed = Replayed::scratch();
    let built = rebuild(&tree, &mut replayed)?;
    report.warnings.extend(replayed.warnings);
    report.losses.extend(replayed.losses);
    Ok((built, report))
}
