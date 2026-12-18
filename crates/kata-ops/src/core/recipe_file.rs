//! A recipe file stores a character as its recipe: the steps from assets, with the parameters and bindings,
//! without the geometry they compute. A cache beside it holds that geometry. The recipe wins.
pub mod check;
mod format;
mod pack;

use std::path::Path;

use kata_lib::gltf;
use kata_model::{PartTree, Report};
use serde::Deserialize;
use serde_json::Value;

use crate::core::resources::asset::{Session, sha256};
use crate::recipe::replay::Replayed;
use crate::{Error, bundled, input};
use format::{Cache, File};

const SETTINGS: &str = include_str!("../../../../assets/recipe_file.json");
const CACHE: &str = "cache.glb";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    /// Arrays of at least this many numbers are packed.
    packed_at: usize,
}

fn io(file: &Path) -> impl FnOnce(std::io::Error) -> Error {
    let name = file.display().to_string();
    move |source| Error::Io { file: name, source }
}

/// The character a recipe file describes, rebuilt from its assets, with what the rebuild had to say.
fn built(file: File) -> Result<(PartTree, Report), Error> {
    let mut replayed = Replayed::scratch();
    let mut report = Report::default();
    let recipe = format::decode(file)?;
    let dangling = check::dangling(&recipe).err().map(|error| error.to_string());
    // A read of a missing step can make the order impossible; name it rather than only the cycle.
    let tree = check::rebuild(&recipe, &mut replayed).map_err(|error| match &dangling {
        Some(missing) => input(format!("{missing}. {error}")),
        None => error,
    })?;
    report.warnings.extend(dangling);
    let mut tree = tree;
    crate::recipe::pending::recheck(&mut tree)?;
    replayed.settle(&tree);
    for (step, notes) in &replayed.notes {
        if let Some(reason) = notes["blocked"].as_str() {
            report.warnings.push(format!("{step}: {reason}"));
        }
    }
    report.warnings.extend(replayed.warnings);
    report.losses.extend(replayed.losses);
    Ok((tree, report))
}

/// Writes the recipe to `file` and, beside it, the character it rebuilds as a cache. Refuses a character
/// that the file, read back and rebuilt from nothing, does not reproduce in every column.
pub fn save(tree: &PartTree, file: &Path) -> Result<(), Error> {
    let settings: Settings = bundled("bundled recipe file settings", SETTINGS)?;
    let _session = Session::begin();
    let (stripped, reasons) = check::recipe(tree)?;
    let mut recipe = format::encode(&stripped, &reasons, settings.packed_at)?;
    let written = serde_json::to_vec(&recipe).map_err(input)?;
    let (read, _) = built(serde_json::from_slice(&written).map_err(input)?)?;
    check::compare(&read, tree, &stripped)?;
    let cache = file.with_extension(CACHE);
    let glb = gltf::write(&read)?;
    std::fs::write(&cache, &glb).map_err(io(&cache))?;
    recipe.cache = Some(Cache {
        file: cache.file_name().expect("a file name").to_string_lossy().into_owned(),
        sha256: sha256(&glb),
        inputs: format::inputs(&recipe)?,
    });
    std::fs::write(file, serde_json::to_vec(&recipe).map_err(input)?).map_err(io(file))
}

/// Whether this JSON is a recipe file rather than glTF.
#[must_use]
pub fn is_recipe_file(value: &Value) -> bool {
    value["format"] == format::FORMAT
}

/// The character of a recipe file: from its cache while every input matches, else rebuilt from the assets.
pub fn load(value: &Value, file: &Path) -> Result<(PartTree, Report), Error> {
    let recipe: File = crate::typed("recipe file", value)?;
    format::check_version(&recipe)?;
    let _session = Session::begin();
    let inputs = format::inputs(&recipe)?;
    let mut stale = None;
    if let Some(cache) = &recipe.cache {
        let beside = file.parent().unwrap_or_else(|| Path::new(".")).join(&cache.file);
        if let Ok(bytes) = std::fs::read(&beside) {
            if sha256(&bytes) != cache.sha256 {
                stale = Some(format!("{} changed since the recipe was saved", cache.file));
            } else if inputs == cache.inputs {
                return Ok(gltf::read(&bytes, beside.parent())?);
            } else {
                let changed: Vec<_> = inputs
                    .keys()
                    .chain(cache.inputs.keys())
                    .filter(|key| inputs.get(*key) != cache.inputs.get(*key))
                    .map(String::as_str)
                    .collect::<std::collections::BTreeSet<_>>()
                    .into_iter()
                    .collect();
                stale = Some(format!(
                    "the recipe changed since the cache was written ({})",
                    changed.join(", ")
                ));
            }
        }
    }
    let (tree, mut report) = built(recipe)?;
    if let Some(stale) = stale {
        report.warnings.insert(0, format!("{stale}; rebuilt from the recipe"));
    }
    Ok((tree, report))
}
