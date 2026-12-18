//! Parts from versioned asset files in the local index. A step records which asset, never its geometry.
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, SemanticPath, Skeleton, Step, Ty};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::recipe::replay::{Ran, Replay, Replayed, rewind};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, insert_part, parse};

pub const SPEC: OpSpec = op(
    "asset",
    "Install one object of a versioned asset file from the local index (the file KATA_LOCAL_INDEX names) as a part. \
     The file's SHA-256 must equal the entry's. The step records only asset_id, version and source_path; replay reads and checks \
     the file again. Point and face IDs are the file's (row numbers where it has none). Weights map to this \
     character's joints by name. With replace=True the asset becomes the first step of the existing part at path, \
     under its later steps, when it equals what that first step made.",
    &[
        CHARACTER,
        PATH,
        param("asset_id", "asset id in the index").of(Ty::Str),
        param("version", "asset version in the index").of(Ty::Int).unit("version number"),
        param("source_path", "part path inside the asset file; None when the file holds one part")
            .of(Ty::Str)
            .keyword()
            .optional(),
        param(
            "replace",
            "put the asset in place of the first step of the existing part, keeping its later steps",
        )
        .of(Ty::Bool)
        .keyword()
        .or("False"),
    ],
    &["<path>/*", "<path>/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_name", "io"])
.examples(&["ch = kata.asset(kata.Character(), 'bone.femur_l', 'z-anatomy/femur-left', 1).value"]);

pub const REPLAY: Replay = Replay::new(SPEC.name, run).start();

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wanted {
    asset_id: String,
    version: u32,
    source_path: Option<String>,
    /// The content the step was made on, pinned when it was installed.
    sha256: String,
}

/// The SHA-256 of these bytes in lowercase hex.
#[must_use]
pub fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().fold(String::new(), |mut hex, byte| {
        let _ = write!(hex, "{byte:02x}");
        hex
    })
}

type Files = HashMap<PathBuf, (String, Arc<PartTree>)>;

thread_local! {
    /// Files already checked during the current rebuild, by path.
    static CHECKED: RefCell<Option<Files>> = const { RefCell::new(None) };
}

/// While it lives, each asset file is read and checked once on this thread; a rebuild shares what it checked.
pub struct Session(bool);

impl Session {
    #[must_use]
    pub fn begin() -> Self {
        Self(CHECKED.with(|checked| {
            let mut checked = checked.borrow_mut();
            let fresh = checked.is_none();
            if fresh {
                *checked = Some(HashMap::new());
            }
            fresh
        }))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.0 {
            CHECKED.with(|checked| checked.borrow_mut().take());
        }
    }
}

/// The file's parts, parsed from the same bytes that were checked to have this digest.
fn read(file: &PathBuf, expected: &str) -> Result<Arc<PartTree>, Error> {
    static PARSED: OnceLock<Mutex<HashMap<String, Arc<PartTree>>>> = OnceLock::new();
    let mismatch = |actual: &str| {
        input(format!(
            "{} has SHA-256 {actual}, not {expected}. Restore the file or register a new version",
            file.display()
        ))
    };
    if let Some((digest, tree)) =
        CHECKED.with(|checked| checked.borrow().as_ref().and_then(|files| files.get(file).cloned()))
    {
        return if digest == expected {
            Ok(tree)
        } else {
            Err(mismatch(&digest))
        };
    }
    let bytes = std::fs::read(file).map_err(|source| Error::Io {
        file: file.display().to_string(),
        source,
    })?;
    let digest = sha256(&bytes);
    if digest != expected {
        return Err(mismatch(&digest));
    }
    let parsed = PARSED.get_or_init(Mutex::default);
    let known = parsed.lock().expect("parsed assets").get(&digest).cloned();
    let tree = if let Some(tree) = known {
        tree
    } else {
        let tree = Arc::new(kata_lib::import::read(&bytes, file.parent(), crate::ImportOptions::default())?.0);
        parsed
            .lock()
            .expect("parsed assets")
            .insert(digest.clone(), tree.clone());
        tree
    };
    CHECKED.with(|checked| {
        if let Some(files) = checked.borrow_mut().as_mut() {
            files.insert(file.clone(), (digest.clone(), tree.clone()));
        }
    });
    Ok(tree)
}

fn remap(mesh: &mut Mesh, from: Option<&Skeleton>, to: Option<&Skeleton>) -> Result<(), String> {
    let Some(joints) = &mesh.joints else { return Ok(()) };
    let names = |s: Option<&Skeleton>| s.map_or_else(Vec::new, |s| s.names.to_vec());
    let (from, to) = (names(from), names(to));
    if from == to {
        return Ok(());
    }
    let mut values = Vec::with_capacity(joints.values.len());
    for &joint in joints.values.iter() {
        let name = from
            .get(usize::from(joint))
            .ok_or_else(|| format!("weights name joint {joint}, which the asset file lacks"))?;
        let at = to
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("the character has no joint {name}, which the asset's weights use"))?;
        values.push(u16::try_from(at).map_err(|e| e.to_string())?);
    }
    mesh.joints = Some(kata_model::SkinRows {
        width: joints.width,
        values: values.into(),
    });
    Ok(())
}

/// The file an index entry names for this id and version, and the digest the entry gives.
fn locate(asset_id: &str, version: u32) -> Result<(PathBuf, String), Error> {
    let (index, entries) = super::read(None)?;
    let name = format!("{asset_id}@{version}");
    let found: Vec<_> = entries
        .resources
        .iter()
        .filter(|e| e.id.as_deref() == Some(asset_id) && e.version == Some(version))
        .collect();
    let entry = match found.as_slice() {
        [entry] => *entry,
        [] => {
            let known: Vec<String> = entries
                .resources
                .iter()
                .filter_map(|e| Some(format!("{}@{}", e.id.as_ref()?, e.version?)))
                .collect();
            return Err(Error::unknown(
                "unknown_name",
                &name,
                &known,
                format!("{} has no asset {name}", index.display()),
            ));
        }
        _ => {
            return Err(input(format!(
                "{} lists asset {name} {} times. Give each content its own version",
                index.display(),
                found.len()
            )));
        }
    };
    let digest = entry
        .sha256
        .as_deref()
        .ok_or_else(|| input(format!("asset {name} in {} has no sha256", index.display())))?;
    let file = index.parent().unwrap_or_else(|| Path::new(".")).join(&entry.path);
    Ok((file, digest.to_ascii_lowercase()))
}

/// The object as the asset holds it, after checking the file has the pinned content.
fn fetch(wanted: &Wanted, skeleton: Option<&Skeleton>) -> Result<Mesh, Error> {
    let name = format!("{}@{}", wanted.asset_id, wanted.version);
    let (file, listed) = locate(&wanted.asset_id, wanted.version)?;
    if listed != wanted.sha256 {
        return Err(input(format!(
            "asset {name}: the index now gives SHA-256 {listed}, but this step was made on {}. \
             Register the new content as another version, or restore the entry",
            wanted.sha256
        )));
    }
    let tree = read(&file, &wanted.sha256).map_err(|error| input(format!("asset {name}: {error}")))?;
    let object = match &wanted.source_path {
        Some(object) => parse(object)?,
        None if tree.parts.len() == 1 => tree.parts.keys().next().expect("one part").clone(),
        None => {
            return Err(input(format!(
                "asset {name} holds {} parts; give source_path",
                tree.parts.len()
            )));
        }
    };
    let mut mesh = tree
        .parts
        .get(&object)
        .ok_or_else(|| {
            let parts = tree.parts.keys().map(SemanticPath::as_str);
            Error::unknown(
                "unknown_name",
                object.as_str(),
                parts,
                format!("asset {name} has no part {object}"),
            )
        })?
        .bare();
    mesh.material = None;
    remap(&mut mesh, tree.skeleton.as_ref(), skeleton).map_err(|e| input(format!("asset {name}: {e}")))?;
    Ok(mesh)
}

fn run(tree: &PartTree, _: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let wanted: Wanted = crate::typed("asset step", &step.params)?;
    Ok(fetch(&wanted, tree.skeleton.as_ref())?.into())
}

pub fn run_asset(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let key = parse(args.str("path")?)?;
    let (asset_id, version) = (args.str("asset_id")?, args.json::<u32>("version")?);
    let (_, digest) = locate(asset_id, version)?;
    let params = json!({
        "asset_id": asset_id, "version": version, "source_path": args.str_opt("source_path")?, "sha256": digest,
    });
    let wanted: Wanted = crate::typed("asset", &params)?;
    let mesh = fetch(&wanted, tree.skeleton.as_ref())?;
    let mut step = Step::new(SPEC.name, params);
    let value = if args.json::<bool>("replace")? {
        let old = crate::part(tree, key.as_str())?;
        let made = if old.recipe.is_empty() {
            old.clone()
        } else {
            rewind(tree, &key, 1, &mut Replayed::default())?
        };
        let differ = crate::recipe::fields::differing(&made, &mesh);
        if !differ.is_empty() {
            let what = old.recipe.first().map_or_else(|| "the part".to_owned(), |s| s.name(0));
            return Err(input(format!(
                "{key}: the asset's {} differ from what {what} made. Install it on another path to compare",
                differ.join(", ")
            )));
        }
        step.order = old.recipe.first().and_then(|s| s.order);
        let mut value = tree.clone();
        let part = value.parts.get_mut(&key).expect("part");
        part.recipe = std::iter::once(Arc::new(step))
            .chain(old.recipe.iter().skip(1).cloned())
            .collect();
        value
    } else {
        if tree.parts.contains_key(&key) {
            return Err(input(format!(
                "{key} exists. Use replace=True to make the asset its first step, or another path"
            )));
        }
        let mut mesh = mesh;
        mesh.recipe = vec![Arc::new(step)];
        insert_part(tree.clone(), key, mesh)?
    };
    Ok(Out::edit(Receipt::new(SPEC.name, tree, &value).into_edit(value)))
}
