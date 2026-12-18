//! Parts from versioned asset files in the local index. A step records which asset, never its geometry.
use std::collections::HashMap;
use std::fmt::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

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
}

/// A read file, valid while its length and modification time stay the same.
struct Read {
    len: u64,
    modified: SystemTime,
    sha256: String,
    tree: Arc<PartTree>,
}

/// The SHA-256 of these bytes in lowercase hex.
#[must_use]
pub fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().fold(String::new(), |mut hex, byte| {
        let _ = write!(hex, "{byte:02x}");
        hex
    })
}

fn read(file: &PathBuf) -> Result<(String, Arc<PartTree>), Error> {
    static FILES: OnceLock<Mutex<HashMap<PathBuf, Read>>> = OnceLock::new();
    let io = |source| Error::Io {
        file: file.display().to_string(),
        source,
    };
    let meta = std::fs::metadata(file).map_err(io)?;
    let modified = meta.modified().map_err(io)?;
    let files = FILES.get_or_init(Mutex::default);
    if let Some(known) = files.lock().expect("asset files").get(file)
        && (known.len, known.modified) == (meta.len(), modified)
    {
        return Ok((known.sha256.clone(), known.tree.clone()));
    }
    let bytes = std::fs::read(file).map_err(io)?;
    let sha256 = sha256(&bytes);
    let tree = Arc::new(crate::load(file)?.0);
    files.lock().expect("asset files").insert(
        file.clone(),
        Read {
            len: meta.len(),
            modified,
            sha256: sha256.clone(),
            tree: tree.clone(),
        },
    );
    Ok((sha256, tree))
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

/// The object as the asset file holds it, after checking the file against the index.
fn fetch(wanted: &Wanted, skeleton: Option<&Skeleton>) -> Result<Mesh, Error> {
    let (index, entries) = super::read(None)?;
    let known: Vec<String> = entries
        .resources
        .iter()
        .filter_map(|e| Some(format!("{}@{}", e.id.as_ref()?, e.version?)))
        .collect();
    let name = format!("{}@{}", wanted.asset_id, wanted.version);
    let entry = entries
        .resources
        .iter()
        .find(|e| e.id.as_deref() == Some(&wanted.asset_id) && e.version == Some(wanted.version))
        .ok_or_else(|| {
            Error::unknown(
                "unknown_name",
                &name,
                &known,
                format!("{} has no asset {name}", index.display()),
            )
        })?;
    let expected = entry
        .sha256
        .as_deref()
        .ok_or_else(|| input(format!("asset {name} in {} has no sha256", index.display())))?;
    let file = index
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(&entry.path);
    let (actual, tree) = read(&file)?;
    if actual != expected.to_ascii_lowercase() {
        return Err(input(format!(
            "asset {name}: {} has SHA-256 {actual}, the index says {expected}. Restore the file or register a new version",
            file.display()
        )));
    }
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

fn differs(a: &Mesh, b: &Mesh) -> Option<String> {
    let checks = [
        ("point count", a.positions.len() == b.positions.len()),
        ("triangles", a.indices == b.indices),
        ("polygon sizes", a.polygon_sizes == b.polygon_sizes),
        ("point IDs", a.point_keys() == b.point_keys()),
        ("face IDs", a.face_keys() == b.face_keys()),
        ("positions", a.positions == b.positions),
    ];
    checks
        .iter()
        .find(|(_, same)| !same)
        .map(|(what, _)| (*what).to_owned())
}

pub fn run_asset(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let key = parse(args.str("path")?)?;
    let params = json!({
        "asset_id": args.str("asset_id")?, "version": args.json::<u32>("version")?,
        "source_path": args.str_opt("source_path")?,
    });
    let wanted: Wanted = crate::typed("asset", &params)?;
    let mesh = fetch(&wanted, tree.skeleton.as_ref())?;
    let mut step = Step::new(SPEC.name, params);
    let value = if args.json::<bool>("replace")? {
        let old = crate::part(tree, key.as_str())?;
        let made = rewind(tree, &key, 1, &mut Replayed::default())?;
        if let Some(what) = differs(&made, &mesh) {
            return Err(input(format!(
                "{key}: the asset's {what} differ from what {} made. Install it on another path to compare",
                old.recipe[0].name(0)
            )));
        }
        step.order = old.recipe[0].order;
        let mut value = tree.clone();
        let part = value.parts.get_mut(&key).expect("part");
        part.recipe = std::iter::once(Arc::new(step))
            .chain(old.recipe[1..].iter().cloned())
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
