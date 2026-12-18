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
     The file's SHA-256 must equal the entry's, and the file must hold all its data (one GLB with embedded buffers \
     and images). The step records asset_id, version, source_path and the file's sha256; replay reads the file \
     again and refuses other content. A process parses each content once and reuses it by digest. Revising the \
     version or asset_id takes the new entry's sha256; the receipt shows both under was and now. Point and face \
     IDs are the file's (row numbers where it has none). Weights map to this character's joints by name. The part \
     comes without the file's material and images; the receipt's losses name them. With \
     replace=True the asset becomes the first step of the existing part at path, under its later steps, when \
     every column equals what that first step made; reads of the old first step follow it.",
    &[
        CHARACTER,
        PATH,
        param("asset_id", "asset id in the index").of(Ty::Str),
        param("version", "asset version in the index")
            .of(Ty::Int)
            .unit("version number"),
        param(
            "source_path",
            "part path inside the asset file; None when the file holds one part",
        )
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

pub const REPLAY: Replay = Replay {
    revised: Some(upgrade),
    ..Replay::new(SPEC.name, run).start()
};

/// Revising an asset step's id or version is an upgrade: the step takes the content the index gives for it.
/// The revision's receipt shows both versions and digests under was and now.
fn upgrade(prior: &Step, step: &mut Step, _: Option<&kata_model::Freeze>) -> Result<(), Error> {
    let moved = ["asset_id", "version"]
        .iter()
        .any(|key| prior.params[*key] != step.params[*key]);
    if moved && prior.params["sha256"] == step.params["sha256"] {
        let wanted: Wanted = crate::typed("asset step", &step.params)?;
        step.params["sha256"] = json!(locate(&wanted.asset_id, wanted.version)?.1);
    }
    Ok(())
}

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

type Files = HashMap<PathBuf, (String, Arc<Content>)>;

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

/// An asset file as parsed: its parts, and what the importer could not keep.
pub struct Content {
    tree: PartTree,
    losses: Vec<String>,
}

/// The files a glTF names beside itself: buffers and images given by a URI that is not inline data.
fn sidecars(bytes: &[u8]) -> Vec<String> {
    let json = if let Some(header) = bytes.strip_prefix(b"glTF") {
        let length = header
            .get(8..12)
            .and_then(|word| word.try_into().ok())
            .map_or(0, |word| u32::from_le_bytes(word) as usize);
        header.get(16..16 + length).unwrap_or_default()
    } else if bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        bytes
    } else {
        return Vec::new();
    };
    let Ok(root) = serde_json::from_slice::<serde_json::Value>(json) else {
        return Vec::new();
    };
    ["buffers", "images"]
        .iter()
        .flat_map(|key| root[*key].as_array().into_iter().flatten())
        .filter_map(|item| item["uri"].as_str())
        .filter(|uri| !uri.starts_with("data:"))
        .map(str::to_owned)
        .collect()
}

/// The file's content, parsed from the same bytes that were checked to have this digest. Nothing beside the
/// file is read, so the digest covers everything the part is made from.
fn read(file: &PathBuf, expected: &str) -> Result<Arc<Content>, Error> {
    static PARSED: OnceLock<Mutex<HashMap<String, Arc<Content>>>> = OnceLock::new();
    let mismatch = |actual: &str| {
        input(format!(
            "{} has SHA-256 {actual}, not {expected}. Restore the file or register a new version",
            file.display()
        ))
    };
    if let Some((digest, content)) =
        CHECKED.with(|checked| checked.borrow().as_ref().and_then(|files| files.get(file).cloned()))
    {
        return if digest == expected {
            Ok(content)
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
    let content = if let Some(content) = known {
        content
    } else {
        let beside = sidecars(&bytes);
        if !beside.is_empty() {
            return Err(input(format!(
                "{} needs files beside it ({}), which its digest does not cover. Store the asset as one GLB with \
                 embedded buffers and images",
                file.display(),
                beside.join(", ")
            )));
        }
        let (tree, report) = kata_lib::import::read(&bytes, None, crate::ImportOptions::default())
            .map_err(|error| input(format!("{} is not a file Kata reads: {error}", file.display())))?;
        let content = Arc::new(Content {
            tree,
            losses: report.losses,
        });
        parsed
            .lock()
            .expect("parsed assets")
            .insert(digest.clone(), content.clone());
        content
    };
    CHECKED.with(|checked| {
        if let Some(files) = checked.borrow_mut().as_mut() {
            files.insert(file.clone(), (digest.clone(), content.clone()));
        }
    });
    Ok(content)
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

/// The version of this asset the index gives this digest, if any.
fn pinned_version(asset_id: &str, digest: &str) -> Option<u32> {
    let (_, entries) = super::read(None).ok()?;
    entries
        .resources
        .iter()
        .find(|e| {
            e.id.as_deref() == Some(asset_id)
                && e.sha256.as_deref().map(str::to_ascii_lowercase).as_deref() == Some(digest)
        })
        .and_then(|e| e.version)
}

/// The object as the asset holds it, after checking the file has the pinned content.
/// Also what the part had in the file that it does not bring: its material and the images that material uses.
/// The part an `asset` step's parameters name, read and checked again.
pub fn fetched(params: &serde_json::Value, skeleton: Option<&Skeleton>) -> Result<Mesh, Error> {
    let wanted: Wanted = crate::typed("asset", params)?;
    fetch(&wanted, skeleton).map(|(mesh, _)| mesh)
}

fn fetch(wanted: &Wanted, skeleton: Option<&Skeleton>) -> Result<(Mesh, Vec<String>), Error> {
    let name = format!("{}@{}", wanted.asset_id, wanted.version);
    let (file, listed) = locate(&wanted.asset_id, wanted.version)?;
    if listed != wanted.sha256 {
        if let Some(other) = pinned_version(&wanted.asset_id, &wanted.sha256) {
            return Err(input(format!(
                "asset {}: the step names version {} but its pinned hash is for version {other}; \
                 revise the version through Kata or update sha256",
                wanted.asset_id, wanted.version
            )));
        }
        return Err(input(format!(
            "asset {name}: the index now gives SHA-256 {listed}, but this step was made on {}. \
             Register the new content as another version, or restore the entry",
            wanted.sha256
        )));
    }
    let content = read(&file, &wanted.sha256).map_err(|error| input(format!("asset {name}: {error}")))?;
    let tree = &content.tree;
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
    let mut losses: Vec<_> = content
        .losses
        .iter()
        .map(|loss| format!("asset {name}: {loss}"))
        .collect();
    if let Some(material) = mesh.material.take() {
        let images: Vec<_> = tree
            .materials
            .get(&material)
            .into_iter()
            .flat_map(kata_model::Material::textures)
            .map(|texture| texture.image.as_str())
            .collect();
        let used = if images.is_empty() {
            String::new()
        } else {
            format!(" and its images {}", images.join(", "))
        };
        losses.push(format!(
            "asset {name}: material {material}{used} not installed; set the part's material with with_material"
        ));
    }
    remap(&mut mesh, tree.skeleton.as_ref(), skeleton).map_err(|e| input(format!("asset {name}: {e}")))?;
    Ok((mesh, losses))
}

fn run(tree: &PartTree, _: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let wanted: Wanted = crate::typed("asset step", &step.params)?;
    Ok(fetch(&wanted, tree.skeleton.as_ref())?.0.into())
}

/// Reads of one step of `path` and binding records that name it follow it to its new name.
fn rename(tree: &mut PartTree, path: &SemanticPath, old: &str, new: &str) {
    if old == new {
        return;
    }
    let label = |name: &str| format!("{path}:{name}");
    let names = |read: &serde_json::Value| read["part"] == path.as_str() && read["step"] == old;
    for mesh in tree.parts.values_mut() {
        for step in &mut mesh.recipe {
            let reads = step.params["reads"]
                .as_array()
                .is_some_and(|reads| reads.iter().any(names));
            let bound = step.bound["earlier"].get(label(old)).is_some();
            if !reads && !bound {
                continue;
            }
            let step = Arc::make_mut(step);
            if let Some(reads) = step.params.get_mut("reads").and_then(serde_json::Value::as_array_mut) {
                for read in reads.iter_mut().filter(|read| names(read)) {
                    read["step"] = json!(new);
                }
            }
            if let Some(earlier) = step.bound.get_mut("earlier").and_then(serde_json::Value::as_object_mut)
                && let Some(params) = earlier.shift_remove(&label(old))
            {
                earlier.insert(label(new), params);
            }
        }
    }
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
    let (mesh, losses) = fetch(&wanted, tree.skeleton.as_ref())?;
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
        if let Some(first) = old.recipe.first() {
            rename(&mut value, &key, &first.name(0), &step.name(0));
        }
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
    let mut receipt = Receipt::new(SPEC.name, tree, &value);
    receipt.losses.extend(losses);
    Ok(Out::edit(receipt.into_edit(value)))
}
