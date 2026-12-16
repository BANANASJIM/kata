//! Files of one session, and the cap on what all sessions keep.
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde_json::Value;
use tempfile::NamedTempFile;

use crate::shot::Shot;

const CAP: u64 = 10 << 30;
/// Below this much free disk, models are skipped and only events are kept.
const ROOM: u64 = 5 << 30;
/// A file younger than this may belong to a manifest or an event another process is about to write.
const FRESH: Duration = Duration::from_secs(30);

/// Marks a file as used again, if it is still there.
pub fn touched(path: &Path) -> bool {
    let file = File::options().append(true).open(path);
    file.and_then(|file| file.set_modified(SystemTime::now())).is_ok()
}

fn room(session: &Path) -> io::Result<bool> {
    fs::create_dir_all(session)?;
    Ok(fs4::available_space(session)? >= ROOM)
}

/// Writes a content-named file whole, unless it is already there.
fn put(path: &Path, bytes: &[u8]) -> io::Result<u64> {
    let size = bytes.len() as u64;
    if fs::metadata(path).is_ok_and(|found| found.len() == size) && touched(path) {
        return Ok(0);
    }
    let directory = path.parent().unwrap_or(path);
    fs::create_dir_all(directory)?;
    let mut file = NamedTempFile::new_in(directory)?;
    file.write_all(bytes)?;
    file.persist(path)?;
    Ok(size)
}

pub fn manifest(session: &Path, version: &str) -> PathBuf {
    session.join("models").join(format!("{version}.gltf"))
}

/// Data first, so a manifest never names a missing file. Returns the bytes written.
pub fn model(session: &Path, shot: &Shot) -> io::Result<u64> {
    if !room(session)? {
        return Ok(0);
    }
    let mut written = 0;
    for (name, bytes) in &shot.blobs {
        written += put(&session.join("data").join(format!("{name}.bin")), bytes)?;
    }
    Ok(written + put(&manifest(session, &shot.version), &shot.manifest)?)
}

pub fn image(session: &Path, bytes: &[u8], extension: &str) -> io::Result<String> {
    let name = format!("{}.{extension}", crate::hash(bytes));
    put(&session.join("images").join(&name), bytes)?;
    Ok(name)
}

/// A picture a call made, which gives way when the disk is nearly full.
pub fn picture(session: &Path, png: &[u8]) -> io::Result<Option<String>> {
    if !room(session)? {
        return Ok(None);
    }
    image(session, png, "png").map(Some)
}

/// Every whole event of a session as (writer file, event).
pub fn events(session: &Path) -> Vec<(PathBuf, Value)> {
    let mut found = Vec::new();
    for path in inside(&session.join("events")) {
        let Ok(text) = fs::read(&path) else { continue };
        let whole = text.iter().rposition(|byte| *byte == b'\n').map_or(0, |end| end + 1);
        found.extend(
            text[..whole]
                .split(|byte| *byte == b'\n')
                .filter_map(|line| Some((path.clone(), serde_json::from_slice(line).ok()?))),
        );
    }
    found
}

/// What a timeline needs: the versions and images of notes, saved versions, and each writer's last result.
fn kept(session: &Path) -> BTreeSet<String> {
    let mut kept = BTreeSet::new();
    let mut last = BTreeMap::new();
    for (writer, event) in events(session) {
        let data = &event["data"];
        if let Some(version) = data["model"].as_str() {
            kept.insert(version.to_owned());
        }
        let images = data["images"].as_array().into_iter().flatten();
        kept.extend(images.filter_map(|name| Some(name.as_str()?.to_owned())));
        if let Some(version) = data["output"].as_str() {
            last.insert(writer, version.to_owned());
        }
    }
    kept.extend(last.into_values());
    kept
}

struct Held {
    path: PathBuf,
    modified: SystemTime,
    size: u64,
}

/// What a directory holds, which is nothing once another process has removed it.
fn inside(directory: &Path) -> Vec<PathBuf> {
    let entries = fs::read_dir(directory).into_iter().flatten();
    entries.filter_map(|entry| Some(entry.ok()?.path())).collect()
}

fn held(directory: &Path) -> Vec<Held> {
    let files = inside(directory).into_iter().filter_map(|path| {
        let found = fs::metadata(&path).ok()?;
        Some(Held {
            modified: found.modified().ok()?,
            size: found.len(),
            path,
        })
    });
    files.collect()
}

impl Held {
    fn is(&self, extension: &str) -> bool {
        self.path.extension().is_some_and(|found| found == extension)
    }

    fn old(&self) -> bool {
        self.modified.elapsed().is_ok_and(|age| age > FRESH)
    }

    /// Removes the file, or finds that another process has. Returns the bytes freed.
    fn drop(&self) -> io::Result<u64> {
        match fs::remove_file(&self.path) {
            Ok(()) => Ok(self.size),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(self.size),
            Err(error) => Err(error),
        }
    }
}

fn named(manifest: &Path) -> io::Result<Vec<String>> {
    let text = match fs::read(manifest) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        text => text?,
    };
    let root: Value = serde_json::from_slice(&text)?;
    let buffers = root["buffers"].as_array().into_iter().flatten();
    Ok(buffers
        .filter_map(|buffer| Some(buffer["uri"].as_str()?.rsplit('/').next()?.to_owned()))
        .collect())
}

/// Drops data no manifest names any more. Returns the bytes freed.
fn sweep(session: &Path) -> io::Result<u64> {
    let mut used = BTreeSet::new();
    let mut spare = Vec::new();
    for file in held(&session.join("models")) {
        if file.is("gltf") {
            // What an unreadable manifest needs is unknown, so its session keeps everything.
            let Ok(names) = named(&file.path) else { return Ok(0) };
            used.extend(names);
        } else {
            spare.push(file);
        }
    }
    spare.extend(held(&session.join("data")));
    let mut freed = 0;
    for file in spare {
        let name = file.path.file_name().unwrap_or_default().to_string_lossy();
        if !used.contains(name.as_ref()) && file.old() {
            freed += file.drop()?;
        }
    }
    Ok(freed)
}

/// While all sessions hold more than the cap, drops the oldest models and pictures nobody pointed at.
pub fn prune(root: &Path) -> io::Result<()> {
    prune_to(root, CAP)
}

fn prune_to(root: &Path, cap: u64) -> io::Result<()> {
    let mut total = 0;
    let mut spare = Vec::new();
    for session in inside(root) {
        let data = held(&session.join("data"));
        let mut files = held(&session.join("models"));
        files.extend(held(&session.join("images")));
        total += data.iter().chain(&files).map(|file| file.size).sum::<u64>();
        spare.extend(files.into_iter().filter(Held::old).map(|file| (session.clone(), file)));
    }
    if total <= cap {
        return Ok(());
    }
    let mut known = BTreeMap::new();
    spare.retain(|(session, file)| {
        let kept = known.entry(session.clone()).or_insert_with(|| kept(session));
        let name = if file.is("gltf") {
            file.path.file_stem()
        } else {
            file.path.file_name()
        };
        name.is_some_and(|name| !kept.contains(name.to_string_lossy().as_ref()))
    });
    spare.sort_by_key(|(_, file)| file.modified);
    // Versions share data, so what a batch frees is known only after its sweep.
    for batch in spare.chunks(16) {
        if total <= cap {
            break;
        }
        for (_, file) in batch {
            total = total.saturating_sub(file.drop()?);
        }
        let sessions: BTreeSet<&PathBuf> = batch.iter().map(|(session, _)| session).collect();
        for session in sessions {
            total = total.saturating_sub(sweep(session)?);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::path::Path;
    use std::time::{Duration, SystemTime};

    use serde_json::{Value, json};

    use super::{events, inside, manifest, model, prune_to};
    use crate::shot::{Shot, alike, take};
    use kata_model::{Mesh, PartTree};

    fn tree(lift: f32) -> PartTree {
        let still = Mesh {
            positions: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].into(),
            indices: [[0, 1, 2]].into(),
            ..Mesh::default()
        };
        let moved = Mesh {
            positions: [[0., lift, 0.], [1., lift, 0.], [0., 1. + lift, 0.]].into(),
            ..still.clone()
        };
        let mut tree = PartTree::default();
        for (path, mesh) in [("body.skin", still), ("hair.front", moved)] {
            tree.parts.insert(path.parse().expect("a path"), mesh);
        }
        tree
    }

    fn shot(lift: f32) -> Shot {
        take(&tree(lift)).expect("a drawable model")
    }

    fn data(session: &Path) -> usize {
        fs::read_dir(session.join("data")).map_or(0, Iterator::count)
    }

    fn age(session: &Path) {
        let old = SystemTime::now() - Duration::from_hours(1);
        for directory in ["data", "models"] {
            for file in fs::read_dir(session.join(directory)).expect("there") {
                let file = File::options().append(true).open(file.expect("a file").path());
                file.and_then(|file| file.set_modified(old)).expect("aged");
            }
        }
    }

    #[test]
    fn a_model_its_writer_has_yet_to_name_survives() {
        let root = tempfile::tempdir().expect("a directory");
        let session = root.path().join("s");
        let shot = shot(0.1);
        model(&session, &shot).expect("written");
        prune_to(root.path(), 0).expect("pruned");
        assert!(manifest(&session, &shot.version).exists());
    }

    #[test]
    fn several_processes_prune_around_what_others_left() {
        let root = tempfile::tempdir().expect("a directory");
        fs::write(root.path().join("stray"), "").expect("written");
        fs::create_dir(root.path().join("empty")).expect("made");
        let session = root.path().join("s");
        for lift in 0..40u8 {
            model(&session, &shot(f32::from(lift))).expect("written");
        }
        fs::write(session.join("models/.tmpcut"), "{").expect("written");
        age(&session);
        std::thread::scope(|scope| {
            let runs: Vec<_> = (0..4).map(|_| scope.spawn(|| prune_to(root.path(), 0))).collect();
            for run in runs {
                run.join().expect("no panic").expect("pruned");
            }
        });
        assert_eq!((inside(&session.join("models")).len(), data(&session)), (0, 0));
    }

    #[test]
    fn versions_share_the_parts_that_stayed() {
        let root = tempfile::tempdir().expect("a directory");
        let (first, second) = (shot(0.5), shot(0.7));
        assert_ne!(first.version, second.version);
        assert_eq!(first.version, shot(0.5).version);
        assert!(model(root.path(), &first).expect("written") > 0);
        model(root.path(), &second).expect("written");
        assert_eq!(data(root.path()), 3);
        let read: Value = serde_json::from_slice(&fs::read(manifest(root.path(), &second.version)).expect("there"))
            .expect("a manifest");
        assert_eq!(
            read["nodes"][1]["extras"],
            json!({"kata": {"path": "hair.front", "layer": null}})
        );
        for buffer in read["buffers"].as_array().expect("buffers") {
            let file = root.path().join("models").join(buffer["uri"].as_str().expect("a uri"));
            assert_eq!(fs::metadata(file).expect("there").len(), buffer["byteLength"]);
        }
    }

    #[test]
    fn the_same_columns_are_alike_without_a_shot() {
        let first = tree(0.5);
        assert!(alike(&first, &first.clone()));
        assert!(!alike(&first, &tree(0.5)));
    }

    #[test]
    fn pruning_keeps_what_notes_and_last_results_show() {
        let root = tempfile::tempdir().expect("a directory");
        let session = root.path().join("s");
        let shots = [shot(0.1), shot(0.2), shot(0.3)];
        for shot in &shots {
            model(&session, shot).expect("written");
        }
        age(&session);
        fs::create_dir(session.join("events")).expect("made");
        let lines = [
            json!({"type": "note", "time": 1, "data": {"text": "first", "model": shots[0].version}}),
            json!({"type": "op.ended", "time": 2, "data": {"call": 0, "output": shots[1].version}}),
            json!({"type": "op.ended", "time": 3, "data": {"call": 1, "output": shots[2].version}}),
        ];
        let text = lines.map(|line| format!("{line}\n")).concat() + "{\"type\": \"no";
        fs::write(session.join("events/w.jsonl"), text).expect("written");
        assert_eq!(events(&session).len(), 3);
        prune_to(root.path(), 0).expect("pruned");
        let left = shots.each_ref().map(|shot| manifest(&session, &shot.version).exists());
        assert_eq!(left, [true, false, true]);
        assert_eq!(data(&session), 3);
    }
}
