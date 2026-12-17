//! Files of one session.
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Write};
use std::iter;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::Deserialize;
use serde_json::Value;
use tempfile::NamedTempFile;

use crate::shot::Shot;

/// Below this much free disk, models are skipped and only events are kept.
const ROOM: u64 = 5 << 30;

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

/// The fields Kata reads back from an event, of whatever shape, so an odd one hides nothing but itself.
#[derive(Deserialize)]
pub struct Event {
    #[serde(rename = "type", default)]
    pub kind: Value,
    #[serde(default)]
    pub time: Value,
    pub data: Data,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Data {
    pub call: Value,
    pub op: Value,
    pub model: Value,
    pub images: Value,
    pub output: Value,
    pub unseen: Value,
    pub dry: Value,
}

/// Every whole event of one writer, read a line at a time since a record can be larger than memory.
pub fn events(writer: &Path) -> impl Iterator<Item = Event> + use<> {
    let mut file = File::open(writer).ok().map(BufReader::new);
    let mut line = Vec::new();
    iter::from_fn(move || {
        loop {
            line.clear();
            file.as_mut()?.read_until(b'\n', &mut line).ok()?;
            if line.pop()? != b'\n' {
                return None;
            }
            if let Ok(event) = serde_json::from_slice(&line) {
                return Some(event);
            }
        }
    })
}

/// What came of a call, ranked by whether it made something rather than loaded it, then by time. Without a version the
/// model went unseen.
pub type Made = ((bool, u64), Option<String>);

/// The newest of these is the model on screen. A trial never takes the screen, and a loaded file only until something is
/// made.
pub fn newer(newest: &mut Option<Made>, made: Made) {
    if newest.as_ref().is_none_or(|(best, _)| made.0 >= *best) {
        *newest = Some(made);
    }
}

/// What came of a writer's event, given the calls it has loaded a file with so far.
pub fn made(event: &Event, loads: &mut HashSet<u64>) -> Option<Made> {
    let data = &event.data;
    let call = data.call.as_u64();
    if event.kind == "op.started" && data.op == "load" {
        loads.extend(call);
    }
    let version = data.output.as_str();
    let shown = data.dry != true && (version.is_some() || data.unseen == true);
    shown.then(|| {
        let loaded = call.is_some_and(|call| loads.contains(&call));
        (
            (!loaded, event.time.as_u64().unwrap_or(0)),
            version.map(ToOwned::to_owned),
        )
    })
}

/// What a directory holds, which is nothing once another process has removed it.
pub fn inside(directory: &Path) -> impl Iterator<Item = PathBuf> + use<> {
    let entries = fs::read_dir(directory).into_iter().flatten();
    entries.filter_map(|entry| Some(entry.ok()?.path()))
}

#[cfg(test)]
pub mod tests {
    use std::fs;
    use std::path::Path;

    use serde_json::{Value, json};

    use super::{manifest, model};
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

    pub fn shot(lift: f32) -> Shot {
        take(&tree(lift)).expect("a drawable model")
    }

    pub fn data(session: &Path) -> usize {
        fs::read_dir(session.join("data")).map_or(0, Iterator::count)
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
}
