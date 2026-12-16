use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

use serde_json::{Value, json};
use tempfile::NamedTempFile;

const RETAIN: u64 = 20;

fn replace(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut temp = NamedTempFile::new_in(path.parent().expect("board directory"))?;
    temp.write_all(bytes)?;
    temp.persist(path)?;
    Ok(())
}

fn read(path: &Path) -> io::Result<Value> {
    match fs::read(path) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(json!({})),
        Err(error) => Err(error),
    }
}

fn update(session: &Path, entry: &Value, model: &Path) -> io::Result<()> {
    let path = session.join("status.json");
    let mut status = read(&path)?;
    status["id"] = json!(session.file_name().and_then(|s| s.to_str()));
    status["started"] = status
        .get("started")
        .or_else(|| status.get("updated"))
        .unwrap_or_else(|| &entry["updated"])
        .clone();
    if status["status"].is_null() {
        status["status"] = json!("running");
    }
    status["model"] = json!(model);
    status["track"] = entry["track"].clone();
    if status["reported_at"].as_f64() < entry["updated"].as_f64() {
        status["updated"] = entry["updated"].clone();
        status["step"] = entry["step"].clone();
    }
    let mut history = File::options()
        .append(true)
        .create(true)
        .open(session.join("history.jsonl"))?;
    history.write_all(format!("{entry}\n").as_bytes())?;
    replace(&path, &serde_json::to_vec(&status)?)
}

pub(super) fn publish(dir: &Path, event: &str, keep: bool, now: f64, bytes: &[u8]) -> io::Result<()> {
    let hash = crate::core::diff::digest([bytes]);
    fs::create_dir_all(dir)?;
    let dir = dir.canonicalize()?;
    let session = dir.parent().and_then(Path::parent).expect("session/revisions/model");
    let lock = File::options()
        .create(true)
        .read(true)
        .append(true)
        .open(session.join(".lock"))?;
    lock.lock()?;
    let pointer = dir.join("latest");
    let latest = read(&pointer)?;
    let previous = latest["revision"].as_u64().unwrap_or_default();
    if latest["hash"] == hash {
        if keep {
            replace(&dir.join(format!("{previous:04}.keep")), &[])?;
        }
        return Ok(());
    }
    let revision = previous + 1;
    let file = dir.join(format!("{revision:04}.glb"));
    let track = dir.file_name().and_then(|s| s.to_str()).expect("model name");
    let mut entry = json!({"updated": now, "step": event, "track": track, "revision": revision, "hash": hash});
    if let Some(changes) = super::changes::describe(&dir.join(format!("{previous:04}.glb")), bytes) {
        entry["changes"] = changes;
    }
    replace(&file, bytes)?;
    if keep {
        replace(&file.with_extension("keep"), &[])?;
    }
    replace(&pointer, &serde_json::to_vec(&entry)?)?;
    update(session, &entry, &file)?;
    if revision > RETAIN {
        let expired = dir.join(format!("{:04}.glb", revision - RETAIN));
        if expired.exists() && !expired.with_extension("keep").exists() {
            fs::remove_file(expired)?;
        }
    }
    Ok(())
}
