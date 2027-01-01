//! Keeps what all sessions hold near the cap. One process at a time clears, on a thread nothing waits for.
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read, Seek, Write};
use std::path::Path;
use std::thread;
use std::time::{Duration, SystemTime};

use serde::Deserialize;
use serde_json::Value;

use crate::store::{events, inside, made, newer};

const CAP: u64 = 10 << 30;
/// Clearing goes this far below the cap, or leaves this much to write when it cannot, so it is seldom due.
const SLACK: u64 = CAP / 10;
/// A file younger than this may belong to a manifest or an event another process is about to write.
const FRESH: Duration = Duration::from_secs(30);

/// Takes what a process wrote from what all may write before the next clearing. True when that is due, which it also
/// is before the first.
pub fn spend(root: &Path, bytes: u64) -> io::Result<bool> {
    let mut file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(root.join("budget"))?;
    // What goes uncounted while another process holds the lock is found when all is measured again.
    if file.try_lock().is_err() {
        return Ok(false);
    }
    let left = count(&mut file, bytes);
    file.unlock()?;
    Ok(left? == 0)
}

// Closing a file does not unlock it while a process forked meanwhile has it open. Locks are released by hand.
fn count(file: &mut File, bytes: u64) -> io::Result<u64> {
    let mut text = String::new();
    file.read_to_string(&mut text)?;
    let left = text.trim().parse::<u64>().unwrap_or(0).min(CAP).saturating_sub(bytes);
    budget(file, left)?;
    Ok(left)
}

fn budget(file: &mut File, left: u64) -> io::Result<()> {
    file.set_len(0)?;
    file.rewind()?;
    write!(file, "{left}")
}

/// Starts clearing unless some process already does. One that ends midway leaves the rest to the next.
pub fn begin(root: &Path) -> io::Result<()> {
    let lock = File::create(root.join("clearing"))?;
    if lock.try_lock().is_err() {
        return Ok(());
    }
    let root = root.to_owned();
    thread::Builder::new().name("kata-clear".into()).spawn(move || {
        let left = clear(&root, CAP, SLACK).map_or_else(
            |error| {
                eprintln!("Kata could not clear old records: {error}");
                SLACK
            },
            |held| CAP.saturating_sub(held).max(SLACK),
        );
        let file = File::options().write(true).open(root.join("budget"));
        let _ = file.and_then(|mut file| {
            file.lock()?;
            let written = budget(&mut file, left);
            file.unlock()?;
            written
        });
        let _ = lock.unlock();
    })?;
    Ok(())
}

/// Above the cap, trims sessions until `slack` is free again, the one idle longest first. Returns what is left.
fn clear(root: &Path, cap: u64, slack: u64) -> io::Result<u64> {
    let mut held = 0;
    let mut sessions = Vec::new();
    for session in inside(root).filter(|path| path.is_dir()) {
        for directory in ["data", "models", "images"] {
            let sizes = inside(&session.join(directory)).filter_map(|path| Some(fs::metadata(path).ok()?.len()));
            held += sizes.sum::<u64>();
        }
        let active = inside(&session.join("events")).filter_map(|path| fs::metadata(path).ok()?.modified().ok());
        sessions.push((active.max(), session));
    }
    if held <= cap {
        return Ok(held);
    }
    sessions.sort();
    for (_, session) in sessions {
        let over = held.saturating_sub(cap - slack);
        if over == 0 {
            break;
        }
        held = held.saturating_sub(trim(&session, over)?);
    }
    Ok(held)
}

/// What a timeline needs: the versions and images of notes, saved versions, and the newest model each writer showed,
/// which a later note can still name.
fn kept(session: &Path) -> HashSet<String> {
    let mut kept = HashSet::new();
    for writer in inside(&session.join("events")) {
        let (mut newest, mut loads) = (None, HashSet::new());
        for event in events(&writer) {
            let images = event.data.images.as_array().into_iter().flatten();
            let names = images.chain([&event.data.model]).filter_map(Value::as_str);
            kept.extend(names.map(ToOwned::to_owned));
            if let Some(made @ (_, Some(_))) = made(&event, &mut loads) {
                newer(&mut newest, made);
            }
        }
        kept.extend(newest.and_then(|(_, version)| version));
    }
    kept
}

fn name(path: &Path) -> String {
    path.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

/// Windows can deny access while another cleaner's deletion is pending.
/// Keep the error unless we can confirm that the file actually disappeared.
#[cfg(windows)]
fn disappeared(path: &Path, error: &io::Error) -> bool {
    const ACCESS_DENIED: i32 = 5;
    const SHARING_VIOLATION: i32 = 32;
    if !matches!(error.raw_os_error(), Some(ACCESS_DENIED | SHARING_VIOLATION)) {
        return false;
    }
    for delay in [1, 2, 4, 8] {
        thread::sleep(Duration::from_millis(delay));
        if matches!(path.try_exists(), Ok(false)) {
            return true;
        }
    }
    false
}

/// The data files a manifest names, or none once another process has removed it.
fn named(manifest: &Path) -> io::Result<Vec<String>> {
    #[derive(Deserialize)]
    struct Manifest {
        #[serde(default)]
        buffers: Vec<Buffer>,
    }
    #[derive(Deserialize)]
    struct Buffer {
        uri: String,
    }
    let text = match fs::read(manifest) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        #[cfg(windows)]
        Err(error) if disappeared(manifest, &error) => return Ok(Vec::new()),
        text => text?,
    };
    let manifest: Manifest = serde_json::from_slice(&text)?;
    Ok(manifest
        .buffers
        .iter()
        .map(|buffer| name(Path::new(&buffer.uri)))
        .collect())
}

/// Removes a file unless it was just used. Returns the bytes freed.
fn remove(path: &Path) -> io::Result<Option<u64>> {
    let removed = fs::metadata(path).and_then(|found| {
        if !found.modified()?.elapsed().is_ok_and(|age| age > FRESH) {
            return Ok(None);
        }
        fs::remove_file(path)?;
        Ok(Some(found.len()))
    });
    match removed {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        #[cfg(windows)]
        Err(error) if disappeared(path, &error) => Ok(None),
        removed => removed,
    }
}

/// Frees up to `over` bytes of a session by dropping its oldest models and pictures nobody pointed at, with the data
/// only they name.
fn trim(session: &Path, over: u64) -> io::Result<u64> {
    let kept = kept(session);
    let mut spare = Vec::new();
    let mut uses = HashMap::new();
    for path in inside(&session.join("models")) {
        let Some(version) = path.file_name().and_then(|name| name.to_str()?.strip_suffix(".gltf")) else {
            spare.push((SystemTime::UNIX_EPOCH, path));
            continue;
        };
        // What an unreadable manifest needs is unknown, so its session keeps everything.
        let Ok(names) = named(&path) else { return Ok(0) };
        for name in names {
            *uses.entry(name).or_insert(0_u32) += 1;
        }
        if !kept.contains(version) {
            spare.push((modified(&path), path));
        }
    }
    let images = inside(&session.join("images")).filter(|path| !kept.contains(&name(path)));
    spare.extend(images.map(|path| (modified(&path), path)));
    spare.sort();

    let data = session.join("data");
    let mut freed = 0;
    for path in inside(&data).filter(|path| !uses.contains_key(&name(path))) {
        freed += remove(&path)?.unwrap_or(0);
    }
    for (_, path) in spare {
        if freed >= over {
            break;
        }
        let names = if path.extension().is_some_and(|extension| extension == "gltf") {
            named(&path)?
        } else {
            Vec::new()
        };
        // The manifest goes first, so none ever names missing data.
        let Some(size) = remove(&path)? else { continue };
        freed += size;
        for name in names {
            let Some(count) = uses.get_mut(&name) else { continue };
            *count -= 1;
            if *count == 0 {
                freed += remove(&data.join(&name))?.unwrap_or(0);
            }
        }
    }
    Ok(freed)
}

fn modified(path: &Path) -> SystemTime {
    let found = fs::metadata(path).and_then(|found| found.modified());
    found.unwrap_or(SystemTime::UNIX_EPOCH)
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::path::Path;
    use std::time::{Duration, SystemTime};

    use serde_json::json;

    use super::{CAP, begin, clear, inside, spend};
    use crate::store::tests::{data, shot};
    use crate::store::{events, manifest, model};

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
        clear(root.path(), 0, 0).expect("cleared");
        assert!(manifest(&session, &shot.version).exists());
    }

    #[cfg(windows)]
    #[test]
    fn a_sharing_violation_on_a_live_manifest_is_not_a_deletion() -> std::io::Result<()> {
        use std::os::windows::fs::OpenOptionsExt;

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("held.gltf");
        fs::write(&path, r#"{"buffers":[{"uri":"held.bin"}]}"#)?;
        let held = File::options().read(true).share_mode(0).open(&path)?;
        assert_eq!(super::named(&path).expect_err("still held").raw_os_error(), Some(32));
        drop(held);
        assert_eq!(super::named(&path)?, ["held.bin"]);
        Ok(())
    }

    #[test]
    fn several_at_once_clear_around_what_others_left() {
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
            let runs: Vec<_> = (0..4).map(|_| scope.spawn(|| clear(root.path(), 0, 0))).collect();
            for run in runs {
                run.join().expect("no panic").expect("cleared");
            }
        });
        clear(root.path(), 0, 0).expect("what they left each other");
        assert_eq!((inside(&session.join("models")).count(), data(&session)), (0, 0));
    }

    #[test]
    fn clearing_keeps_what_notes_and_last_results_show() {
        let root = tempfile::tempdir().expect("a directory");
        let session = root.path().join("s");
        let shots = [0.1, 0.2, 0.3, 0.4, 0.5].map(shot);
        for shot in &shots {
            model(&session, shot).expect("written");
        }
        age(&session);
        fs::create_dir(session.join("events")).expect("made");
        let lines = [
            json!({"type": "note", "time": 1, "data": {"text": "first", "model": shots[0].version}}),
            json!({"type": "op.ended", "time": 2, "data": {"call": 0, "output": shots[1].version}}),
            json!({"type": "op.ended", "time": 3, "data": {"call": 1, "output": shots[2].version}}),
            json!({"type": "op.started", "time": 4, "data": {"call": 2, "op": "load"}}),
            json!({"type": "op.ended", "time": 5, "data": {"call": 2, "output": shots[3].version}}),
            json!({"type": "op.ended", "time": "odd", "data": {"call": [], "model": shots[4].version, "images": 7}}),
        ];
        let text = lines.map(|line| format!("{line}\n")).concat() + "{\"type\": \"no";
        let writer = session.join("events/w.jsonl");
        fs::write(&writer, text).expect("written");
        assert_eq!(events(&writer).count(), 6);
        clear(root.path(), 0, 0).expect("cleared");
        let left = shots.each_ref().map(|shot| manifest(&session, &shot.version).exists());
        assert_eq!(left, [true, false, true, false, true]);
        assert_eq!(data(&session), 4);
    }

    #[test]
    fn the_session_idle_longest_gives_way_first() {
        let root = tempfile::tempdir().expect("a directory");
        let [idle, busy] = ["a", "b"].map(|name| root.path().join(name));
        for (session, hours) in [(&busy, 1), (&idle, 2)] {
            for lift in 0..10u8 {
                model(session, &shot(f32::from(lift))).expect("written");
            }
            age(session);
            fs::create_dir(session.join("events")).expect("made");
            let writer = File::create(session.join("events/w.jsonl")).expect("made");
            let last = SystemTime::now() - Duration::from_hours(hours);
            writer.set_modified(last).expect("aged");
        }
        let held = clear(root.path(), u64::MAX, 0).expect("measured");
        let left = clear(root.path(), held - 1, held / 10).expect("cleared");
        assert!(left <= held - held / 10);
        assert_eq!(inside(&busy.join("models")).count(), 10);
        assert!((1..10).contains(&inside(&idle.join("models")).count()));
        assert_eq!(clear(root.path(), u64::MAX, 0).expect("measured"), left);
    }

    #[test]
    fn one_process_clears_and_sets_what_all_may_write_next() {
        let root = tempfile::tempdir().expect("a directory");
        let root = root.path();
        assert!(spend(root, 1).expect("counted"));
        let other = File::create(root.join("clearing")).expect("made");
        other.lock().expect("locked");
        begin(root).expect("left to the other");
        assert!(spend(root, 1).expect("counted"));
        other.unlock().expect("unlocked");
        begin(root).expect("begun");
        File::open(root.join("clearing"))
            .and_then(|file| file.lock())
            .expect("done");
        assert!(!spend(root, CAP - 1).expect("counted"));
        assert!(spend(root, 1).expect("counted"));
    }

    #[test]
    fn the_budget_is_never_waited_for_nor_larger_than_the_cap() {
        let root = tempfile::tempdir().expect("a directory");
        let root = root.path();
        fs::write(root.join("budget"), u64::MAX.to_string()).expect("written");
        let other = File::open(root.join("budget")).expect("there");
        other.lock().expect("locked");
        assert!(!spend(root, CAP).expect("skipped"));
        other.unlock().expect("unlocked");
        assert!(spend(root, CAP).expect("counted"));
    }
}
