//! One background thread per process turns what front ends report into files.
use std::collections::{HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::UNIX_EPOCH;

use kata_model::PartTree;
use serde_json::{Value, json};

use crate::place::Place;
use crate::queue::{Message, Queue};
use crate::shot::{self, Shot};
use crate::{Note, Outcome, clear, hash, store, tidy};

/// Recent characters whose version is known, so an op's input costs nothing to name.
const KNOWN: usize = 3;
/// A file's time may lag behind the events in it by this many milliseconds.
const LAG: u64 = 1000;

/// What came of a call, ranked by whether it made something rather than loaded it, then by time. Without a version the
/// model went unseen.
type Made = ((bool, u64), Option<String>);

struct Worker {
    place: Place,
    log: Option<File>,
    writer: PathBuf,
    newest: Option<Made>,
    known: VecDeque<(PartTree, String)>,
    warned: bool,
}

/// The newer of two results.
fn newer(newest: &mut Option<Made>, made: Made) {
    if newest.as_ref().is_none_or(|(best, _)| made.0 >= *best) {
        *newest = Some(made);
    }
}

impl Worker {
    /// Recording goes on after a failure: another process may have moved a file, or the disk may have room later.
    fn ok<T>(&mut self, result: io::Result<T>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                if !self.warned {
                    eprintln!("Kata could not record everything for the viewer: {error}");
                    self.warned = true;
                }
                None
            }
        }
    }

    fn open(&mut self, time: u64) -> io::Result<File> {
        let directory = self.place.session.join("events");
        fs::create_dir_all(&directory)?;
        let writer = hash(format!("{}:{time}:{:p}", std::process::id(), &raw const *self).as_bytes());
        self.writer = directory.join(format!("{}.jsonl", &writer[..16]));
        let mut log = File::options().append(true).create_new(true).open(&self.writer)?;
        let started = json!({
            "producer": concat!("kata/", env!("CARGO_PKG_VERSION")),
            "agent": self.place.agent,
            "label": self.place.label,
        });
        line(&mut log, "started", time, &started)?;
        Ok(log)
    }

    fn event(&mut self, kind: &str, time: u64, data: &Value) {
        let log = self.log.take().map_or_else(|| self.open(time), Ok);
        // After a torn line nothing may follow in that file, so the next event starts another one.
        let written = log.and_then(|mut log| line(&mut log, kind, time, data).map(|()| log));
        self.log = self.ok(written);
    }

    fn version(&mut self, tree: &PartTree) -> io::Result<(String, Option<Shot>)> {
        if let Some((_, version)) = self.known.iter().find(|(known, _)| shot::alike(known, tree)) {
            return Ok((version.clone(), None));
        }
        let shot = shot::take(tree).map_err(io::Error::other)?;
        if self.known.len() == KNOWN {
            self.known.pop_front();
        }
        self.known.push_back((tree.clone(), shot.version.clone()));
        Ok((shot.version.clone(), Some(shot)))
    }

    /// The version, with its model on disk.
    fn keep(&mut self, tree: &PartTree) -> io::Result<String> {
        let (version, shot) = self.version(tree)?;
        if store::touched(&store::manifest(&self.place.session, &version)) {
            return Ok(version);
        }
        let shot = shot.map_or_else(|| shot::take(tree).map_err(io::Error::other), Ok)?;
        let written = store::model(&self.place.session, &shot)?;
        self.spend(written);
        Ok(version)
    }

    fn spend(&mut self, bytes: u64) {
        let root = &self.place.root;
        let due = clear::spend(root, bytes).and_then(|due| if due { clear::begin(root) } else { Ok(()) });
        self.ok(due);
    }

    fn model(&mut self, tree: &PartTree) -> Option<String> {
        let kept = self.keep(tree);
        self.ok(kept)
    }

    fn ended(&mut self, call: u64, time: u64, leads: bool, unseen: bool, outcome: Outcome) {
        let mut data = json!({"call": call});
        if let Some(tree) = &outcome.output {
            match self.model(tree) {
                Some(version) => {
                    if outcome.saved {
                        data["model"] = json!(version);
                    }
                    data["output"] = json!(version);
                }
                None => data["unseen"] = json!(true),
            }
        }
        if unseen {
            data["unseen"] = json!(true);
        }
        if let Some(png) = outcome.image.and_then(|picture| picture.0()) {
            let kept = store::picture(&self.place.session, &png);
            if let Some(name) = self.ok(kept).flatten() {
                self.spend(png.len() as u64);
                data["image"] = json!(name);
            }
        }
        for (key, list) in [("changed", outcome.changed), ("warnings", outcome.warnings)] {
            if !list.is_empty() {
                data[key] = tidy::value(json!(list));
            }
        }
        if outcome.dry {
            data["dry"] = json!(true);
        } else if data["unseen"] == true || data["output"].is_string() {
            let version = data["output"].as_str().map(ToOwned::to_owned);
            newer(&mut self.newest, ((leads, time), version));
        }
        if let Some(error) = outcome.error {
            data["error"] = json!(tidy::text(&error));
        }
        self.event("op.ended", time, &data);
    }

    /// The model on screen when the note was written, from any process of the session. A trial never takes the screen,
    /// and a loaded file only until something is made.
    fn latest(&self) -> Option<String> {
        let others = store::inside(&self.place.session.join("events")).filter(|path| *path != self.writer);
        let mut others: Vec<_> = others
            .filter_map(|path| {
                let changed = fs::metadata(&path).ok()?.modified().ok()?;
                Some((changed.duration_since(UNIX_EPOCH).ok()?.as_millis(), path))
            })
            .collect();
        others.sort_unstable();
        let mut newest = self.newest.clone();
        for (changed, writer) in others.into_iter().rev() {
            if matches!(newest, Some(((true, time), _)) if changed + u128::from(LAG) < u128::from(time)) {
                break;
            }
            let mut loads = HashSet::new();
            for store::Event { kind, time, data } in store::events(&writer) {
                if kind == "op.started" && data.op.is_some_and(|op| op == "load") {
                    loads.insert(data.call);
                } else if !data.dry && (data.unseen || data.output.is_some()) {
                    newer(&mut newest, ((!loads.contains(&data.call), time), data.output));
                }
            }
        }
        newest?.1
    }

    fn note(&mut self, time: u64, note: Note) {
        let mut data = json!({"text": note.text});
        if let Some(model) = self.latest() {
            data["model"] = json!(model);
        }
        if let Some(detail) = note.detail {
            data["detail"] = json!(detail);
        }
        let mut images = Vec::new();
        for (bytes, extension) in &note.images {
            let kept = store::image(&self.place.session, bytes, extension);
            images.extend(self.ok(kept));
        }
        if !images.is_empty() {
            data["images"] = json!(images);
        }
        if let Some(state) = note.state {
            data["state"] = json!(state);
        }
        self.event("note", time, &data);
    }

    fn take(&mut self, message: Message) {
        match message {
            Message::Began {
                call,
                time,
                op,
                inputs,
                args,
            } => {
                let inputs: Vec<_> = inputs.iter().filter_map(|tree| self.model(tree)).collect();
                let mut data = json!({"call": call, "op": op});
                if !inputs.is_empty() {
                    data["inputs"] = json!(inputs);
                }
                if !args.is_empty() {
                    data["args"] = tidy::value(Value::Object(args));
                }
                self.event("op.started", time, &data);
            }
            Message::Ended {
                call,
                time,
                leads,
                unseen,
                outcome,
            } => self.ended(call, time, leads, unseen, *outcome),
            Message::Note(time, note) => self.note(time, note),
            Message::Flush(done) => {
                let _ = done.send(());
            }
        }
    }
}

fn line(log: &mut File, kind: &str, time: u64, data: &Value) -> io::Result<()> {
    let mut line = serde_json::to_vec(&json!({"type": kind, "time": time, "data": data}))?;
    line.push(b'\n');
    log.write_all(&line)
}

pub fn run(place: Place, inbox: &Queue) {
    let mut worker = Worker {
        place,
        log: None,
        writer: PathBuf::new(),
        newest: None,
        known: VecDeque::new(),
        warned: false,
    };
    loop {
        worker.take(inbox.pop());
    }
}
