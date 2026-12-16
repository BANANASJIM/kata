//! One background thread per process turns what front ends report into files.
use std::collections::{BTreeSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, Write};

use kata_model::PartTree;
use serde_json::{Value, json};

use crate::place::Place;
use crate::queue::{Message, Queue};
use crate::shot::{self, Shot};
use crate::{Note, Outcome, hash, store, tidy};

/// Recent characters whose version is known, so an op's input costs nothing to name.
const KNOWN: usize = 3;
/// How much a process writes between checks of the cap.
const PRUNE_EVERY: u64 = 512 << 20;

struct Worker {
    place: Place,
    log: Option<File>,
    known: VecDeque<(PartTree, String)>,
    written: u64,
    warned: bool,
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

    fn open(&self, time: u64) -> io::Result<File> {
        let directory = self.place.session.join("events");
        fs::create_dir_all(&directory)?;
        let writer = hash(format!("{}:{time}:{:p}", std::process::id(), &raw const *self).as_bytes());
        let path = directory.join(format!("{}.jsonl", &writer[..16]));
        let mut log = File::options().append(true).create_new(true).open(path)?;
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
        let before = self.written / PRUNE_EVERY;
        let first = self.written == 0;
        self.written += store::model(&self.place.session, &shot)?.max(1);
        if first || self.written / PRUNE_EVERY > before {
            let pruned = store::prune(&self.place.root);
            self.ok(pruned);
        }
        Ok(version)
    }

    fn model(&mut self, tree: &PartTree) -> Option<String> {
        let kept = self.keep(tree);
        self.ok(kept)
    }

    fn ended(&mut self, call: u64, time: u64, unseen: bool, outcome: Outcome) {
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
        }
        if let Some(error) = outcome.error {
            data["error"] = json!(tidy::text(&error));
        }
        self.event("op.ended", time, &data);
    }

    /// The model on screen when the note was written, from any process of the session. A trial never takes the screen,
    /// and a loaded file only until something is made.
    fn latest(&self) -> Option<String> {
        let mut loads = BTreeSet::new();
        let mut newest = None;
        for (writer, event) in store::events(&self.place.session) {
            let data = &event["data"];
            let call = (writer, data["call"].as_u64());
            if event["type"] == "op.started" && data["op"] == "load" {
                loads.insert(call);
            } else if data["dry"] != true && (data["unseen"] == true || data["output"].is_string()) {
                let rank = (!loads.contains(&call), event["time"].as_u64());
                if newest.as_ref().is_none_or(|(best, _)| rank >= *best) {
                    newest = Some((rank, data["output"].as_str().map(ToOwned::to_owned)));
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
                unseen,
                outcome,
                ..
            } => self.ended(call, time, unseen, *outcome),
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
        known: VecDeque::new(),
        written: 0,
        warned: false,
    };
    loop {
        worker.take(inbox.pop());
    }
}
