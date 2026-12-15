//! Publish completed work without requiring a running board.
mod changes;
mod files;
mod worker;

use std::path::{Path, PathBuf};
use std::{env, io};

use kata_model::{OpSpec, PartTree, Ty};

use crate::spec::{CHARACTER, op, param};
use crate::{Args, Error, Out};

pub use worker::flush;

pub(super) const SNAPSHOT: OpSpec = op(
    "snapshot",
    "Queue a GLB checkpoint for KATA_BOARD_SESSION. Without a session nothing is written. Keep protects this revision from pruning.",
    &[
        CHARACTER,
        param("model", "model name within the session, defaults to KATA_BOARD_MODEL or model").of(Ty::Str).optional(),
        param("keep", "retain this checkpoint").of(Ty::Bool).keyword().or("False"),
    ],
    &[],
)
.returns(Ty::Nothing)
.errors(&["invalid_input"])
.examples(&["kata.snapshot(character, 'head', keep=True)"]);

pub(super) fn run_snapshot(args: &Args<'_>) -> Result<Out, Error> {
    let model = args.str_opt("model")?;
    if model.is_some_and(|name| !component(name)) {
        return Err(crate::input("model must be a single directory name"));
    }
    let tree = args.character("character")?;
    queue(model, "snapshot", args.json("keep")?, || {
        Source::Tree(Box::new(tree.clone()))
    });
    Ok(Out::None)
}

fn component(name: &str) -> bool {
    !matches!(name, "" | "." | "..") && !name.contains(['/', '\\']) && Path::new(name).file_name().is_some()
}

enum Source {
    Tree(Box<PartTree>),
    Glb(Vec<u8>),
}

struct Job {
    directory: PathBuf,
    event: &'static str,
    keep: bool,
    at: f64,
    source: Source,
}

impl Job {
    fn publish(self) {
        let result = match self.source {
            Source::Tree(tree) => crate::glb(&tree).map_err(io::Error::other),
            Source::Glb(bytes) => Ok(bytes),
        };
        if let Err(error) =
            result.and_then(|bytes| files::publish(&self.directory, self.event, self.keep, self.at, &bytes))
        {
            eprintln!("Kata board: {error}");
        }
    }
}

fn queue(name: Option<&str>, event: &'static str, keep: bool, source: impl FnOnce() -> Source) {
    let Ok(id) = env::var("KATA_BOARD_SESSION") else { return };
    let model = name.map_or_else(
        || env::var("KATA_BOARD_MODEL").unwrap_or_else(|_| "model".into()),
        str::to_owned,
    );
    if !component(&id) || !component(&model) {
        return;
    }
    let Some(root) = env::var_os("KATA_BOARD_ROOT")
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|home| home.join(".local/share/kata-board")))
    else {
        return;
    };
    let directory = root.join("sessions").join(id).join("revisions").join(model);
    worker::submit(Job {
        directory,
        event,
        keep,
        at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64(),
        source: source(),
    });
}

pub fn output(path: &Path, bytes: Vec<u8>, event: &'static str) {
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| *s != "-" && env::var_os("KATA_BOARD_MODEL").is_none());
    queue(name, event, false, || Source::Glb(bytes));
}

pub(crate) fn checkpoint(tree: &PartTree, event: &'static str) {
    queue(None, event, false, || Source::Tree(Box::new(tree.clone())));
}

pub(crate) fn exported(bytes: &[u8]) {
    queue(None, "export", false, || Source::Glb(bytes.to_vec()));
}
