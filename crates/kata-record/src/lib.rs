//! Records what front ends do, for a viewer that only reads files. The format is `protocol/README.md`.
//!
//! Nothing is written until a viewer has created the record directory, nothing here waits for a viewer,
//! and Kata never reads a character back from a record.
mod clear;
mod place;
mod queue;
mod shot;
mod store;
mod tidy;
mod worker;

use std::fmt::{self, Debug, Formatter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use kata_model::PartTree;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use queue::{Message, Queue};

/// The longest a process waits at exit for its last events.
const PATIENCE: Duration = Duration::from_secs(5);

type Encode = Box<dyn FnOnce() -> Option<Vec<u8>> + Send>;

/// A picture a call made. Encoding one can wait for the writer thread.
pub struct Picture(Encode);

impl Picture {
    #[must_use]
    pub fn png(bytes: Vec<u8>) -> Self {
        Self(Box::new(|| Some(bytes)))
    }

    /// `encode` gives a PNG, or nothing when it cannot.
    #[must_use]
    pub fn later(encode: impl FnOnce() -> Option<Vec<u8>> + Send + 'static) -> Self {
        Self(Box::new(encode))
    }
}

impl Debug for Picture {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("Picture")
    }
}

/// What a call gave back.
#[derive(Debug, Default)]
pub struct Outcome {
    pub output: Option<PartTree>,
    /// The call wrote `output` to a file, so the viewer keeps it.
    pub saved: bool,
    /// The call only tried something and returned its input.
    pub dry: bool,
    pub changed: Vec<String>,
    pub warnings: Vec<String>,
    pub image: Option<Picture>,
    pub error: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Ask,
    Done,
}

/// What an agent says about its task.
#[derive(Clone, Debug, Default)]
pub struct Note {
    pub text: String,
    pub detail: Option<String>,
    images: Vec<(Vec<u8>, &'static str)>,
    pub state: Option<State>,
}

impl Note {
    /// Attaches a PNG or JPEG, told apart by its first bytes.
    pub fn attach(&mut self, image: Vec<u8>) -> Result<(), &'static str> {
        let extension = match image.as_slice() {
            [0x89, b'P', b'N', b'G', ..] => "png",
            [0xff, 0xd8, 0xff, ..] => "jpg",
            _ => return Err("a PNG or JPEG image"),
        };
        self.images.push((image, extension));
        Ok(())
    }

    /// The state for a front end's two flags; a question outweighs an ending.
    #[must_use]
    pub const fn marked(mut self, ask: bool, done: bool) -> Self {
        self.state = match (ask, done) {
            (true, _) => Some(State::Ask),
            (false, true) => Some(State::Done),
            (false, false) => None,
        };
        self
    }
}

struct Recorder {
    process: u32,
    queue: Arc<Queue>,
}

/// A call that has begun; dropping it leaves the call open in the record.
#[derive(Debug)]
pub struct Call {
    number: u64,
    /// A loaded file may be a reference, so it does not replace the model under way.
    load: bool,
}

fn hash(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    })
}

fn now() -> u64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    u64::try_from(since.as_millis()).unwrap_or(u64::MAX)
}

fn recorder() -> Option<&'static Recorder> {
    static RECORDER: OnceLock<Option<Recorder>> = OnceLock::new();
    RECORDER
        .get_or_init(|| {
            let place = place::find()?;
            let queue = Arc::new(Queue::default());
            let inbox = Arc::clone(&queue);
            std::thread::Builder::new()
                .name("kata-record".into())
                .spawn(move || worker::run(place, &inbox))
                .ok()?;
            Some(Recorder {
                process: std::process::id(),
                queue,
            })
        })
        .as_ref()
        // A forked child has the queue but not the thread that empties it.
        .filter(|recorder| recorder.process == std::process::id())
}

/// Whether this process records, for callers that would otherwise prepare arguments for nothing.
#[must_use]
pub fn active() -> bool {
    recorder().is_some()
}

pub fn began(op: &str, inputs: &[&PartTree], args: Map<String, Value>) -> Option<Call> {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let recorder = recorder()?;
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    recorder.queue.push(Message::Began {
        call,
        time: now(),
        op: op.to_owned(),
        inputs: inputs.iter().map(|tree| (*tree).clone()).collect(),
        args,
    });
    Some(Call {
        number: call,
        load: op == "load",
    })
}

impl Call {
    pub fn ended(self, outcome: Outcome) {
        if let Some(recorder) = recorder() {
            recorder.queue.push(Message::Ended {
                call: self.number,
                time: now(),
                leads: !self.load && !outcome.dry,
                unseen: false,
                outcome: Box::new(outcome),
            });
        }
    }
}

/// Adds a note to the session, if anyone watches on this machine.
pub fn note(note: Note) {
    if let Some(recorder) = recorder() {
        recorder.queue.push(Message::Note(now(), note));
    }
}

/// Waits a bounded time for what was queued, as a process must before it exits.
pub fn flush() {
    if let Some(recorder) = recorder() {
        let (done, wait) = mpsc::channel();
        recorder.queue.push(Message::Flush(done));
        let _ = wait.recv_timeout(PATIENCE);
    }
}
