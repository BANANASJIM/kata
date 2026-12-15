use std::collections::BTreeMap;
use std::sync::{OnceLock, mpsc};
use std::time::{Duration, Instant};

use super::Job;

const WINDOW: Duration = Duration::from_secs(3);
static QUEUE: OnceLock<mpsc::Sender<Message>> = OnceLock::new();

enum Message {
    Update(Job),
    Flush(mpsc::Sender<()>),
}

pub(super) fn submit(job: Job) {
    let sender = QUEUE.get_or_init(|| {
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || run(&receiver));
        sender
    });
    let _ = sender.send(Message::Update(job));
}

/// Short-lived CLI and Python processes must drain the last partial window.
pub fn flush() {
    if let Some(queue) = QUEUE.get() {
        let (done, wait) = mpsc::channel();
        if queue.send(Message::Flush(done)).is_ok() {
            let _ = wait.recv();
        }
    }
}

fn run(inbox: &mpsc::Receiver<Message>) {
    let mut pending = BTreeMap::new();
    while let Ok(first) = inbox.recv() {
        let deadline = Instant::now() + WINDOW;
        let mut next = Some(first);
        let mut done = None;
        while let Some(message) = next {
            match message {
                Message::Update(job) => {
                    let key = job.directory.clone();
                    if job.keep {
                        pending.remove(&key);
                        job.publish();
                    } else {
                        pending.insert(key, job);
                    }
                }
                Message::Flush(signal) => {
                    done = Some(signal);
                    break;
                }
            }
            next = deadline
                .checked_duration_since(Instant::now())
                .and_then(|left| inbox.recv_timeout(left).ok());
        }
        let mut jobs: Vec<_> = std::mem::take(&mut pending).into_values().collect();
        jobs.sort_by(|a, b| a.at.total_cmp(&b.at));
        for job in jobs {
            job.publish();
        }
        if let Some(signal) = done {
            let _ = signal.send(());
        }
    }
}
