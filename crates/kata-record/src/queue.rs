//! What waits for the writer thread. Events always wait their turn; models give way, so a fast script
//! neither piles up characters nor waits for pictures of results it has already replaced.
use std::collections::VecDeque;
use std::sync::mpsc::Sender;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use kata_model::PartTree;
use serde_json::{Map, Value};

use crate::{Note, Outcome, Picture};

/// The most results and pictures kept waiting when notes or saves ask for each of them.
const RESULTS: usize = 8;
const PICTURES: usize = 32;

pub enum Message {
    Began {
        call: u64,
        time: u64,
        op: String,
        inputs: Vec<PartTree>,
        args: Map<String, Value>,
    },
    Ended {
        call: u64,
        time: u64,
        /// The result takes the screen, unlike a trial or a file only looked at.
        leads: bool,
        /// There was a result, but a newer one came before it was written.
        unseen: bool,
        outcome: Box<Outcome>,
    },
    Note(u64, Note),
    Flush(Sender<()>),
}

impl Message {
    const fn leads(&self) -> bool {
        matches!(self, Self::Ended { leads: true, outcome, .. } if outcome.output.is_some())
    }

    fn replaced(&mut self) {
        match self {
            Self::Began { inputs, .. } => inputs.clear(),
            Self::Ended {
                leads: true, outcome, ..
            } if !outcome.saved => self.forget(),
            _ => {}
        }
    }

    fn holds(&self) -> bool {
        match self {
            Self::Began { inputs, .. } => !inputs.is_empty(),
            Self::Ended { outcome, .. } => outcome.output.is_some(),
            _ => false,
        }
    }

    fn forget(&mut self) {
        match self {
            Self::Began { inputs, .. } => inputs.clear(),
            Self::Ended { unseen, outcome, .. } => *unseen |= outcome.output.take().is_some(),
            _ => {}
        }
    }

    fn picture(&mut self) -> Option<&mut Option<Picture>> {
        match self {
            Self::Ended { outcome, .. } if outcome.image.is_some() => Some(&mut outcome.image),
            _ => None,
        }
    }
}

#[derive(Default)]
pub struct Queue {
    waiting: Mutex<VecDeque<Message>>,
    ready: Condvar,
}

impl Queue {
    fn lock(&self) -> MutexGuard<'_, VecDeque<Message>> {
        self.waiting.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn push(&self, message: Message) {
        let mut waiting = self.lock();
        if message.leads() {
            // A note shows the model it was written about, so nothing before it is replaced.
            for earlier in waiting
                .iter_mut()
                .rev()
                .take_while(|one| !matches!(one, Message::Note(..)))
            {
                earlier.replaced();
            }
        }
        waiting.push_back(message);
        let held = waiting.iter().filter(|one| one.holds()).count();
        for old in waiting
            .iter_mut()
            .filter(|one| one.holds())
            .take(held.saturating_sub(RESULTS))
        {
            old.forget();
        }
        let mut pictures: Vec<_> = waiting.iter_mut().filter_map(Message::picture).collect();
        let spare = pictures.len().saturating_sub(PICTURES);
        for old in &mut pictures[..spare] {
            **old = None;
        }
        drop(waiting);
        self.ready.notify_one();
    }

    pub fn pop(&self) -> Message {
        let mut waiting = self.lock();
        loop {
            if let Some(message) = waiting.pop_front() {
                return message;
            }
            waiting = self.ready.wait(waiting).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

#[cfg(test)]
mod tests {
    use kata_model::PartTree;

    use super::{Message, Queue, RESULTS};
    use crate::{Note, Outcome};

    fn ended(call: u64, leads: bool, saved: bool) -> Message {
        let outcome = Outcome {
            output: Some(PartTree::default()),
            saved,
            ..Outcome::default()
        };
        Message::Ended {
            call,
            time: 0,
            leads,
            unseen: false,
            outcome: Box::new(outcome),
        }
    }

    /// The calls whose results are still there to be written.
    fn left(messages: impl IntoIterator<Item = Message>) -> Vec<u64> {
        let queue = Queue::default();
        let count = messages.into_iter().map(|message| queue.push(message)).count();
        (0..count)
            .filter_map(|_| match queue.pop() {
                Message::Ended {
                    call, unseen, outcome, ..
                } => {
                    assert_ne!(unseen, outcome.output.is_some());
                    outcome.output.map(|_| call)
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn only_the_newest_result_waits() {
        assert_eq!(left((0..400).map(|call| ended(call, true, false))), [399]);
    }

    #[test]
    fn notes_saves_and_trials_hold_what_they_show() {
        let note = || Message::Note(0, Note::default());
        assert_eq!(left([ended(0, true, false), note(), ended(1, true, false)]), [0, 1]);
        assert_eq!(left([ended(0, true, true), ended(1, true, false)]), [0, 1]);
        assert_eq!(left([ended(0, true, false), ended(1, false, false)]), [0, 1]);
    }

    #[test]
    fn even_saves_stay_within_bounds() {
        let kept = left((0..100).map(|call| ended(call, true, true)));
        assert_eq!((kept.len(), kept.last()), (RESULTS, Some(&99)));
    }
}
