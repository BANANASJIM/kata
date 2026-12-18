//! Which step outputs are out of date, step by step through what each step actually reads. A built-in step
//! is out of date when a part it reads now differs from what it last ran on, when that part is out of date at
//! its last step, or when the step before it is. A step that hands on a fixed output (a frozen step, a kept
//! output that cannot run, a caller's sample) stops this. A reader of a whole part asks about its last step,
//! a reader of one step about that step.
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use kata_model::{PartTree, SemanticPath};

use super::{FREEFORM, replay};
use crate::core::diff::part_signature;

pub struct Stale {
    /// Parts a preview knows its revision changes, from which step on.
    forced: BTreeMap<SemanticPath, usize>,
    steps: RefCell<HashMap<(SemanticPath, usize), bool>>,
    signatures: RefCell<HashMap<SemanticPath, String>>,
}

impl Stale {
    #[must_use]
    pub fn new(forced: BTreeMap<SemanticPath, usize>) -> Self {
        Self {
            forced,
            steps: RefCell::default(),
            signatures: RefCell::default(),
        }
    }

    /// Whether the output the first `end` steps of `part` make is out of date.
    pub fn through(&self, tree: &PartTree, part: &SemanticPath, end: usize) -> bool {
        end > 0 && tree.parts.get(part).is_some_and(|mesh| end <= mesh.recipe.len()) && self.after(tree, part, end - 1)
    }

    fn after(&self, tree: &PartTree, path: &SemanticPath, index: usize) -> bool {
        let key = (path.clone(), index);
        let known = self.steps.borrow().get(&key).copied();
        if let Some(stale) = known {
            return stale;
        }
        // A read back into a part still being decided sees it as it is.
        self.steps.borrow_mut().insert(key.clone(), false);
        let step = &tree.parts[path].recipe[index];
        let stale = !(replay::passes(step) || step.op == FREEFORM)
            && ((index > 0 && self.after(tree, path, index - 1))
                || self.forced.get(path) == Some(&index)
                || self.follows_changed(tree, path, index));
        self.steps.borrow_mut().insert(key, stale);
        stale
    }

    /// A built-in step whose recorded reads differ from those parts now, or reach a part out of date. Only the
    /// reads the step declares now count, so a paused or detached connection reads nothing; a read without a
    /// record counts as current.
    fn follows_changed(&self, tree: &PartTree, path: &SemanticPath, index: usize) -> bool {
        let step = &tree.parts[path].recipe[index];
        let Some(was) = step.inputs["reads"].as_object() else {
            return false;
        };
        replay::reads(step).iter().filter(|read| *read != path).any(|read| {
            let Some(signature) = was.get(read.as_str()) else {
                return false;
            };
            let Some(mesh) = tree.parts.get(read) else {
                return true;
            };
            self.through(tree, read, mesh.recipe.len())
                || Some(self.signature(tree, read).as_str()) != signature.as_str()
        })
    }

    fn signature(&self, tree: &PartTree, path: &SemanticPath) -> String {
        self.signatures
            .borrow_mut()
            .entry(path.clone())
            .or_insert_with(|| part_signature(&tree.parts[path]))
            .clone()
    }
}
