//! What a picked point tells its part's steps, so each can name the design handles beside it.
use glam::Vec3;
use kata_model::{Anchor, PartTree, SemanticPath, Step};
use serde_json::Value;

pub struct Picked<'a> {
    pub tree: &'a PartTree,
    pub path: &'a SemanticPath,
    pub regions: &'a [&'a str],
    pub anchor: Anchor,
    pub uv: Option<[f32; 2]>,
    /// The bind-space move the caller proposes.
    pub grab: Option<Vec3>,
}

impl Picked<'_> {
    #[must_use]
    pub fn region(&self) -> &str {
        self.regions.first().copied().unwrap_or_default()
    }
}

/// Design handles at the point, or None when the step has none there. Edits the step proposes go into the sample.
pub type Describe = fn(&Picked, &Step, &mut Value) -> Option<Value>;
