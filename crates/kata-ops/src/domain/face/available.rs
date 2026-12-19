use crate::{Error, measure::face_rig};
use kata_face::Rig;
use kata_model::PartTree;
use serde_json::Value;
pub(super) fn available(tree: &PartTree, explicit: Option<Rig>) -> Result<(Rig, Value), Error> {
    let strict = explicit.is_some();
    let rig = match explicit {
        Some(r) => r,
        None => face_rig(None)?,
    };
    Ok(kata_face::review::available(tree, rig, strict)?)
}
