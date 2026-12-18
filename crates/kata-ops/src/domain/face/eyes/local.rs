//! Only layer differences belong on the generated parts. The face owns the support and lid motion.
use serde_json::{Value, json};

use super::data::{Data, Design};
use crate::{Error, input, recipe::replay};

const SHARED: &[&str] = &[
    "lid_poses",
    "blink_arc",
    "lower_blink_arc",
    "blink_corners",
    "lower_lift",
    "lid_follow",
    "contour",
    "corner_recess",
    "socket_depth",
    "lid_overhang",
    "support",
];

fn shared(field: &str) -> Error {
    input(format!("{field} is shared across eye groups. Change it with eye_rig"))
}

pub(super) fn validate(design: &Value) -> Result<(), Error> {
    if let Some(key) = SHARED.iter().find(|key| design.get(**key).is_some()) {
        return Err(shared(key));
    }
    if let Some(a) = design.get("anatomy")
        && a.as_object().is_none_or(|obj| obj.keys().any(|k| k != "iris_slope"))
    {
        return Err(shared("anatomy"));
    }
    Ok(())
}

// Earlier group steps can contain the entire design. Read only their layer
// values. A local slope stays dormant while the rig uses a moving white.
pub(super) fn replay(patch: &mut Value, rig: &Value) {
    if let Some(obj) = patch.as_object_mut() {
        obj.retain(|k, _| !SHARED.contains(&k.as_str()));
        if let Some(a) = obj.remove("anatomy")
            && rig["anatomy"].is_object()
            && let Some(slope) = a.get("iris_slope")
        {
            obj.insert("anatomy".into(), json!({"iris_slope":slope}));
        }
    }
}

pub(super) fn resolve(data: &Data, rig: &Design, given: Option<&Value>) -> Result<(Design, Value), Error> {
    let Some(patch) = given else {
        return Ok((rig.clone(), json!({})));
    };
    if let Some(a) = patch.get("anatomy")
        && a.is_object() != rig.anatomy.is_some()
    {
        return Err(shared("anatomy"));
    }
    let base = json!(rig);
    let mut merged = base.clone();
    replay::merge(&mut merged, patch);
    let design = data.resolve(Some(&merged))?;
    // Compare resolved values so a complete design with implicit defaults
    // is equivalent to the same design read back from the rig.
    let mut diff = json!(design);
    diff.as_object_mut().expect("design").retain(|k, v| *v != base[k]);
    if let Some(a) = diff.get_mut("anatomy").and_then(Value::as_object_mut) {
        for k in [
            "lid_radius",
            "lid_pitch",
            "iris_flatten",
            "iris_side_wrap",
            "corner_forward",
            "lid_flare",
            "pivot",
        ] {
            if a.get(k) != base["anatomy"].get(k) {
                return Err(shared(k));
            }
        }
        a.retain(|k, _| k == "iris_slope");
    }
    validate(&diff)?;
    Ok((design, diff))
}
