//! Only layer differences belong on the generated parts. The face owns the support and lid motion.
use serde_json::{Value, json};

use super::data::{Data, Design};
use crate::{Error, input};

const SHARED: &[&str] = &["turn_deg", "lid_follow", "support", "gaze_mode", "seal_gap_m"];

fn shared(field: &str) -> Error {
    input(format!("{field} belongs to the lids too. Change it with eye_rig"))
}

fn validate(design: &Value) -> Result<(), Error> {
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

/// The design of the layers: that of the rig with the given keys changed, and which of them differ.
pub fn resolve(
    data: &Data,
    rig: &Design,
    given: Option<&Value>,
    place: impl Fn(&mut Design) -> Result<(), Error>,
) -> Result<(Design, Value), Error> {
    let base = json!(rig);
    let mut design = data.resolve(Some(&base), given)?;
    place(&mut design)?;
    let mut diff = json!(design);
    diff.as_object_mut().expect("design").retain(|k, v| *v != base[k]);
    if let Some(a) = diff.get_mut("anatomy").and_then(Value::as_object_mut) {
        for k in [
            "lid_radius",
            "iris_flatten",
            "iris_side_wrap",
            "lid_flare",
            "pivot",
            "yaw_track",
        ] {
            if a.get(k) != base["anatomy"].get(k) {
                return Err(shared(k));
            }
        }
        a.retain(|k, _| k == "iris_slope");
    }
    validate(&diff)?;
    // The rig can bind yaw only if the globe and its layers agree on whether the white turns rigidly.
    if design.anatomy.is_none() && (design.yaw_gain() == 0.) != (rig.yaw_gain() == 0.) {
        return Err(shared("ball_flatten"));
    }
    Ok((design, diff))
}
