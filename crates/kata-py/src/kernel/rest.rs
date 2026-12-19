use kata_anatomy::objects::reshape_rest;
use kata_model::Mesh;
use serde_json::{Value, json};

const REST_ATTR: &str = "rest";
const SOFT_REST_ATTR: &str = "soft_rest_m";

pub(super) fn edit(
    mut before: Mesh,
    apply: impl FnOnce(&Mesh) -> Result<(Mesh, Value), String>,
) -> Result<(Mesh, Value), String> {
    // Core Geometry stores `rest`; kata-anatomy's `reshape_rest` reads `soft_rest_m`.
    let had_rest = !before.attributes.contains_key(SOFT_REST_ATTR) && before.attributes.contains_key(REST_ATTR);
    if had_rest && let Some(attr) = before.attributes.remove(REST_ATTR) {
        before.attributes.insert(SOFT_REST_ATTR.into(), attr);
    }
    let (mut out, mut notes) = apply(&before)?;
    if let Some(turned) = reshape_rest(&before, &mut out) {
        notes["rest_turned_from_pose"] = json!(true);
        if !turned.unsure.is_empty() {
            notes["rest_unsure_rows"] = json!(turned.unsure);
        }
    }
    if had_rest && let Some(attr) = out.attributes.remove(SOFT_REST_ATTR) {
        out.attributes.insert(REST_ATTR.into(), attr);
    }
    Ok((out, notes))
}
