use kata_model::Mesh;
use kata_simulate::reshape_rest;
use serde_json::{Value, json};

pub(super) fn edit(
    before: Mesh,
    apply: impl FnOnce(&Mesh) -> Result<(Mesh, Value), String>,
) -> Result<(Mesh, Value), String> {
    let (mut out, mut notes) = apply(&before)?;
    if let Some(turned) = reshape_rest(&before, &mut out) {
        notes["rest_turned_from_pose"] = json!(true);
        if !turned.unsure.is_empty() {
            notes["rest_unsure_rows"] = json!(turned.unsure);
        }
    }
    Ok((out, notes))
}
