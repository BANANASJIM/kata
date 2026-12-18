//! Lines on the driven part that meet after it follows its supports, recomputed on every replay.
use crate::recipe::edit::rows_by_id;
use crate::{Error, input, typed};
use glam::Vec3;
use kata_connections::Connections;
use kata_connections::meet::Meet;
use kata_kernel::field::{displace_mesh, morph_target};
use kata_model::Mesh;
use serde_json::{Map, Value, json};

fn closed(mesh: &Mesh, meet: &Meet) -> Result<Vec<Vec3>, String> {
    let rest = mesh.positions.iter().copied().map(Vec3::from);
    let Some(name) = &meet.morph else {
        return Ok(rest.collect());
    };
    let (_, morph) = mesh
        .morphs
        .iter()
        .find(|(n, _)| n == name)
        .ok_or_else(|| format!("meet {}: no morph {name} on the part", meet.id))?;
    Ok(rest
        .zip(morph.positions.iter())
        .map(|(p, &d)| p + Vec3::from(d))
        .collect())
}

fn close_morph(mesh: &mut Mesh, name: &str, shifts: &[Vec3]) {
    let k = mesh.morphs.iter().position(|(n, _)| n == name).expect("checked morph");
    let deltas = mesh.morphs[k]
        .1
        .positions
        .iter()
        .zip(shifts)
        .map(|(&d, s)| (Vec3::from(d) + *s).to_array())
        .collect();
    mesh.morphs[k].1 = morph_target(mesh, deltas);
}

/// Applies each meet in order to the part as the follow left it. A meet whose lines are lost
/// leaves the part as it was and says so in its notes and in `warnings`.
pub fn apply(saved: &Connections, mut mesh: Mesh, warnings: &mut Vec<Value>) -> Result<(Mesh, Value), Error> {
    let original = mesh.clone();
    let mut notes = Map::new();
    for meet in saved.meets() {
        let lookup = rows_by_id(&mesh);
        match meet.solve(&mesh, &lookup, &closed(&mesh, meet).map_err(input)?) {
            Ok(solved) => {
                let shifts = &solved.shifts;
                match &meet.morph {
                    Some(name) => close_morph(&mut mesh, name, shifts),
                    None => {
                        if let Some(moved) = displace_mesh(&mesh, &|i, _| shifts[i]) {
                            mesh = moved;
                        }
                    }
                }
                notes.insert(meet.id.clone(), solved.notes);
            }
            Err(lost) => {
                warnings.push(json!(format!(
                    "meet {} does not apply: {}. Give its lines again with edit_connection",
                    meet.id, lost.reason
                )));
                notes.insert(
                    meet.id.clone(),
                    json!({"state":"needs_rebind", "missing": lost.missing, "reason": lost.reason}),
                );
            }
        }
    }
    // Later meets can move the lines of earlier ones, so every gap is measured again at the end.
    let lookup = rows_by_id(&mesh);
    for meet in saved.meets() {
        let Some(note) = notes.get_mut(&meet.id).filter(|n| n["state"] == "recomputed") else {
            continue;
        };
        let gap = match meet.measure(&original, &lookup, &closed(&mesh, meet).map_err(input)?) {
            Ok(gap) => gap,
            Err(lost) => {
                note["final"] = json!({"reason": lost.reason, "point_ids": lost.missing});
                warnings.push(json!(format!(
                    "meet {}: after the step {} ({:?}), so its gap cannot be measured again; gap_error_m is from its own solve",
                    meet.id, lost.reason, lost.missing
                )));
                continue;
            }
        };
        note["solved_gap_error_m"] = note["gap_error_m"].clone();
        note["gap_error_m"] = json!(gap);
        if f64::from(gap) > settled(meet) {
            warnings.push(json!(format!(
                "meet {} misses its gap by up to {gap} m after the step",
                meet.id
            )));
        }
    }
    Ok((mesh, Value::Object(notes)))
}

// Positions are rounded to f32, so a gap within a few ulps of the line size counts as met.
fn settled(meet: &Meet) -> f64 {
    4. * f64::from(f32::EPSILON) * f64::from(meet.gap_m.abs().max(1.))
}

/// Handles `{id, meet: {...}}` and `{id, detach: true}` for a meet. Returns false for other changes.
pub fn change(saved: &mut Connections, change: &Value) -> Result<bool, Error> {
    let Some(id) = change["id"].as_str() else {
        return Ok(false);
    };
    let fields = change.as_object().map_or(0, Map::len);
    if let Some(raw) = change.get("meet") {
        if fields != 2 || id.trim().is_empty() {
            return Err(input("give {id, meet: {a, b, at, gap_m, fade_m, morph}}"));
        }
        let mut meet: Meet = typed("meet", raw)?;
        id.clone_into(&mut meet.id);
        saved.set_meet(meet).map_err(input)?;
        return Ok(true);
    }
    Ok(change["detach"] == true && fields == 2 && saved.remove_meet(id))
}

/// Why the named meet could not apply when the step ran, from its notes.
pub fn lost(notes: &Value, id: &str) -> Option<String> {
    let n = notes["meets"].get(id).filter(|n| n["state"] == "needs_rebind")?;
    Some(format!(
        "meet {id}: {} {}",
        n["reason"].as_str().unwrap_or_default(),
        n["missing"]
    ))
}
