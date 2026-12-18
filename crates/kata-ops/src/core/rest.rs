//! A shape step moves a soft part's rest shape with it, reports the rest measures and can hold its volume.
use kata_anatomy::objects::{Turned, measure, reshape_rest, rest_rows};
use kata_model::{Mesh, PartTree, SemanticPath, Step, Ty};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::recipe::replay::{Ran, Run};
use crate::spec::param;
use crate::{Error, Param, input, typed};

pub const KEEP: Param = param(
    "keep",
    "Hold the enclosed volume by solving one number of this step on every run, including replays: \
     {volume_m3, by, range: [low, high]}. by is a JSON pointer to a continuous control of this step \
     present in its parameters, as kata.recipe lists them, such as '/profile/depth_scale'. The volume is that \
     of the rest shape of a soft part, else of its positions, after frozen points, and needs closed shells \
     that are welded and face outward. The range must bracket the target. The solved value is stored at by. \
     Replay notes keep give value, volume_m3, error_m3 and reached; a miss also warns.",
)
.of(Ty::Object("Keep"))
.unit("m^3")
.keyword()
.optional();

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Keep {
    volume_m3: f64,
    by: String,
    range: [f64; 2],
}

/// Every part a shape edit wrote, except layers bound to a driver, which follow it. Returns the parts
/// whose edit turned back from a pose.
pub fn carry_tree(before: &PartTree, after: &mut PartTree) -> Vec<(String, Turned)> {
    let mut turned = Vec::new();
    for (path, mesh) in &mut after.parts {
        if crate::recipe::layer::active(mesh).is_none()
            && let Some(old) = before.parts.get(path)
            && let Some(turn) = reshape_rest(old, mesh)
        {
            turned.push((path.to_string(), turn));
        }
    }
    turned
}

/// Notes that the rest shape turned back from a pose, and the rows that turned on their own though they
/// coincide with others.
pub fn note(notes: &mut Value, turned: &Turned) {
    notes["rest_turned_from_pose"] = json!(true);
    if !turned.unsure.is_empty() {
        notes["rest_unsure_rows"] = json!(turned.unsure);
    }
}

/// Report the parts a direct write turned back from a pose, with any unsure rows by part.
pub fn written(receipt: &mut crate::Receipt, turned: &[(String, Turned)]) {
    let notes: Vec<(String, Value)> = turned
        .iter()
        .map(|(path, turn)| {
            let mut notes = json!({});
            note(&mut notes, turn);
            (path.clone(), notes)
        })
        .collect();
    self::turned(receipt, notes.iter().map(|(path, n)| (path.clone(), n)));
    let unsure: Map<String, Value> = notes
        .into_iter()
        .filter_map(|(path, n)| Some((path, n.get("rest_unsure_rows")?.clone())))
        .collect();
    if !unsure.is_empty() {
        receipt.extras.insert("rest_unsure_rows".into(), Value::Object(unsure));
    }
}

/// How the warning for rows that only point IDs could join or keep apart ends.
pub const UNSURE: &str = "Give point_ids to make this unambiguous";

/// The warning for rows that only point IDs could join or keep apart.
#[must_use]
pub fn unsure(name: &str, rows: &Value) -> String {
    format!(
        "{name}: rows {rows} coincide with other rows in both shapes, and without point_ids the mesh cannot say \
         whether they are one material point. They turned back from the pose on their own. {UNSURE}"
    )
}

/// List where a rest shape turned back from a pose, by part or step, under `rest_turned_from_pose`, and
/// warn about rows only point IDs could decide.
pub fn turned<'a>(receipt: &mut crate::Receipt, notes: impl IntoIterator<Item = (String, &'a Value)>) {
    for (name, notes) in notes {
        if notes.get("rest_turned_from_pose").is_none() {
            continue;
        }
        let list = receipt
            .extras
            .entry("rest_turned_from_pose")
            .or_insert_with(|| json!([]));
        list.as_array_mut().expect("list of names").push(json!(name));
        if let Some(rows) = notes.get("rest_unsure_rows") {
            receipt.warnings.push(unsure(&name, rows));
        }
    }
}

/// Rest measures before and after, by part, where the rest shape changed.
#[must_use]
pub fn report(before: &PartTree, after: &PartTree) -> Map<String, Value> {
    after
        .parts
        .iter()
        .filter_map(|(path, mesh)| {
            let old = before.parts.get(path)?;
            let (a, b) = (rest_rows(old)?, rest_rows(mesh)?);
            (a != b).then(|| {
                (
                    path.to_string(),
                    json!({"before": measure(old), "after": measure(mesh)}),
                )
            })
        })
        .collect()
}

/// A trial's real distance from the target, with its run.
struct Trial {
    x: f64,
    error: f64,
    ran: Ran,
}

/// Run a step with a keep request, solving its named number for the volume after `finish`, which
/// completes the step's output as the replay will, rest shape and frozen points included.
pub fn solve(
    tree: &PartTree,
    path: &SemanticPath,
    step: &Step,
    run: Run,
    solvable: fn(&str) -> bool,
    finish: &dyn Fn(&mut Mesh) -> Result<(), Error>,
) -> Result<Ran, Error> {
    let keep: Keep = typed("keep", &step.params["keep"])?;
    let [low, high] = keep.range;
    if !(keep.volume_m3.is_finite() && low.is_finite() && high.is_finite() && low < high) {
        return Err(input("keep needs a finite volume_m3 and an increasing finite range"));
    }
    if keep.by.starts_with("/keep")
        || !solvable(&keep.by)
        || !step.params.pointer(&keep.by).is_some_and(Value::is_number)
    {
        return Err(input(format!(
            "keep.by {} names no solvable shape number of this step. Give a pointer to a scale, angle or offset \
             present in its parameters, as kata.recipe lists them",
            keep.by
        )));
    }
    let trial = |x: f64| -> Result<Trial, Error> {
        let mut changed = step.clone();
        *changed.params.pointer_mut(&keep.by).expect("checked pointer") = json!(x);
        let mut ran = run(tree, path, &changed)?;
        let mut probe = ran.mesh.clone();
        finish(&mut probe)?;
        let measured = measure(&probe);
        let volume = measured.volume_m3.ok_or_else(|| {
            input(format!(
                "keep needs a measurable volume: {}",
                measured.unmeasured.unwrap_or_default()
            ))
        })?;
        let mut params = ran.params.take().unwrap_or(changed.params);
        if let Some(slot) = params.pointer_mut(&keep.by) {
            *slot = json!(x);
        }
        ran.params = Some(params);
        Ok(Trial {
            x,
            error: volume - keep.volume_m3,
            ran,
        })
    };
    // Positions are single precision, so stop at that resolution.
    let tolerance = f64::from(f32::EPSILON) * keep.volume_m3.abs();
    let (mut a, mut b) = (trial(low)?, trial(high)?);
    if a.error.abs() > tolerance && b.error.abs() > tolerance && a.error.signum() == b.error.signum() {
        return Err(input(format!(
            "keep: volume {} m^3 at {}={low} and {} m^3 at {high}. Choose a range that brackets {} m^3",
            a.error + keep.volume_m3,
            keep.by,
            b.error + keep.volume_m3,
            keep.volume_m3
        )));
    }
    // Illinois false position on weighted residuals; the real errors decide the answer.
    let (mut fa, mut fb) = (a.error, b.error);
    let mut last = 0;
    while a.error.abs() > tolerance && b.error.abs() > tolerance {
        let x = b.x.mul_add(fa, -(a.x * fb)) / (fa - fb);
        if !(x > a.x.min(b.x) && x < a.x.max(b.x)) {
            break;
        }
        let next = trial(x)?;
        if next.error.signum() == fb.signum() {
            fb = next.error;
            b = next;
            if last == 1 {
                fa /= 2.;
            }
            last = 1;
        } else {
            fa = next.error;
            a = next;
            if last == -1 {
                fb /= 2.;
            }
            last = -1;
        }
    }
    let best = if a.error.abs() <= b.error.abs() { a } else { b };
    let mut ran = best.ran;
    let reached = best.error.abs() <= tolerance;
    ran.notes["keep"] = json!({
        "by": keep.by, "value": best.x, "volume_m3": best.error + keep.volume_m3,
        "target_m3": keep.volume_m3, "error_m3": best.error, "reached": reached,
    });
    Ok(ran)
}
