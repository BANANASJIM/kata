//! A shape step moves a soft part's rest shape with it, reports the rest measures and can hold its volume.
use kata_anatomy::objects::{measure, reshape_rest, rest_rows};
use kata_model::{PartTree, SemanticPath, Step, Ty};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::recipe::replay::{Ran, Run};
use crate::spec::param;
use crate::{Error, Param, input, typed};

pub const KEEP: Param = param(
    "keep",
    "Hold the enclosed volume by solving one number of this step on every run, including replays: \
     {volume_m3, by, range: [low, high]}. by is a JSON pointer into the step's parameters, \
     as kata.recipe lists them, such as '/profile/depth_scale'. The volume is that of the rest shape \
     of a soft part, else of its positions, and needs a closed welded surface. The range must bracket \
     the target. The solved value is stored at by and reported under replay notes keep.",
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

/// Every part a shape edit wrote, except layers bound to a driver, which follow it.
pub fn carry_tree(before: &PartTree, after: &mut PartTree) {
    for (path, mesh) in &mut after.parts {
        if crate::recipe::layer::active(mesh).is_none()
            && let Some(old) = before.parts.get(path)
        {
            reshape_rest(old, mesh);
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
            let posed = old.positions.as_flattened() != a;
            (a != b).then(|| {
                let report = json!({"before": measure(old), "after": measure(mesh), "turned_from_pose": posed});
                (path.to_string(), report)
            })
        })
        .collect()
}

/// Run a step with a keep request, solving its named number for the volume.
pub fn solve(tree: &PartTree, path: &SemanticPath, step: &Step, run: Run) -> Result<Ran, Error> {
    let keep: Keep = typed("keep", &step.params["keep"])?;
    let [low, high] = keep.range;
    if !(keep.volume_m3.is_finite() && low.is_finite() && high.is_finite() && low < high) {
        return Err(input("keep needs a finite volume_m3 and an increasing finite range"));
    }
    if !step.params.pointer(&keep.by).is_some_and(Value::is_number) {
        return Err(input(format!(
            "keep.by {} names no number in this step's parameters. Read them with kata.recipe",
            keep.by
        )));
    }
    let before = &tree.parts[path];
    let trial = |x: f64| -> Result<(Ran, f64), Error> {
        let mut changed = step.clone();
        *changed.params.pointer_mut(&keep.by).expect("checked pointer") = json!(x);
        let mut ran = run(tree, path, &changed)?;
        let mut probe = ran.mesh.clone();
        reshape_rest(before, &mut probe);
        let volume = measure(&probe)
            .volume_m3
            .ok_or_else(|| input("keep needs a closed surface: every welded edge with exactly two faces"))?;
        let mut params = ran.params.take().unwrap_or(changed.params);
        if let Some(slot) = params.pointer_mut(&keep.by) {
            *slot = json!(x);
        }
        ran.params = Some(params);
        ran.notes["keep"] = json!({"by": keep.by, "value": x, "volume_m3": volume, "target_m3": keep.volume_m3});
        Ok((ran, volume - keep.volume_m3))
    };
    let (mut a, mut b) = (trial(low)?, trial(high)?);
    if a.1 == 0. {
        return Ok(a.0);
    }
    if b.1 == 0. {
        return Ok(b.0);
    }
    if a.1.signum() == b.1.signum() {
        return Err(input(format!(
            "keep: volume {} m^3 at {}={low} and {} m^3 at {high}. Choose a range that brackets {} m^3",
            a.1 + keep.volume_m3,
            keep.by,
            b.1 + keep.volume_m3,
            keep.volume_m3
        )));
    }
    // Illinois false position. Positions are single precision, so stop at that resolution.
    let tolerance = f64::from(f32::EPSILON) * keep.volume_m3.abs();
    let (mut xa, mut xb) = (low, high);
    let mut last = 0;
    loop {
        let x = xb.mul_add(a.1, -(xa * b.1)) / (a.1 - b.1);
        if !(x > xa.min(xb) && x < xa.max(xb)) {
            break;
        }
        let next = trial(x)?;
        if next.1.abs() <= tolerance {
            return Ok(next.0);
        }
        if next.1.signum() == b.1.signum() {
            (xb, b) = (x, next);
            if last == 1 {
                a.1 /= 2.;
            }
            last = 1;
        } else {
            (xa, a) = (x, next);
            if last == -1 {
                b.1 /= 2.;
            }
            last = -1;
        }
    }
    Ok(if a.1.abs() <= b.1.abs() { a.0 } else { b.0 })
}
