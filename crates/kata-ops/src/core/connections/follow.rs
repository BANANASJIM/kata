//! The response to a support belongs to the driven object, independently of its shape.
use super::{binding, is_link};
use crate::recipe::{
    edit,
    replay::{self, Ran, Replay, Replayed},
};
use crate::spec::{CHARACTER, op, param};
use crate::{Args, Error, Mode, Out, Receipt, input, part, typed};
use glam::{DMat3, DVec3};
use kata_connections::End;
use kata_kernel::field::{displace_mesh, polar_rotation};
use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeSet, sync::Arc};

pub const SPEC: OpSpec = op(
    "set_follow",
    "Set how each named object follows supports. Direct edits can always reshape it. Unmarked objects retain their existing behavior. Inspect replay.notes for errors per connection.",
    &[
        CHARACTER,
        param("parts","Distinct driven part paths.").of(Ty::List(&Ty::Str)),
        param("mode","soft uses the binding field, rigid fits one rotation and translation, translate only shifts. Patches have equal weight.").of(Ty::Choice(&["soft","rigid","translate"])),
        param("primary","Fit only this connection id. Split a connection to prioritize one end.").of(Ty::Str).keyword().optional(),
        super::PREVIEW,
    ], &["<parts>/recipe","<parts>/positions","<dependent layers>/*"],
).returns(EDIT_TY).errors(&["invalid_input","unknown_part"])
.examples(&["carried = kata.set_follow(ch, ['link', 'tip'], 'rigid')"]);

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Response {
    Soft,
    Rigid,
    Translate,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    mode: Response,
    primary: Option<String>,
}

pub const REPLAY: Replay = Replay::new(SPEC.name, rebuild);

fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let _: Policy = typed("follow", &step.params)?;
    Ok(Ran::from(tree.parts[path].clone()))
}

pub fn run(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let parts: Vec<SemanticPath> = args.json("parts")?;
    let policy = Policy {
        mode: args.json("mode")?,
        primary: args.json_opt("primary")?,
    };
    let paths: BTreeSet<_> = parts.iter().cloned().collect();
    if paths.is_empty() || paths.len() != parts.len() {
        return Err(input("give distinct part paths"));
    }
    if policy.mode == Response::Soft && policy.primary.is_some() {
        return Err(input("primary selects a patch for rigid or translate follow"));
    }
    for path in &paths {
        part(tree, path.as_str())?;
    }
    let mut work = tree.clone();
    let at = replay::timeline::next(tree);
    let mut report = Replayed::default();
    for path in replay::ordered(tree, &paths)? {
        let mesh = part(&work, path.as_str())?;
        if let Some(id) = &policy.primary {
            let Some((_, step, adapter)) = binding(mesh) else {
                return Err(input(format!("no connection {id} on {path}")));
            };
            let links = (adapter.load)(&step.stash).map_err(input)?;
            if !links.list(false).iter().any(|r| r["id"] == *id && r["paused"] == false) {
                return Err(input(format!("no active connection {id} on {path}")));
            }
        }
        let mut step = Step::new(SPEC.name, json!(policy));

        if let Some(index) = mesh.recipe.iter().position(|s| s.op == SPEC.name || is_link(s)) {
            step.order = mesh.recipe[index].order;
            step.before.clone_from(&mesh.recipe[index].before);
            let step = Arc::new(step);
            let mut steps = mesh.recipe[index..].to_vec();
            if steps[0].op == SPEC.name {
                steps[0] = step;
            } else {
                for (i, later) in steps.iter_mut().enumerate() {
                    let name = later.name(index + i);
                    Arc::make_mut(later).id = Some(name);
                }
                steps.insert(0, step);
            }
            let recipe = &mut work.parts.get_mut(&path).expect("part").recipe;
            recipe.truncate(index);
            recipe.extend(steps);
        } else {
            let item = work.parts.get_mut(&path).expect("selected");
            replay::timeline::stamp(&tree.parts[&path], item, step, at);
        }
    }
    let value = replay::timeline::bindings(&work, &paths, &mut report)?;
    let mut receipt = Receipt::new(SPEC.name, tree, &value);
    report.annotate(&mut receipt);
    let dry: Value = args.json("dry_run")?;
    receipt.repeat_with(json!({"parts":parts,"mode":policy.mode,"primary":policy.primary,"dry_run":dry}));
    if super::preview(&dry)? {
        receipt.mode = Mode::Exact;
        receipt.preview = Value::Null;
        receipt.next = receipt.repeat.clone();
        receipt.next["args"]["dry_run"] = json!(false);
        return Ok(Out::edit(receipt.into_edit(tree.clone())));
    }
    Ok(Out::edit(receipt.into_edit(value)))
}

fn point(mesh: &Mesh, i: usize) -> DVec3 {
    glam::Vec3::from(mesh.positions[i]).as_dvec3()
}

pub(super) fn coverage(source: &Mesh, target: &Mesh, ids: &BTreeSet<u64>) -> End {
    let keys = source.point_keys();
    let rows: Vec<usize> = (0..source.positions.len())
        .filter(|&i| ids.contains(&keys[i]))
        .collect();
    End {
        name: super::COVER.into(),
        ids: rows.iter().map(|&i| keys[i]).collect(),
        pairs: rows.iter().map(|&i| (point(source, i), point(target, i))).collect(),
    }
}

fn ends(tree: &PartTree, path: &SemanticPath, target: &Mesh, step: &Step, rule: &Replay) -> Result<Vec<End>, Error> {
    let source = &tree.parts[path];
    let Some(adapter) = rule.connections else {
        return Ok(vec![coverage(source, target, &super::cover::ids(step))]);
    };
    let saved = (adapter.load)(&step.stash).map_err(input)?;
    saved
        .rigid_ends(source, &edit::rows_by_id(source), |s| super::support(tree, path, s))
        .map_err(input)
}

pub fn constrain(
    tree: &PartTree,
    path: &SemanticPath,
    step: &Step,
    rule: &Replay,
    ran: &mut Ran,
    extra: Option<End>,
) -> Result<(), Error> {
    let source = &tree.parts[path];
    let Some(settings) = source.step(SPEC.name) else {
        return Ok(());
    };
    let policy: Policy = typed("follow", &settings.params)?;
    if policy.mode == Response::Soft {
        return Ok(());
    }
    let mut ends = ends(tree, path, &ran.mesh, step, rule)?;
    ends.extend(extra);
    ends.retain(|e| !e.pairs.is_empty());
    let mut samples = Vec::new();
    for end in &ends {
        if policy.primary.as_ref().is_some_and(|p| *p != end.name) {
            continue;
        }
        let n = f64::from(u32::try_from(end.pairs.len()).map_err(input)?);
        samples.extend(end.pairs.iter().map(|&(a, b)| (a, b, 1. / n)));
    }
    if samples.is_empty() {
        if let Some(primary) = policy.primary {
            ran.mesh = source.clone();
            ran.notes["warnings"] = json!([format!("Primary {primary} unavailable. Holding placement.")]);
        }
        return Ok(());
    }
    let weight: f64 = samples.iter().map(|p| p.2).sum();
    let a = samples.iter().map(|&(x, _, w)| x * w).sum::<DVec3>() / weight;
    let shift = samples.iter().map(|&(x, y, w)| (y - x) * w).sum::<DVec3>() / weight;
    let rotation = if policy.mode == Response::Translate
        || samples.iter().all(|&(x, y, _)| y - x == samples[0].1 - samples[0].0)
    {
        DMat3::IDENTITY
    } else {
        let mut covariance = DMat3::ZERO;
        for (x, y, w) in samples {
            let u = x - a;
            let v = (y - a - shift) * w;
            covariance += DMat3::from_cols(v * u.x, v * u.y, v * u.z);
        }
        polar_rotation(covariance)
    };
    let delta = |x: DVec3| shift + (rotation - DMat3::IDENTITY) * (x - a);
    let inherited = inherited(source, &ran.mesh);
    ran.mesh = displace_mesh(source, &|_, p| delta(p.as_dvec3()).as_vec3()).unwrap_or_else(|| source.clone());
    add_morphs(&mut ran.mesh, inherited);
    let mut placed = json!({});
    for end in &ends {
        placed[&end.name] = json!(
            end.pairs
                .iter()
                .map(|&(x, y)| (x + delta(x)).distance(y))
                .fold(0., f64::max)
        );
    }
    ran.notes["placed_miss_m"] = placed;
    Ok(())
}

/// Measures how far the part as it finally stands, after its meets, misses each connection's
/// targets under a rigid or translating follow, and warns where it misses.
/// `target` is the follow's result before the rigid fit, which a cover alone aims at.
pub fn measure(
    tree: &PartTree,
    path: &SemanticPath,
    (step, rule): (&Step, &Replay),
    ran: &mut Ran,
    target: &Mesh,
    extra: Option<End>,
) -> Result<(), Error> {
    let source = &tree.parts[path];
    let Some(settings) = source.step(SPEC.name) else {
        return Ok(());
    };
    let policy: Policy = typed("follow", &settings.params)?;
    if policy.mode == Response::Soft || ran.notes.get("placed_miss_m").is_none() {
        return Ok(());
    }
    let mut ends = ends(tree, path, target, step, rule)?;
    ends.extend(extra);
    ends.retain(|e| !e.pairs.is_empty());
    let rows = edit::rows_by_id(&ran.mesh);
    let at = |id: u64| rows.get(&id).and_then(|r| r.first()).map(|&i| point(&ran.mesh, i));
    let mut readings: crate::receipt::Readings = if let Some(value) = ran.notes.get("readings") {
        typed("binding readings", value)?
    } else {
        crate::receipt::Readings::default()
    };
    let mut errors = json!({});
    let mut warnings = Vec::new();
    for end in ends {
        let miss = end
            .ids
            .iter()
            .zip(&end.pairs)
            .filter_map(|(&id, &(_, y))| Some(at(id)?.distance(y)))
            .fold(0., f64::max);
        // Triangle projection and fitting both round coordinates to f32.
        let size = end
            .pairs
            .iter()
            .flat_map(|(x, y)| [x.length(), y.length()])
            .fold(1., f64::max);
        let tolerance = 4. * f64::from(f32::EPSILON) * size;
        errors[&end.name] = json!(miss);
        readings.check(
            &format!("{} follow error", end.name),
            crate::receipt::Status::tested(miss <= tolerance),
            0.,
            miss,
            "m",
        );
        if miss > tolerance {
            warnings.push(json!(format!(
                "{} misses its target by up to {miss} m under {} follow",
                end.name, settings.params["mode"]
            )));
        }
    }
    if !warnings.is_empty() {
        let list = ran
            .notes
            .as_object_mut()
            .expect("binding notes")
            .entry("warnings")
            .or_insert_with(|| json!([]));
        list.as_array_mut().expect("warnings").extend(warnings);
    }
    ran.notes["readings"] = json!(readings);
    ran.notes["miss_m"] = errors;
    Ok(())
}

type Deltas = Vec<(String, Vec<glam::Vec3>)>;

// What the follow added to each morph beyond the morph the part brought in. The rigid motion
// turns the brought-in morphs itself; the added part was already computed on the moved supports.
fn inherited(source: &Mesh, followed: &Mesh) -> Deltas {
    followed
        .morphs
        .iter()
        .map(|(name, morph)| {
            let brought = source.morphs.iter().find(|(n, _)| n == name);
            let deltas = morph
                .positions
                .iter()
                .enumerate()
                .map(|(i, &d)| glam::Vec3::from(d) - brought.map_or(glam::Vec3::ZERO, |(_, b)| b.positions[i].into()))
                .collect();
            (name.clone(), deltas)
        })
        .filter(|(name, deltas): &(String, Vec<glam::Vec3>)| {
            !source.morphs.iter().any(|(n, _)| n == name) || deltas.iter().any(|d| *d != glam::Vec3::ZERO)
        })
        .collect()
}

fn add_morphs(mesh: &mut Mesh, extra: Deltas) {
    for (name, deltas) in extra {
        let k = mesh.morphs.iter().position(|(n, _)| *n == name);
        let total = deltas
            .iter()
            .enumerate()
            .map(|(i, d)| (*d + k.map_or(glam::Vec3::ZERO, |k| mesh.morphs[k].1.positions[i].into())).to_array())
            .collect();
        let morph = kata_kernel::field::morph_target(mesh, total);
        match k {
            Some(k) => mesh.morphs[k].1 = morph,
            None => mesh.morphs.push((name, morph)),
        }
    }
}
