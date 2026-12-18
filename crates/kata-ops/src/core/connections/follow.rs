//! The response to a support belongs to the driven object, independently of its shape.
use super::{binding, is_link};
use crate::recipe::{
    edit,
    replay::{self, Ran, Replay, Replayed},
};
use crate::spec::{CHARACTER, op, param};
use crate::{Args, Error, Mode, Out, Receipt, input, part, typed};
use glam::DVec3;
use kata_connections::{Connections, End, Kind};
use kata_kernel::field::displace_mesh;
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
        param("mode","soft uses the binding field, rigid fits one rotation and translation, translate only shifts. Patches have equal weight. Pivot connections are met exactly and the rotation turns about them; slide connections count only along their support normals.").of(Ty::Choice(&["soft","rigid","translate"])),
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

impl Policy {
    /// The follow a rigid fit runs under, as a record compares it: mode and primary.
    fn fit(&self) -> String {
        format!("{}:{}", json!(self.mode), self.primary.as_deref().unwrap_or_default())
    }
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
            // The link's place in the recipe as it stands, before the follow step goes in.
            let inserted = usize::from(steps[0].op == SPEC.name && mesh.recipe[index].op != SPEC.name);
            for (j, later) in steps.iter_mut().enumerate().skip(1) {
                if is_link(later) {
                    record_follow(tree, &path, (index + j - inserted, &policy), Arc::make_mut(later))?;
                }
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
        kind: Kind::Stick,
        support: String::new(),
        ids: rows.iter().map(|&i| keys[i]).collect(),
        pairs: rows.iter().map(|&i| (point(source, i), point(target, i))).collect(),
    }
}

fn ends(
    tree: &PartTree,
    path: &SemanticPath,
    target: &Mesh,
    step: &Step,
    rule: &Replay,
) -> Result<(Connections, Vec<End>), Error> {
    let source = &tree.parts[path];
    let Some(adapter) = rule.connections else {
        return Ok((
            Connections::default(),
            vec![coverage(source, target, &super::cover::ids(step))],
        ));
    };
    let saved = (adapter.load)(&step.stash).map_err(input)?;
    let ends = saved
        .rigid_ends(source, &edit::rows_by_id(source), |s| super::support(tree, path, s))
        .map_err(input)?;
    Ok((saved, ends))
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
    let (saved, mut ends) = ends(tree, path, &ran.mesh, step, rule)?;
    ends.extend(extra);
    ends.retain(|e| !e.pairs.is_empty());
    let chosen: Vec<&End> = ends
        .iter()
        .filter(|end| policy.primary.as_ref().is_none_or(|p| *p == end.name))
        .collect();
    if chosen.is_empty() {
        if let Some(primary) = policy.primary {
            ran.mesh = source.clone();
            ran.notes["warnings"] = json!([format!("Primary {primary} unavailable. Holding placement.")]);
        }
        return Ok(());
    }
    let resolve = |s: &str| super::support(tree, path, s);
    let all: Vec<&End> = ends.iter().collect();
    let rigid = saved
        .fit_rigid(&chosen, policy.mode == Response::Translate, resolve)
        .map_err(input)?;
    let misses = saved
        .misses(&all, |end, k| end.pairs[k].0 + rigid.delta(end.pairs[k].0), resolve)
        .map_err(input)?;
    let delta = |x: DVec3| rigid.delta(x);
    let inherited = inherited(source, &ran.mesh);
    ran.mesh = displace_mesh(source, &|_, p| delta(p.as_dvec3()).as_vec3()).unwrap_or_else(|| source.clone());
    add_morphs(&mut ran.mesh, inherited);
    moved(source, &ran.mesh, &mut ran.notes);
    saved
        .report_landings(
            &all,
            |end, k| end.pairs[k].0 + rigid.delta(end.pairs[k].0),
            resolve,
            &mut ran.notes,
        )
        .map_err(input)?;
    // What the slides removed: against where the other connections alone would put the part,
    // keeping the chosen primary; when the primary is a slide, all the other connections.
    let mut others: Vec<&End> = chosen.iter().copied().filter(|e| e.kind != Kind::Slide).collect();
    if others.is_empty() {
        others = ends.iter().filter(|e| e.kind != Kind::Slide).collect();
    }
    let alone = saved
        .fit_rigid(&others, policy.mode == Response::Translate, resolve)
        .map_err(input)?;
    // Only the slides the fit used removed anything; the others' misses are reported above.
    saved
        .report_cancellations(
            &chosen,
            (
                |end: &End, k: usize| end.pairs[k].0 + rigid.delta(end.pairs[k].0),
                |end: &End, k: usize| end.pairs[k].0 + alone.delta(end.pairs[k].0),
            ),
            ((!others.is_empty()).then(|| policy.fit()).as_deref(), resolve),
            &mut ran.notes,
        )
        .map_err(input)?;
    ran.notes["rigid_fit"] = json!({"stop": rigid.stop.name(), "rounds": rigid.rounds});
    if !rigid.settled {
        push_warning(
            &mut ran.notes,
            &format!("the sliding points did not settle in {} rounds", rigid.rounds),
        );
    }
    let mut placed = json!({});
    for (end, miss) in ends.iter().zip(misses) {
        placed[&end.name] = json!(miss);
    }
    ran.notes["placed_miss_m"] = placed;
    Ok(())
}

/// For sliding points whose reference the change just applied made (bound, rebound or switched
/// to slide) under a rigid or translating follow (the latest `set_follow` on `part`), records
/// where the part's other connections alone put them now. `source` is the part's input; `tree`
/// holds its supports.
pub fn record_unslid(
    tree: &PartTree,
    path: &SemanticPath,
    (part, source): (&Mesh, &Mesh),
    saved: &mut Connections,
) -> Result<(), Error> {
    let fresh = saved.take_fresh();
    let Some(settings) = part.step(SPEC.name) else {
        return Ok(());
    };
    let policy: Policy = typed("follow", &settings.params)?;
    unslid(tree, path, (&policy, source), saved, &fresh)
}

/// Records, for `points` that slide, where the part's other connections alone put them under
/// `policy` (with the fit's primary rule), so receipts measure those connections' later motion
/// from there. Nothing under a soft follow.
fn unslid(
    tree: &PartTree,
    path: &SemanticPath,
    (policy, source): (&Policy, &Mesh),
    saved: &mut Connections,
    points: &BTreeSet<u64>,
) -> Result<(), Error> {
    if policy.mode == Response::Soft || points.is_empty() {
        return Ok(());
    }
    let resolve = |s: &str| super::support(tree, path, s);
    let ends = saved
        .rigid_ends(source, &edit::rows_by_id(source), resolve)
        .map_err(input)?;
    let chosen: Vec<&End> = ends
        .iter()
        .filter(|end| policy.primary.as_ref().is_none_or(|p| *p == end.name))
        .collect();
    let mut others: Vec<&End> = chosen.iter().copied().filter(|e| e.kind != Kind::Slide).collect();
    if others.is_empty() {
        others = ends.iter().filter(|e| e.kind != Kind::Slide).collect();
    }
    let alone = saved
        .fit_rigid(&others, policy.mode == Response::Translate, resolve)
        .map_err(input)?;
    let places: Vec<(u64, DVec3)> = ends
        .iter()
        .filter(|end| end.kind == Kind::Slide)
        .flat_map(|end| end.ids.iter().zip(&end.pairs))
        .filter(|(point, _)| points.contains(point))
        .map(|(&point, &(x, _))| (point, x + alone.delta(x)))
        .collect();
    saved.record_unslid(&places, &policy.fit());
    Ok(())
}

/// When a follow is set, the sliding points of the part's connection step (at `index` in the
/// part's recipe) get a new record of where the other connections alone put them under it.
fn record_follow(
    tree: &PartTree,
    path: &SemanticPath,
    (index, policy): (usize, &Policy),
    step: &mut Step,
) -> Result<(), Error> {
    if policy.mode == Response::Soft || step.op != super::EDIT.name || step.stash.is_null() {
        return Ok(());
    }
    let mut seen = Replayed::default();
    let source = replay::rewind(tree, path, index, &mut seen)?;
    let view = crate::recipe::replay::shared::inputs(
        tree,
        path,
        &tree.parts[path].recipe,
        index,
        replay::reads(step),
        &mut seen,
    )?;
    let mut saved = Connections::load(&step.stash).map_err(input)?;
    let points = saved.slide_points();
    unslid(&view, path, (policy, &source), &mut saved, &points)?;
    super::store(step, &saved);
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
    let (saved, mut ends) = ends(tree, path, target, step, rule)?;
    ends.extend(extra);
    ends.retain(|e| !e.pairs.is_empty());
    let rows = edit::rows_by_id(&ran.mesh);
    let at = |end: &End, k: usize| {
        rows.get(&end.ids[k])
            .and_then(|r| r.first())
            .map_or(end.pairs[k].0, |&i| point(&ran.mesh, i))
    };
    let all: Vec<&End> = ends.iter().collect();
    let misses = saved
        .misses(&all, at, |s| super::support(tree, path, s))
        .map_err(input)?;
    let mut readings: crate::receipt::Readings = if let Some(value) = ran.notes.get("readings") {
        typed("binding readings", value)?
    } else {
        crate::receipt::Readings::default()
    };
    let mut errors = json!({});
    let mut warnings = Vec::new();
    for (end, miss) in ends.iter().zip(misses) {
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

fn push_warning(notes: &mut Value, message: &str) {
    if !notes.is_object() {
        *notes = json!({});
    }
    let list = notes
        .as_object_mut()
        .expect("notes")
        .entry("warnings")
        .or_insert_with(|| json!([]));
    list.as_array_mut().expect("warnings").push(json!(message));
}

// The rigid placement replaces the follow's mesh, so its movement counts are measured again.
fn moved(source: &Mesh, out: &Mesh, notes: &mut Value) {
    let (mut count, mut peak) = (0, 0_f32);
    for (a, b) in source.positions.iter().zip(out.positions.iter()) {
        let d = glam::Vec3::from(*a).distance(glam::Vec3::from(*b));
        if d > 0. {
            count += 1;
            peak = peak.max(d);
        }
    }
    if notes.is_object() {
        notes["moved"] = json!(count);
        notes["peak_move_m"] = json!(peak);
    }
}
