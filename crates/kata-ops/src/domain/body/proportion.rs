mod regroup;
use std::collections::{BTreeMap, BTreeSet};

use crate::recipe::replay::articulation::layout as frames;
use kata_anatomy::proportion::{Controls, Layout, Solution};
use kata_model::{EDIT_TY, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};

use crate::core::connections;
use crate::receipt::{Readings, Status};
use crate::recipe::replay::{self, Members, Ran, Replay, Replayed};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, parse, part, typed};

pub const SPEC: kata_model::OpSpec = op(
    "body_proportion",
    "Edit connected rest bones. Pick one participating bone as path. It stores the joint layout and \
     controls. All other members read its body_proportion step. Revise controls there to rebuild the \
     bones, attached muscles and cover. Each child inherits its parent's displacement in world space. \
     Layout controls take precedence over conflicting surface targets inside the group. Check receipt.warnings. \
     receipt.proportion gives joints_m and lengths_m. A weighted layout carries rig centres and replays later poses.",
    &[
        CHARACTER,
        PATH,
        param(
            "layout",
            "{landmarks: {name: XYZ in metres}, segments: [{name, axis: [parent, child], \
             kind: long or rigid, side: transverse XYZ or landmark pair, parts: bone paths, \
             optional twist for long segments: landmark pair}], ends: rest fraction preserved at each end of long bones \
             in [0, 0.5), mounts: optional map from joint to parent segment name}. A mounted joint \
             follows that segment through a link from its endpoint or another mounted joint. \
             A bone between mounts uses both carried endpoints before any further length scaling. One parent per child. A segment may carry several parts. Use distinct paths \
             across segments. Use regroup=True with the full layout to change membership. Use targets_m to pin joints. \
             Individual steps cannot be frozen.",
        ).of(Ty::Object("ProportionLayout")).unit("m"),
        param(
            "controls",
            "Optional maps: length_scale by segment (positive, default 1), shift_m by joint \
             (added XYZ after inheritance), targets_m by joint (absolute XYZ pin, replacing inheritance). \
             A pin adjusts the incoming segment only. Do not also scale that segment or shift that joint. \
             Rigid segments retain length. profiles maps long segment names to optional width \
             (axis cross side) and depth (projected side) scales. Each scale is positive or a list \
             of [rest axis fraction, scale] with increasing fractions in [0, 1]. Smooth interpolation \
             holds the outer values beyond the stations. Profiles explicitly resize even the ends. \
             roll_deg rotates each named segment as a whole about its parent-to-child axis \
             (right-handed degrees), in addition to any gradual twist. \
             A part-free mount has no independent controls. Remove an override with None in a revise patch.",
        ).of(Ty::Object("ProportionControls")).optional().unit("ratio, m"),
        param("regroup","Replace the existing layout on its driver. Supply new members in rest coordinates. Departing members keep their current placement as a local edit. Omit controls to retain them.").of(Ty::Bool).keyword().or("False"),
        connections::PREVIEW,
    ],
    &["<parts>/positions", "<parts>/normals", "<parts>/recipe", "<dependent layers>/*","skeleton/translations","skeleton/inverse_binds","skeleton/bind_reference"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["edited = kata.body_proportion(ch, driver, layout, {'length_scale': {'thigh': 1.05}})"]);

pub const REPLAY: Replay = Replay {
    membership: Some(membership),
    freeze_error: Some(
        "Cannot freeze a body_proportion member independently. Use controls.targets_m on the driver to pin a joint.",
    ),
    ..Replay::new(SPEC.name, rebuild)
};

fn members(layout: &Layout) -> Result<BTreeSet<SemanticPath>, Error> {
    layout
        .segments
        .iter()
        .flat_map(|s| &s.parts)
        .map(|path| parse(path))
        .collect()
}

fn solution(step: &Step) -> Result<Solution, Error> {
    let settings = frames::settings(step)?;
    if json!(members(&settings.layout)?) != step.stash {
        return Err(input(
            "keep the original bone paths in revise or use body_proportion(..., regroup=True) on the existing driver",
        ));
    }
    settings.solve()
}

fn notes(tree: &PartTree, paths: &BTreeSet<SemanticPath>, solved: &Solution) -> Result<Value, Error> {
    let mut notes = json!({"joints_m": solved.joints, "lengths_m": solved.lengths_m});
    let mut warnings = Vec::new();
    let mut readings = Readings::default();
    for path in paths {
        let mesh = part(tree, path.as_str())?;
        let Some((index, step, adapter)) = connections::binding(mesh) else {
            continue;
        };
        let saved = (adapter.load)(&step.stash).map_err(input)?;
        let mut sources = BTreeMap::new();
        let mut worst = BTreeMap::new();
        for (id, support, point, rest) in saved.contacts() {
            let key = parse(support)?;
            let members = sources
                .entry(support)
                .or_insert_with(|| replay::shared::sources(tree, key, paths));
            let placed = solved.position(path.as_str(), rest);
            for source in members.iter() {
                let target = solved.position(source.as_str(), rest);
                let distance = placed.distance(target);
                let limit = f64::from(f32::EPSILON) * placed.length().max(target.length()).max(1.);
                if distance > limit {
                    let entry = worst
                        .entry((id, support))
                        .or_insert_with(|| (point, distance, source.clone()));
                    if distance > entry.1 {
                        *entry = (point, distance, source.clone());
                    }
                }
            }
        }
        for ((id, support), (point, gap, source)) in worst {
            let name = format!("{path}:{} connection {id} point {point}", step.name(index));
            let issue = if source.as_str() == support {
                let mm = gap * f64::from(kata_model::MM_PER_M);
                readings.check(&format!("{name} layout disagreement"), Status::Fail, 0., mm, "mm");
                format!("Its transforms place {name} and its captured target on {support} {mm:.6} mm apart.")
            } else {
                // A bridge may blend several motions, so the layout alone cannot determine the gap.
                readings.check(
                    &format!("{name} indirect target"),
                    Status::Unknown,
                    0.,
                    Value::Null,
                    "mm",
                );
                format!("{name} may miss its target on {support}, which depends on a different transform on {source}.")
            };
            warnings.push(format!(
                "body_proportion keeps the layout. {issue} Check kata.connections with details=True, \
                 then adjust the controls or use kata.edit_connection to retarget or pause the connection."
            ));
        }
    }
    if !warnings.is_empty() {
        notes["warnings"] = json!(warnings);
        notes["readings"] = json!(readings);
    }
    Ok(notes)
}

fn validate_links(tree: &PartTree, driver: &SemanticPath, step: &Step) -> Result<BTreeSet<SemanticPath>, Error> {
    let paths: BTreeSet<SemanticPath> = typed("proportion members", &step.stash)?;
    for path in &paths {
        if path != driver
            && !tree
                .parts
                .get(path)
                .and_then(|m| m.step(SPEC.name))
                .is_some_and(|s| s.reads.as_slice() == std::slice::from_ref(driver) && s.freeze.is_off())
        {
            return Err(input(format!(
                "{path} lost its body_proportion binding to {driver}. Restore the linked part or bind the original character again."
            )));
        }
    }
    Ok(paths)
}

fn membership(tree: &PartTree, driver: &SemanticPath, prior: &Step, next: &Step) -> Result<Members, Error> {
    let paths = validate_links(tree, driver, prior)?;
    let from = solution(prior)?;
    let to = solution(next)?;
    let notes = notes(tree, &paths, &to)?;
    let unchanged = paths
        .into_iter()
        .filter(|p| {
            let steps = &tree.parts[p].recipe;
            let rest = steps
                .iter()
                .enumerate()
                .find(|(_, s)| s.op == SPEC.name)
                .and_then(|(i, s)| s.before.as_deref().or_else(|| steps[..i].last()?.output.as_deref()));
            to.unchanged(Some(&from), p.as_str(), rest)
        })
        .collect();
    Ok(Members {
        op: SPEC.name,
        unchanged,
        notes,
    })
}

fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let source = if let Some(driver) = step.reads.first() {
        if step.params != json!({}) {
            return Err(input(format!("revise body_proportion controls on {driver}")));
        }
        let root = part(tree, driver.as_str())?;
        root.recipe
            .iter()
            .find(|s| s.op == SPEC.name && s.reads.is_empty())
            .ok_or_else(|| input(format!("missing body_proportion driver on {driver}")))?
    } else {
        step
    };
    let solved = solution(source)?;
    let mesh = solved.apply(path.as_str(), &tree.parts[path]).map_err(input)?;
    let notes = if step.reads.is_empty() {
        notes(tree, &typed("proportion members", &step.stash)?, &solved)?
    } else {
        Value::Null
    };
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

fn rest(
    tree: &PartTree,
    paths: &BTreeSet<SemanticPath>,
    regroup: bool,
    report: &mut Replayed,
) -> Result<(PartTree, replay::timeline::Stages, u64), Error> {
    // Layout coordinates describe rest. Install the first layout below
    // existing poses just as a revision of that layout would run.
    let posed = !regroup
        && paths.iter().any(|p| {
            tree.parts
                .get(p)
                .is_some_and(|m| m.step(crate::recipe::JOINT_POSE).is_some())
        });
    Ok(if let Some(start) = replay::timeline::first(tree).filter(|_| posed) {
        let (base, stages) = replay::timeline::Stages::before_edit(tree, start, report)?;
        (base, stages, start.saturating_sub(1))
    } else {
        (
            tree.clone(),
            replay::timeline::Stages::default(),
            replay::timeline::next(tree),
        )
    })
}

pub fn run(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let driver = parse(args.str("path")?)?;
    let raw: Value = args.json("layout")?;
    let paths = members(&typed("layout", &raw)?)?;
    if !paths.contains(&driver) {
        return Err(input(format!("include driver {driver} among layout segment parts")));
    }
    let regroup: bool = args.json("regroup")?;
    let controls = match args.json_opt::<Controls>("controls")? {
        Some(controls) => controls,
        None if regroup => part(tree, driver.as_str())?
            .step(SPEC.name)
            .map(|s| typed("controls", &s.params["controls"]))
            .transpose()?
            .unwrap_or_default(),
        None => Controls::default(),
    };
    let mut root = Step::new(SPEC.name, json!({"layout":raw,"controls":controls}));
    root.stash = json!(paths);
    let original = tree;
    let mut report = Replayed::default();
    let (base, stages, at) = rest(tree, &paths, regroup, &mut report)?;
    let tree = &base;
    let mut child = Step::new(SPEC.name, json!({}));
    child.reads.push(driver.clone());

    let solved = solution(&root)?;
    let mut group = Members {
        op: SPEC.name,
        unchanged: BTreeSet::new(),
        notes: notes(tree, &paths, &solved)?,
    };
    let value = if regroup {
        regroup::change(tree, &driver, &paths, root, &child, &mut report)?
    } else {
        let mut work = tree.clone();
        if tree.skeleton.is_some() {
            let from = typed("landmarks", &root.params["layout"]["landmarks"])?;
            frames::carry(&mut work, &from, &solved.joints, &root);
        }
        for path in &paths {
            let mesh = part(tree, path.as_str())?;
            if mesh.step(SPEC.name).is_some() {
                return Err(input(format!(
                    "{path} already has body_proportion; revise the driver step"
                )));
            }
            let current = work.parts.get_mut(path).expect("known part");
            let step = if path == &driver { root.clone() } else { child.clone() };
            let label = format!("{path}:{}", step.name(current.recipe.len()));
            if path == &driver {
                report.notes.insert(label.clone(), group.notes.clone());
            }
            if solved.unchanged(None, path.as_str(), Some(mesh)) {
                group.unchanged.insert(path.clone());
            } else {
                *current = solved.apply(path.as_str(), current).map_err(input)?;
                report.rebuilt.push(label);
            }
            replay::timeline::stamp(mesh, current, step, at);
        }
        replay::timeline::Placements::default().advance_group(tree, work, paths.clone(), &mut report, Some(&group))?
    };
    let value = stages.replay(value, &mut report)?;
    let tree = original;
    let mut receipt = Receipt::new(SPEC.name, tree, &value).with("proportion", &group.notes);
    let index = regroup::index(&value, &driver)?;
    let owner = &value.parts[&driver].recipe[index];
    if let Some(selection) = replay::members::describe(tree, &value, driver.as_str(), owner, index)? {
        receipt = receipt.with("selection", selection);
    }
    report.annotate(&mut receipt);
    let dry: Value = args.json("dry_run")?;
    receipt.repeat_with(json!({"path":driver,"layout":raw,"controls":controls,"regroup":regroup,"dry_run":dry}));
    if connections::preview(&dry)? {
        receipt.mode = crate::Mode::Exact;
        receipt.preview = Value::Null;
        receipt.next = receipt.repeat.clone();
        receipt.next["args"]["dry_run"] = json!(false);
        return Ok(Out::edit(
            receipt.into_edit(crate::recipe::pending::previewed(&value, tree)?),
        ));
    }
    Ok(Out::edit(receipt.into_edit(value)))
}
