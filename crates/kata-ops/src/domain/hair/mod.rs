//! Named sheets retain a replayable layout even after a batch of edits.
mod cards;
mod handles;
pub mod review;

pub use cards::hair_cards;
use kata_hair::sheet::{Batch, Built, Fan, Lock, Mass, Style};
use kata_model::{EDIT_TY, OpSpec, Ty};
use serde_json::{Value, json};

use crate::recipe::{attached, defaults, defaults_used, flatten, generated, replay};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::typed;
use crate::{Edit, Error, PartTree, Receipt, input, parse, part};

pub const LAYOUT: OpSpec = op(
    "hair_layout",
    "Loft editable two-rail locks into one hair sheet with one region and UV island per ID. \
     Optionally start with masses or a fan. The recipe step stores the expanded controls.",
    &[
        CHARACTER,
        PATH,
        param(
            "style",
            "{scalp: {center, radii}, head: optional joint for local coordinates and rigid binding, \
             material, layer, steps per interval, columns, locks: {ID: {left, right, tip, tip_span, thickness, ridge, bulge, tilt, \
             uv: [u0,v0,u1,v1], frozen}}, forks: [[a,b,k],...], masses, fan}. Each rail is an equal-length list \
             of XYZ controls. Control 0 is a scalp root in radii from center. Others and the \
             tip are head-local (bind world if no head). tip_span is the full right-minus-left XYZ vector \
             centered on tip (zero for a point). Down cross across faces out. Positive thickness in m adds \
             a separate inner wall with parabolic gap, limited to 1/4 local width and zero at the end. \
             Use at least three columns. bulge is rise / \
             width. Optional ridge adds an XYZ midpoint offset in m per rail control. _HAIR_FLOW is \
             UV direction along arc length. _HAIR_HIGHLIGHT is a bind tangent \
             across the flow, tilt toward the tip. Fork joins a.right to b.left through control k \
             inclusive, a wins unless b is frozen. Optional masses: {ID: {stroke: [[x,y,z,full width],...], tip: XYZ, \
             tip_span, thickness, roll: degrees or one per stroke point, bulge, uv}}. Stroke, tip and tip_span in scalp radii. Width is \
             perpendicular to the front projection (+X for downward flow, +X for axial flow), rolled around \
             the 3D tangent before scaling by radii. Explicit locks override masses, then fan. \
             Optional fan {count, arc: azimuth [from,to] from +Z \
             toward +X, crown: scalp point, sweep: degrees, split: height at fork, hem: tip height, \
             flare: extra radius, uv, bulge}. Heights in scalp radii. Give scalar or count values (count+1 for \
             split). IDs fan.0 onward, explicit locks override. Receipt charts and inner locate row-major outer and inner vertices.",
        )
        .of(Ty::Object("HairStyle"))
        .defaults(style_defaults)
        .unit("m, degrees, scalp radii"),
    ],
    &["<path>/*", "relations/attachments"],
)
.returns(EDIT_TY)
.errors(&["invalid_input"])
.examples(&[
    "hair = kata.hair_layout(character, 'hair.bob', {'scalp': scalp, 'fan': {'count': 12, 'split': 0.2, 'hem': -0.6}})",
]);

pub const EDIT: OpSpec = op(
    "hair_edit",
    "Edit hair_layout controls in order, resample changed locks, refresh sheet normals and flow. \
     Read receipt['rebuilt'] for resampled IDs, recipe for the new layout and replay.notes for hand edits by lock, wall and rail station. \
     Manual joints and weights persist on the same grid. Changing row counts or adding or removing walls restores the layout skin and reports a loss.",
    &[
        CHARACTER,
        PATH,
        param(
            "batch",
            "{edits: [{id, range: [first,last], set, delta, freeze: bool}], relayout: {fan, masses, locks} as in \
             hair_layout}. set then delta each take {tip: XYZ, tip_span: XYZ, thickness: m, left: XYZ, right: XYZ, ridge: XYZ, width: full span, \
             depth: midpoint Z, bulge: rise / width, tilt: degrees}. Range selects rail controls inclusive, \
             default all except root. Use [0,0] for scalp root XYZ. Width and depth follow edge edits. \
             Tip, tip_span, thickness, bulge, tilt, freeze apply to the lock. Shared edges update both locks. Freeze protects \
             against relayout, explicit edits still work. To hold one lock through revise and hair_edit, \
             use revise(character, path, 'hair_layout#0', freeze={'region': id}). Use freeze=False to release. \
             Relayout runs last on existing IDs and \
             keeps their fork graph. Use hair_layout for new IDs.",
        )
        .of(Ty::Object("HairBatch"))
        .defaults(batch_defaults)
        .unit("m, degrees, scalp radii"),
    ],
    &["<path>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["edit = kata.hair_edit(hair, 'hair.bob', {'edits': [{'id': 'fan.0', 'delta': {'tip': [0, 0.008, 0]}}]})"]);

fn fan_defaults() -> Value {
    defaults::<Fan>(&json!({"count":0,"split":0,"hem":0}))
}

fn style_defaults() -> Value {
    let mut style = defaults::<Style>(&json!({"scalp":{"center":[0,0,0],"radii":[1,1,1]}}));
    style["locks"]["*"] = defaults::<Lock>(&json!({"left":[],"right":[],"tip":[0,0,0]}));
    style["masses"]["*"] = defaults::<Mass>(&json!({"stroke":[],"tip":[0,0,0]}));
    style["fan"] = fan_defaults();
    style
}

fn batch_defaults() -> Value {
    let mut batch = defaults::<Batch>(&json!({}));
    batch["relayout"]["fan"] = fan_defaults();
    let mut style = style_defaults();
    batch["relayout"]["masses"] = style["masses"].take();
    batch["relayout"]["locks"] = style["locks"].take();
    batch
}

fn finish(
    tree: &PartTree,
    path: &str,
    style: &Style,
    built: Built,
    previous: Option<&Style>,
    used: &Value,
) -> Result<Edit, Error> {
    let key = parse(path)?;
    let mut value = generated(
        attached(tree.clone(), &key, None),
        key.clone(),
        built.mesh,
        &LAYOUT,
        style,
    )?;
    let mut lost_skin = false;
    if let Some(prior) = previous
        && let Some(old) = tree.parts.get(&key)
        && old.step(LAYOUT.name).is_some_and(|s| s.params["skin_override"] == true)
    {
        let mesh = value.parts.get_mut(&key).expect("generated hair");
        if style.same_grid(prior) && old.positions.len() == mesh.positions.len() {
            mesh.joints.clone_from(&old.joints);
            mesh.weights.clone_from(&old.weights);
            std::sync::Arc::make_mut(mesh.recipe.last_mut().expect("generated step")).params["skin_override"] =
                json!(true);
        } else {
            lost_skin = true;
        }
    }
    let (op, key) = if previous.is_some() {
        (EDIT.name, "batch")
    } else {
        (LAYOUT.name, "style")
    };
    let mut receipt = Receipt::new(op, tree, &value)
        .with("charts", built.charts)
        .with("inner", built.inner)
        .with("rebuilt", &built.rebuilt);
    receipt
        .readings
        .effect("rebuilt locks", built.requested, built.rebuilt, "lock IDs");
    if lost_skin {
        receipt.losses.push(format!(
            "{path}: different chart samples, reverted custom skin to the layout binding"
        ));
    }
    flatten(key, used, &mut receipt.defaults);
    Ok(receipt.into_edit(value))
}

pub fn layout(tree: &PartTree, path: &str, raw: &Value) -> Result<Edit, Error> {
    let mut style: Style = typed("style", raw)?;
    let used = defaults_used(raw, &json!(style));
    style.resolve().map_err(input)?;
    let built = style.build(tree.skeleton.as_ref(), None).map_err(input)?;
    let mut result = finish(tree, path, &style, built, None, &used)?;
    result.receipt.repeat_with(json!({"path":path,"style":raw}));
    Ok(result)
}

pub fn edit(tree: &PartTree, path: &str, raw: &Value) -> Result<Edit, Error> {
    let batch: Batch = typed("batch", raw)?;
    let mesh = part(tree, path)?;
    let key = parse(path)?;
    let edits = replay::local_edits(mesh, LAYOUT.name);
    let mut base = replay::rewind(
        tree,
        &key,
        mesh.recipe.len() - edits.len(),
        &mut replay::Replayed::default(),
    )?;
    base.material.clone_from(&mesh.material);
    base.layer = mesh.layer;
    let source = base
        .top()
        .filter(|src| src.op == LAYOUT.name)
        .ok_or_else(|| input(format!("{path}: edit the hair_layout value before baking or binding")))?;
    let old: Style = typed("source.style", &source.params["style"])?;
    let (style, built) = old.edited(&batch, &base, tree.skeleton.as_ref()).map_err(input)?;
    let mut edit = finish(
        tree,
        path,
        &style,
        built,
        Some(&old),
        &defaults_used(raw, &json!(batch)),
    )?;
    edit.value = replay::reapply(edit.value, &key, mesh, edits, &mut edit.receipt)?;
    edit.receipt.refresh(tree, &edit.value);
    edit.receipt.repeat_with(json!({"path":path,"batch":raw}));
    Ok(edit)
}

fn run_layout(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let style: Value = args.json("style")?;
    layout(args.character("character")?, args.str("path")?, &style).map(crate::Out::edit)
}

fn run_edit(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let batch: Value = args.json("batch")?;
    edit(args.character("character")?, args.str("path")?, &batch).map(crate::Out::edit)
}

fn run_cards(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let group: Value = args.json("group")?;
    hair_cards(args.character("character")?, args.str("path")?, &group).map(crate::Out::edit)
}

fn run_review(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let review = crate::review::Arguments::read(args)?;
    let request = review.request(args.character_opt("reference")?);
    let mode = args.str("mode")?;
    review::review(args.character("character")?, args.str("path")?, mode, &request).map(crate::Out::picture)
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "hair",
    summary: "editable hair sheets and hair cards",
    replays: &[
        replay::Replay {
            charts: Some(handles::CHARTS),
            describe: Some(|picked, step, out| Some(handles::describe(picked, step, out))),
            freezes: Some(handles::freezes),
            hand_skin: Some("skin_override"),
            ..replay::Replay::new(LAYOUT.name, replay::call).start().takes(&["style"])
        },
        replay::Replay {
            describe: Some(|picked, step, _| Some(handles::card(picked, step))),
            ..replay::Replay::new(cards::HAIR.name, replay::call)
                .start()
                .takes(&["group"])
                .reads(|step| replay::named(step, "/group/surface/part"))
        },
    ],
    ops: &[
        crate::Op::new(cards::HAIR, run_cards),
        crate::Op::new(LAYOUT, run_layout),
        crate::Op::new(EDIT, run_edit),
        crate::Op::new(review::SPEC, run_review),
    ],
    data: &[],
};
