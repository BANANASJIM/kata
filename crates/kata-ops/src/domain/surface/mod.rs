mod attach;
mod bending;
mod contours;
mod curve;
mod loft;
mod nearest;
mod offset;
mod patch;
mod probes;
mod rays;
mod relief;
mod response;
mod spans;
mod strip;
mod subd;
mod visibility;

pub use attach::{attach, clearance, follow};
pub use strip::profile;

use glam::Vec3;
use kata_garment::Pattern;
use kata_garment::fit::{self, Contact, Solve};
use kata_kernel::{Pose, surface};
use kata_lib::blend::Joints;
use kata_lib::panels::sheet_normals;
use kata_lib::section::section;
use kata_model::{EDIT_TY, JSON_TY, Mesh, Morph, MorphBind, SemanticPath, Ty};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::recipe::{append, attached, defaults, defaults_used, flatten, generated};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::typed;
use crate::{Edit, Error, OpSpec, PartTree, Receipt, generation_receipt, input, insert_part, parse, part};

pub const SECTION: OpSpec = op(
    "surface_section",
    "Slice a bind mesh into segments {face, points} and sample all radial hits in meters.",
    &[
        CHARACTER,
        PATH,
        param(
            "plane",
            "{origin, normal, optional region, optional rays: [[x,y,z],...]}. Directions project into the \
             plane. radii lists sorted nonnegative distances per ray, [] on a miss. On-plane vertices count as \
             positive, coplanar faces are skipped.",
        )
        .of(Ty::Object("Plane"))
        .unit("m"),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["cut = kata.surface_section(character, 'body', {'origin':[0,1,0], 'normal':[0,1,0], 'rays':[[0,0,1]]})"]);

pub const PANELS: OpSpec = op(
    "surface_panels",
    "Build a custom mesh from your own grids of 3D points, in any number of states, as one Part with face regions, \
     UV islands, seams and optional lining. Receipt charts {start, rows, columns} locate each grid in positions and morphs.",
    &[
        CHARACTER,
        PATH,
        param(
            "pattern",
            "{panels: {NAME: {rows: points [R,C,3] or band: {points, width, offset}, states, closed, flip, \
             mirror, columns, uvs, normals, joint}}, \
             seams, thickness, layer, material, hair, body, region, blend}. Give rows or a band. Down cross \
             across faces out, flip turns it in. states {NAME: points [R,C,3]} gives the same grid elsewhere. \
             Each becomes a morph with normals and an expression of that name on this part. Panels without it hold still. closed joins \
             the last column to the first. mirror negates X and keeps faces out and UVs as given. joint binds a panel \
             to a joint, by its name or the standard name mapped to it, or to a {from, to, amount} mix of two. amount \
             is a scalar or a flat list. Without body weights or blend, give every panel a joint or none. \
             Samples within 1 um of each other in every state share one point ID and normal, and stay split where only some \
             states touch. Optional columns resamples each polyline at equal arc intervals, or sets band \
             resolution (default 2). Band projects centers and samples on body by winding, width and offset \
             scalar or per center. Optional uvs (V down the image) and normals hold a vector per point, as a grid \
             or flat. uvs, normals and amount count the points after columns. UVs that run around a closed panel \
             need one more column, where the image ends at the seam. Each seam is \
             two {panel, edge: left|right|top|bottom, range: optional inclusive [start,end]} with equal \
             counts. Reverse indices to flip. Joined positions average, UVs stay split. Positive thickness \
             adds inward lining and boundary rim. hair writes _HAIR_FLOW along columns in UV space. Optional \
             body transfers weights and anchors for follow. Optional blend as garment_shell, per exterior \
             vertex in sorted panel order, first coincident sample wins.",
        )
        .of(Ty::Object("Pattern"))
        .defaults(pattern_defaults)
        .unit("m"),
    ],
    &["<path>/*", "relations/attachments", "mapping/expressions"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "edit = kata.surface_panels(character, 'cloth.sleeve', {'material': 'cotton', 'panels': {'cuff.L': {'rows': \
             ring, 'states': {'flared': wide}, 'uvs': uvs, 'closed': True, 'joint': 'hand.L'}}})",
    "edit = kata.surface_panels(character, 'cloth.panel', {'panels': {'front': {'rows': rows}}, \
             'body': 'body', 'thickness': 0.001})",
]);

fn pattern_defaults() -> Value {
    let mut out = defaults::<Pattern>(&json!({"panels":{}}));
    out["panels"]["*"] = defaults::<kata_lib::panels::Panel>(&json!({}));
    out
}

pub fn surface_section(tree: &PartTree, path: &str, raw: &Value) -> Result<Value, Error> {
    let plane = typed("plane", raw)?;
    Ok(json!(section(part(tree, path)?, &plane).map_err(Error::Input)?))
}

pub fn surface_panels(tree: &PartTree, path: &str, raw: &Value) -> Result<Edit, Error> {
    let pattern: Pattern = typed("pattern", raw)?;
    let target = parse(path)?;
    if pattern.body.as_ref() == Some(&target) {
        return Err(Error::Input("use a separate path for the attachment surface".into()));
    }
    let body = pattern.body.as_ref().map(|p| part(tree, p.as_str())).transpose()?;
    let (mesh, charts) =
        kata_garment::panels(body, Joints::of(tree), &pattern).map_err(|e| Error::Input(format!("{path}: {e}")))?;
    let base = attached(tree.clone(), &target, pattern.body.as_ref());
    let loose = mesh.weights.is_none() && tree.skeleton.is_some();
    let mut edited = generated(base, target.clone(), mesh, &PANELS, &pattern)?;
    drive(&mut edited, &target);
    let mut receipt = generation_receipt(PANELS.name, tree, &edited, path, "pattern", raw)?.with("charts", charts);
    if loose {
        receipt.warnings.push(format!(
            "{path} follows no joint and stays behind when the character moves. Give its panels a joint or a skinned body"
        ));
    }
    let later = tree
        .parts
        .get(&target)
        .map_or(&[][..], |old| old.recipe.get(1..).unwrap_or_default());
    if !later.is_empty() {
        let steps: Vec<_> = (1..).zip(later).map(|(index, step)| step.name(index)).collect();
        receipt.warnings.push(format!(
            "{path}: replaced a part with later steps {}. Use revise to change the pattern and keep them",
            steps.join(", ")
        ));
    }
    Ok(receipt.into_edit(edited))
}

/// Each morph answers to the expression of its name. Binds to morphs the part no longer has go.
fn drive(tree: &mut PartTree, part: &SemanticPath) {
    let PartTree { parts, mapping, .. } = tree;
    let (mesh, expressions) = (&parts[part], &mut mapping.expressions);
    let local = |bind: &MorphBind| bind.part == *part;
    expressions.retain(|_, binds| {
        let empty = binds.is_empty();
        binds.retain(|bind| !local(bind) || mesh.morphs.iter().any(|(name, _)| *name == bind.morph));
        empty || !binds.is_empty()
    });
    for (name, _) in &mesh.morphs {
        let binds = expressions.entry(name.clone()).or_default();
        if !binds.iter().any(local) {
            binds.push(MorphBind {
                part: part.clone(),
                morph: name.clone(),
                weight: 1.0,
            });
        }
    }
}

macro_rules! contacts {
    () => {
        "contacts is a list of {part, optional region, side: closed (default, open gives \
             unknown)|normal|reverse|unsigned, clearance: minimum gap (default 0), reach: optional \
             max nearest distance}. normal and reverse use the closest triangle's oriented plane, \
             local evidence only. reach excludes gap samples, never crossings."
    };
}

pub const REVIEW: OpSpec = op(
    "surface_review",
    "Measure bind or posed fit. Each frame reports strict crossings, minimum gap at vertices and \
     centroids, unknown samples and absolute principal strain relative to bind (p95, max, face).",
    &[
        CHARACTER,
        PATH,
        param(
            "review",
            concat!(
                "{poses: optional list as in pose, contacts: optional list}. Omit poses to measure bind. ",
                contacts!()
            ),
        )
        .of(Ty::Object("SurfaceReview"))
        .unit("m, strain as fraction"),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "audit = kata.surface_review(character, 'skirt', {'contacts':[{'part':'body','side':'normal'}], \
             'poses':kata.default_poses()['poses']})",
]);

pub const SETTLE: OpSpec = op(
    "surface_settle",
    "Project a sheet against frozen surfaces in list order. Edit bind or add a named corrective morph \
     for one pose. Inspect before and after even when constraints conflict.",
    &[
        CHARACTER,
        PATH,
        param(
            "settings",
            concat!(
                "{solve: {iterations, contacts, mobility, initial, weld, centroids, stretch, bend, tether}, pose, morph}. \
             Give both pose and new morph name or neither. Apply the pose in the receipt to see the corrective. mobility is scalar or per \
             vertex, 0 pins, default 1. Each iteration projects rest edges (stretch 1), opposite vertices \
             (bend 0), pulls toward input (tether 0) then projects vertex contacts. Coefficients in [0,1]. \
             weld (true) moves equal bind positions together. centroids (false) also projects face centers. \
             Optional initial positions [N,3] in the measured frame seed the solve. Self crossings are measured only. ",
                contacts!()
            ),
        )
        .of(Ty::Object("SurfaceSettle"))
        .defaults(solve_defaults)
        .unit("m"),
    ],
    &[
        "<path>/positions",
        "<path>/normals",
        "<path>/morphs/*",
        "<path>/attributes/_OFFSET",
        "<path>/recipe",
    ],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["edit = kata.surface_settle(character, 'skirt', \
             {'solve':{'iterations':20,'contacts':[{'part':'body','side':'normal','clearance':0.003}]}})"]);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Audit {
    poses: Option<Vec<Pose>>,
    #[serde(default)]
    contacts: Vec<Contact>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    solve: Solve,
    pose: Option<Pose>,
    morph: Option<String>,
}

fn solve_defaults() -> Value {
    defaults::<Settings>(&json!({"solve":{"iterations":0,"contacts":[]}}))
}

pub fn surface_review(tree: &PartTree, path: &str, raw: &Value) -> Result<Value, Error> {
    let audit: Audit = typed("review", raw)?;
    let rest = part(tree, path)?;
    let mut frames = Vec::new();
    let poses = audit
        .poses
        .map_or_else(|| vec![None], |poses| poses.into_iter().map(Some).collect());
    for pose in &poses {
        let current = crate::posed(tree, pose.as_ref())?;
        let colliders = crate::colliders(&current, path, &audit.contacts)?;
        let report = fit::review(rest, part(&current, path)?, &colliders).map_err(input)?;
        let mut row = json!(report);
        row["pose"] = json!(pose.as_ref().map(|p| &p.name));
        frames.push(row);
    }
    Ok(json!({"path":path,"contacts":audit.contacts,"frames":frames}))
}

fn update_offsets(tree: &PartTree, path: &str, mesh: &mut Mesh) -> Result<(), Error> {
    if let Some(rows) = surface::anchors(mesh)
        && let Some(link) = tree.relations.attachments.iter().find(|a| a.part.as_str() == path)
    {
        let base = part(tree, link.surface.as_str())?;
        let anchors: Vec<_> = rows.iter().map(|r| r.0).collect();
        let offsets = anchors
            .iter()
            .zip(mesh.positions.iter())
            .map(|(&a, &p)| surface::offset(base, a, p.into()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(input)?;
        mesh.attributes.extend(surface::attachments(&anchors, &offsets));
    }
    Ok(())
}

pub fn surface_settle(tree: &PartTree, path: &str, raw: &Value) -> Result<Edit, Error> {
    let settings: Settings = typed("settings", raw)?;
    let rest = part(tree, path)?;
    let key = parse(path)?;
    if settings.pose.is_some() != settings.morph.is_some() {
        return Err(input("give both pose and morph or neither"));
    }
    let current = crate::posed(tree, settings.pose.as_ref())?;
    let initial = part(&current, path)?;
    let contacts = crate::colliders(&current, path, &settings.solve.contacts)?;
    let before = fit::review(rest, initial, &contacts).map_err(input)?;
    let mut mesh = fit::settle(rest, initial, &contacts, &settings.solve).map_err(input)?;
    let delta: Vec<_> = mesh
        .positions
        .iter()
        .zip(initial.positions.iter())
        .map(|(&a, &b)| Vec3::from(a) - Vec3::from(b))
        .collect();
    let max_move = delta.iter().map(|v| v.length()).fold(0.0, f32::max);
    let mut corrected = settings.pose.clone();
    if let (Some(pose), Some(name)) = (&mut corrected, &settings.morph) {
        if rest.morphs.iter().any(|(m, _)| m == name) {
            return Err(input(format!("morph {name} exists, give a new name")));
        }
        let positions = kata_kernel::corrective::unskin(&current, rest, &delta).map_err(input)?;
        mesh = rest.clone();
        mesh.morphs.push((
            name.clone(),
            Morph {
                positions,
                normals: None,
            },
        ));
        pose.morphs.push(MorphBind {
            part: key.clone(),
            morph: name.clone(),
            weight: 1.0,
        });
    } else if max_move > 0.0 {
        mesh.normals = Some(sheet_normals(&mesh.positions, &mesh.indices).0.into());
        update_offsets(tree, path, &mut mesh)?;
    }
    if mesh != *rest {
        mesh.recipe.clone_from(&rest.recipe);
        append(&mut mesh, SETTLE.name, json!({"path":path,"settings":settings}));
    }
    let edited = insert_part(tree.clone(), key, mesh)?;
    let actual = crate::posed(&edited, corrected.as_ref())?;
    let after = fit::review(rest, part(&actual, path)?, &contacts).map_err(input)?;
    let mut receipt = Receipt::new(SETTLE.name, tree, &edited)
        .with("pose", corrected)
        .with("max_move_m", max_move)
        .with("before", before)
        .with("after", &after);
    flatten("settings", &defaults_used(raw, &json!(settings)), &mut receipt.defaults);
    if after.unresolved() {
        receipt.warnings.push(format!(
            "{path}: inspect after for residual crossings, gaps or unknown samples"
        ));
    }
    if settings.pose.is_some() {
        receipt
            .warnings
            .push("position corrective only, apply the pose in the receipt explicitly".into());
    }
    Ok(receipt.into_edit(edited))
}

fn run_panels(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let pattern: Value = args.json("pattern")?;
    surface_panels(args.character("character")?, args.str("path")?, &pattern).map(crate::Out::edit)
}

fn run_section(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let plane: Value = args.json("plane")?;
    surface_section(args.character("character")?, args.str("path")?, &plane).map(|report| crate::Out::json(&report))
}

fn run_review(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let review: Value = args.json("review")?;
    surface_review(args.character("character")?, args.str("path")?, &review).map(|report| crate::Out::json(&report))
}

fn run_settle(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let settings: Value = args.json("settings")?;
    surface_settle(args.character("character")?, args.str("path")?, &settings).map(crate::Out::edit)
}

fn run_strip(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let rows: Vec<Vec<[f32; 3]>> = args.json("rows")?;
    let v = args.f32("v")?;
    if v.shape.len() != 1 {
        return Err(Error::Input(format!("v needs shape (N); got {:?}", v.shape)));
    }
    crate::geometry::strip(&rows, &v.values).map(|part| crate::Out::Part(Box::new(part)))
}

fn run_profile(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let count: usize = args.json("count")?;
    let values = profile(&args.json("value")?, count)?;
    Ok(crate::Out::F32(crate::Array {
        values,
        shape: vec![count],
    }))
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "surface",
    summary: "build, slice, settle and measure surface sheets, and keep parts on surfaces",
    replays: &[
        crate::recipe::replay::Replay::new(subd::FAIR.name, subd::replay_fair),
        patch::generator(loft::LOFT.name),
        offset::layer(offset::OFFSET.name),
        offset::layer(offset::SHELL.name),
        patch::generator(patch::SWEEP.name),
        patch::generator(patch::COONS.name),
        patch::generator(patch::BLEND.name),
        crate::recipe::replay::Replay::new(PANELS.name, crate::recipe::replay::call)
            .start()
            .attaches("/pattern/body")
            .apply(|tree, path, _| {
                drive(tree, path);
                Ok(None)
            }),
    ],
    ops: &[
        crate::Op::new(strip::STRIP, run_strip),
        crate::Op::new(strip::PROFILE, run_profile),
        crate::Op::new(curve::SAMPLE, curve::run_sample),
        crate::Op::new(curve::FIT, curve::run_fit),
        crate::Op::new(loft::BASIS, loft::run_basis),
        crate::Op::new(relief::SPEC, relief::run_relief),
        crate::Op::new(loft::LOFT, loft::run_loft),
        crate::Op::new(offset::OFFSET, offset::run_offset),
        crate::Op::new(offset::SHELL, offset::run_shell),
        crate::Op::new(patch::SWEEP, patch::run_sweep),
        crate::Op::new(patch::COONS, patch::run_coons),
        crate::Op::new(patch::BLEND, patch::run_blend),
        crate::Op::new(patch::INSPECT, patch::run_inspect),
        crate::Op::new(PANELS, run_panels),
        crate::Op::new(SECTION, run_section),
        crate::Op::new(rays::SPEC, rays::run_rays),
        crate::Op::new(nearest::SPEC, nearest::run_nearest),
        crate::Op::new(visibility::SPEC, visibility::run_visibility),
        crate::Op::new(response::SPEC, response::run_response),
        crate::Op::new(bending::SPEC, bending::run_bending),
        crate::Op::new(probes::SPEC, probes::run_probes),
        crate::Op::new(spans::SPEC, spans::run_spans),
        crate::Op::new(contours::SPEC, contours::run_contours),
        crate::Op::new(REVIEW, run_review),
        crate::Op::new(SETTLE, run_settle),
        crate::Op::new(subd::CAGE_ROWS, subd::run_cage),
        crate::Op::new(subd::EVALUATE, subd::run_evaluate),
        crate::Op::new(subd::FIT, subd::run_fit),
        crate::Op::new(subd::FAIR, subd::run_fair),
        crate::Op::new(subd::MEASURE, subd::run_measure),
        crate::Op::new(attach::ATTACH, attach::run_attach),
        crate::Op::new(attach::FOLLOW, attach::run_follow),
        crate::Op::new(attach::CLEARANCE, attach::run_clearance),
    ],
};
