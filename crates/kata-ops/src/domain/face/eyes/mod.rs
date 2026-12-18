#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::suboptimal_flops
)]
//! Layered eyes: iris, pupil, highlights, sclera, lids and lashes, each a part that follows the face.
mod assemble;
mod ball;
mod binding;
mod brow;
mod clearance;
mod data;
mod fit;
mod frame;
mod gaze;
mod ink;
mod layers;
mod local;
mod material;
mod math;
pub(super) mod measure;
mod motion;
mod opening;
mod patch;
mod rim;
mod setup;
mod support;
mod surfaces;
pub(super) use fit::{FIT, run_fit};
pub(super) use gaze::{GAZE, run_gaze};
pub(super) use setup::{RIG, RIG_REPLAY, run_rig};
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::recipe::replay::{self, Ran, Replay, Replayed};
use crate::recipe::{defaults_used, flatten, stamp};
use crate::spec::{CHARACTER, op, param};
use crate::{Args, Error, Out, Receipt, input, insert_part, parse, with_material};
use data::{Data, data};

const FACE: kata_model::Param = param("face", "The head face part. None uses the bundled path.")
    .of(Ty::Str)
    .optional()
    .keyword();
const DESIGN: kata_model::Param = param(
    "design",
    "A new eye names its construction: pass a preset's design from eye_presets(), anatomy for a generated \
    white (null for the moving white), or support {parts, pivot} for parts of your own that the lids close over. \
    support.pivot is [out, up, forward] in opening widths about the opening center on the rim plane, \"joint\" \
    to keep the mapped eye joints, or omitted for the center of the sphere that best fits the support. Support parts turn with \
    an eye where they are skinned to its joint. An installed rig takes sparse overrides. corner_recess and ball_depth use horizontal eye center spacing, \
    toe_out uses degrees, lid_follow has upper and lower pitch gains. Other lengths use opening widths. \
    blink_corners gives full closure shifts [inner, outer] along Y. blink_arc and lower_blink_arc \
    give upper and lower mid-blink shifts along Y. lid_poses shapes wide, squint, angry and sad \
    [upper, lower, upper tilt] and smile and wink lifts in fractions of the local lid gap. \
    brow sets height, width, thickness, arch and tilt in opening widths. \
    Trace contour.upper and lower inner to outer about the opening center, +Y up. Optional contour.recess \
    holds matching upper and lower depths back from the inner corner. Glints use iris radii. \
    Optional anatomy fits a convex white under the lids. lid_radius sets curvature, lid_pitch (degrees) \
    turns an untraced support about the corners. corner_forward advances untraced corners. lid_flare tucks the \
    inner wall under each lid up to the edge of the white. sclera_depth and iris_depth are radial \
    setbacks before shaping the optics. iris_flatten blends from the curved patch (0) to its tangent \
    plane (1) before iris_recess and concavity. iris_side_wrap [inner, outer] returns each side over \
    a fraction of the iris radius. iris_slope adds tilt [dz/out, dz/up]. pivot [out, up, \
    forward] about the opening center on the fitted rim plane defaults to the center of curvature.",
)
.of(Ty::Object("EyeDesign"))
.optional()
.keyword();

pub(super) const SPEC: OpSpec = op(
    "eye_layers",
    "Install eye_rig and generate paired layers from the face openings. Iris, pupil, cornea and highlights \
     follow the eye joints. With anatomy the white stays with the head. Lashes sweep with the lids. \
     Layers use <prefix>.<layer> with a region eye.<side>.<layer> per eye (default brows use brow with brow.L/R), UVs, skin \
     and the face's morphs carried over, and the material eyes.<layer>. The openings come from the \
     face's eye.<side>.inner and outer corner landmarks on its open boundary. The step reads the face, so \
     revising the head rebuilds the layers and keeps hand edits",
    &[
        CHARACTER,
        param(
            "prefix",
            "the part path the layers go under; None is the bundled prefix",
        )
        .of(Ty::Str)
        .optional()
        .keyword(),
        FACE,
        DESIGN,
        param(
            "groups",
            "optics (iris, pupil, cornea, highlight), socket (sclera, lid, lid_shadow) ink (lashes, line) and brows to \
             generate. None rebuilds all groups and updates the shared rig. With an existing rig, a group \
             override is local to its layers. Use eye_rig for shared changes. Existing parts of a chosen group \
             the design no longer makes are removed",
        )
        .of(Ty::List(&Ty::Choice(&["optics", "socket", "ink", "brows"])))
        .optional()
        .keyword(),
        param(
            "materials",
            "{layer: material name} to take a layer's material from an existing one; others get a flat default",
        )
        .of(Ty::Map(&Ty::Str))
        .optional()
        .keyword(),
    ],
    &[
        "<face>/*",
        "<prefix>.<layer>/*",
        "brow/*",
        "materials/*",
        "skeleton/*",
        "mapping/*",
    ],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "bundled_data"])
.examples(&[
    "start = kata.eye_presets()['eyes/start']['design']\nedit = kata.eye_layers(character, design=start)",
    "edit = kata.eye_layers(character, groups=['optics'], design={'iris_width': 0.6})",
]);

pub(super) const PRESETS: OpSpec = op(
    "eye_presets",
    "The bundled eye presets by name, each {description, design}. A preset is data: pass its design, \
     edited or whole, to eye_rig, eye_layers or eye_fit",
    &[],
    &[],
)
.returns(kata_model::JSON_TY)
.errors(&["bundled_data"])
.examples(&["design = kata.eye_presets()['eyes/start']['design']"]);

pub(super) fn run_presets(_: &Args<'_>) -> Result<Out, Error> {
    Ok(Out::json(&json!(data::presets()?)))
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Request {
    path: Option<String>,
    prefix: Option<String>,
    face: Option<String>,
    design: Option<Value>,
    /// The shared design the layer was built on, to reinstall when its face has lost the rig.
    rig: Option<Value>,
    groups: Option<Vec<String>>,
    materials: BTreeMap<String, String>,
}

impl Request {
    fn layer_path(&self, data: &Data, role: &str) -> Result<SemanticPath, Error> {
        let prefix = self.prefix.as_deref().unwrap_or(&data.prefix);
        if role == "brow" && prefix == data.prefix {
            parse(role)
        } else {
            parse(&format!("{prefix}.{role}"))
        }
    }

    fn read(args: &Args<'_>) -> Result<Self, Error> {
        Ok(Self {
            path: None,
            prefix: args.str_opt("prefix")?.map(str::to_owned),
            face: args.str_opt("face")?.map(str::to_owned),
            design: args.json_opt("design")?,
            rig: None,
            groups: args.json_opt("groups")?,
            materials: args.json_opt("materials")?.unwrap_or_default(),
        })
    }
}

fn joint(tree: &PartTree, name: &str) -> Result<u16, Error> {
    let target = tree.mapping.bones.get(name).map_or(name, String::as_str);
    tree.skeleton
        .as_ref()
        .and_then(|skeleton| skeleton.names.iter().position(|n| n == target))
        .and_then(|at| u16::try_from(at).ok())
        .ok_or_else(|| input(format!("expected a mapped {name} joint")))
}

fn selected<'a>(
    tree: &PartTree,
    data: &'a Data,
    request: &Request,
) -> Result<(BTreeSet<String>, BTreeSet<&'a str>), Error> {
    let mut groups: BTreeSet<String> = request
        .groups
        .clone()
        .unwrap_or_else(|| data.groups.keys().cloned().collect())
        .into_iter()
        .collect();
    if groups.is_empty() {
        return Err(input("choose eye groups from optics, socket, ink, brows"));
    }
    if let Some(unknown) = groups.iter().find(|g| !data.groups.contains_key(*g)) {
        return Err(input(format!(
            "unknown eye group {unknown}; groups: optics, socket, ink, brows"
        )));
    }
    if request.groups.is_none() && brow::authored(tree, &request.layer_path(data, "brow")?) {
        groups.remove("brows");
    }
    let roles: BTreeSet<&str> = groups
        .iter()
        .flat_map(|g| &data.groups[g])
        .map(String::as_str)
        .collect();
    if let Some(unknown) = request.materials.keys().find(|r| !roles.contains(r.as_str())) {
        return Err(input(format!("unknown eye layer {unknown} for the chosen groups")));
    }

    Ok((groups, roles))
}

#[derive(Debug, Default)]
struct FitReport {
    readings: crate::receipt::Readings,
    warnings: Vec<String>,
}

fn clearance_mm(mm: f64) -> String {
    if mm < 0.001 {
        "less than 0.001".to_owned()
    } else {
        format!("{mm:.3}")
    }
}

impl FitReport {
    fn setback(&mut self, eye: &frame::Eye<'_>) {
        let side = eye.o.side;
        let mm = eye.clearance.setback * eye.o.width * f64::from(kata_model::MM_PER_M);
        if mm > 0. {
            self.readings.effect(&format!("eye.{side} skin setback"), 0, mm, "mm");
            let distance = clearance_mm(mm);
            let reason = if eye.clearance.for_iris {
                "flattened iris clearance"
            } else {
                "skin clearance"
            };
            self.warnings.push(format!(
                "eye.{side} white and optics moved back {distance} mm for {reason}. Check the depth in profile."
            ));
        }
    }

    fn deviation(&mut self, eye: &frame::Eye<'_>) {
        if eye.support.ahead().is_some() {
            let mm = eye.support.deviation * eye.o.width * f64::from(kata_model::MM_PER_M);
            self.readings
                .effect(&format!("eye.{} support surface deviation", eye.o.side), 0, mm, "mm");
        }
    }

    fn iris(&mut self, eye: &frame::Eye<'_>) {
        let [samples, rings] = eye.t.disk.iris;
        let Some((gap, rim)) = eye.support.iris_gap(eye.d, samples) else {
            return;
        };
        if gap < 0. {
            let side = eye.o.side;
            let mm = -gap * eye.o.width * f64::from(kata_model::MM_PER_M);
            self.readings.check(
                &format!("eye.{side} iris centre behind white"),
                crate::receipt::Status::Fail,
                0,
                mm,
                "mm",
            );
            let distance = clearance_mm(mm);
            self.warnings.push(format!(
                "eye.{side} iris centre is {distance} mm behind the white. The pupil may be hidden. Reduce iris_recess or concavity, or increase sclera_depth."
            ));
        } else if rim < 0. {
            let mm = -rim * eye.o.width * f64::from(kata_model::MM_PER_M);
            self.warnings.push(format!(
                "eye.{} iris edge reaches {} mm behind the white. Check iris_slope, iris_side_wrap and sclera_depth.",
                eye.o.side,
                clearance_mm(mm)
            ));
        } else if let Some(overlap) = eye.turn_gap() {
            let mm = overlap * eye.o.width * f64::from(kata_model::MM_PER_M);
            self.warnings.push(format!(
                "eye.{} iris reaches {} mm behind the fitted white on a {} degree turn. Check anatomy.pivot and sclera_depth.",
                eye.o.side, clearance_mm(mm), eye.t.motion.pitch
            ));
        }
        if eye
            .d
            .anatomy
            .as_ref()
            .and_then(|a| a.iris_side_wrap)
            .is_some_and(|widths| widths.iter().any(|&w| w > 0. && w * rings as f64 <= 1.))
        {
            self.warnings.push(format!(
                "eye.{} iris_side_wrap bends a single ring. Widen the band to soften the fold.",
                eye.o.side
            ));
        }
    }

    fn layer(
        &mut self,
        eye: &frame::Eye<'_>,
        request: &Request,
        roles: &BTreeSet<&str>,
        overrides: &Value,
        report: &Replayed,
    ) {
        // Report the shared fit once on the rig. Replay only local readings on the affected layer.
        let role = request.path.as_ref().and_then(|path| path.rsplit('.').next());
        if role.is_none() && report.rebuilt.is_empty() {
            self.setback(eye);
        }
        if role.is_none_or(|r| matches!(r, "iris" | "sclera"))
            && !overrides.as_object().expect("layer changes").is_empty()
        {
            self.iris(eye);
        }
        if roles.contains("sclera") && role.is_none_or(|r| r == "sclera") {
            self.socket(eye);
        }
    }

    fn socket(&mut self, eye: &frame::Eye<'_>) {
        let side = eye.o.side;
        let mm = eye.clearance.shortfall * eye.o.width * f64::from(kata_model::MM_PER_M);
        if mm > 0. {
            self.readings.check(
                &format!("eye.{side} skin clearance shortfall"),
                crate::receipt::Status::Fail,
                0,
                mm,
                "mm",
            );
            let distance = clearance_mm(mm);
            self.warnings.push(format!(
                "eye.{side} local white lacks {distance} mm of skin clearance. Set sclera_depth, sclera_flare or lid_depth with eye_rig to refit the support."
            ));
        }
    }

    fn annotate(self, notes: &mut Value) {
        if !self.readings.is_empty() || !self.warnings.is_empty() {
            notes["readings"] = json!(self.readings);
            notes["warnings"] = json!(self.warnings);
        }
    }
}

/// Only a generated construction has optics and a socket to build.
fn generated(shared: &data::Design, groups: &BTreeSet<String>) -> Result<(), Error> {
    if shared.support.is_some()
        && let Some(group) = ["optics", "socket"].into_iter().find(|g| groups.contains(*g))
    {
        return Err(input(format!(
            "{group} builds a generated white and optics, but this rig closes over its support parts. \
             Choose groups from ink and brows"
        )));
    }
    Ok(())
}

fn generate(tree: &PartTree, request: &Request, data: &Data) -> Result<(PartTree, Value, Replayed, FitReport), Error> {
    let prefix = request.prefix.as_deref().unwrap_or(&data.prefix);
    let face_path = request.face.as_deref().unwrap_or(&data.face);
    let (mut groups, mut roles) = selected(tree, data, request)?;
    let brow = request.layer_path(data, "brow")?;
    let existing_brow = tree.parts.get(&brow).and_then(|mesh| mesh.params(SPEC.name)).is_some();
    let prior = setup::rig(crate::part(tree, face_path)?);
    // The rig replays an existing brow with its local design and edit layers.
    if existing_brow && prior.is_some() && request.groups.is_none() && !request.materials.contains_key("brow") {
        groups.remove("brows");
        roles.remove("brow");
    }
    let mut work = tree.clone();
    for role in &roles {
        let path = request.layer_path(data, role)?;
        work.parts.remove(&path);
        if *role != "brow" || !existing_brow {
            binding::clear(&mut work, &path);
        }
    }
    let reinstall = request.rig.as_ref().filter(|_| prior.is_none());
    let local = (prior.is_some() || reinstall.is_some()) && request.groups.is_some();
    let dimensions = reinstall.or_else(|| request.design.as_ref().filter(|_| !local));
    let (rigged, mut report) = setup::install(&work, face_path, dimensions, data)?;
    let original = tree;
    let tree = &rigged;
    let face = crate::part(tree, face_path)?;
    let rig = &setup::rig(face).expect("installed").1.params["design"];
    let shared = data.resolve(Some(rig))?;
    let (design, overrides) = local::resolve(data, &shared, request.design.as_ref().filter(|_| local))?;
    if request.groups.as_ref().is_some_and(|g| g.iter().any(|g| g == "brows")) && design.brow.is_none() {
        return Err(input(
            "brows need design.brow with height, width, thickness, arch and tilt. The eyes/start preset has one",
        ));
    }
    generated(&shared, &groups)?;
    let own = surfaces::gather(tree, face_path, &shared, data)?;
    let positions: Vec<DVec3> = face.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
    let openings = opening::openings(face)?;
    let frames = openings
        .iter()
        .map(|o| frame::Eye::new(&positions, Some((face, &shared)), o, &design, data, own.as_ref()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut fit = FitReport::default();
    for eye in &frames {
        eye.support.check(&eye.rim(), &design)?;
        fit.layer(eye, request, &roles, &overrides, &report);
    }
    let built: Vec<_> = frames.iter().map(|eye| eye.layers(&groups)).collect();
    let mut work = tree.clone();
    if groups.contains("brows") && design.brow.is_none() {
        binding::clear(&mut work, &brow);
    }
    let resolved = json!({
        "prefix": prefix,
        "face": face_path,
        "design": design,
        "groups": groups,
        "materials": request.materials,
    });
    let face_key = parse(face_path)?;
    let mut made = Vec::new();
    for (at, (role, _)) in built[0].iter().enumerate() {
        let name = format!("eyes.{role}");
        let mut mesh = assemble::build(tree, face, &frames, &built, at, &name)?;
        let path = request.layer_path(data, role)?;
        let mut params = resolved.clone();
        params["design"] = overrides.clone();
        params["rig"] = json!(shared);
        params["path"] = json!(path);
        params["fixed_white"] = json!(shared.anatomy.is_some() || shared.support.is_some());
        if role == "lid" {
            rim::identify(&mut mesh, face, &openings);
        }
        stamp(&mut mesh, SPEC.name, params);
        std::sync::Arc::make_mut(mesh.recipe.last_mut().expect("stamped")).version = REPLAY.version;
        let source = request.materials.get(role);
        let keep_lid = role == "lid"
            && source.is_none()
            && tree.materials.contains_key(&name)
            && prior.is_some_and(|(_, p)| p.params["design"]["anatomy"].is_object() == shared.anatomy.is_some());
        if !keep_lid {
            let mat = material::material(tree, data, role, source, shared.anatomy.is_some(), design.lash_reveal)?;
            work = with_material(&work, &name, mat)?;
        }
        work = insert_part(work, path.clone(), mesh)?;
        if role == "brow" && !existing_brow {
            binding::brows(&mut work, &path, data, &mut report, (original, &face_key));
        }
        binding::layer(&mut work, &path, &face_key);
        made.push(path);
    }
    if request.path.is_none() {
        work = carry_layers(work, original, roles, request, data, &mut report)?;
    }
    Ok((
        work,
        json!({"resolved": resolved, "parts": made,"curves":rim::describe(face,&openings),"bound_rims":rim::drivers(face,&openings)?}),
        report,
        fit,
    ))
}

// Only a direct rebuild replaces the layer stack. During replay its later steps already run.
fn carry_layers(
    mut work: PartTree,
    before: &PartTree,
    roles: BTreeSet<&str>,
    request: &Request,
    data: &Data,
    report: &mut Replayed,
) -> Result<PartTree, Error> {
    for role in roles {
        let path = request.layer_path(data, role)?;
        let Some(old) = before.parts.get(&path) else { continue };
        if !work.parts.contains_key(&path) {
            let edits = if old.recipe.len() > 1 { " and its edits" } else { "" };
            report.losses.push(format!("Removed {path}{edits}"));
            continue;
        }
        if let Some((source, edits)) = replay::live(old)
            && source.op == SPEC.name
            && source.freeze.is_off()
        {
            work = replay::extend(work, &path, edits, report)?;
        } else {
            report.losses.push(format!(
                "Replaced {path} and its previous recipe. Use eye_rig to update existing layers."
            ));
        }
        if !request.materials.contains_key(role)
            && let Some(name) = &old.material
            && (work.parts[&path].material != old.material || before.materials.get(name) != work.materials.get(name))
        {
            report.losses.push(format!("Replaced material {name} on {path}"));
        }
    }
    Ok(work)
}

fn warn_unused(data: &Data, receipt: &mut Receipt, given: &Value, resolved: &Value) {
    if resolved["contour"]["recess"].is_object() {
        let fields = [
            "corner_recess",
            "lid_overhang",
            "anatomy.corner_forward",
            "anatomy.lid_pitch",
        ];
        // A complete design states every field; only a sparse change asks for one the trace overrides.
        let sparse = !Data::recorded(given);
        let ignored: Vec<_> = fields
            .into_iter()
            .filter(|field| {
                let pointer = format!("/{}", field.replace('.', "/"));
                sparse && given.pointer(&pointer).is_some_and(Value::is_number)
            })
            .collect();
        if !ignored.is_empty() {
            receipt
                .warnings
                .push(format!("The traced depth profile overrides {}", ignored.join(", ")));
        }
        receipt.extras.insert("traced_depth_overrides".into(), json!(fields));
    }
    if resolved["anatomy"].is_object() {
        for key in ["ball_depth", "ball_flatten", "iris_wrap", "sclera_bulge", "toe_out"] {
            if given.get(key).is_some_and(|v| *v != data.design[key]) {
                receipt.warnings.push(format!("{key} has no effect with anatomy"));
            }
        }
    }
}

pub(super) fn run(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let request = Request::read(args)?;
    let data = data()?;
    let (mut edited, info, report, fit) = generate(tree, &request, &data)?;
    // A face edited outside its recipe may have acquired new lid targets.
    if request
        .groups
        .as_ref()
        .is_none_or(|groups| groups.iter().any(|g| g == "socket"))
    {
        let driver = parse(request.face.as_deref().unwrap_or(&data.face))?;
        crate::recipe::layer::refresh_from(&mut edited, &driver)?;
    }
    let given = json!({"design": request.design.as_ref().unwrap_or(&Value::Null)});
    let mut receipt = Receipt::new(SPEC.name, tree, &edited)
        .with("parts", &info["parts"])
        .with("resolved", &info["resolved"])
        .with("curves", &info["curves"])
        .with("bound_rims", &info["bound_rims"]);
    report.annotate(&mut receipt);
    receipt.readings.effects.extend(fit.readings.effects);
    receipt.readings.checks.extend(fit.readings.checks);
    receipt.warnings.extend(fit.warnings);
    warn_unused(&data, &mut receipt, &given["design"], &info["resolved"]["design"]);
    flatten(
        "design",
        &defaults_used(&given["design"], &info["resolved"]["design"]),
        &mut receipt.defaults,
    );
    Ok(Out::edit(receipt.into_edit(edited)))
}

fn replay_layer(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let mut request: Request = serde_json::from_value(step.params.clone()).map_err(input)?;
    let data = data()?;
    let group = data
        .groups
        .iter()
        .find(|(_, roles)| {
            roles
                .iter()
                .any(|role| path.as_str().rsplit('.').next() == Some(role.as_str()))
        })
        .ok_or_else(|| input(format!("unknown eye layer {path}")))?
        .0;
    request.groups = Some(vec![group.clone()]);
    request.materials.retain(|role, _| data.groups[group].contains(role));
    if let Some(patch) = &mut request.design
        && let Some((_, rig)) = setup::rig(crate::part(tree, request.face.as_deref().unwrap_or(&data.face))?)
    {
        local::replay(patch, &rig.params["design"]);
    }
    let (edited, _, _, fit) = generate(tree, &request, &data)?;
    let mesh: Mesh = edited
        .parts
        .get(path)
        .cloned()
        .ok_or_else(|| input(format!("{} made no part {path}", SPEC.name)))?;
    let mut params = step.params.clone();
    params["fixed_white"] = mesh.params(SPEC.name).expect("generated layer")["fixed_white"].clone();
    let mut ran = Ran::from(mesh);
    ran.params = Some(params);
    fit.annotate(&mut ran.notes);
    Ok(ran)
}

fn sync_layer(tree: &mut PartTree, path: &SemanticPath, step: &Step) -> Result<Option<String>, Error> {
    let data = data()?;
    let face = parse(step.params["face"].as_str().unwrap_or(&data.face))?;
    binding::layer(tree, path, &face);
    Ok(None)
}

pub(super) const REPLAY: Replay = Replay {
    version: 2,
    oldest: 2,
    row_ids: replay::RowIds::Topology,
    validate_patch: Some(|patch| local::validate(&patch["design"])),
    ..Replay::new(SPEC.name, replay_layer)
        .start()
        .apply(sync_layer)
        .reads(|step| replay::named(step, "/face"))
};
