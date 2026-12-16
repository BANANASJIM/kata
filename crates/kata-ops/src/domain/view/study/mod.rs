mod metrics;
mod missed;
mod panels;
mod plan;
mod surface;

use kata_model::{CHARACTER_TY, JSON_TY, OpSpec, Param, PartTree, Ty};
use kata_view::{Difference, Render, ReviewSettings};
use serde_json::{Value, json};

use crate::review::{self, BACKEND, FEATURES, HIDE, LAYERS, REFERENCE, SCALE, SIZE, VIEWS};
use crate::spec::{CHARACTER, op, param};
use crate::{Arg, Args, Error, Out, input};
use plan::{Plan, Role};

const PLAN: Param = param(
    "plan",
    "Shared orthographic review. Pass {} to start or reuse the returned plan unchanged. \
     views: [[yaw,pitch],...] in degrees, 'sphere' or {steps,pitches} as in review_head. \
     at [x,y,z], radius and padding_m in registered meters default to framing the selected reference. \
     Views draw whatever any input has in front, but the frame fits the reference. warnings says when another input \
     reaches outside it. Use framing='union' to frame all inputs. Reuse the resolved plan for a fixed camera. \
     registration: 'head' aligns upright heads by anatomy E and origin, or {reference, baseline, candidate}, \
     each {scale,offset} maps evaluated meters to scale * point + offset. Default identity. \
     subdivision: {role: {exact part path: positive level}} samples live cages for review, compare, review_frame and preview. \
     parts: part patterns to isolate. regions: {name: {select: part or region patterns, optional bounds: [min,max] \
     in registered meters, tolerance_mm}}. samples: area probe count or {view: index} for visible pixels. Also size, backend, lighting, scale_mm, \
     layers as in review_depth. Read the resolved settings in plan.",
)
.of(Ty::Object("ReviewPlan"))
.keyword();
const BASELINE: Param = param(
    "baseline",
    "Previous character in its own registered frame. Compared to the same reference.",
)
.of(CHARACTER_TY)
.keyword()
.optional();
const PANELS: Param = param(
    "panels",
    "Columns per view. clay, color, normal, ids, zebra, curvature draw each input. \
     depth_delta (signed mm), error (distance to reference triangles), overlay (coverage) draw each comparison.",
)
.of(Ty::List(&Ty::Choice(&[
    "clay",
    "color",
    "normal",
    "ids",
    "zebra",
    "curvature",
    "depth_delta",
    "error",
    "overlay",
])))
.keyword()
.optional();
const ROWS: Param = param(
    "rows",
    "Zero-based plan view indices for the sheet. Defaults to the first view. compare measures every view.",
)
.of(Ty::List(&Ty::Int))
.unit("view index")
.keyword()
.optional();

pub(super) const REVIEW: OpSpec = op(
    review::REVIEW_NAME,
    "With plan, render reference, optional baseline and candidate in fixed cameras. Returns (sheet PNG, {plan, inputs, columns, views}). \
     Reuse plan in compare and review_frame. Without a plan or comparison options, keep the relief, depth and feature review.",
    &[
        CHARACTER, REFERENCE.optional(), VIEWS, SIZE, BACKEND, LAYERS, FEATURES, SCALE, HIDE,
        crate::ranges::GUIDE.keyword(), PLAN.optional(), BASELINE, PANELS, ROWS,
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Bytes, JSON_TY]))
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"])
.examples(&["png, review = kata.review(character, reference, baseline=previous, plan={'views':'sphere'})"]);

pub(super) const COMPARE: OpSpec = op(
    "compare",
    "Measure every registered view and both surface directions by region in mm. Returns plan, input fingerprints, \
     views with silhouette and depth, worst view per metric, and surface statistics with addresses for explain. \
     Baseline deltas are candidate minus baseline. Missing observations are unknown.",
    &[CHARACTER, REFERENCE, PLAN, BASELINE],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"])
.examples(&["gap = kata.compare(character, reference, plan=review['plan'], baseline=previous)"]);

pub(super) const FRAME: OpSpec = op(
    "review_frame",
    "Recover a registered color Render with raw channels, original recipe and stable IDs for explain and preview.",
    &[
        CHARACTER,
        param("view", "Zero-based view index.").of(Ty::Int).unit("view index"),
        PLAN.with_help("Resolved plan from review or compare with numeric registration for this role."),
        param("role", "The character's registration in the plan.")
            .of(Ty::Choice(&["candidate", "baseline", "reference"]))
            .keyword()
            .or("'candidate'"),
    ],
    &[],
)
.returns(Ty::Value("Render"))
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"])
.examples(&["frame = kata.review_frame(character, 0, plan=gap['plan'])\nhit = kata.explain(frame, [(x,y)])"]);

struct Study {
    originals: Vec<String>,
    plan: Plan,
    settings: ReviewSettings,
    clay: String,
    inputs: Vec<(Role, PartTree)>,
}

impl Study {
    fn read(args: &Args<'_>, defaults: &review::Bundle) -> Result<Self, Error> {
        let reference = args.character("reference")?;
        let mut inputs = vec![(Role::Reference, reference)];
        if let Some(before) = args.character_opt("baseline")? {
            inputs.push((Role::Baseline, before));
        }
        inputs.push((Role::Candidate, args.character("character")?));
        let originals = inputs.iter().map(|(_, tree)| crate::fingerprint(tree)).collect();
        let mut inputs: Vec<_> = inputs.into_iter().map(|(role, tree)| (role, tree.clone())).collect();
        let plan = Plan::resolve(args, defaults, &mut inputs)?;
        Ok(Self {
            plan,
            settings: defaults.settings.clone(),
            clay: defaults.shading.clone(),
            inputs,
            originals,
        })
    }

    fn receipt(&self) -> Result<Value, Error> {
        let mut inputs = json!({});
        for ((role, tree), fingerprint) in self.inputs.iter().zip(&self.originals) {
            let parts: Vec<_> = tree.parts.keys().filter(|p| self.plan.includes(p)).collect();
            inputs[role.name()] = json!({"fingerprint":fingerprint,"parts":parts});
            crate::recipe::pending::report(tree, &mut inputs[role.name()]);
            if self.plan.subdivision.contains_key(role) {
                inputs[role.name()]["evaluated_fingerprint"] = json!(crate::fingerprint(tree));
            }
        }
        Ok(json!({
            "inputs":inputs,
            "plan":self.plan,
            "pairing":{"min_facing":self.settings.min_facing,"max_jump_mm":self.settings.max_jump_mm},
            "warnings":missed::warnings(&self.plan, &self.inputs)?,
        }))
    }

    fn row(&self, view: usize, clay: bool) -> Result<Vec<Render>, Error> {
        let recipe = self.plan.recipe(view, clay.then(|| self.clay.clone()))?;
        let camera = self.plan.camera(view)?;
        self.inputs
            .iter()
            .map(|(role, tree)| {
                crate::render_through(tree, recipe.clone(), &self.plan.options(*role), None, Some(&camera))
            })
            .collect()
    }

    fn difference(&self, target: &Render, fit: &Render) -> Result<Difference, Error> {
        Ok(Difference::new(
            target,
            fit,
            &review::layer_of(self.plan.layers.as_ref()),
            &self.settings,
        )?)
    }
}

pub(super) fn run_review(args: &Args<'_>) -> Result<Out, Error> {
    let given = |name: &str| !matches!(args.get(name), Arg::None);
    if !["plan", "baseline", "panels", "rows"].into_iter().any(given) {
        return review::default_review(args);
    }
    if ["views", "features", "hide", "guide"].into_iter().any(given) {
        return Err(input(
            "for shared review use plan.views, plan.regions and plan.parts, and call range_guide separately",
        ));
    }
    let defaults = crate::bundled("bundled review", review::REVIEW)?;
    let study = Study::read(args, &defaults)?;
    panels::sheet(&study, args, &defaults).map(Out::picture)
}

pub(super) fn run_compare(args: &Args<'_>) -> Result<Out, Error> {
    let study = Study::read(args, &crate::bundled("bundled review", review::REVIEW)?)?;
    let mut receipt = study.receipt()?;
    let visible = metrics::compare(&study, &mut receipt)?;
    receipt["surface"] = surface::compare(&study, &visible)?;
    Ok(Out::json(&receipt))
}

pub(super) fn run_frame(args: &Args<'_>) -> Result<Out, Error> {
    let plan: Plan = args.json("plan")?;
    plan.validate()?;
    let role: Role = args.json("role")?;
    if !plan.registration.contains_key(&role) {
        return Err(input(format!("no {} registration in this plan", role.name())));
    }
    let mut overrides = plan.options(role);
    overrides.review_regions = plan.regions.clone();
    let mut tree = args.character("character")?.clone();
    let sources = plan
        .subdivision
        .get(&role)
        .map(|levels| crate::core::subdivision::apply(&mut tree, levels))
        .transpose()?
        .unwrap_or_default();
    let view = args.json("view")?;
    let camera = plan.camera(view)?;
    let render = crate::render_through(&tree, plan.recipe(view, None)?, &overrides, None, Some(&camera))?;
    Ok(Out::Render(Box::new(crate::Frame {
        render,
        tree,
        sources,
        overrides,
        pose: None,
        channels: crate::Channel::DEFAULT.to_vec(),
    })))
}
