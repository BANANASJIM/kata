mod metrics;
mod missed;
mod orbit;
mod panels;
mod plan;
mod surface;

use kata_model::{CHARACTER_TY, JSON_TY, OpSpec, Param, PartTree, Ty};
use kata_view::{Difference, Render, ReviewSettings};
use serde_json::{Value, json};

use crate::review::{self, BACKEND, FEATURES, HIDE, LAYERS, REFERENCE, SCALE, SIZE, VIEWS};
use crate::spec::{CHARACTER, RECIPE, op, param};
use crate::{Arg, Args, Error, Out, Recipe, input};
use plan::{Plan, Role};

const PLAN: Param = param(
    "plan",
    "Shared cameras for every input. Pass {} to start or reuse the returned plan unchanged. \
     views: a list of cameras as for render, 'sphere' (yaw rings at several pitches and both \
     poles), {steps, pitches} for other rings, or {views: [[yaw, pitch], ...]}. [yaw, pitch] frames the \
     selected reference, or every input with framing='union'. The returned plan holds exact cameras. \
     warnings says when another input reaches outside a view that shows all of the reference. \
     registration: 'head' aligns upright heads by anatomy E and origin, or {reference, baseline, candidate}, \
     each {scale,offset} maps evaluated meters to scale * point + offset. Default identity. \
     subdivision: {role: {exact part path: positive level}} samples live cages for review, compare, review_frame and preview. \
     parts: part patterns to isolate. regions: {name: {select: part or region patterns, optional bounds: [min,max] \
     in registered meters, tolerance_mm}}. samples: area probe count or {view: index} for visible pixels. Also size, backend, lighting and shading as for render, scale_mm, \
     layers like the argument. Read the resolved settings in plan.",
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
    "Zero-based plan view indices for the sheet. Defaults to every view of views, or the first one of plan. compare \
     measures every view.",
)
.of(Ty::List(&Ty::Int))
.unit("view index")
.keyword()
.optional();

pub(super) const REVIEW: OpSpec = op(
    review::REVIEW_NAME,
    "With plan, render reference, optional baseline and candidate in fixed cameras. Returns (sheet PNG, {plan, inputs, columns, views}). \
     Reuse plan in compare and review_frame. baseline, panels and rows do the same without one. Without any of these, \
     each view shows relief clay (grazing light and local normal contrast) and, with a reference, its signed depth \
     difference (red and positive where the character is in front) and the features in the reference only (cyan), the \
     character only (magenta) and both (grey). The data has each view's paired and clipped pixels and, per feature, \
     known or unknown, pixels, IoU, centroid shift in the view plane (right, up, mm), median and 95th percentile \
     depth difference (mm) and the worst pixel with its point, part and face on both sides. warnings says what a \
     camera leaves out.",
    &[
        CHARACTER, REFERENCE.optional(), VIEWS, RECIPE, SIZE, BACKEND, LAYERS, FEATURES, SCALE, HIDE,
        PLAN.optional(), BASELINE, PANELS, ROWS,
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
    "Recover a registered color Render with raw channels, stable IDs for explain and preview.",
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
    clay: crate::ShadingChoice,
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

    /// What this view's camera leaves out, by role.
    fn unseen(&self, view: usize, images: &[Render]) -> Vec<String> {
        let named = self.inputs.iter().zip(images);
        review::unseen(named.map(|((role, _), image)| (format!("view {view}, {}", role.name()), image)))
    }

    fn receipt(&self) -> Value {
        let mut inputs = json!({});
        for ((role, tree), fingerprint) in self.inputs.iter().zip(&self.originals) {
            let parts: Vec<_> = tree.parts.keys().filter(|p| self.plan.includes(p)).collect();
            inputs[role.name()] = json!({"fingerprint":fingerprint,"parts":parts});
            crate::recipe::pending::report(tree, &mut inputs[role.name()]);
            if self.plan.subdivision.contains_key(role) {
                inputs[role.name()]["evaluated_fingerprint"] = json!(crate::fingerprint(tree));
            }
        }
        json!({
            "inputs":inputs,
            "plan":self.plan,
            "pairing":{"min_facing":self.settings.min_facing,"max_jump_mm":self.settings.max_jump_mm},
        })
    }

    fn row(&self, view: usize, clay: bool) -> Result<Vec<Render>, Error> {
        let camera = self.plan.camera(view)?.into();
        self.inputs
            .iter()
            .map(|(role, tree)| {
                let mut options = self.plan.options(*role);
                if clay {
                    options.shading = Some(self.clay.clone());
                }
                crate::render(tree, &camera, Recipe::default(), &options, None)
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
    if ["features", "hide", "recipe"].into_iter().any(given) {
        return Err(input(
            "with plan, baseline, panels or rows use plan.regions, plan.parts, plan.lighting and plan.shading",
        ));
    }
    let defaults = crate::bundled("bundled review", review::REVIEW)?;
    let study = Study::read(args, &defaults)?;
    panels::sheet(&study, args, &defaults).map(Out::picture)
}

pub(super) fn run_compare(args: &Args<'_>) -> Result<Out, Error> {
    let study = Study::read(args, &crate::bundled("bundled review", review::REVIEW)?)?;
    let mut receipt = study.receipt();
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
    let render = crate::render(&tree, &plan.camera(view)?.into(), Recipe::default(), &overrides, None)?;
    Ok(Out::Render(Box::new(crate::Frame {
        render,
        tree,
        sources,
        overrides,
        pose: None,
        channels: crate::Channel::DEFAULT.to_vec(),
    })))
}
