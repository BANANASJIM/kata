//! Geometry review: the tools of `kata_view::review` over characters, plus the default combined review.

use std::collections::BTreeMap;

use kata_model::{PartTree, SemanticPath};
use kata_view::{Backend, Difference, FeatureReport, Render, ReviewSettings, Tile};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use kata_model::{CHARACTER_TY, JSON_TY, OpSpec, Param, Ty};

use crate::spec::{CHARACTER, VIEW_TY, op, param};
use crate::{Args, Error, Overrides, bundled, from_name, recipe_arg, render_recipe, render_through};

pub const REVIEW_NAME: &str = "review";

pub const REVIEW: &str = include_str!("../../../../assets/review.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Bundle {
    pub size: [u32; 2],
    /// The program relief clay draws with.
    pub shading: String,
    pub views: Vec<String>,
    pub settings: ReviewSettings,
    pub study: Value,
    pub probe: BTreeMap<String, f64>,
}

pub(crate) const REFERENCE: Param = param(
    "reference",
    "the character to compare with; its render sets the camera, and what it lacks is reported unknown. A file in the CLI",
)
.of(CHARACTER_TY);
const VIEW: Param = param(
    "view",
    "a view as for render; None is the first bundled review view, head_front. Inline JSON in the CLI",
)
.of(VIEW_TY)
.unit("degrees")
.keyword()
.optional();
pub(crate) const VIEWS: Param = param(
    "views",
    "views as for render, one row each; None is the bundled review views, head_front and head_yaw_p45/n45. \
     Inline JSON in the CLI",
)
.of(Ty::List(&VIEW_TY))
.unit("degrees")
.keyword()
.optional();
pub(crate) const SIZE: Param = param("size", "[width, height] of one view; None is the bundled review size")
    .of(Ty::Tuple(&[Ty::Int, Ty::Int]))
    .unit("px")
    .keyword()
    .optional();
pub(crate) const BACKEND: Param = param("backend", "auto or cpu, as for render; None keeps the bundled one")
    .of(Ty::Choice(&["auto", "cpu"]))
    .keyword()
    .optional();
pub(crate) const LAYERS: Param = param(
    "layers",
    "{layer: [part path or prefix patterns]}; pixels pair only within one layer, and a part outside every layer is \
     its own. None pairs by part path. Inline JSON in the CLI",
)
.of(Ty::Map(&Ty::List(&Ty::Str)))
.keyword()
.optional();
pub(crate) const FEATURES: Param = param(
    "features",
    "{feature: [part or region name patterns]}, patterns with * as in render's hide; None is the bundled features \
     (face, brow.L/R, iris.L/R, sclera.L/R, lashes.L/R, mouth). Inline JSON in the CLI",
)
.of(Ty::Map(&Ty::List(&Ty::Str)))
.keyword()
.optional();
pub(crate) const SCALE: Param = param(
    "scale",
    "the signed depth scale: the colours run from -scale (behind the reference) to +scale (in front); None is the \
     bundled 1 mm, and the bundled fine scale is 0.2",
)
.of(Ty::Float)
.unit("mm")
.keyword()
.optional();
pub(crate) const HIDE: Param = param(
    "hide",
    "part path patterns to leave out, as render's hide, to drop decals from the relief",
)
.of(Ty::List(&Ty::Str))
.keyword()
.optional();

pub const DEPTH_OP: OpSpec = op(
    "review_depth",
    "Signed depth difference between a character and a reference, both rendered through the reference's camera: \
     reference depth minus character depth in millimetres, so positive is the character in front. Pixels pair when \
     both show the same layer facing the camera within the jump limit; the rest are unknown. The image uses a fixed \
     colour scale, red in front and blue behind. The data has the scale, paired and clipped pixel counts",
    &[CHARACTER, REFERENCE, VIEW, SIZE, BACKEND, LAYERS, SCALE],
    &[],
)
.returns(Ty::Tuple(&[Ty::Bytes, JSON_TY]))
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"]);

pub const OVERLAY_OP: OpSpec = op(
    "review_overlay",
    "Feature overlay: the pixels of the chosen features in the reference only (cyan), the character only (magenta) \
     and both (grey), differences widened for display only. The data has each feature's metrics, as review_metrics",
    &[CHARACTER, REFERENCE, VIEW, SIZE, BACKEND, LAYERS, FEATURES],
    &[],
)
.returns(Ty::Tuple(&[Ty::Bytes, JSON_TY]))
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"]);

pub const METRICS_OP: OpSpec = op(
    "review_metrics",
    "Per view and feature: status known or unknown (unknown when the reference shows none of it), reference and \
     character pixels, IoU, centroid shift in the view plane (right, up, mm), paired pixels, median and 95th \
     percentile |depth difference| (mm) and the worst pixel with its point, part and face on both sides. Measured \
     on the raw pixels, never the image",
    &[CHARACTER, REFERENCE, VIEWS, SIZE, BACKEND, LAYERS, FEATURES, SCALE],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"]);

pub const RELIEF_OP: OpSpec = op(
    "review_relief",
    "Relief clay: grazing light and local normal contrast over the geometry pass, which shows the relief of a flat \
     face. Reads only normals and coverage, so materials and decals play no part",
    &[CHARACTER, VIEW, SIZE, BACKEND, HIDE],
    &[],
)
.returns(Ty::Bytes)
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"]);

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub select: Vec<String>,
    pub bounds: Option<[[f32; 3]; 2]>,
    pub tolerance_mm: f64,
}

impl Region {
    #[must_use]
    pub fn contains(&self, p: [f32; 3]) -> bool {
        self.bounds
            .is_none_or(|[min, max]| (0..3).all(|k| (min[k]..=max[k]).contains(&p[k])))
    }
}

pub type Groups = BTreeMap<String, Vec<String>>;

/// The bundled review settings: the overlay colours and widening other review tools share.
pub(crate) fn settings() -> Result<ReviewSettings, Error> {
    Ok(bundled::<Bundle>("bundled review", REVIEW)?.settings)
}

#[derive(Default)]
pub struct Request<'a> {
    pub reference: Option<&'a PartTree>,
    pub guide: Option<&'a crate::ranges::Guide>,
    pub views: Option<&'a [Value]>,
    pub size: Option<[u32; 2]>,
    pub backend: Option<Backend>,
    pub features: Option<&'a Groups>,
    pub layers: Option<&'a Groups>,
    pub scale: Option<f32>,
    pub hide: Option<&'a [String]>,
}

/// The owned arguments of a review op, which a `Request` borrows.
pub struct Arguments {
    views: Option<Vec<Value>>,
    layers: Option<Groups>,
    features: Option<Groups>,
    hide: Option<Vec<String>>,
    size: Option<[u32; 2]>,
    backend: Option<Backend>,
    scale: Option<f32>,
}

impl Arguments {
    pub fn read(args: &Args<'_>) -> Result<Self, Error> {
        Ok(Self {
            views: match args.json_opt::<Value>("view")? {
                Some(view) => Some(vec![view]),
                None => args.json_opt("views")?,
            },
            layers: args.json_opt("layers")?,
            features: args.json_opt("features")?,
            hide: args.json_opt("hide")?,
            size: args.json_opt("size")?,
            backend: args
                .str_opt("backend")?
                .map(|name| from_name("backend", name))
                .transpose()?,
            scale: args.json_opt("scale")?,
        })
    }

    #[must_use]
    pub fn request<'a>(&'a self, reference: Option<&'a PartTree>) -> Request<'a> {
        Request {
            guide: None,
            reference,
            views: self.views.as_deref(),
            size: self.size,
            backend: self.backend,
            features: self.features.as_ref(),
            layers: self.layers.as_ref(),
            scale: self.scale,
            hide: self.hide.as_deref(),
        }
    }
}

struct Shot {
    label: String,
    target: Render,
    fit: Render,
    difference: Difference,
}

fn needed<'a>(request: &Request<'a>, what: &str) -> Result<&'a PartTree, Error> {
    request
        .reference
        .ok_or_else(|| Error::Input(format!("{what} compares with a reference; give one")))
}

/// Each view to draw, named as given or by its position when it is a recipe value; None takes the bundled views.
pub fn views(given: Option<&[Value]>, bundled: &[String]) -> Result<Vec<(String, kata_view::Recipe)>, Error> {
    let values: Vec<Value> = given.map_or_else(|| bundled.iter().map(|name| json!(name)).collect(), <[Value]>::to_vec);
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            Ok((
                value.as_str().map_or_else(|| format!("view {index}"), str::to_owned),
                recipe_arg(value)?,
            ))
        })
        .collect()
}

/// The size and backend a review draws with, the size defaulting to the bundled one.
#[must_use]
pub fn sized(size: Option<[u32; 2]>, bundled: [u32; 2], backend: Option<Backend>) -> Overrides {
    Overrides {
        size: Some(size.unwrap_or(bundled)),
        backend,
        ..Overrides::default()
    }
}

pub(crate) fn layer_of(layers: Option<&Groups>) -> impl Fn(&SemanticPath) -> String + '_ {
    move |path| {
        layers
            .into_iter()
            .flatten()
            .find(|(_, patterns)| patterns.iter().any(|pattern| kata_view::selects(pattern, path)))
            .map_or_else(|| path.to_string(), |(name, _)| name.clone())
    }
}

fn shoot(
    tree: &PartTree,
    reference: &PartTree,
    label: &str,
    recipe: &kata_view::Recipe,
    request: &Request,
    bundle: &Bundle,
) -> Result<Shot, Error> {
    let overrides = sized(request.size, bundle.size, request.backend);
    let target = render_recipe(reference, recipe.clone(), &overrides, None)?;
    let fit = render_through(tree, recipe.clone(), &overrides, None, Some(&target.camera))?;
    let difference = Difference::new(&target, &fit, &layer_of(request.layers), &bundle.settings)?;
    Ok(Shot {
        label: label.to_owned(),
        target,
        fit,
        difference,
    })
}

fn features<'a>(request: &Request<'a>, bundle: &'a Bundle) -> &'a Groups {
    request.features.unwrap_or(&bundle.settings.features)
}

/// What the overlay draws: the features asked for, or the bundled ones that read as shapes (not the whole face).
fn drawn(request: &Request, bundle: &Bundle) -> Groups {
    request.features.cloned().unwrap_or_else(|| {
        bundle
            .settings
            .features
            .iter()
            .filter(|(name, _)| bundle.settings.overlay_features.contains(name))
            .map(|(name, patterns)| (name.clone(), patterns.clone()))
            .collect()
    })
}

fn feature_masks(shot: &Shot, patterns: &[String]) -> (Vec<bool>, Vec<bool>) {
    (
        kata_view::mask(&shot.target, patterns),
        kata_view::mask(&shot.fit, patterns),
    )
}

fn reports(shot: &Shot, groups: &Groups) -> BTreeMap<String, FeatureReport> {
    groups
        .iter()
        .map(|(name, patterns)| {
            let (target, fit) = feature_masks(shot, patterns);
            (
                name.clone(),
                kata_view::measure(&shot.target, &shot.fit, &shot.difference, (&target, &fit), name),
            )
        })
        .collect()
}

fn union(shot: &Shot, groups: &Groups) -> (Vec<bool>, Vec<bool>) {
    let size = shot.target.id.len();
    let mut both = (vec![false; size], vec![false; size]);
    for patterns in groups.values() {
        let (target, fit) = feature_masks(shot, patterns);
        for pixel in 0..size {
            both.0[pixel] |= target[pixel];
            both.1[pixel] |= fit[pixel];
        }
    }
    both
}

#[derive(Serialize)]
struct DepthData {
    view: String,
    size: [u32; 2],
    unit: &'static str,
    scale_mm: f32,
    paired_pixels: usize,
    clipped_pixels: usize,
}

fn depth_data(shot: &Shot, scale: f32) -> DepthData {
    DepthData {
        view: shot.label.clone(),
        size: shot.target.size,
        unit: "mm",
        scale_mm: scale,
        paired_pixels: shot.difference.paired(),
        clipped_pixels: shot.difference.clipped(scale),
    }
}

fn first_shot(tree: &PartTree, request: &Request, what: &str, bundle: &Bundle) -> Result<Shot, Error> {
    let reference = needed(request, what)?;
    let views = views(request.views, &bundle.views)?;
    let (label, recipe) = &views[0];
    shoot(tree, reference, label, recipe, request, bundle)
}

/// The signed depth difference of the first view on a fixed colour scale.
pub fn depth(tree: &PartTree, request: &Request) -> Result<(Vec<u8>, Value), Error> {
    let bundle: Bundle = bundled("bundled review", REVIEW)?;
    let shot = first_shot(tree, request, "review_depth", &bundle)?;
    let scale = request.scale.unwrap_or(bundle.settings.scale_mm);
    let picture = shot.difference.picture(scale, &bundle.settings);
    Ok((picture.png()?, json!(depth_data(&shot, scale))))
}

/// The features of the first view in two colours, target only and fit only, with their metrics.
pub fn overlay(tree: &PartTree, request: &Request) -> Result<(Vec<u8>, Value), Error> {
    let bundle: Bundle = bundled("bundled review", REVIEW)?;
    let shot = first_shot(tree, request, "review_overlay", &bundle)?;
    let groups = features(request, &bundle);
    let (target, fit) = union(&shot, groups);
    let picture = kata_view::overlay(
        &target,
        &fit,
        shot.target.size,
        bundle.settings.expand,
        &bundle.settings,
    );
    Ok((
        picture.png()?,
        json!({"view": shot.label, "features": reports(&shot, groups)}),
    ))
}

/// Per view: the depth statistics and each feature's overlap, shift and depth difference, as data.
pub fn metrics(tree: &PartTree, request: &Request) -> Result<Value, Error> {
    let bundle: Bundle = bundled("bundled review", REVIEW)?;
    let reference = needed(request, "review_metrics")?;
    let scale = request.scale.unwrap_or(bundle.settings.scale_mm);
    let views = views(request.views, &bundle.views)?
        .iter()
        .map(|(label, recipe)| {
            let shot = shoot(tree, reference, label, recipe, request, &bundle)?;
            Ok(json!({"depth": depth_data(&shot, scale), "features": reports(&shot, features(request, &bundle))}))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    Ok(json!({"views": views}))
}

fn relief_picture(
    tree: &PartTree,
    recipe: &kata_view::Recipe,
    request: &Request,
    bundle: &Bundle,
    camera: Option<&kata_view::Camera>,
) -> Result<Tile, Error> {
    let mut recipe = recipe.clone();
    recipe.shading = Some(bundle.shading.clone());
    recipe
        .hide
        .extend(request.hide.iter().flat_map(|hide| hide.iter().cloned()));
    let render = render_through(
        tree,
        recipe,
        &sized(request.size, bundle.size, request.backend),
        None,
        camera,
    )?;
    Ok(relief_tile(&render, bundle))
}

fn relief_tile(render: &Render, bundle: &Bundle) -> Tile {
    let covered: Vec<bool> = render.id.iter().map(|id| id[0] >= 0).collect();
    kata_view::relief(render, &covered, &bundle.settings)
}

/// Relief clay of the first view: grazing light and local normal contrast over the geometry pass.
pub fn relief(tree: &PartTree, request: &Request) -> Result<Vec<u8>, Error> {
    let bundle: Bundle = bundled("bundled review", REVIEW)?;
    let views = views(request.views, &bundle.views)?;
    Ok(relief_picture(tree, &views[0].1, request, &bundle, None)?.png()?)
}

/// The default review: per view, relief clay of the character and, with a reference, its signed depth
/// difference and feature overlay, in one sheet, with the metrics as data.
pub fn review(tree: &PartTree, request: &Request) -> Result<(Vec<u8>, Value), Error> {
    let bundle: Bundle = bundled("bundled review", REVIEW)?;
    let scale = request.scale.unwrap_or(bundle.settings.scale_mm);
    let groups = features(request, &bundle);
    let (mut tiles, mut data) = (Vec::new(), Vec::new());
    for (label, recipe) in views(request.views, &bundle.views)? {
        let Some(reference) = request.reference else {
            tiles.push(relief_picture(tree, &recipe, request, &bundle, None)?);
            data.push(json!({"view": label}));
            continue;
        };
        let shot = shoot(tree, reference, &label, &recipe, request, &bundle)?;
        tiles.push(if request.hide.is_some() {
            relief_picture(tree, &recipe, request, &bundle, Some(&shot.target.camera))?
        } else {
            relief_tile(&shot.fit, &bundle)
        });
        tiles.push(shot.difference.picture(scale, &bundle.settings));
        let (target, fit) = union(&shot, &drawn(request, &bundle));
        tiles.push(kata_view::overlay(
            &target,
            &fit,
            shot.target.size,
            bundle.settings.expand,
            &bundle.settings,
        ));
        data.push(json!({"view": label, "depth": depth_data(&shot, scale), "features": reports(&shot, groups)}));
    }
    let columns = if request.reference.is_some() { 3 } else { 1 };
    let mut report = json!({"views": data});
    crate::recipe::pending::report(tree, &mut report);
    if let Some(reference) = request.reference {
        let names = crate::recipe::pending::paths(reference);
        if !names.is_empty() {
            report["reference_pending"] = json!(names);
        }
    }
    if let Some(guide) = request.guide {
        report["ranges"] = crate::ranges::ranges(tree, guide)?;
    }
    Ok((kata_view::sheet(&tiles, columns, 0)?, report))
}

pub(crate) fn run_review_depth(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let review = crate::review::Arguments::read(args)?;
    crate::review::depth(
        args.character("character")?,
        &review.request(Some(args.character("reference")?)),
    )
    .map(crate::Out::picture)
}

pub(crate) fn run_review_overlay(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let review = crate::review::Arguments::read(args)?;
    crate::review::overlay(
        args.character("character")?,
        &review.request(Some(args.character("reference")?)),
    )
    .map(crate::Out::picture)
}

pub(crate) fn run_review_metrics(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let review = crate::review::Arguments::read(args)?;
    crate::review::metrics(
        args.character("character")?,
        &review.request(Some(args.character("reference")?)),
    )
    .map(|data| crate::Out::json(&data))
}

pub(crate) fn run_review_relief(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let review = crate::review::Arguments::read(args)?;
    crate::review::relief(args.character("character")?, &review.request(None)).map(crate::Out::Bytes)
}

pub(crate) fn default_review(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let guide = args.json_opt("guide")?;
    let review = crate::review::Arguments::read(args)?;
    let request = crate::review::Request {
        guide: guide.as_ref(),
        ..review.request(args.character_opt("reference")?)
    };
    crate::review::review(args.character("character")?, &request).map(crate::Out::picture)
}
