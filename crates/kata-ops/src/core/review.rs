//! Geometry review: the tools of `kata_view::review` over characters, plus the default combined review.

use std::collections::BTreeMap;

use kata_model::{PartTree, SemanticPath};
use kata_view::{Backend, Camera, Difference, FeatureReport, Render, ReviewSettings, Tile};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use kata_model::{CHARACTER_TY, Param, Ty};

use crate::core::view;
use crate::spec::{CAMERA_TY, param};
use crate::{Args, Error, Overrides, Recipe, Subject, View, bundled, from_name, render};

pub const REVIEW_NAME: &str = "review";

pub const REVIEW: &str = include_str!("../../../../assets/review.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Bundle {
    pub size: [u32; 2],
    /// The program relief clay draws with.
    pub shading: kata_view::ShadingChoice,
    /// The sides the head is seen from.
    pub views: Vec<[f64; 2]>,
    pub bone: String,
    pub settings: ReviewSettings,
    pub study: Value,
    pub probe: BTreeMap<String, f64>,
}

pub(crate) const REFERENCE: Param = param(
    "reference",
    "the character to compare with; [yaw, pitch] frames it, and what it lacks is reported unknown. A file in the CLI",
)
.of(CHARACTER_TY);
pub(crate) const VIEWS: Param = param(
    "views",
    "cameras as for render, one row each; None frames the head from the front, 45 and 135 degrees to both sides and \
     behind. Inline JSON in the CLI",
)
.of(Ty::List(&CAMERA_TY))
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
     bundled 1 mm, and 0.2 shows finer differences",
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
    pub views: Option<&'a [View]>,
    pub size: Option<[u32; 2]>,
    pub backend: Option<Backend>,
    pub recipe: Recipe,
    pub features: Option<&'a Groups>,
    pub layers: Option<&'a Groups>,
    pub scale: Option<f32>,
    pub hide: Option<&'a [String]>,
}

/// The owned arguments of a review op, which a `Request` borrows.
pub struct Arguments {
    views: Option<Vec<View>>,
    recipe: Recipe,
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
            views: crate::args::views(args, "views")?,
            recipe: crate::args::recipe(args)?,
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
            recipe: self.recipe.clone(),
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
    target: Render,
    fit: Render,
    difference: Difference,
}

/// The cameras to draw from, the bundled ones round the head where none are given.
fn cameras(tree: &PartTree, request: &Request, bundle: &Bundle) -> Result<Vec<View>, Error> {
    if let Some(views) = request.views {
        return Ok(views.to_vec());
    }
    let sides: Vec<View> = bundle.views.iter().copied().map(View::side).collect();
    let head = || Subject::bone(tree, &kata_kernel::evaluate(tree), &bundle.bone);
    let cameras = view::cameras(&sides, head, request.size.unwrap_or(bundle.size))?;
    Ok(cameras.into_iter().map(View::Camera).collect())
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
    view: &View,
    request: &Request,
    bundle: &Bundle,
) -> Result<Shot, Error> {
    let overrides = sized(request.size, bundle.size, request.backend);
    let target = render(reference, view, request.recipe.clone(), &overrides, None)?;
    let fit = render(tree, &target.camera.into(), request.recipe.clone(), &overrides, None)?;
    let difference = Difference::new(&target, &fit, &layer_of(request.layers), &bundle.settings)?;
    Ok(Shot {
        target,
        fit,
        difference,
    })
}

/// What cameras leave out of a comparison, by picture.
pub(crate) fn unseen<'a>(pictures: impl IntoIterator<Item = (String, &'a Render)>) -> Vec<String> {
    let said = |(name, picture): (String, &Render)| Some(format!("{name}: {}", picture.unseen.as_ref()?));
    pictures.into_iter().filter_map(said).collect()
}

impl Shot {
    fn unseen(&self, view: usize) -> Vec<String> {
        unseen([
            (format!("view {view}, reference"), &self.target),
            (format!("view {view}, character"), &self.fit),
        ])
    }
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
    camera: Camera,
    size: [u32; 2],
    unit: &'static str,
    scale_mm: f32,
    paired_pixels: usize,
    clipped_pixels: usize,
}

fn depth_data(shot: &Shot, scale: f32) -> DepthData {
    DepthData {
        camera: shot.target.camera,
        size: shot.target.size,
        unit: "mm",
        scale_mm: scale,
        paired_pixels: shot.difference.paired(),
        clipped_pixels: shot.difference.clipped(scale),
    }
}

fn relief_render(tree: &PartTree, view: &View, request: &Request, bundle: &Bundle) -> Result<Render, Error> {
    let mut recipe = request.recipe.clone();
    recipe.shading = Some(bundle.shading.clone());
    recipe.hide.extend(request.hide.into_iter().flatten().cloned());
    render(
        tree,
        view,
        recipe,
        &sized(request.size, bundle.size, request.backend),
        None,
    )
}

fn relief_tile(render: &Render, bundle: &Bundle) -> Tile {
    let covered: Vec<bool> = render.id.iter().map(|id| id[0] >= 0).collect();
    kata_view::relief(render, &covered, &bundle.settings)
}

/// The default review: per view, relief clay of the character and, with a reference, its signed depth
/// difference and feature overlay, in one sheet, with the metrics as data.
pub fn review(tree: &PartTree, request: &Request) -> Result<(Vec<u8>, Value), Error> {
    let bundle: Bundle = bundled("bundled review", REVIEW)?;
    let scale = request.scale.unwrap_or(bundle.settings.scale_mm);
    let groups = features(request, &bundle);
    let (mut tiles, mut data, mut warnings) = (Vec::new(), Vec::new(), Vec::new());
    let cameras = cameras(request.reference.unwrap_or(tree), request, &bundle)?;
    for (index, view) in cameras.into_iter().enumerate() {
        let Some(reference) = request.reference else {
            let render = relief_render(tree, &view, request, &bundle)?;
            tiles.push(relief_tile(&render, &bundle));
            warnings.extend(unseen([(format!("view {index}"), &render)]));
            data.push(json!({"camera": render.camera}));
            continue;
        };
        let shot = shoot(tree, reference, &view, request, &bundle)?;
        warnings.extend(shot.unseen(index));
        tiles.push(if request.hide.is_some() {
            relief_tile(
                &relief_render(tree, &shot.target.camera.into(), request, &bundle)?,
                &bundle,
            )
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
        data.push(json!({"camera": shot.target.camera, "depth": depth_data(&shot, scale), "features": reports(&shot, groups)}));
    }
    let columns = if request.reference.is_some() { 3 } else { 1 };
    let mut report = json!({"views": data, "warnings": warnings});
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

pub(crate) fn default_review(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let guide = args.json_opt("guide")?;
    let review = crate::review::Arguments::read(args)?;
    let request = crate::review::Request {
        guide: guide.as_ref(),
        ..review.request(args.character_opt("reference")?)
    };
    crate::review::review(args.character("character")?, &request).map(crate::Out::picture)
}
