mod core;
mod domain;

pub use crate::core::op::{Arg, Args, Array, Domain, Frame, Op, Out};
pub use crate::core::spec::{lookup, ops, spec};
use crate::core::{diff, modeling, primitives, receipt, resources, spec, validate, verify};
pub use crate::core::{edits, ranges, review, turnaround};
pub use crate::domain::DOMAINS;
use crate::domain::check::{conform, triage};
pub use crate::domain::face::features;
pub use crate::domain::view::{pick, video};
pub use crate::domain::{anatomy, deform, expression, face, garment, hair, layer, param, sculpt, shading, surface};

pub use conform::{STANDARD, conform};
pub use diff::{diff, fingerprint};
pub use kata_conform::{Item as ConformItem, Report as ConformReport};
pub use modeling::{
    closest_points, garment_shell, generation_receipt, hair_cards, invalidate, mark_edited, project_points,
    transfer_weights,
};
pub use primitives::{append_chains, blend_weights, merge_weights, profile, strip};
pub use receipt::{Edit, Receipt};
pub use resources::{INDEX_ENV, resources};
pub use triage::{Request as TriageRequest, triage};
use validate::{check_faces, check_material, check_skin};
pub use verify::{Expect, ProblemCount, Surprise, Verdict, verify};

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

pub use kata_annotate::Annotation;
pub use kata_check::{Finding as CheckFinding, Issue as CheckIssue, PoseSet, Report as CheckReport};
use kata_export::{Manifest, Profile};
pub use kata_kernel::Pose;
pub use kata_kernel::resample::Welded;
use kata_kernel::weights;
pub use kata_kernel::weights::{INFLUENCES, Skin, Weights};
pub use kata_lib::import::{MMD_UNIT_METERS, Options as ImportOptions};
pub use kata_lib::intersect::Hits;
use kata_lib::{gltf, import, intersect, mesh};
use kata_model::{
    Column, Footprint, IMAGE_MIME_TYPES, Image, Mapping, Material, Mesh, OpSpec, Param, PartTree, Relations, Report,
    SemanticPath, Skeleton, registry,
};
pub use kata_rig::Moves;
pub use kata_view::{Backend, Channel, Program, Recipe, Render, ShadingChoice};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Input(String),
    #[error("{}", .0.message)]
    Problem(Box<Problem>),
    #[error("{0}")]
    Bundled(String),
    #[error("{0}")]
    Gltf(#[from] gltf::Error),
    #[error("{file}: {source}")]
    Io { file: String, source: std::io::Error },
    #[error("{0}")]
    Render(String),
}

/// An error as data: what went wrong, where, what would have been valid, and what to try.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Problem {
    pub code: &'static str,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

/// Every error code an op can give, with what it means.
pub const ERRORS: &[(&str, &str)] = &[
    (
        "invalid_input",
        "a value has the wrong shape, type or range; the message says which and what is valid",
    ),
    ("unknown_part", "no part at that path; expected lists the parts"),
    (
        "unknown_name",
        "a material, image, control, expression, recipe or profile the character or bundle lacks",
    ),
    (
        "unknown_measure",
        "a measure the body set does not define; expected lists the measures",
    ),
    (
        "in_use",
        "refused while something still refers to it; remove or replace the user first",
    ),
    (
        "bundled_data",
        "a bundled asset failed to parse; a bug in Kata, not in the call",
    ),
    ("io", "a file could not be read or written"),
    ("gltf", "a file is not valid glTF"),
    (
        "render",
        "rendering failed: no usable Vulkan adapter, or image encoding",
    ),
];

impl Error {
    /// A name that is not there, with the names that are.
    pub fn unknown<S: AsRef<str>>(
        code: &'static str,
        name: &str,
        known: impl IntoIterator<Item = S>,
        message: String,
    ) -> Self {
        let known: Vec<String> = known.into_iter().map(|name| name.as_ref().to_owned()).collect();
        let suggestion = known
            .iter()
            .filter(|_| !name.is_empty())
            .find(|candidate| candidate.contains(name) || name.contains(candidate.as_str()))
            .map(|close| format!("did you mean {close}?"));
        Self::Problem(Box::new(Problem {
            code,
            message,
            target: Some(name.to_owned()),
            expected: Some(json!(known)),
            actual: Some(json!(name)),
            suggestion,
        }))
    }

    /// Any error in the structured form.
    #[must_use]
    pub fn problem(&self) -> Problem {
        let plain = |code| Problem {
            code,
            message: self.to_string(),
            ..Problem::default()
        };
        match self {
            Self::Problem(problem) => (**problem).clone(),
            Self::Input(_) => plain("invalid_input"),
            Self::Bundled(_) => plain("bundled_data"),
            Self::Gltf(_) => plain("gltf"),
            Self::Io { .. } => plain("io"),
            Self::Render(_) => plain("render"),
        }
    }
}

pub fn input(error: impl std::fmt::Display) -> Error {
    Error::Input(error.to_string())
}

impl From<import::Error> for Error {
    fn from(error: import::Error) -> Self {
        match error {
            import::Error::Gltf(error) => Self::Gltf(error),
            error => Self::Input(error.to_string()),
        }
    }
}

impl From<kata_view::Error> for Error {
    fn from(error: kata_view::Error) -> Self {
        match error {
            kata_view::Error::Png(_) | kata_view::Error::Gpu(_) | kata_view::Error::Pipeline(_) => {
                Self::Render(error.to_string())
            }
            kata_view::Error::Shading { ref name, ref known } => {
                Self::unknown("unknown_name", name, known.split(", "), error.to_string())
            }
            _ => Self::Input(error.to_string()),
        }
    }
}

impl From<kata_export::Error> for Error {
    fn from(error: kata_export::Error) -> Self {
        match error {
            kata_export::Error::Input(message) => Self::Input(message),
            kata_export::Error::Gltf(error) => Self::Gltf(error),
        }
    }
}

/// How a receipt or report says the call used the character's own mapping.
pub const OWN_MAPPING: &str = "mapping: the character's own";

pub const DEFAULT_POSES: &str = include_str!("../../../assets/poses.json");
pub const RECIPES: &str = include_str!("../../../assets/recipes.json");
pub const THRESHOLDS: &str = include_str!("../../../assets/check.json");

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Thresholds {
    touch: f32,
    self_contact: Vec<String>,
    rank: Vec<kata_check::Measure>,
    top: usize,
    views: Vec<String>,
}

fn thresholds() -> Result<Thresholds, Error> {
    bundled("bundled thresholds", THRESHOLDS)
}

fn limits(touch: Option<f32>, bundle: &Thresholds) -> kata_check::Limits {
    kata_check::Limits {
        touch: touch.unwrap_or(bundle.touch),
        self_contact: bundle.self_contact.clone(),
        rank: bundle.rank.clone(),
    }
}

fn parse(path: &str) -> Result<SemanticPath, Error> {
    path.parse().map_err(|error| Error::Input(format!("{error}")))
}

pub fn load(file: &Path) -> Result<(PartTree, Report), Error> {
    load_with(file, ImportOptions::default())
}

pub fn load_with(file: &Path, options: ImportOptions) -> Result<(PartTree, Report), Error> {
    let io = |source| Error::Io {
        file: file.display().to_string(),
        source,
    };
    let mut bytes = Vec::new();
    if file == Path::new("-") {
        std::io::stdin().read_to_end(&mut bytes).map_err(io)?;
    } else {
        bytes = std::fs::read(file).map_err(io)?;
    }
    let loaded = import::read(&bytes, file.parent(), options)?;
    loaded
        .0
        .skeleton
        .as_ref()
        .map(Skeleton::validate)
        .transpose()
        .map_err(input)?;
    Ok(loaded)
}

pub fn glb(tree: &PartTree) -> Result<Vec<u8>, Error> {
    Ok(gltf::write(tree)?)
}

pub fn save(tree: &PartTree, file: &Path) -> Result<(), Error> {
    std::fs::write(file, glb(tree)?).map_err(|source| Error::Io {
        file: file.display().to_string(),
        source,
    })
}

pub fn parts<'a>(tree: &'a PartTree, prefix: Option<&str>) -> Result<Vec<&'a SemanticPath>, Error> {
    let prefix = prefix.map(parse).transpose()?;
    Ok(tree
        .parts
        .keys()
        .filter(|path| prefix.as_ref().is_none_or(|prefix| path.is_within(prefix)))
        .collect())
}

pub fn part<'a>(tree: &'a PartTree, path: &str) -> Result<&'a Mesh, Error> {
    tree.parts.get(&parse(path)?).ok_or_else(|| {
        let known: Vec<_> = tree.parts.keys().map(SemanticPath::as_str).collect();
        let message = format!("no part {path}; parts: {}", known.join(", "));
        Error::unknown("unknown_part", path, known, message)
    })
}

pub fn with_part(tree: &PartTree, path: &str, mut mesh: Mesh) -> Result<PartTree, Error> {
    let path = parse(path)?;
    if mesh
        .source
        .as_ref()
        .is_none_or(|source| source.params.get("path").is_some_and(|p| p != path.as_str()))
    {
        mark_edited(&mut mesh);
    } else if let Some(old) = tree.parts.get(&path) {
        invalidate(old, &mut mesh);
    }
    insert_part(tree.clone(), path, mesh)
}

fn insert_part(mut tree: PartTree, path: SemanticPath, mesh: Mesh) -> Result<PartTree, Error> {
    mesh.validate().map_err(input)?;
    check_skin(&path, &mesh, tree.skeleton.as_ref())?;
    check_material(&tree, &path, &mesh)?;
    tree.parts.insert(path, mesh);
    Ok(tree)
}

pub fn without_part(tree: &PartTree, path: &str) -> Result<PartTree, Error> {
    part(tree, path)?;
    let path = parse(path)?;
    let mut tree = tree.clone();
    tree.parts.remove(&path);
    tree.mapping.expressions.retain(|_, binds| {
        let before = binds.len();
        binds.retain(|bind| bind.part != path);
        before == 0 || !binds.is_empty()
    });
    Ok(tree)
}

pub fn with_mapping(tree: &PartTree, mapping: Mapping) -> Result<PartTree, Error> {
    let joints = tree.skeleton.as_ref().map_or(&[][..], |skeleton| &skeleton.names[..]);
    if let Some((name, joint)) = mapping.bones.iter().find(|(_, joint)| !joints.contains(joint)) {
        return Err(Error::Input(format!(
            "mapping.bones.{name} names joint {joint}; joints: {}",
            joints.join(", ")
        )));
    }
    for (name, binds) in &mapping.expressions {
        for bind in binds {
            let mesh = part(tree, bind.part.as_str())?;
            if !mesh.morphs.iter().any(|(morph, _)| *morph == bind.morph) {
                let known: Vec<&str> = mesh.morphs.iter().map(|(morph, _)| morph.as_str()).collect();
                return Err(Error::Input(format!(
                    "mapping.expressions.{name} binds morph {} of part {}; morphs: {}",
                    bind.morph,
                    bind.part,
                    known.join(", ")
                )));
            }
        }
    }
    Ok(PartTree {
        mapping,
        ..tree.clone()
    })
}

pub fn annotate(tree: &PartTree, source: Option<&str>, rest: bool) -> Result<(PartTree, Annotation), Error> {
    kata_annotate::annotate(tree, source, rest).map_err(|error| match error {
        kata_annotate::Error::Input(message) | kata_annotate::Error::Data(message) => Error::Input(message),
    })
}

#[must_use]
pub fn sources() -> Value {
    kata_model::source::raw_sources()
}

pub fn with_skeleton(
    tree: &PartTree,
    skeleton: Option<Skeleton>,
    parts: impl IntoIterator<Item = (String, Mesh)>,
) -> Result<PartTree, Error> {
    if let Some(skeleton) = &skeleton {
        skeleton.validate().map_err(input)?;
    }
    let mut tree = PartTree {
        skeleton,
        ..tree.clone()
    };
    for (path, mesh) in parts {
        let path = parse(&path)?;
        mesh.validate().map_err(input)?;
        check_material(&tree, &path, &mesh)?;
        tree.parts.insert(path, mesh);
    }
    for (path, mesh) in &tree.parts {
        check_skin(path, mesh, tree.skeleton.as_ref())?;
    }
    Ok(tree)
}

pub fn part_path(name: &str) -> Result<SemanticPath, Error> {
    gltf::part_path(name, &mut Report::default()).map_err(input)
}

pub fn prune_joints(tree: &PartTree, keep: &[String]) -> Result<(PartTree, Moves), Error> {
    kata_rig::prune(tree, keep).map_err(input)
}

pub fn rename_joints(tree: &PartTree, names: &BTreeMap<String, String>) -> Result<PartTree, Error> {
    let renamed = kata_rig::rename(tree, names).map_err(input)?;
    renamed
        .skeleton
        .as_ref()
        .map(Skeleton::validate)
        .transpose()
        .map_err(input)?;
    Ok(renamed)
}

pub fn retarget(
    tree: &PartTree,
    skeleton: &Skeleton,
    joints: Option<&BTreeMap<String, String>>,
) -> Result<(PartTree, Moves), Error> {
    skeleton.validate().map_err(input)?;
    kata_rig::retarget(tree, skeleton, joints).map_err(input)
}

pub fn vertex_normals(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Result<Column<[f32; 3]>, Error> {
    check_faces("faces", positions, faces)?;
    Ok(mesh::vertex_normals(positions, faces))
}

#[must_use]
pub fn weld(part: &Mesh) -> (Mesh, Column<u32>, Welded) {
    kata_kernel::resample::weld(part, &mesh::position_remap(&part.positions))
}

pub fn boundary_loops(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Result<Vec<Vec<u32>>, Error> {
    check_faces("faces", positions, faces)?;
    Ok(mesh::boundary_loops(positions, faces))
}

pub fn limit_weights(joints: &[[u16; 4]], weights: &[[f32; 4]], limit: usize) -> Result<Skin, Error> {
    primitives::matching_rows(joints.len(), weights.len())?;
    weights::limit(joints, weights, limit).map_err(input)
}

pub fn pack_weights(dense: &[f32], joints: usize, limit: usize) -> Result<Skin, Error> {
    weights::pack(dense, joints, limit).map_err(input)
}

pub fn with_material(tree: &PartTree, name: &str, material: Material) -> Result<PartTree, Error> {
    if let Some(texture) = material
        .textures()
        .find(|texture| !tree.images.contains_key(&texture.image))
    {
        let known: Vec<_> = tree.images.keys().map(String::as_str).collect();
        return Err(Error::Input(format!(
            "material {name} uses image {}; images: {} (add it with with_image)",
            texture.image,
            known.join(", ")
        )));
    }
    if let Some(toon) = &material.toon {
        registry()
            .validate(toon)
            .map_err(|message| Error::Input(format!("material {name}: {message}")))?;
    }
    let mut tree = tree.clone();
    tree.materials
        .insert(name.to_owned(), material.with_core(&registry().core));
    Ok(tree)
}

pub fn with_image(tree: &PartTree, name: &str, image: Image) -> Result<PartTree, Error> {
    if !IMAGE_MIME_TYPES.contains(&image.mime_type.as_str()) {
        return Err(Error::Input(format!(
            "image {name} has mime_type {}; glTF images are {}",
            image.mime_type,
            IMAGE_MIME_TYPES.join(" or ")
        )));
    }
    let mut tree = tree.clone();
    tree.images.insert(name.to_owned(), image);
    Ok(tree)
}

pub fn without_material(tree: &PartTree, name: &str) -> Result<PartTree, Error> {
    known(name, "material", tree.materials.keys())?;
    if let Some(path) = tree
        .parts
        .iter()
        .find_map(|(path, mesh)| (mesh.material.as_deref() == Some(name)).then_some(path))
    {
        return Err(in_use(
            name,
            path.as_str(),
            format!("part {path} uses material {name}; give it another material or none first"),
        ));
    }
    let mut tree = tree.clone();
    tree.materials.remove(name);
    Ok(tree)
}

pub fn without_image(tree: &PartTree, name: &str) -> Result<PartTree, Error> {
    known(name, "image", tree.images.keys())?;
    if let Some(material) = tree.materials.iter().find_map(|(material, value)| {
        value
            .textures()
            .any(|texture| texture.image == name)
            .then_some(material)
    }) {
        return Err(in_use(
            name,
            material,
            format!("material {material} uses image {name}; replace that material first"),
        ));
    }
    let mut tree = tree.clone();
    tree.images.remove(name);
    Ok(tree)
}

fn in_use(name: &str, user: &str, message: String) -> Error {
    Error::Problem(Box::new(Problem {
        code: "in_use",
        message,
        target: Some(name.to_owned()),
        actual: Some(json!(user)),
        suggestion: Some(format!("change or remove {user} first")),
        ..Problem::default()
    }))
}

fn known<'a>(name: &str, kind: &str, known: impl Iterator<Item = &'a String>) -> Result<(), Error> {
    let known: Vec<_> = known.map(String::as_str).collect();
    if known.contains(&name) {
        return Ok(());
    }
    let message = format!("no {kind} {name}; {kind}s: {}", known.join(", "));
    Err(Error::unknown("unknown_name", name, known, message))
}

pub fn export(
    tree: &PartTree,
    profile: &str,
    mapping: Option<&str>,
    meta: Option<&str>,
) -> Result<(Vec<u8>, Manifest), Error> {
    let result = distribution(tree, profile, mapping, meta)?;
    Ok((result.bytes, result.manifest))
}

fn distribution(
    tree: &PartTree,
    profile: &str,
    mapping: Option<&str>,
    meta: Option<&str>,
) -> Result<kata_export::Distribution, Error> {
    if profile == kata_export::CORE {
        return Ok(kata_export::core(tree)?);
    }
    let profile = match Profile::builtin(profile) {
        Some(profile) => profile,
        None => Profile::parse(&std::fs::read_to_string(profile).map_err(|_| {
            let mut names = Profile::builtin_names();
            names.push(kata_export::CORE);
            let message = format!(
                "no profile {profile}; built-in profiles: {}; or give the path of a profile JSON file",
                names.join(", ")
            );
            Error::unknown("unknown_name", profile, names, message)
        })?)?,
    };
    let invalid = |what: &'static str| move |error: serde_json::Error| Error::Input(format!("{what}: {error}"));
    Ok(kata_export::vrm(
        tree,
        &profile,
        &mapping
            .map(serde_json::from_str::<Mapping>)
            .transpose()
            .map_err(invalid("mapping"))?
            .unwrap_or_else(|| tree.mapping.clone()),
        &meta
            .map_or_else(|| Ok(Map::new()), serde_json::from_str)
            .map_err(invalid("meta"))?,
    )?)
}

#[must_use]
pub fn with_relations(tree: &PartTree, relations: Relations) -> PartTree {
    PartTree {
        relations,
        ..tree.clone()
    }
}

/// What a check compares against: an earlier report that lists all its issues, or the earlier character itself,
/// which is checked here with the same poses, mapping, relations and touch.
#[derive(Clone, Copy, Debug)]
pub enum Baseline<'a> {
    Report(&'a CheckReport),
    Character(&'a PartTree),
}

pub fn check(
    tree: &PartTree,
    poses: Option<&PoseSet>,
    mapping: Option<&Mapping>,
    relations: Option<&Relations>,
    touch: Option<f32>,
    baseline: Option<Baseline>,
    show: Show,
) -> Result<CheckReport, Error> {
    let bundled: PoseSet = bundled("bundled poses", DEFAULT_POSES)?;
    let bundle = thresholds()?;
    let limits = limits(touch, &bundle);
    let run = |tree: &PartTree, baseline: Option<&CheckReport>| {
        let mut report = kata_check::check(
            tree,
            poses.unwrap_or(&bundled),
            Some(mapping.unwrap_or(&tree.mapping)),
            relations.unwrap_or(&tree.relations),
            &limits,
            baseline,
        )
        .map_err(input)?;
        report.inputs.character = Some(fingerprint(tree));
        Ok::<_, Error>(report)
    };
    let earlier = match baseline {
        Some(Baseline::Character(earlier)) => Some(run(earlier, None)?),
        _ => None,
    };
    let given = match baseline {
        Some(Baseline::Report(report)) => Some(report),
        _ => earlier.as_ref(),
    };
    let mut report = run(tree, given)?;
    if touch.is_none() {
        report
            .defaults
            .push(format!("touch: {} m, bundled (default_thresholds)", limits.touch));
    }
    if poses.is_none() {
        report.defaults.push("poses: the bundled set (default_poses)".into());
    }
    if relations.is_none() {
        report.defaults.push("relations: the character's own".into());
    }
    if mapping.is_none() {
        report.defaults.push(OWN_MAPPING.into());
    }
    if show.top.is_none() {
        report
            .defaults
            .push(format!("top: {} issues, bundled (default_thresholds)", bundle.top));
    }
    if !show.detail {
        report.findings.clear();
    }
    Ok(shorten(report, show.top.unwrap_or(bundle.top)))
}

/// How much of a check report to keep.
#[derive(Clone, Copy, Debug, Default)]
pub struct Show {
    /// How many issues to list, all for 0; None is the bundled number.
    pub top: Option<usize>,
    /// Keep every finding, with its faces.
    pub detail: bool,
}

/// The first `top` issues, all of them for 0, with the rest counted in `omitted`.
fn shorten(mut report: CheckReport, top: usize) -> CheckReport {
    if top > 0 && report.issues.len() > top {
        report.omitted = report.issues.len() - top;
        report.issues.truncate(top);
    }
    report
}

pub fn pose(tree: &PartTree, pose: &Pose, mapping: Option<&Mapping>) -> Result<PartTree, Error> {
    kata_kernel::pose(tree, pose, Some(mapping.unwrap_or(&tree.mapping))).map_err(input)
}

pub fn bake_rest_pose(tree: &PartTree, pose: &Pose, mapping: Option<&Mapping>) -> Result<PartTree, Error> {
    Ok(kata_kernel::bake(&self::pose(tree, pose, mapping)?))
}

#[must_use]
pub fn evaluate(tree: &PartTree) -> BTreeMap<SemanticPath, Column<[f32; 3]>> {
    kata_kernel::evaluate(tree)
}

#[must_use]
pub fn world_matrices(tree: &PartTree) -> Column<[[f32; 4]; 4]> {
    tree.skeleton.as_ref().map_or_default(kata_kernel::world_matrices)
}

#[derive(Clone, Debug, Default)]
pub struct Overrides {
    pub part: Option<String>,
    pub at: Option<[f32; 3]>,
    pub radius: Option<f32>,
    pub isolate: Option<bool>,
    pub size: Option<[u32; 2]>,
    pub crop: Option<[u32; 4]>,
    pub backend: Option<Backend>,
    pub mapping: Option<Mapping>,
    pub lighting: Option<kata_view::LightingChoice>,
    pub shading: Option<kata_view::ShadingChoice>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    options: kata_view::Options,
    recipes: BTreeMap<String, kata_view::Recipe>,
}

pub fn recipe(name: &str) -> Result<Recipe, Error> {
    let mut bundle: Bundle = bundled("bundled recipes", RECIPES)?;
    bundle.recipes.remove(name).ok_or_else(|| {
        let known: Vec<_> = bundle.recipes.keys().map(String::as_str).collect();
        let message = format!(
            "no recipe {name}; bundled: {}; or give a recipe value",
            known.join(", ")
        );
        Error::unknown("unknown_name", name, known, message)
    })
}

pub fn recipe_value(mut value: serde_json::Value) -> Result<Recipe, Error> {
    let Some(base) = value.as_object_mut().and_then(|fields| fields.remove("base")) else {
        return from_json("recipe", &value.to_string());
    };
    let name = base
        .as_str()
        .ok_or_else(|| Error::Input("a recipe base is the name of a bundled recipe".into()))?;
    let mut merged = serde_json::to_value(recipe(name)?).expect("a recipe serializes");
    if let (Some(into), serde_json::Value::Object(fields)) = (merged.as_object_mut(), value) {
        into.extend(fields);
    }
    from_json("recipe", &merged.to_string())
}

/// A recipe given as the name of a bundled one or as a value (which may name a `base`).
pub fn recipe_arg(value: &Value) -> Result<Recipe, Error> {
    value.as_str().map_or_else(|| recipe_value(value.clone()), recipe)
}

pub fn view(tree: &PartTree, recipe: Recipe, overrides: &Overrides, pose: Option<&Pose>) -> Result<Render, Error> {
    view_through(tree, recipe, overrides, pose, None)
}

/// [`view`] from the camera of another render, so the two compare pixel for pixel; a bone target is not resolved then.
pub fn view_through(
    tree: &PartTree,
    mut recipe: Recipe,
    overrides: &Overrides,
    pose: Option<&Pose>,
    camera: Option<&kata_view::Camera>,
) -> Result<Render, Error> {
    let mut options = bundled::<Bundle>("bundled recipes", RECIPES)?.options;
    let mut defaults = vec!["shading: the bundled base and background".to_owned()];
    if recipe.lighting.is_none() && overrides.lighting.is_none() {
        defaults.push(format!("lighting: {} (bundled)", options.shading.lighting));
    }
    if overrides.size.is_none() {
        defaults.push(format!("size: {:?} (bundled)", options.size));
    }
    if overrides.backend.is_none() {
        defaults.push(format!("backend: {:?} (bundled)", options.backend));
    }
    options.size = overrides.size.unwrap_or(options.size);
    options.crop = overrides.crop.or(options.crop);
    options.backend = overrides.backend.unwrap_or(options.backend);
    recipe.isolate = overrides.isolate.unwrap_or(recipe.isolate);
    recipe.lighting = overrides.lighting.clone().or(recipe.lighting);
    let program = match &overrides.shading {
        Some(kata_view::ShadingChoice::Named(name)) => {
            recipe.shading = Some(name.clone());
            None
        }
        Some(kata_view::ShadingChoice::Given(value)) => Some(kata_view::Program::load(&value.manifest, &value.source)?),
        None => None,
    };
    if recipe.shading.is_none() && program.is_none() {
        defaults.push(format!("shading: {} (bundled)", options.shading.program));
    }
    recipe.target = match (&overrides.part, overrides.at, overrides.radius) {
        (Some(_), Some(_), _) => return Err(Error::Input("give part or at, not both".into())),
        (Some(part), None, _) => kata_view::Target::Part(parse(part)?),
        (None, Some(at), Some(radius)) => kata_view::Target::Point { at, radius },
        (None, Some(_), None) => return Err(Error::Input("at needs radius, in meters".into())),
        (None, None, _) => recipe.target,
    };
    let posed = pose
        .map(|pose| self::pose(tree, pose, overrides.mapping.as_ref()))
        .transpose()?;
    let tree = posed.as_ref().unwrap_or(tree);
    let positions = kata_kernel::evaluate(tree);
    if camera.is_some()
        && matches!(
            recipe.target,
            kata_view::Target::Bone(_) | kata_view::Target::BoneSphere(_)
        )
    {
        recipe.target = kata_view::Target::Whole;
    }
    if let kata_view::Target::Bone(bone) | kata_view::Target::BoneSphere(bone) = &recipe.target {
        let [min, max] = bone_bounds(
            tree,
            &positions,
            bone,
            Some(overrides.mapping.as_ref().unwrap_or(&tree.mapping)),
        )?;
        recipe.target = if matches!(recipe.target, kata_view::Target::BoneSphere(_)) {
            let (low, high) = (glam::Vec3::from(min), glam::Vec3::from(max));
            kata_view::Target::Point {
                at: ((low + high) * 0.5).to_array(),
                radius: (high - low).length() * 0.5,
            }
        } else {
            kata_view::Target::Bounds { min, max }
        };
    }
    let mut normals = kata_kernel::evaluate_normals(tree);
    let mut shaded;
    let tree = if tree.parts.values().any(|m| {
        ["_HAIR_HIGHLIGHT", "_KATA_OUTLINE_NORMAL", "_KATA_SHADING_NORMAL"]
            .iter()
            .any(|n| m.attributes.contains_key(*n))
    }) {
        shaded = tree.clone();
        kata_kernel::skin_directions(
            &mut shaded,
            &["_KATA_OUTLINE_NORMAL", "_KATA_SHADING_NORMAL"],
            &["_HAIR_HIGHLIGHT"],
        );
        &shaded
    } else {
        tree
    };
    let geometry = positions
        .into_iter()
        .map(|(path, positions)| {
            let normals = normals.remove(&path);
            (path, kata_view::Geometry { positions, normals })
        })
        .collect();
    let mapping = overrides.mapping.as_ref().unwrap_or(&tree.mapping);
    let setup = kata_view::Setup {
        camera,
        frames: frames(tree, &options.frames, mapping),
        program: program.as_ref(),
    };
    let mut render = kata_view::render_through(tree, &geometry, &recipe, &options, &setup)?;
    defaults.append(&mut render.defaults);
    render.defaults = defaults;
    Ok(render)
}

/// The posed world axes of each frame's joint: its rest model axes carried by the joint's skinning.
fn frames(tree: &PartTree, joints: &BTreeMap<kata_view::Frame, String>, mapping: &Mapping) -> kata_view::Frames {
    let Some(skeleton) = &tree.skeleton else {
        return kata_view::Frames::new();
    };
    let worlds = kata_kernel::world_matrices(skeleton);
    joints
        .iter()
        .filter_map(|(frame, bone)| {
            let joint = mapping.bones.get(bone).map_or(bone.as_str(), String::as_str);
            let index = skeleton.names.iter().position(|name| name == joint)?;
            let skinning = kata_kernel::matrix(&worlds[index]) * kata_kernel::matrix(&skeleton.inverse_binds[index]);
            let axis = |axis: glam::Vec3| skinning.transform_vector3(axis).normalize().to_array();
            Some((*frame, [axis(glam::Vec3::X), axis(glam::Vec3::Y), axis(glam::Vec3::Z)]))
        })
        .collect()
}

fn bone_bounds(
    tree: &PartTree,
    positions: &BTreeMap<SemanticPath, Column<[f32; 3]>>,
    bone: &str,
    mapping: Option<&Mapping>,
) -> Result<[[f32; 3]; 2], Error> {
    let skeleton = tree
        .skeleton
        .as_ref()
        .ok_or_else(|| Error::Input(format!("target bone {bone} needs a skeleton")))?;
    let joint = mapping
        .and_then(|mapping| mapping.bones.get(bone))
        .map_or(bone, String::as_str);
    let root = skeleton
        .names
        .iter()
        .position(|name| name.as_str() == joint)
        .ok_or_else(|| {
            Error::Input(format!(
                "no joint {joint} for bone {bone}; give a mapping that names it, or use a joint: {}",
                skeleton.names.join(", ")
            ))
        })?;
    let points = tree.parts.iter().flat_map(|(path, mesh)| {
        let skin = mesh
            .joints
            .iter()
            .zip(mesh.weights.iter())
            .flat_map(|(joints, weights)| joints.iter().zip(weights.iter()));
        skin.zip(positions[path].iter())
            .filter_map(move |((joints, weights), point)| {
                let weight: f32 = joints
                    .iter()
                    .zip(weights)
                    .filter(|&(&joint, _)| usize::from(joint) == root)
                    .map(|(_, weight)| weight)
                    .sum();
                (weight > 0.5).then_some(*point)
            })
    });
    let points: Vec<[f32; 3]> = points.collect();
    if points.is_empty() {
        return Err(Error::Input(format!("no vertex is mainly skinned to {joint}")));
    }
    Ok(kata_model::bounds(points))
}

pub type Triangles<'a> = (&'a [[f32; 3]], &'a [[u32; 3]]);

pub fn intersecting_faces(a: Triangles<'_>, b: Option<Triangles<'_>>, touch: Option<f32>) -> Result<Hits, Error> {
    let touch = touch.map_or_else(|| thresholds().map(|bundle| bundle.touch), Ok)?;
    check_faces("a_faces", a.0, a.1)?;
    let Some(a) = intersect::surface(a.0, a.1) else {
        return Ok(Hits::default());
    };
    let Some(b) = b else {
        return Ok(intersect::self_intersecting_faces(&a, touch));
    };
    check_faces("b_faces", b.0, b.1)?;
    Ok(intersect::surface(b.0, b.1).map_or_else(Hits::default, |b| intersect::intersecting_faces(&a, &b, touch)))
}

pub fn from_json<T: DeserializeOwned>(what: &str, text: &str) -> Result<T, Error> {
    serde_json::from_str(text).map_err(|error| Error::Input(format!("{what}: {error}")))
}

/// An enum variant given by its name, like a backend.
pub fn from_name<T: DeserializeOwned>(what: &str, name: &str) -> Result<T, Error> {
    from_json(what, &json!(name).to_string())
}

/// Parse a bundled asset; a failure is Kata's, not the caller's.
pub fn bundled<T: DeserializeOwned>(what: &str, text: &str) -> Result<T, Error> {
    serde_json::from_str(text).map_err(|error| Error::Bundled(format!("{what}: {error}")))
}
