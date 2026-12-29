//! Value-based export kernels: GLB and VRM 1.0 via `kata-export`.
use std::collections::BTreeMap;

use kata_export::{Error as ExportError, Gaze, NormalPolicy, Profile, ShadingNormalPolicy};
use kata_model::driver::Driver;
use kata_model::{
    ExpressionOptions, Image, MToon, Mapping, Material, Mesh, MorphBind, PartTree, SemanticPath, SpringBones,
};
use kata_view::png_rgba;
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::super::{Skeleton, to_python};
use super::{Geometry, from_python, from_python_opt, input};

type RawImages = BTreeMap<String, ([u32; 2], Vec<[u8; 4]>)>;

enum RunError {
    Export(ExportError),
    Png(String),
}

impl From<RunError> for PyErr {
    fn from(error: RunError) -> Self {
        match error {
            RunError::Export(ExportError::Gpu(err)) => PyRuntimeError::new_err(err.to_string()),
            RunError::Export(err @ (ExportError::Input(_) | ExportError::Gltf(_))) => {
                PyValueError::new_err(err.to_string())
            }
            RunError::Png(message) => PyRuntimeError::new_err(message),
        }
    }
}

fn parse_parts(parts: BTreeMap<String, Geometry>) -> PyResult<BTreeMap<SemanticPath, Mesh>> {
    parts
        .into_iter()
        .map(|(name, geometry)| Ok((name.parse::<SemanticPath>().map_err(input)?, geometry.0)))
        .collect()
}

fn extract_images(images: &Bound<'_, PyDict>) -> PyResult<RawImages> {
    let numpy = images.py().import("numpy")?;
    let mut out = BTreeMap::new();
    for (key, value) in images.iter() {
        let name: String = key.extract()?;
        let given = numpy.call_method1("asarray", (value,))?;
        let dtype: String = given.getattr("dtype")?.str()?.extract()?;
        if dtype != "uint8" {
            return Err(input(format!("images[{name:?}] must have dtype uint8; got {dtype}")));
        }
        let contiguous = numpy.call_method1("ascontiguousarray", (given,))?;
        let typed: PyReadonlyArrayDyn<'_, u8> = contiguous.extract()?;
        let shape = typed.shape();
        let [height, width, 4] = *shape else {
            return Err(input(format!(
                "images[{name:?}] must have shape (H, W, 4); got {shape:?}"
            )));
        };
        if height == 0 || width == 0 {
            return Err(input(format!("images[{name:?}] must have positive width and height")));
        }
        let size = [
            u32::try_from(width).map_err(input)?,
            u32::try_from(height).map_err(input)?,
        ];
        let pixels: Vec<[u8; 4]> = typed.as_slice()?.as_chunks::<4>().0.to_vec();
        out.insert(name, (size, pixels));
    }
    Ok(out)
}

fn encode_images(raw: &RawImages) -> Result<BTreeMap<String, Image>, RunError> {
    raw.iter()
        .map(|(name, (size, pixels))| {
            let data = png_rgba(*size, pixels).map_err(|err| RunError::Png(format!("image {name:?}: {err}")))?;
            Ok((
                name.clone(),
                Image {
                    mime_type: "image/png".into(),
                    data: data.into(),
                },
            ))
        })
        .collect()
}

fn load_profile(profile: &str) -> PyResult<Profile> {
    if let Some(builtin) = Profile::builtin(profile) {
        return Ok(builtin);
    }
    let text = std::fs::read_to_string(profile).map_err(|_| {
        let names = Profile::builtin_names();
        input(format!(
            "no profile {profile}; built-in profiles: {}; or give the path of a profile JSON file",
            names.join(", ")
        ))
    })?;
    Profile::parse(&text).map_err(|err| PyErr::from(RunError::Export(err)))
}

fn parse_shading_normal_policy(shading_normals: &str) -> PyResult<ShadingNormalPolicy> {
    match shading_normals {
        "bake_to_normal" => Ok(ShadingNormalPolicy::BakeToNormal),
        "keep" => Ok(ShadingNormalPolicy::Keep),
        other => Err(input(format!(
            "unknown shading_normals policy {other:?}; expected 'bake_to_normal' or 'keep'"
        ))),
    }
}

type MtoonRanges = BTreeMap<String, (Option<f64>, Option<f64>)>;

#[pyfunction(signature = (profile = "vrm1"))]
pub(super) fn kernel_profile_mtoon_ranges(profile: &str) -> PyResult<MtoonRanges> {
    let loaded = load_profile(profile)?;
    Ok(loaded
        .mtoon_ranges
        .into_iter()
        .map(|(field, [low, high])| (field, (low.and_then(|n| n.as_f64()), high.and_then(|n| n.as_f64()))))
        .collect())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DetailedExpression {
    #[serde(default, alias = "morphTargetBinds")]
    morphs: Vec<MorphBind>,
    #[serde(flatten)]
    options: ExpressionOptions,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ExpressionInput {
    Binds(Vec<MorphBind>),
    Detailed(DetailedExpression),
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct MappingInput {
    #[serde(default)]
    bones: BTreeMap<String, String>,
    #[serde(default)]
    expressions: BTreeMap<String, ExpressionInput>,
}

fn parse_mapping(value: Option<&Bound<'_, PyAny>>) -> PyResult<(Mapping, BTreeMap<String, ExpressionOptions>)> {
    let input_map: MappingInput = from_python_opt(value, "mapping")?.unwrap_or_default();
    let mut expressions = BTreeMap::new();
    let mut expression_options = BTreeMap::new();
    for (name, expr) in input_map.expressions {
        match expr {
            ExpressionInput::Binds(binds) => {
                expressions.insert(name, binds);
            }
            ExpressionInput::Detailed(detailed) => {
                if !detailed.morphs.is_empty() || detailed.options.is_empty() {
                    expressions.insert(name.clone(), detailed.morphs);
                }
                if !detailed.options.is_empty() {
                    expression_options.insert(name, detailed.options);
                }
            }
        }
    }
    Ok((
        Mapping {
            bones: input_map.bones,
            expressions,
        },
        expression_options,
    ))
}

#[pyfunction(signature = (parts, materials, images, *, skeleton = None, mapping = None, drivers = None, spring_bones = None, shading_normals = "bake_to_normal"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_export_glb<'py>(
    py: Python<'py>,
    parts: BTreeMap<String, Geometry>,
    materials: &Bound<'py, PyAny>,
    images: &Bound<'py, PyDict>,
    skeleton: Option<PyRef<'_, Skeleton>>,
    mapping: Option<&Bound<'py, PyAny>>,
    drivers: Option<&Bound<'py, PyAny>>,
    spring_bones: Option<&Bound<'py, PyAny>>,
    shading_normals: &str,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let parts = parse_parts(parts)?;
    let materials: BTreeMap<String, Material> = from_python(materials, "materials")?;
    let raw_images = extract_images(images)?;
    let skeleton = skeleton.map(|rig| rig.inner.clone());
    let (mapping, expression_options) = parse_mapping(mapping)?;
    let drivers: BTreeMap<String, Driver> = from_python_opt(drivers, "drivers")?.unwrap_or_default();
    let spring_bones: SpringBones = from_python_opt(spring_bones, "spring_bones")?.unwrap_or_default();
    let shading_policy = parse_shading_normal_policy(shading_normals)?;

    let (bytes, manifest) = py.detach(|| {
        let encoded = encode_images(&raw_images)?;
        let tree = PartTree {
            parts,
            skeleton,
            materials,
            images: encoded,
            drivers,
            spring_bones,
            mapping,
            expression_options,
            ..PartTree::default()
        };
        kata_export::core(&tree, shading_policy).map_err(RunError::Export)
    })?;

    Ok((PyBytes::new(py, &bytes), to_python(py, &manifest)?))
}

fn parse_normal_policy(normals: &str) -> PyResult<NormalPolicy> {
    match normals {
        "transform" => Ok(NormalPolicy::Transform),
        "recompute" => Ok(NormalPolicy::Recompute),
        other => Err(input(format!(
            "unknown normals policy {other:?}; expected 'transform' or 'recompute'"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction(signature = (parts, materials, mtoons, images, meta, *, skeleton = None, mapping = None, drivers = None, spring_bones = None, profile = "vrm1", normals = "transform", shading_normals = "bake_to_normal", gaze = None, first_person = None, look_at_output_scale = None, preview = false))]
pub(super) fn kernel_export_vrm<'py>(
    py: Python<'py>,
    parts: BTreeMap<String, Geometry>,
    materials: &Bound<'py, PyAny>,
    mtoons: &Bound<'py, PyAny>,
    images: &Bound<'py, PyDict>,
    meta: &Bound<'py, PyAny>,
    skeleton: Option<PyRef<'_, Skeleton>>,
    mapping: Option<&Bound<'py, PyAny>>,
    drivers: Option<&Bound<'py, PyAny>>,
    spring_bones: Option<&Bound<'py, PyAny>>,
    profile: &str,
    normals: &str,
    shading_normals: &str,
    gaze: Option<&Bound<'py, PyAny>>,
    first_person: Option<&Bound<'py, PyAny>>,
    look_at_output_scale: Option<f32>,
    preview: bool,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let parts = parse_parts(parts)?;
    let materials: BTreeMap<String, Material> = from_python(materials, "materials")?;
    let mtoons: BTreeMap<String, MToon> = from_python(mtoons, "mtoons")?;
    let raw_images = extract_images(images)?;
    let meta: Map<String, Value> = from_python(meta, "meta")?;
    let skeleton = skeleton.map(|rig| rig.inner.clone());
    let (mapping, expression_options) = parse_mapping(mapping)?;
    let drivers: BTreeMap<String, Driver> = from_python_opt(drivers, "drivers")?.unwrap_or_default();
    let spring_bones: SpringBones = from_python_opt(spring_bones, "spring_bones")?.unwrap_or_default();
    let gaze: Gaze = from_python_opt(gaze, "gaze")?.unwrap_or_default();
    let first_person = from_python_opt(first_person, "first_person")?.unwrap_or_default();
    let mut loaded_profile = load_profile(profile)?;
    if preview {
        // A material or part can be previewed before the humanoid and publication metadata are complete.
        loaded_profile.meta.required.clear();
        for bone in &mut loaded_profile.humanoid {
            bone.required = false;
        }
    }
    if let Some(degrees) = look_at_output_scale {
        loaded_profile = loaded_profile
            .with_look_at_output_scale(degrees)
            .map_err(RunError::Export)?;
    }
    let normal_policy = parse_normal_policy(normals)?;
    let shading_policy = parse_shading_normal_policy(shading_normals)?;

    let (bytes, manifest) = py.detach(|| {
        let encoded = encode_images(&raw_images)?;
        let tree = PartTree {
            parts,
            skeleton,
            materials,
            images: encoded,
            drivers,
            spring_bones,
            mapping,
            expression_options,
            first_person,
            ..PartTree::default()
        };
        kata_export::export_mtoon(
            &tree,
            &loaded_profile,
            &gaze,
            &meta,
            &mtoons,
            normal_policy,
            shading_policy,
        )
        .map_err(RunError::Export)
    })?;

    Ok((PyBytes::new(py, &bytes), to_python(py, &manifest)?))
}
