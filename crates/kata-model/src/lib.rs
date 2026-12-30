//! Character data, vocabulary, the attribute table and the delivery protocol. No algorithms, no other Kata crate.
mod attribute;
pub mod driver;
pub mod heuristics;
mod ids;
mod material;
mod mtoon;
mod normals;
mod path;
mod places;
pub mod protocol;
mod sets;
mod skin;
pub mod source;
pub mod spring_bone;
pub mod standard;
mod stats;
mod transform;
pub use skin::{SkinColumns, SkinRows, skin_columns};
mod validate;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

pub use attribute::{Attribute, Carry, Level, Spec, Values, VectorTransform, bare_name, insert_column};
pub use ids::element_id;
pub use material::{
    AlphaMode, ColorSpace, IMAGE_MIME_TYPES, Image, MagFilter, Material, MinFilter, Pbr, Sampler, TextureRef, Wrap,
    compact,
};
pub use mtoon::{MTOON_SPEC_VERSION, MToon, OutlineWidthMode};
pub use normals::{
    Shaded, ShapeNormals, area_normals, area_sums, area_sums_f64, closed_inside_out, shape_normals, smooth_normals,
    smooth_vertex_normals,
};
pub use path::{PathError, SemanticPath, glob, within};
pub use places::{position_remap, seam_remap};
pub use sets::Sets;
pub use spring_bone::{Collider, ColliderShape, JointLimit, Spring, SpringBones, SpringJoint};
pub use stats::interpolated_percentile;
pub use transform::{decompose_local, orthonormal_right_handed};

pub const MM_PER_M: f32 = 1000.0;

pub type Column<T> = Arc<[T]>;

#[must_use]
pub fn transpose(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    std::array::from_fn(|row| std::array::from_fn(|column| m[column][row]))
}

/// The axis-aligned box `[low, high]` of `points`; inverted and infinite when there are none.
pub fn bounds(points: impl IntoIterator<Item = [f32; 3]>) -> [[f32; 3]; 2] {
    points
        .into_iter()
        .fold([[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]], |[low, high], point| {
            [
                std::array::from_fn(|axis| low[axis].min(point[axis])),
                std::array::from_fn(|axis| high[axis].max(point[axis])),
            ]
        })
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub positions: Column<[f32; 3]>,
    pub indices: Column<[u32; 3]>,
    /// Corners of each polygon; polygon `i` is the next `n - 2` triangles, fanned from its first corner.
    pub polygon_sizes: Option<Column<u32>>,
    /// The stable ID of each vertex's point; copies split at seams share one. Derived from row numbers when absent.
    pub point_ids: Option<Column<u64>>,
    /// The stable ID of each polygon. Derived from polygon numbers when absent.
    pub face_ids: Option<Column<u64>>,
    pub normals: Option<Column<[f32; 3]>>,
    pub uvs: Option<Column<[f32; 2]>>,
    pub joints: Option<SkinRows<u16>>,
    pub weights: Option<SkinRows<f32>>,
    pub attributes: BTreeMap<String, Attribute>,
    pub morphs: Vec<(String, Morph)>,
    pub regions: BTreeMap<String, Column<u32>>,
    pub landmarks: BTreeMap<String, Anchor>,
    pub material: Option<String>,
    pub layer: Option<i32>,
    /// Keep shading continuous where smoothed normals pass grazing, instead of flipping them toward the viewer.
    /// None is off, and takes the setting of the part it replaces.
    pub smooth_grazing: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Morph {
    pub positions: Column<[f32; 3]>,
    pub normals: Option<Column<[f32; 3]>>,
}

impl Morph {
    #[must_use]
    pub fn is_zero(&self) -> bool {
        let zero = |values: &Column<[f32; 3]>| values.as_flattened().iter().all(|&x| x == 0.);
        zero(&self.positions) && self.normals.as_ref().is_none_or(zero)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Anchor {
    pub face: u32,
    pub barycentric: [f32; 3],
}

impl Anchor {
    pub fn validate_weights(&self) -> Result<(), &'static str> {
        let weights = self.barycentric;
        if weights.iter().any(|&w| !(0.0..=1.).contains(&w)) || (weights.iter().sum::<f32>() - 1.).abs() > f32::EPSILON
        {
            return Err("sample barycentric weights must be nonnegative and sum to one");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skeleton {
    pub names: Column<String>,
    pub parents: Column<i32>,
    pub translations: Column<[f32; 3]>,
    pub rotations: Column<[f32; 4]>,
    pub scales: Column<[f32; 3]>,
    pub inverse_binds: Column<[[f32; 4]; 4]>,
    /// Original world times inverse bind, in double precision, per joint.
    pub bind_reference: Option<Column<[[f64; 4]; 4]>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum FirstPersonType {
    Auto,
    Both,
    ThirdPersonOnly,
    FirstPersonOnly,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum OverrideType {
    #[default]
    None,
    Block,
    Blend,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum MaterialColorType {
    Color,
    EmissionColor,
    ShadeColor,
    MatcapColor,
    RimColor,
    OutlineColor,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialColorBind {
    pub material: String,
    #[serde(rename = "type")]
    pub kind: MaterialColorType,
    #[serde(alias = "targetValue")]
    pub target_value: [f32; 4],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextureTransformBind {
    pub material: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<[f32; 2]>,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpressionOptions {
    #[serde(default, alias = "materialColorBinds", skip_serializing_if = "Vec::is_empty")]
    pub material_colors: Vec<MaterialColorBind>,
    #[serde(default, alias = "textureTransformBinds", skip_serializing_if = "Vec::is_empty")]
    pub texture_transforms: Vec<TextureTransformBind>,
    #[serde(default, alias = "isBinary", skip_serializing_if = "is_false")]
    pub is_binary: bool,
    #[serde(default, alias = "overrideBlink", skip_serializing_if = "Option::is_none")]
    pub override_blink: Option<OverrideType>,
    #[serde(default, alias = "overrideLookAt", skip_serializing_if = "Option::is_none")]
    pub override_look_at: Option<OverrideType>,
    #[serde(default, alias = "overrideMouth", skip_serializing_if = "Option::is_none")]
    pub override_mouth: Option<OverrideType>,
}

impl ExpressionOptions {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.material_colors.is_empty()
            && self.texture_transforms.is_empty()
            && !self.is_binary
            && self.override_blink.is_none()
            && self.override_look_at.is_none()
            && self.override_mouth.is_none()
    }
}

#[derive(Clone, Debug, Default)]
pub struct PartTree {
    pub parts: BTreeMap<SemanticPath, Mesh>,
    pub skeleton: Option<Skeleton>,
    pub materials: BTreeMap<String, Material>,
    pub images: BTreeMap<String, Image>,
    pub drivers: BTreeMap<String, driver::Driver>,
    pub spring_bones: SpringBones,
    pub mapping: Mapping,
    pub expression_options: BTreeMap<String, ExpressionOptions>,
    pub first_person: BTreeMap<SemanticPath, FirstPersonType>,
    pub vrm_meta: Option<serde_json::Map<String, serde_json::Value>>,
    pub look_at: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mapping {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub bones: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub expressions: BTreeMap<String, Vec<MorphBind>>,
}

impl Mapping {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bones.is_empty() && self.expressions.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MorphBind {
    pub part: SemanticPath,
    pub morph: String,
    pub weight: f32,
}

pub const ANCHOR: &str = "_ANCHOR";
pub const OFFSET: &str = "_OFFSET";
pub const DROPPED_WEIGHT: &str = "_DROPPED_WEIGHT";
pub const FLOW: &str = "_FLOW";
pub const TANGENT: &str = "_TANGENT";

#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub defaults: Vec<String>,
    pub losses: Vec<String>,
}

pub const LEFT: [f32; 3] = [1.0, 0.0, 0.0];
pub const UP: [f32; 3] = [0.0, 1.0, 0.0];
pub const FORWARD: [f32; 3] = [0.0, 0.0, 1.0];

impl Skeleton {
    #[must_use]
    pub fn index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|joint| joint == name)
    }

    pub fn ancestors(&self, joint: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(usize::try_from(self.parents[joint]).ok(), |&up| {
            usize::try_from(self.parents[up]).ok()
        })
    }
}

/// One polygon: its triangles in `indices` and its corners in winding order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Polygon {
    pub triangles: std::ops::Range<usize>,
    pub corners: Vec<u32>,
}

impl Mesh {
    /// Every polygon in order; each triangle is its own polygon when `polygon_sizes` is absent.
    #[must_use]
    pub fn polygons(&self) -> Vec<Polygon> {
        let mut start = 0;
        let sizes = self
            .polygon_sizes
            .as_deref()
            .map_or_else(|| std::iter::repeat_n(3, self.indices.len()).collect(), <[u32]>::to_vec);
        sizes
            .into_iter()
            .map(|size| {
                let triangles = start..start + (size as usize).saturating_sub(2);
                start = triangles.end;
                let fan = &self.indices[triangles.clone()];
                let corners = fan
                    .first()
                    .into_iter()
                    .flat_map(|first| first.iter().copied())
                    .chain(fan.iter().skip(1).map(|triangle| triangle[2]))
                    .collect();
                Polygon { triangles, corners }
            })
            .collect()
    }

    #[must_use]
    pub fn face_vertices(&self, faces: &[u32]) -> BTreeSet<u32> {
        faces.iter().flat_map(|&face| self.indices[face as usize]).collect()
    }
}

#[must_use]
pub fn mean(points: impl ExactSizeIterator<Item = glam::Vec3>) -> glam::Vec3 {
    #[allow(clippy::cast_precision_loss)]
    let count = points.len() as f32;
    points.sum::<glam::Vec3>() / count
}
