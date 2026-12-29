use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use kata_model::Mesh;

use super::{lids::Lid, opening::Opening};
use crate::{Error, bundled, input};

const DATA: &str = include_str!("../../../../assets/eyes.json");

pub fn data() -> Result<Data, Error> {
    let mut loaded: Data = bundled("bundled eyes", DATA)?;
    let default = loaded.resolve_tessellation(None)?;
    loaded.probe = default;
    loaded.mesh = default;
    Ok(loaded)
}

const MAX_DISK_STEPS: usize = 512;
const MAX_DISK_RINGS: usize = 64;
const MAX_SOCKET_ROWS: usize = 128;
const MAX_SHADOW_SAMPLES: usize = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tessellation {
    pub iris: [usize; 2],
    pub other: [usize; 2],
    pub socket_rows: usize,
    pub shadow_samples: usize,
}

impl Tessellation {
    /// Put an interior ring in each wrapped side fold so its curvature is sampled.
    pub(super) fn resolve_side_wrap(&mut self, d: &Design) {
        if let Some(widths) = d.anatomy.as_ref().and_then(|a| a.iris_side_wrap) {
            for width in widths {
                if width > 0. {
                    let needed = (width.recip().floor() + 1.).min(MAX_DISK_RINGS as f64) as usize;
                    self.iris[1] = self.iris[1].max(needed);
                }
            }
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !(3..=MAX_DISK_STEPS).contains(&self.iris[0]) || !(1..=MAX_DISK_RINGS).contains(&self.iris[1]) {
            return Err(input(format!(
                "tessellation.iris requires [steps in 3..={MAX_DISK_STEPS}, rings in 1..={MAX_DISK_RINGS}]"
            )));
        }
        if !(3..=MAX_DISK_STEPS).contains(&self.other[0]) || !(1..=MAX_DISK_RINGS).contains(&self.other[1]) {
            return Err(input(format!(
                "tessellation.other requires [steps in 3..={MAX_DISK_STEPS}, rings in 1..={MAX_DISK_RINGS}]"
            )));
        }
        if !(1..=MAX_SOCKET_ROWS).contains(&self.socket_rows) {
            return Err(input(format!(
                "tessellation.socket_rows must be in 1..={MAX_SOCKET_ROWS}"
            )));
        }
        if !(2..=MAX_SHADOW_SAMPLES).contains(&self.shadow_samples) {
            return Err(input(format!(
                "tessellation.shadow_samples must be in 2..={MAX_SHADOW_SAMPLES}"
            )));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TessellationTable {
    pub default: String,
    pub presets: BTreeMap<String, Tessellation>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Data {
    pub prefix: String,
    pub face: String,
    pub groups: BTreeMap<String, Vec<String>>,
    pub moving: Vec<String>,
    pub joints: Joints,
    pub envelope: EnvelopeSampling,
    pub design: BTreeMap<String, Field>,
    pub lids: BTreeMap<String, Lid>,
    pub positive: Vec<String>,
    pub motion: Motion,
    pub tessellation: TessellationTable,
    /// Fixed canonical sampling resolution for clearance/fit probing so pivot and setback stay invariant across presets.
    #[serde(skip)]
    pub probe: Tessellation,
    /// Output mesh tessellation resolution for generated eye layer patches.
    #[serde(skip)]
    pub mesh: Tessellation,
    pub disk: Disk,
    pub socket: Socket,
    pub shadow: Shadow,
}

#[derive(Deserialize)]
pub struct Joints {
    pub fixed: String,
    pub moving: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvelopeSampling {
    pub grid: usize,
    pub margin: f64,
    pub reach: f64,
    pub min_samples: usize,
    pub max_radius: f64,
    pub turning_weight: f32,
}

#[derive(Deserialize)]
pub struct Disk {
    pub wrap_taper: f64,
    pub iris_uv: [f64; 2],
    pub other_uv: [f64; 2],
    pub lift: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
pub struct Socket {
    pub floor: [f64; 2],
    pub uv: [f64; 2],
}

#[derive(Deserialize)]
pub struct Shadow {
    pub margin: f64,
    pub depth: f64,
}

/// One key of the eye design: what it is for and the value it has unless given, or the keys inside it.
#[derive(Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Field {
    Value(FieldValue),
    Group(FieldGroup),
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FieldValue {
    pub default: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    pub doc: String,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FieldGroup {
    pub doc: String,
    pub fields: BTreeMap<String, Field>,
}

fn defaults(fields: &BTreeMap<String, Field>) -> Value {
    let value = |field: &Field| match field {
        Field::Value(field) => field.default.clone(),
        Field::Group(group) => defaults(&group.fields),
    };
    fields
        .iter()
        .map(|(name, field)| (name.clone(), value(field)))
        .collect()
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Glint {
    pub x: f64,
    pub y: f64,
    pub rx: f64,
    pub ry: f64,
}

#[derive(Deserialize)]
pub struct Motion {
    pub clearance_steps: usize,
    pub fold_radius: f64,
    /// How far an eye with a pivot of its own may be moved back to stay behind the skin, in opening widths.
    pub sink: f64,
    pub relax: kata_kernel::curves::Relaxation,
    pub spread: f64,
    pub retract: f64,
    pub pupil_small: f64,
    pub half: f32,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Follow {
    pub upper: f64,
    pub lower: f64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Anatomy {
    pub lid_radius: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iris_flatten: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iris_side_wrap: Option<[f64; 2]>,
    pub iris_slope: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lid_flare: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pivot: Option<[f64; 3]>,
    pub yaw_track: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Keep {
    Joint,
}

#[derive(Clone, Copy, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Pivot {
    At([f64; 3]),
    Keep(Keep),
}

impl<'de> Deserialize<'de> for Pivot {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        if value == "joint" {
            return Ok(Self::Keep(Keep::Joint));
        }
        serde_json::from_value(value)
            .map(Self::At)
            .map_err(|_| serde::de::Error::custom("support.pivot is [out, up, forward] in opening widths or \"joint\""))
    }
}

/// Parts the caller brings for the lids to close over, instead of a generated white.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Surfaces {
    pub parts: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pivot: Option<Pivot>,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GazeMode {
    Bone,
    Morph,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Design {
    pub seal_gap_m: f64,
    pub gaze_mode: GazeMode,
    pub anatomy: Option<Anatomy>,
    #[serde(default)]
    pub support: Option<Surfaces>,
    pub ball_depth: f64,
    pub ball_flatten: f64,
    pub iris_recess: f64,
    pub lid_follow: Follow,
    pub toe_out: f64,
    pub sclera_depth: f64,
    pub sclera_bulge: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iris_box: Option<[f64; 4]>,
    pub iris_width: f64,
    pub iris_height: f64,
    pub iris_out: f64,
    pub iris_up: f64,
    pub iris_depth: f64,
    pub iris_wrap: f64,
    pub concavity: f64,
    pub pupil_width: f64,
    pub pupil_height: f64,
    pub pupil_taper: f64,
    pub glints: Vec<Glint>,
    pub glint_lift: f64,
    pub lid_depth: f64,
    pub lid_inset: f64,
    pub lid_shadow: f64,
    pub sclera_flare: f64,
    pub turn_deg: f64,
}

impl Design {
    fn validate_motion(&self) -> Result<(), Error> {
        if self.gaze_mode == GazeMode::Morph && self.anatomy.is_none() {
            return Err(input("morph gaze needs a fixed white with anatomy"));
        }
        if self.seal_gap_m < 0. || self.lid_depth < 0. {
            return Err(input("seal_gap_m and lid_depth must be nonnegative"));
        }
        if self.pupil_taper.abs() > 1. {
            return Err(input("pupil_taper must be in [-1, 1]"));
        }
        if self.toe_out.abs() >= 90. {
            return Err(input("toe_out must be between -90 and 90 degrees"));
        }
        if self.ball_flatten > 1. {
            return Err(input("use ball_flatten in (0,1]"));
        }
        if !(self.turn_deg > 0. && self.turn_deg < 90.) {
            return Err(input("turn_deg must be between 0 and 90 degrees"));
        }
        Ok(())
    }

    /// Turn an iris given in head space into shares of the opening it stands in.
    pub fn place(&mut self, left: &Opening, face: &Mesh) -> Result<(), Error> {
        let Some([x0, y0, x1, y1]) = self.iris_box.take() else {
            return Ok(());
        };
        let middle = left.middle(face);
        self.iris_width = (x1 - x0) / left.width;
        self.iris_height = (y1 - y0) / left.width;
        self.iris_out = (f64::midpoint(x0, x1) - middle.x) / left.width;
        self.iris_up = (f64::midpoint(y0, y1) - middle.y) / left.width;
        let near = self.iris_out.abs().max(self.iris_up.abs()) < 1.;
        if !(near && self.iris_width > 0. && self.iris_height > 0.) {
            return Err(input(
                "iris_box is [left, bottom, right, top] of the left iris in metres, in front of the left opening",
            ));
        }
        Ok(())
    }

    pub(super) fn lid_flare(&self) -> f64 {
        self.anatomy.as_ref().and_then(|a| a.lid_flare).unwrap_or_default()
    }

    pub(super) fn iris_axes(&self) -> glam::DVec2 {
        glam::DVec2::new(self.iris_width, self.iris_height) / 2.
    }

    pub(super) fn yaw_gain(&self) -> f64 {
        if self.support.is_some() || self.gaze_mode == GazeMode::Morph {
            0.
        } else if let Some(a) = &self.anatomy {
            a.yaw_track
        } else {
            // A flattened globe retains this fraction of the sphere's tilt in the socket frame.
            1. - self.ball_flatten.powi(2)
        }
    }
}

impl Data {
    /// Resolve a tessellation preset name or override object against bundled presets.
    pub fn resolve_tessellation(&self, spec: Option<&Value>) -> Result<Tessellation, Error> {
        let preset = |name: &str| -> Result<Tessellation, Error> {
            self.tessellation.presets.get(name).copied().ok_or_else(|| {
                let names: Vec<_> = self.tessellation.presets.keys().map(String::as_str).collect();
                input(format!(
                    "unknown eye tessellation preset {name:?}; expected one of {}",
                    names.join(", ")
                ))
            })
        };
        let resolved = match spec {
            None | Some(Value::Null) => preset(&self.tessellation.default)?,
            Some(Value::String(name)) => preset(name)?,
            Some(Value::Object(map)) => {
                let base_name = match map.get("preset") {
                    None | Some(Value::Null) => self.tessellation.default.as_str(),
                    Some(Value::String(name)) => name.as_str(),
                    Some(_) => return Err(input("tessellation.preset must be a preset name string")),
                };
                let mut merged = serde_json::to_value(preset(base_name)?).expect("tessellation serializes");
                let mut patch = map.clone();
                patch.remove("preset");
                kata_lib::json::merge(&mut merged, &Value::Object(patch));
                crate::typed("tessellation", &merged)?
            }
            Some(_) => {
                return Err(input(
                    "tessellation must be a preset name or an object of resolution counts",
                ));
            }
        };
        resolved.validate()?;
        Ok(resolved)
    }

    /// The given keys over those of an eye that is there already, or over the defaults.
    pub fn resolve(&self, known: Option<&Value>, given: Option<&Value>) -> Result<Design, Error> {
        let standard = defaults(&self.design);
        let mut merged = known.unwrap_or(&standard).clone();
        match given {
            None | Some(Value::Null) => {}
            Some(patch @ Value::Object(own)) => {
                if let Some(key) = own.keys().find(|key| !self.design.contains_key(*key)) {
                    let known: Vec<_> = self.design.keys().map(String::as_str).collect();
                    return Err(input(format!(
                        "design has no {key}. Lids are lines in lids of eye_rig; lashes, eyeliner, crease and brow are \
                         strokes of layer_strip. The keys of design are {}",
                        known.join(", ")
                    )));
                }
                // Parts of the caller's own take the place of the generated white.
                if own.get("support").is_some_and(Value::is_object) && !own.contains_key("anatomy") {
                    merged["anatomy"] = Value::Null;
                } else if own.get("anatomy").is_some_and(Value::is_object) && merged["anatomy"].is_null() {
                    merged["anatomy"] = standard["anatomy"].clone();
                }
                kata_lib::json::merge(&mut merged, patch);
            }
            Some(_) => return Err(input("design is an object of eye dimensions")),
        }
        let design: Design = crate::typed("design", &merged)?;
        if let Some(own) = &design.support {
            if design.anatomy.is_some() {
                return Err(input(
                    "give anatomy for a generated white or support for parts of your own, not both. \
                     Pass support=None to leave the support parts, or anatomy=None to keep them",
                ));
            }
            if own.parts.is_empty() {
                return Err(input(
                    "support.parts names at least one part for the lids to close over",
                ));
            }
            if let Some(Pivot::At(p)) = own.pivot
                && !p.iter().all(|x| x.is_finite())
            {
                return Err(input("support.pivot needs finite [out, up, forward] in opening widths"));
            }
        }
        if let Some(a) = &design.anatomy {
            if a.lid_radius <= 0. {
                return Err(input("anatomy.lid_radius must be positive"));
            }
            if a.iris_flatten.is_some_and(|k| !(0. ..=1.).contains(&k)) {
                return Err(input("anatomy.iris_flatten must be in [0, 1]"));
            }
            if a.iris_side_wrap
                .is_some_and(|sides| sides.iter().any(|k| !(0. ..=1.).contains(k)))
            {
                return Err(input("anatomy.iris_side_wrap fractions must be in [0, 1]"));
            }
            if !(0. ..=1.).contains(&a.yaw_track) {
                return Err(input("anatomy.yaw_track must be in [0, 1]"));
            }
            if design.lid_flare() < 0. {
                return Err(input("anatomy.lid_flare must be nonnegative"));
            }
            if design.sclera_depth.max(design.iris_depth) >= a.lid_radius {
                return Err(input("sclera_depth and iris_depth must fit within anatomy.lid_radius"));
            }
        }
        design.validate_motion()?;
        let numbers = merged.as_object().expect("bundled design").iter().filter(|(name, _)| {
            !matches!(
                name.as_str(),
                "glints" | "lid_follow" | "anatomy" | "support" | "iris_box" | "gaze_mode"
            )
        });
        for (name, value) in numbers {
            let number = value.as_f64().filter(|n| n.is_finite());
            if number.is_none_or(|n| n <= 0. && self.positive.contains(name)) {
                return Err(input(format!(
                    "invalid eye dimension {name}={value}; use finite values and positive sizes"
                )));
            }
        }
        if design
            .glints
            .iter()
            .any(|g| !(g.x + g.y).is_finite() || g.rx.min(g.ry) <= 0. || !(g.rx + g.ry).is_finite())
        {
            return Err(input("glints need finite coordinates and positive radii"));
        }
        Ok(design)
    }
}
