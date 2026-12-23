use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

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
const MAX_RIBBON_SAMPLES: usize = 512;
const MAX_SHADOW_SAMPLES: usize = 256;
const MAX_WING_STEPS: usize = 64;
const MAX_BROW_SAMPLES: usize = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tessellation {
    pub iris: [usize; 2],
    pub other: [usize; 2],
    pub socket_rows: usize,
    pub ribbon_samples: usize,
    pub shadow_samples: usize,
    pub wing_steps: usize,
    pub brow_samples: usize,
}

impl Tessellation {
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
        if !(5..=MAX_RIBBON_SAMPLES).contains(&self.ribbon_samples) {
            return Err(input(format!(
                "tessellation.ribbon_samples must be in 5..={MAX_RIBBON_SAMPLES}"
            )));
        }
        if !(2..=MAX_SHADOW_SAMPLES).contains(&self.shadow_samples) {
            return Err(input(format!(
                "tessellation.shadow_samples must be in 2..={MAX_SHADOW_SAMPLES}"
            )));
        }
        if !(2..=MAX_WING_STEPS).contains(&self.wing_steps) {
            return Err(input(format!(
                "tessellation.wing_steps must be in 2..={MAX_WING_STEPS}"
            )));
        }
        if !(2..=MAX_BROW_SAMPLES).contains(&self.brow_samples) {
            return Err(input(format!(
                "tessellation.brow_samples must be in 2..={MAX_BROW_SAMPLES}"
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
    pub design: Value,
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
    pub ribbon: Ribbon,
    pub brows: Brows,
    pub wing: Wing,
    pub drape: f64,
    pub optic_shade: [f32; 3],
    pub ink_shade: [f32; 3],
    pub materials: BTreeMap<String, RoleMaterial>,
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

#[derive(Deserialize)]
pub struct Taper {
    pub power: f64,
    pub floor: f64,
}

#[derive(Deserialize)]
pub struct Start {
    pub upper: f64,
    pub lower: f64,
    pub fold: [f64; 2],
}

#[derive(Deserialize)]
pub struct Lower {
    pub scale: [f64; 4],
}

#[derive(Deserialize)]
pub struct Fold {
    pub keep: f64,
    pub floor: usize,
    pub x: f64,
    pub degree: usize,
}

#[derive(Deserialize)]
pub struct Clearance {
    pub upper: f64,
    pub lower: f64,
}

#[derive(Deserialize)]
pub struct Ribbon {
    pub taper: Taper,
    pub corner: f64,
    pub reach: f64,
    pub span: f64,
    pub start: Start,
    pub lower: Lower,
    pub fold: Fold,
    pub rows: Vec<[f64; 2]>,
    pub v: Vec<f64>,
    pub clearance: Clearance,
    pub sweep: f64,
}

#[derive(Deserialize)]
pub struct WingUv {
    pub pair: [[f64; 2]; 2],
    pub tip: [f64; 2],
    pub lower_v: f64,
}

#[derive(Deserialize)]
pub struct Wing {
    pub upper: Vec<[f64; 5]>,
    pub lower: Vec<[f64; 5]>,
    pub curl: [f64; 2],
    pub taper: f64,
    pub uv: WingUv,
}

#[derive(Deserialize)]
pub struct RoleMaterial {
    pub layer: String,
    pub color: [f32; 4],
    #[serde(default)]
    pub blend: bool,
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
    pub pitch: f64,
    pub clearance_steps: usize,
    pub relax: kata_kernel::curves::Relaxation,
    pub spread: f64,
    pub closure: f64,
    pub retract: f64,
    pub pupil_small: f64,
    pub half: f32,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recess {
    pub upper: Vec<f64>,
    pub lower: Vec<f64>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Contour {
    pub recess: Option<Recess>,
    pub upper: Vec<[f64; 2]>,
    pub lower: Vec<[f64; 2]>,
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
    pub lid_pitch: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iris_flatten: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iris_side_wrap: Option<[f64; 2]>,
    pub iris_slope: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corner_forward: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lid_flare: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pivot: Option<[f64; 3]>,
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

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Brow {
    pub height: f64,
    pub width: f64,
    pub thickness: f64,
    pub arch: f64,
    pub tilt: f64,
}

#[derive(Deserialize)]
pub struct Brows {
    pub clearance: f64,
    pub taper: [f64; 2],
    pub poses: BTreeMap<String, [f64; 3]>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LidPoses {
    pub wide: [f64; 3],
    pub squint: [f64; 3],
    pub angry: [f64; 3],
    pub sad: [f64; 3],
    pub smile: f64,
    pub wink: f64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Design {
    pub lid_poses: Option<LidPoses>,
    pub brow: Option<Brow>,
    pub anatomy: Option<Anatomy>,
    #[serde(default)]
    pub support: Option<Surfaces>,
    pub contour: Option<Contour>,
    pub socket_depth: f64,
    pub corner_recess: f64,
    pub ball_depth: f64,
    pub ball_flatten: f64,
    pub iris_recess: f64,
    pub lid_overhang: f64,
    pub lid_follow: Follow,
    pub toe_out: f64,
    pub blink_arc: f64,
    #[serde(default)]
    pub lower_blink_arc: f64,
    #[serde(default)]
    pub blink_corners: [f64; 2],
    pub lower_lift: f64,
    pub sclera_depth: f64,
    pub sclera_bulge: f64,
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
    pub liner: f64,
    pub lower_liner: f64,
    pub wing: f64,
    pub fold_gap: f64,
    pub fold_width: f64,
    pub lid_shadow: f64,
    pub sclera_flare: f64,
    pub lower_wing: f64,
    pub lash_reveal: f64,
}

impl Design {
    pub(super) fn traced_depth(&self) -> bool {
        self.contour.as_ref().is_some_and(|c| c.recess.is_some())
    }

    pub(super) fn lid_flare(&self) -> f64 {
        self.anatomy.as_ref().and_then(|a| a.lid_flare).unwrap_or_default()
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

    /// A complete design replaces the rig's design rather than patching it.
    #[must_use]
    pub fn recorded(value: &Value) -> bool {
        Design::deserialize(value).is_ok()
    }

    /// A new eye names its construction: a generated white through `anatomy`
    /// (null for the moving white) or the caller's own parts through `support`.
    pub fn construct(&self, given: Option<&Value>) -> Result<Design, Error> {
        let named = given.is_some_and(|d| d.get("anatomy").is_some() || d.get("support").is_some_and(Value::is_object));
        if !named {
            return Err(input(
                "a new eye needs a design with anatomy (null for a moving white) or support for your own parts",
            ));
        }
        self.resolve(given)
    }

    /// Resolve recorded dimensions without adding new shape controls.
    pub fn resolve(&self, given: Option<&Value>) -> Result<Design, Error> {
        let mut merged = self.design.clone();
        match given {
            None | Some(Value::Null) => {}
            Some(patch @ Value::Object(_)) => kata_lib::json::merge(&mut merged, patch),
            Some(_) => return Err(input("design is an object of eye dimensions")),
        }
        if let Some(a) = merged["anatomy"].as_object()
            && !(a.contains_key("lid_radius") && a.contains_key("iris_slope"))
        {
            return Err(input(
                "switching a moving white to anatomy requires lid_radius and iris_slope together on eye_rig",
            ));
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
        if let Some(b) = &design.brow
            && (b.width <= 0. || b.thickness <= 0.)
        {
            return Err(input("brow width and thickness must be positive"));
        }
        if let Some(contour) = &design.contour {
            contour.validate()?;
        }
        if let Some(a) = &design.anatomy {
            if a.lid_radius <= 0. {
                return Err(input("anatomy.lid_radius must be positive"));
            }
            if a.lid_pitch.is_some_and(|p| p.abs() >= 90.) {
                return Err(input("anatomy.lid_pitch must be between -90 and 90 degrees"));
            }
            if a.iris_flatten.is_some_and(|k| !(0. ..=1.).contains(&k)) {
                return Err(input("anatomy.iris_flatten must be in [0, 1]"));
            }
            if a.iris_side_wrap
                .is_some_and(|sides| sides.iter().any(|k| !(0. ..=1.).contains(k)))
            {
                return Err(input("anatomy.iris_side_wrap fractions must be in [0, 1]"));
            }
            if design.lid_flare() < 0. {
                return Err(input("anatomy.lid_flare must be nonnegative"));
            }
            if design.sclera_depth.max(design.iris_depth) >= a.lid_radius {
                return Err(input("sclera_depth and iris_depth must fit within anatomy.lid_radius"));
            }
        }
        if design.toe_out.abs() >= 90. {
            return Err(input("toe_out must be between -90 and 90 degrees"));
        }
        if design.ball_flatten > 1. {
            return Err(input("use ball_flatten in (0,1]"));
        }
        let numbers = merged.as_object().expect("bundled design").iter().filter(|(name, _)| {
            !matches!(
                name.as_str(),
                "glints" | "contour" | "lid_follow" | "anatomy" | "support" | "blink_corners" | "brow" | "lid_poses"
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
