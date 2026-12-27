//! Parameters shared by the card and canopy sweeps.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::section::{SectionProfile, TipMode};
use crate::taper::TipShape;

/// Bounds the face count of one release.
const MAX_RELEASE_RINGS: usize = 64;

const fn default_split_u() -> f64 {
    0.30
}
const fn default_flute_depth() -> f64 {
    0.25
}
pub fn default_section() -> String {
    "crescent".to_owned()
}
pub fn default_tip() -> String {
    "welded_point".to_owned()
}
pub const fn default_true() -> bool {
    true
}
pub const fn default_root_thickness_floor() -> f64 {
    0.01
}
pub const fn default_uv_pad() -> f64 {
    0.005
}
pub fn default_uv_layout() -> String {
    "atlas_rows".to_owned()
}
pub fn default_uv_density() -> String {
    "area".to_owned()
}
pub const fn default_uv_slots() -> usize {
    8
}
const fn default_release_aspect() -> f64 {
    1.0
}
const fn default_release_rings() -> usize {
    4
}

/// Parameters for [`cards`](crate::cards).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CardsSpec {
    #[serde(default = "default_section")]
    pub section: String,
    #[serde(default)]
    pub custom_section: Option<Vec<[f64; 2]>>,
    #[serde(default = "default_true")]
    pub custom_closed: bool,
    /// Grooves down the outer wall of every strand.
    #[serde(default)]
    pub grooves: usize,
    /// How strands end; `None` is a point, or flat where some of the width is left at the tip.
    #[serde(default)]
    pub tip: Option<String>,
    /// Share of its width a strand keeps at its tip; `None` keeps all of it for a blunt cap and nothing otherwise.
    #[serde(default)]
    pub tip_width: Option<f64>,
    /// Share of its length below which a strand narrows to that; `None` is the lower half.
    #[serde(default)]
    pub taper_from: Option<f64>,
    /// Runs a smooth curve through the guide points and adds rings where it turns more than this.
    #[serde(default)]
    pub max_turn_deg: Option<f64>,
    #[serde(default = "default_root_thickness_floor")]
    pub root_thickness_floor: f64,
    #[serde(default = "default_uv_pad")]
    pub uv_pad: f64,
    #[serde(default = "default_uv_layout")]
    pub uv_layout: String,
    #[serde(default = "default_uv_density")]
    pub uv_density: String,
    #[serde(default = "default_uv_slots")]
    pub uv_slots: usize,
    #[serde(default)]
    pub uv_slot_attr: Option<String>,
    #[serde(default = "default_true")]
    pub cap_roots: bool,
    /// Length over which neighbors separate, as a multiple of the distance between their centers.
    #[serde(default = "default_release_aspect")]
    pub release_aspect: f64,
    /// Rings emitted along that length.
    #[serde(default = "default_release_rings")]
    pub release_rings: usize,
}

/// Parameters for [`canopy`](crate::canopy()).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CanopySpec {
    #[serde(default = "default_split_u")]
    pub split_u: f64,
    #[serde(default)]
    pub split_u_per_strand: Option<Vec<f64>>,
    #[serde(default)]
    pub wrap: bool,
    #[serde(default = "default_flute_depth")]
    pub flute_depth: f64,
    #[serde(default)]
    pub flute_depth_values: Option<Vec<f64>>,
    #[serde(default)]
    pub flute_depth_profile: Option<Vec<f64>>,
    #[serde(default)]
    pub flute_depth_per_seam: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    pub flute_depth_overrides: Option<BTreeMap<usize, Vec<f64>>>,
    #[serde(default)]
    pub bank_per_strand: Option<Vec<i32>>,
    #[serde(default)]
    pub bank_attr: Option<String>,
    #[serde(default)]
    pub seam_depth_m: Option<f64>,
    #[serde(default = "default_section")]
    pub section: String,
    #[serde(default)]
    pub custom_section: Option<Vec<[f64; 2]>>,
    #[serde(default = "default_true")]
    pub custom_closed: bool,
    /// Grooves down the outer wall of every strand.
    #[serde(default)]
    pub grooves: usize,
    /// How strands end; `None` is a point, or flat where some of the width is left at the tip.
    #[serde(default)]
    pub tip: Option<String>,
    /// Share of its width a strand keeps at its tip; `None` keeps all of it for a blunt cap and nothing otherwise.
    #[serde(default)]
    pub tip_width: Option<f64>,
    /// Share of its length below which a strand narrows to that; `None` is the lower half.
    #[serde(default)]
    pub taper_from: Option<f64>,
    /// Runs a smooth curve through the guide points and adds rings where it turns more than this.
    #[serde(default)]
    pub max_turn_deg: Option<f64>,
    #[serde(default = "default_root_thickness_floor")]
    pub root_thickness_floor: f64,
    #[serde(default = "default_uv_pad")]
    pub uv_pad: f64,
    #[serde(default = "default_uv_layout")]
    pub uv_layout: String,
    #[serde(default = "default_uv_density")]
    pub uv_density: String,
    #[serde(default = "default_uv_slots")]
    pub uv_slots: usize,
    #[serde(default)]
    pub uv_slot_attr: Option<String>,
    #[serde(default = "default_true")]
    pub cap_roots: bool,
    /// Length over which neighbors separate, as a multiple of the distance between their centers.
    #[serde(default = "default_release_aspect")]
    pub release_aspect: f64,
    /// Rings emitted along that length.
    #[serde(default = "default_release_rings")]
    pub release_rings: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum UvLayout {
    SingleRow,
    AtlasRows,
    SharedSlots,
}

pub fn parse_uv_layout(raw: &str) -> Result<UvLayout, String> {
    match raw {
        "single_row" => Ok(UvLayout::SingleRow),
        "atlas_rows" => Ok(UvLayout::AtlasRows),
        "shared_slots" => Ok(UvLayout::SharedSlots),
        other => Err(format!(
            "unknown uv_layout {other:?}; choose 'single_row', 'atlas_rows', or 'shared_slots'"
        )),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum UvDensity {
    Area,
    Equal,
}

pub fn parse_uv_density(raw: &str) -> Result<UvDensity, String> {
    match raw {
        "area" => Ok(UvDensity::Area),
        "equal" => Ok(UvDensity::Equal),
        other => Err(format!("unknown uv_density {other:?}; choose 'area' or 'equal'")),
    }
}

/// The parsed form of the names in a [`CardsSpec`].
pub struct ResolvedSpec {
    pub section: SectionProfile,
    /// How the strands end that do not say how wide their tip is.
    pub tip: TipShape,
    pub uv_layout: UvLayout,
    pub uv_density: UvDensity,
}

impl CardsSpec {
    fn tip_shape(&self) -> Result<TipShape, String> {
        let asked = self.tip.as_deref().map(TipMode::parse).transpose()?;
        let whole = asked == Some(TipMode::BluntCap);
        let left = self.tip_width.unwrap_or_else(|| f64::from(u8::from(whole)));
        Ok(match asked {
            Some(mode) if left > 0.0 || mode != TipMode::BluntCap => TipShape { mode, left },
            _ => TipShape::of(left),
        })
    }

    /// Checks every parameter and parses the section, tip and UV names.
    pub(crate) fn resolve(&self) -> Result<ResolvedSpec, String> {
        let resolved = ResolvedSpec {
            section: SectionProfile::resolve(
                &self.section,
                self.custom_section.as_deref(),
                self.custom_closed,
                self.grooves,
            )?,
            tip: self.tip_shape()?,
            uv_layout: parse_uv_layout(&self.uv_layout)?,
            uv_density: parse_uv_density(&self.uv_density)?,
        };
        if let Some(share) = self.tip_width
            && !(0.0..=1.0).contains(&share)
        {
            return Err("tip_width must be in [0, 1]".into());
        }
        if let Some(share) = self.taper_from {
            if !(0.0..1.0).contains(&share) {
                return Err("taper_from is a share of the length, from 0 to below 1".into());
            }
            if resolved.tip.left >= 1.0 {
                return Err(
                    "taper_from has no effect on a tip that keeps its whole width; give `tip_width` below 1".into(),
                );
            }
        }
        if !self.root_thickness_floor.is_finite() || !(0.0..=1.0).contains(&self.root_thickness_floor) {
            return Err("root_thickness_floor must be finite and in [0, 1]".into());
        }
        if !self.uv_pad.is_finite() || !(0.0..0.45).contains(&self.uv_pad) {
            return Err("uv_pad must be in [0, 0.45)".into());
        }
        if self.uv_slots == 0 {
            return Err("uv_slots must be at least 1".into());
        }
        if let Some(attr) = &self.uv_slot_attr
            && attr.is_empty()
        {
            return Err("uv_slot_attr must be non-empty".into());
        }
        if !self.release_aspect.is_finite() || self.release_aspect <= 0.0 {
            return Err("release_aspect must be finite and positive".into());
        }
        if !(1..=MAX_RELEASE_RINGS).contains(&self.release_rings) {
            return Err(format!("release_rings must be in [1, {MAX_RELEASE_RINGS}]"));
        }
        Ok(resolved)
    }
}

impl CanopySpec {
    /// The parameters of the locks that hang below the canopy shell.
    pub(crate) fn cards(&self) -> CardsSpec {
        CardsSpec {
            section: self.section.clone(),
            custom_section: self.custom_section.clone(),
            grooves: self.grooves,
            custom_closed: self.custom_closed,
            tip: self.tip.clone(),
            tip_width: self.tip_width,
            taper_from: self.taper_from,
            max_turn_deg: self.max_turn_deg,
            root_thickness_floor: self.root_thickness_floor,
            uv_pad: self.uv_pad,
            uv_layout: self.uv_layout.clone(),
            uv_density: self.uv_density.clone(),
            uv_slots: self.uv_slots,
            uv_slot_attr: self.uv_slot_attr.clone(),
            cap_roots: self.cap_roots,
            release_aspect: self.release_aspect,
            release_rings: self.release_rings,
        }
    }
}
