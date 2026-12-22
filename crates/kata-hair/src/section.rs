//! Anime cross-section profiles, crease layout, and tip modes shared by `hair_cards` and `hair_sheet`.

use serde::{Deserialize, Serialize};

/// One vertex along a cross-section profile in normalized `(x, y)` coordinates.
///
/// `x` spans `[-1, 1]` along the local transverse binormal (`0.5 * width`), and `y` scales by `0.5 * thickness`
/// along the local outward RMF normal.
#[derive(Clone, Copy, Debug)]
pub struct ProfileVertex {
    pub x: f64,
    pub y: f64,
    /// Normalized parameter in `[0, 1]` across the strand width for UV0 `u`.
    pub u_s: f64,
    /// Whether this vertex lies on the exterior/outer wall (for UV1 inner/outer wall separation).
    pub is_outer: bool,
    /// Whether adjacent longitudinal strip faces meeting at this profile vertex split their normals (sharp ridge/edge).
    pub crease: bool,
}

const fn pv(x: f64, y: f64, u_s: f64, is_outer: bool, crease: bool) -> ProfileVertex {
    ProfileVertex {
        x,
        y,
        u_s,
        is_outer,
        crease,
    }
}

/// Resolved cross-section profile.
#[derive(Clone, Debug)]
pub struct SectionProfile {
    pub name: String,
    pub closed: bool,
    /// Index of the rightmost side-edge vertex separating outer (`0..=right_edge`) and inner (`right_edge..len, 0`).
    pub right_edge: usize,
    pub vertices: Vec<ProfileVertex>,
}

/// Tip closure mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TipMode {
    WeldedPoint,
    QuadChisel,
    BluntCap,
}

impl TipMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "welded_point" => Ok(Self::WeldedPoint),
            "quad_chisel" => Ok(Self::QuadChisel),
            "blunt_cap" => Ok(Self::BluntCap),
            other => Err(format!(
                "unknown tip mode {other:?}; choose 'welded_point', 'quad_chisel', or 'blunt_cap'"
            )),
        }
    }
}

impl SectionProfile {
    /// Builds one of the built-in anime cross-sections or a custom 2D profile.
    pub fn resolve(name: &str, custom: Option<&[[f64; 2]]>, custom_closed: bool) -> Result<Self, String> {
        if let Some(pts) = custom {
            return Self::from_custom(pts, custom_closed);
        }
        match name {
            "flat" => Ok(Self {
                name: "flat".to_owned(),
                closed: false,
                right_edge: 1,
                vertices: vec![pv(-1.0, 0.0, 0.0, true, true), pv(1.0, 0.0, 1.0, true, true)],
            }),
            "crescent" => Ok(Self {
                name: "crescent".to_owned(),
                closed: true,
                right_edge: 3,
                vertices: vec![
                    pv(-1.0, 0.0, 0.0, true, true),
                    pv(-0.45, 0.85, 0.30, true, false),
                    pv(0.45, 0.85, 0.70, true, false),
                    pv(1.0, 0.0, 1.0, true, true),
                    pv(0.40, -0.35, 0.70, false, false),
                    pv(-0.40, -0.35, 0.30, false, false),
                ],
            }),
            "diamond" => Ok(Self {
                name: "diamond".to_owned(),
                closed: true,
                right_edge: 4,
                vertices: vec![
                    pv(-1.0, 0.0, 0.0, true, true),
                    pv(-0.48, 0.55, 0.26, true, false),
                    pv(0.0, 1.0, 0.50, true, true),
                    pv(0.48, 0.55, 0.74, true, false),
                    pv(1.0, 0.0, 1.0, true, true),
                    pv(0.0, -0.55, 0.50, false, true),
                ],
            }),
            "m_ridge" => Ok(Self {
                name: "m_ridge".to_owned(),
                closed: true,
                right_edge: 4,
                vertices: vec![
                    pv(-1.0, 0.0, 0.0, true, true),
                    pv(-0.55, 1.0, 0.24, true, true),
                    pv(0.0, 0.40, 0.50, true, true),
                    pv(0.55, 1.0, 0.76, true, true),
                    pv(1.0, 0.0, 1.0, true, true),
                    pv(0.45, -0.45, 0.72, false, false),
                    pv(0.0, -0.55, 0.50, false, false),
                    pv(-0.45, -0.45, 0.28, false, false),
                ],
            }),
            "fluted_canopy" => Ok(Self {
                name: "fluted_canopy".to_owned(),
                closed: true,
                right_edge: 5,
                vertices: vec![
                    pv(-1.0, -0.10, 0.0, true, true),
                    pv(-0.62, 0.88, 0.20, true, true),
                    pv(-0.22, 0.55, 0.39, true, false),
                    pv(0.22, 0.55, 0.61, true, false),
                    pv(0.62, 0.88, 0.80, true, true),
                    pv(1.0, -0.10, 1.0, true, true),
                    pv(0.42, -0.45, 0.71, false, false),
                    pv(-0.42, -0.45, 0.29, false, false),
                ],
            }),
            other => Err(format!(
                "unknown section {other:?}; choose 'flat', 'crescent', 'diamond', 'm_ridge', or 'fluted_canopy'"
            )),
        }
    }

    fn from_custom(pts: &[[f64; 2]], closed: bool) -> Result<Self, String> {
        let min_pts = if closed { 4 } else { 2 };
        if pts.len() < min_pts {
            return Err(format!(
                "custom {} section needs at least {min_pts} points, got {}",
                if closed { "closed" } else { "open" },
                pts.len()
            ));
        }
        if pts.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
            return Err("custom section coordinates must be finite".into());
        }
        let min_x = pts.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
        let max_x = pts.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        let span_x = (max_x - min_x).max(1e-6);
        let right_edge = if closed {
            pts.iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a[0].total_cmp(&b[0]))
                .map_or(pts.len() / 2, |(i, _)| i)
                .clamp(2, pts.len() - 2)
        } else {
            pts.len() - 1
        };
        let mut vertices = Vec::with_capacity(pts.len());
        for (i, &[x, y]) in pts.iter().enumerate() {
            let u_s = ((x - min_x) / span_x).clamp(0.0, 1.0);
            let is_outer = !closed || i <= right_edge;
            let crease = i == 0 || i == right_edge;
            vertices.push(pv(x, y, u_s, is_outer, crease));
        }
        Ok(Self {
            name: "custom".to_owned(),
            closed,
            right_edge,
            vertices,
        })
    }

    /// Number of longitudinal strip faces around one station step.
    #[must_use]
    pub const fn face_count(&self) -> usize {
        if self.closed {
            self.vertices.len()
        } else {
            self.vertices.len() - 1
        }
    }

    /// Returns true if the strip face `j -> j+1` lies on the outer wall.
    #[must_use]
    pub const fn strip_is_outer(&self, j: usize) -> bool {
        !self.closed || j < self.right_edge
    }

    /// Smooth-group bucket index for strip face `j` within one strand: increments across every creased profile vertex.
    #[must_use]
    pub fn strip_smooth_buckets(&self) -> Vec<u32> {
        let count = self.face_count();
        let mut buckets = vec![0_u32; count];
        let mut group = 0_u32;
        for j in 0..count {
            if j > 0 && self.vertices[j].crease {
                group += 1;
            }
            buckets[j] = group;
        }
        if self.closed && !self.vertices[0].crease && group > 0 {
            for b in &mut buckets {
                if *b == group {
                    *b = 0;
                }
            }
        }
        buckets
    }
}
