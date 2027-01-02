//! Anime cross-section profiles, crease layout, convex cap decomposition, and tip modes.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use kata_lib::loft::step;
use serde::{Deserialize, Serialize};

const HAIR_CONFIG_JSON: &str = include_str!("../../../assets/hair.json");

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HairConfig {
    pub endpoint_tolerance_m: f64,
    pub sections: BTreeMap<String, SectionAsset>,
    pub grooves: GrooveConfig,
    pub taper: TaperConfig,
    pub cut: CutConfig,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SectionAsset {
    pub closed: bool,
    pub right_edge: usize,
    pub vertices: Vec<VertexAsset>,
    #[serde(default)]
    pub cap_faces: Option<Vec<Vec<usize>>>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VertexAsset {
    pub x: f64,
    pub y: f64,
    pub u_s: f64,
    pub is_outer: bool,
    pub crease: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrooveConfig {
    pub width: f64,
    pub default_depth: f64,
    pub default_open_u: f64,
    pub closed_fraction: f64,
    pub max_grooves: usize,
    pub max_clearance_fraction: f64,
    pub supported_sections: Vec<String>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaperConfig {
    pub full_share: f64,
    pub root_flat_span_u: f64,
    pub chisel_width: f64,
    pub chisel_height: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CutConfig {
    pub felt_depths: f64,
    pub taper_u: f64,
    pub blade_bias: f64,
    /// Share of its thickness that a strand still has where the feathered edge begins.
    pub edge_thickness: f64,
    /// Where the row of vertices between the last ring and the edge lies, as a share of the way down.
    pub collar_place: f64,
    /// Share of the thickness at the last ring that is left at that row.
    pub collar_thickness: f64,
    /// The least share of the whole thickness there, which keeps the two walls apart.
    pub collar_least: f64,
}

/// Shared hair section, groove, taper, and cut configuration loaded once from `assets/hair.json`.
#[must_use]
pub fn hair_config() -> &'static HairConfig {
    static CONFIG: OnceLock<HairConfig> = OnceLock::new();
    CONFIG.get_or_init(|| serde_json::from_str(HAIR_CONFIG_JSON).expect("bundled assets/hair.json"))
}

/// One vertex along a cross-section profile in normalized `(x, y)` coordinates.
///
/// `x` runs along the local transverse binormal and scales by `0.5 * width`, `y` along the local outward RMF normal and
/// scales by `0.5 * thickness`. Both run from -1 to 1 once [`SectionProfile::resolve`] returns.
#[derive(Clone, Copy, Debug)]
pub struct ProfileVertex {
    pub x: f64,
    pub y: f64,
    /// Depth of the groove here below `y`, where it is fully open.
    pub groove: f64,
    /// Curve parameter at which grooves reach full depth.
    pub groove_open_u: f64,
    /// Normalized parameter in `[0, 1]` across the strand width for UV0 `u`.
    pub u_s: f64,
    /// Whether this vertex lies on the exterior/outer wall (for UV1 inner/outer wall separation).
    pub is_outer: bool,
    /// Whether adjacent longitudinal strip faces meeting at this profile vertex split their normals (sharp ridge/edge).
    pub crease: bool,
}

impl ProfileVertex {
    /// Its height at a place of the strand, given by the curve parameter.
    #[must_use]
    pub fn height(&self, curve_u: f64) -> f64 {
        if self.groove == 0.0 {
            return self.y;
        }
        let closed = hair_config().grooves.closed_fraction;
        let open = if self.groove_open_u <= 1e-12 {
            1.0
        } else {
            (1.0 - closed).mul_add(step(0.0, self.groove_open_u, curve_u), closed)
        };
        self.groove.mul_add(-open, self.y)
    }
}

const fn pv(x: f64, y: f64, u_s: f64, is_outer: bool, crease: bool) -> ProfileVertex {
    ProfileVertex {
        x,
        y,
        groove: 0.0,
        groove_open_u: 0.5,
        u_s,
        is_outer,
        crease,
    }
}

/// The outer wall runs from the left to the right rim, the inner wall back from right to left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wall {
    Outer = 0,
    Inner = 1,
}

/// Resolved cross-section profile.
#[derive(Clone, Debug)]
pub struct SectionProfile {
    pub name: String,
    pub closed: bool,
    /// Index of the rightmost side-edge vertex separating outer (`0..=right_edge`) and inner (`right_edge..len, 0`).
    pub right_edge: usize,
    pub vertices: Vec<ProfileVertex>,
    /// Strictly outward-facing tip-cap faces (CCW in 2D `(x, y)`).
    pub cap_faces: Vec<Vec<usize>>,
    /// Strictly outward-facing root-cap faces (CCW in 2D `(x, y)` at `curve_u = 0.0`, reversed on emission).
    pub root_cap_faces: Vec<Vec<usize>>,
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

/// How an authored `cut` outline closes at the strand end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CutTip {
    Feathered,
    Blunt,
}

impl CutTip {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "feathered" => Ok(Self::Feathered),
            "blunt" => Ok(Self::Blunt),
            other => Err(format!("unknown cut_tip {other:?}; choose 'feathered' or 'blunt'")),
        }
    }
}

fn cross_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]).mul_add(c[1] - a[1], -(b[1] - a[1]) * (c[0] - a[0]))
}

fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    const EPS: f64 = -1e-12;
    cross_2d(a, b, p) >= EPS && cross_2d(b, c, p) >= EPS && cross_2d(c, a, p) >= EPS
}

fn on_segment_2d(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> bool {
    const EPS: f64 = 1e-12;
    p[0] >= a[0].min(b[0]) - EPS
        && p[0] <= a[0].max(b[0]) + EPS
        && p[1] >= a[1].min(b[1]) - EPS
        && p[1] <= a[1].max(b[1]) + EPS
}

fn segments_intersect_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    const EPS: f64 = 1e-12;
    if a[0].max(b[0]) < c[0].min(d[0]) - EPS
        || c[0].max(d[0]) < a[0].min(b[0]) - EPS
        || a[1].max(b[1]) < c[1].min(d[1]) - EPS
        || c[1].max(d[1]) < a[1].min(b[1]) - EPS
    {
        return false;
    }
    let o1 = cross_2d(a, b, c);
    let o2 = cross_2d(a, b, d);
    let o3 = cross_2d(c, d, a);
    let o4 = cross_2d(c, d, b);
    if ((o1 > EPS && o2 < -EPS) || (o1 < -EPS && o2 > EPS)) && ((o3 > EPS && o4 < -EPS) || (o3 < -EPS && o4 > EPS)) {
        return true;
    }
    (o1.abs() <= EPS && on_segment_2d(a, b, c))
        || (o2.abs() <= EPS && on_segment_2d(a, b, d))
        || (o3.abs() <= EPS && on_segment_2d(c, d, a))
        || (o4.abs() <= EPS && on_segment_2d(c, d, b))
}

fn validate_custom_polygon(pts: &[[f64; 2]], closed: bool) -> Result<(), String> {
    let count = pts.len();
    let edge_count = if closed { count } else { count - 1 };
    for i in 0..edge_count {
        let p0 = pts[i];
        let p1 = pts[(i + 1) % count];
        if pxfm::f_hypot(p1[0] - p0[0], p1[1] - p0[1]) <= 1e-9 {
            return Err("custom section contains duplicate or zero-length adjacent vertices".into());
        }
    }
    if closed {
        for i in 0..count {
            let p0 = pts[i];
            let p1 = pts[(i + 1) % count];
            for j in (i + 2)..count {
                if i == 0 && j + 1 == count {
                    continue;
                }
                let q0 = pts[j];
                let q1 = pts[(j + 1) % count];
                if segments_intersect_2d(p0, p1, q0, q1) {
                    return Err("custom closed section must be a simple non-self-intersecting polygon".into());
                }
            }
        }
    }
    Ok(())
}

/// Ear-clips the reversed (CCW) closed profile ring and merges adjacent strictly convex triangle pairs into quads.
#[allow(clippy::many_single_char_names)]
fn ear_clip_cap_faces(verts: &[ProfileVertex]) -> Vec<Vec<usize>> {
    let m = verts.len();
    if m < 3 {
        return Vec::new();
    }
    let pt = |i: usize| [verts[i].x, verts[i].y];
    let mut poly: Vec<usize> = std::iter::once(0).chain((1..m).rev()).collect();
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(m - 2);

    while poly.len() > 3 {
        let len = poly.len();
        let mut clipped = false;
        for i in 0..len {
            let prev = poly[(i + len - 1) % len];
            let curr = poly[i];
            let next = poly[(i + 1) % len];
            if cross_2d(pt(prev), pt(curr), pt(next)) <= 1e-12 {
                continue;
            }
            let contains_other = poly
                .iter()
                .copied()
                .any(|v| v != prev && v != curr && v != next && point_in_tri_2d(pt(v), pt(prev), pt(curr), pt(next)));
            if !contains_other {
                tris.push([prev, curr, next]);
                poly.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            let best = (0..len)
                .max_by(|&a, &b| {
                    let ca = cross_2d(pt(poly[(a + len - 1) % len]), pt(poly[a]), pt(poly[(a + 1) % len]));
                    let cb = cross_2d(pt(poly[(b + len - 1) % len]), pt(poly[b]), pt(poly[(b + 1) % len]));
                    ca.total_cmp(&cb)
                })
                .unwrap_or(0);
            tris.push([poly[(best + len - 1) % len], poly[best], poly[(best + 1) % len]]);
            poly.remove(best);
        }
    }
    if poly.len() == 3 {
        tris.push([poly[0], poly[1], poly[2]]);
    }

    let mut used = vec![false; tris.len()];
    let mut faces: Vec<Vec<usize>> = Vec::with_capacity(tris.len());
    for i in 0..tris.len() {
        if used[i] {
            continue;
        }
        let mut merged_quad: Option<Vec<usize>> = None;
        let t1 = tris[i];
        'search: for j in (i + 1)..tris.len() {
            if used[j] {
                continue;
            }
            let t2 = tris[j];
            for e1 in 0..3 {
                let a = t1[e1];
                let b = t1[(e1 + 1) % 3];
                let c = t1[(e1 + 2) % 3];
                for e2 in 0..3 {
                    if t2[e2] == b && t2[(e2 + 1) % 3] == a {
                        let d = t2[(e2 + 2) % 3];
                        let quad = [c, a, d, b];
                        let convex =
                            (0..4).all(|k| cross_2d(pt(quad[k]), pt(quad[(k + 1) % 4]), pt(quad[(k + 2) % 4])) > 1e-12);
                        if convex {
                            used[j] = true;
                            merged_quad = Some(quad.to_vec());
                            break 'search;
                        }
                    }
                }
            }
        }
        used[i] = true;
        faces.push(merged_quad.unwrap_or_else(|| t1.to_vec()));
    }
    faces
}

impl SectionProfile {
    /// Builds one of the built-in anime cross-sections or a custom 2D profile, as wide as `width`, as high as `thickness`
    /// and with the guide in its middle.
    pub fn resolve(
        name: &str,
        custom: Option<&[[f64; 2]]>,
        custom_closed: bool,
        custom_creases: Option<&[usize]>,
        grooves: usize,
        groove_depth: f64,
        groove_open_u: f64,
    ) -> Result<Self, String> {
        if custom.is_none() && custom_creases.is_some() {
            return Err("custom_creases requires custom_section".into());
        }
        if !groove_depth.is_finite() || !(0.0..=1.0).contains(&groove_depth) {
            return Err("groove_depth must be finite and in [0, 1]".into());
        }
        if !groove_open_u.is_finite() || !(0.0..=1.0).contains(&groove_open_u) {
            return Err("groove_open_u must be finite and in [0, 1]".into());
        }
        let mut profile = Self::drawn(name, custom, custom_closed, custom_creases)?;
        if grooves > 0 {
            profile = profile.grooved(grooves, groove_depth, groove_open_u)?;
        }
        let extent = |of: fn(&ProfileVertex) -> f64| {
            let [low, high] = profile
                .vertices
                .iter()
                .map(of)
                .fold([f64::MAX, f64::MIN], |[low, high], x| [low.min(x), high.max(x)]);
            let scale = if high > low { 2.0 / (high - low) } else { 1.0 };
            (f64::midpoint(low, high), scale)
        };
        let ((x_mid, x_scale), (y_mid, y_scale)) = (extent(|v| v.x), extent(|v| v.y));
        for vertex in &mut profile.vertices {
            vertex.x = (vertex.x - x_mid) * x_scale;
            vertex.y = (vertex.y - y_mid) * y_scale;
            vertex.groove *= y_scale;
        }
        Ok(profile)
    }

    /// Interpolates the inner wall height at normalized coordinate `x` (left-to-right).
    fn sample_inner_y(&self, x: f64) -> f64 {
        let inner: Vec<ProfileVertex> = std::iter::once(self.vertices[0])
            .chain(self.vertices[self.right_edge..].iter().copied().rev())
            .collect();
        let idx = inner.partition_point(|v| v.x < x).clamp(1, inner.len() - 1);
        let [from, to] = [inner[idx - 1], inner[idx]];
        let span = to.x - from.x;
        let along = if span.abs() > 1e-12 {
            ((x - from.x) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (to.y - from.y).mul_add(along, from.y)
    }

    /// The same section with narrow grooves evenly across its outer wall.
    fn grooved(self, grooves: usize, groove_depth: f64, groove_open_u: f64) -> Result<Self, String> {
        let cfg = &hair_config().grooves;
        let supported = cfg.supported_sections.iter().any(|s| s == &self.name);
        if !supported || grooves > cfg.max_grooves {
            return Err(format!(
                "grooves are cut into \"crescent\", \"blade\", or \"m_ridge\", at most {}; draw others as a custom_section",
                cfg.max_grooves
            ));
        }
        let on_wall = |x: f64, groove: f64| {
            let idx = self.vertices[..=self.right_edge]
                .partition_point(|vertex| vertex.x < x)
                .clamp(1, self.right_edge);
            let [from, to] = [self.vertices[idx - 1], self.vertices[idx]];
            let along = (x - from.x) / (to.x - from.x);
            let height = (to.y - from.y).mul_add(along, from.y);
            let u_s = (to.u_s - from.u_s).mul_add(along, from.u_s);
            ProfileVertex {
                groove,
                groove_open_u,
                ..pv(x, height, u_s, true, groove > 0.0)
            }
        };

        let w = cfg.width;
        let mut intervals: Vec<(f64, f64)> = Vec::with_capacity(grooves);
        let mut inserted: Vec<ProfileVertex> = Vec::with_capacity(3 * grooves);
        for k in 1..=grooves {
            #[allow(clippy::cast_precision_loss)]
            let middle = (2.0 * k as f64).mul_add(1.0 / (grooves + 1) as f64, -1.0);
            let outer_y = on_wall(middle, 0.0).y;
            let inner_y = self.sample_inner_y(middle);
            let clearance = (outer_y - inner_y).max(0.0);
            // Scale groove depth within local wall thickness so concave undersides never self-intersect.
            let depth = groove_depth * cfg.max_clearance_fraction * clearance;
            intervals.push((middle - w - 1e-4, middle + w + 1e-4));
            inserted.extend([
                on_wall(middle - w, 0.0),
                on_wall(middle, depth),
                on_wall(middle + w, 0.0),
            ]);
        }

        let mut outer = Vec::with_capacity(self.right_edge + 1 + inserted.len());
        outer.push(self.vertices[0]);
        for &v in &self.vertices[1..self.right_edge] {
            if !intervals.iter().any(|&(lo, hi)| v.x >= lo && v.x <= hi) {
                outer.push(v);
            }
        }
        outer.extend(inserted);
        outer.push(self.vertices[self.right_edge]);
        outer.sort_by(|a, b| a.x.total_cmp(&b.x));

        let right_edge = outer.len() - 1;
        outer.extend_from_slice(&self.vertices[self.right_edge + 1..]);
        let open: Vec<ProfileVertex> = outer
            .iter()
            .map(|&vertex| ProfileVertex {
                y: vertex.height(1.0),
                ..vertex
            })
            .collect();
        let at_root: Vec<ProfileVertex> = outer
            .iter()
            .map(|&vertex| ProfileVertex {
                y: vertex.height(0.0),
                ..vertex
            })
            .collect();
        Ok(Self {
            right_edge,
            cap_faces: ear_clip_cap_faces(&open),
            root_cap_faces: ear_clip_cap_faces(&at_root),
            vertices: outer,
            ..self
        })
    }

    /// The vertices of the outer and the inner wall from the left rim to the right one.
    #[must_use]
    pub fn wall_vertices(&self) -> [Vec<usize>; 2] {
        let inner = std::iter::once(0).chain((self.right_edge..self.vertices.len()).rev());
        [
            (0..=self.right_edge).collect(),
            if self.closed { inner.collect() } else { Vec::new() },
        ]
    }

    /// The section with a cap that joins its walls column by column, since an outline leaves the points of a ring at many
    /// heights. `across` is where each vertex lies there, and no face reaches over a place that both walls have.
    #[must_use]
    pub fn capped_by_columns(mut self, across: &[f64]) -> Self {
        if !self.closed {
            return self;
        }
        let [outer, inner] = self.wall_vertices();
        self.cap_faces.clear();
        let (mut i, mut j) = (0, 0);
        while i + 1 < outer.len() || j + 1 < inner.len() {
            let down = i + 1 == outer.len() || (j + 1 < inner.len() && across[inner[j + 1]] <= across[outer[i + 1]]);
            let next = if down { inner[j + 1] } else { outer[i + 1] };
            let face = [outer[i], inner[j], next];
            if face[0] != face[1] && face[1] != face[2] && face[2] != face[0] {
                self.cap_faces.push(face.to_vec());
            }
            if down {
                j += 1;
            } else {
                i += 1;
            }
        }
        self
    }

    /// The section with its rims at the height of the guide, for a sheet whose guides are its rims.
    #[must_use]
    pub fn resting_on_rims(mut self) -> Self {
        let rim = self.vertices[0].y;
        for vertex in &mut self.vertices {
            vertex.y -= rim;
        }
        self
    }

    fn drawn(
        name: &str,
        custom: Option<&[[f64; 2]]>,
        custom_closed: bool,
        custom_creases: Option<&[usize]>,
    ) -> Result<Self, String> {
        if let Some(pts) = custom {
            return Self::from_custom(pts, custom_closed, custom_creases);
        }
        let cfg = hair_config();
        let Some(asset) = cfg.sections.get(name) else {
            return Err(format!(
                "unknown section {name:?}; choose 'flat', 'crescent', 'diamond', 'blade', 'm_ridge', or 'wedge'"
            ));
        };
        let vertices: Vec<ProfileVertex> = asset
            .vertices
            .iter()
            .map(|v| pv(v.x, v.y, v.u_s, v.is_outer, v.crease))
            .collect();
        let cap_faces = if !asset.closed {
            Vec::new()
        } else if let Some(explicit) = &asset.cap_faces {
            explicit.clone()
        } else {
            ear_clip_cap_faces(&vertices)
        };
        Ok(Self {
            name: name.to_owned(),
            closed: asset.closed,
            right_edge: asset.right_edge,
            vertices,
            root_cap_faces: cap_faces.clone(),
            cap_faces,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn from_custom(pts: &[[f64; 2]], closed: bool, custom_creases: Option<&[usize]>) -> Result<Self, String> {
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
        let mut user_creases = vec![false; pts.len()];
        if let Some(indices) = custom_creases {
            for &idx in indices {
                if idx >= pts.len() {
                    return Err(format!(
                        "custom_creases index {idx} out of range for custom_section with {} points",
                        pts.len()
                    ));
                }
                user_creases[idx] = true;
            }
        }

        validate_custom_polygon(pts, closed)?;
        let mut flagged: Vec<([f64; 2], bool)> = pts.iter().copied().zip(user_creases).collect();
        let n = flagged.len();
        let right_edge = if closed {
            // Built-in closed profiles wind CW in 2D (x, y) (negative shoelace area) from leftmost vertex 0
            // along the outer (+y) wall to rightmost vertex `right_edge`, then back along the inner (-y) wall.
            let mut area2 = 0.0_f64;
            for i in 0..n {
                let a = flagged[i].0;
                let b = flagged[(i + 1) % n].0;
                area2 += a[0].mul_add(b[1], -(b[0] * a[1]));
            }
            if area2.abs() <= 1e-12 {
                return Err("custom closed section must enclose a non-zero area".into());
            }
            if area2 > 0.0 {
                flagged.reverse();
            }
            // Rotate so vertex 0 is leftmost (min x, tie-broken by lowest y), preserving crease flags.
            let left_idx = flagged
                .iter()
                .enumerate()
                .min_by(|(_, (a, _)), (_, (b, _))| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])))
                .map_or(0, |(i, _)| i);
            flagged.rotate_left(left_idx);
            flagged
                .iter()
                .enumerate()
                .skip(1)
                .max_by(|(_, (a, _)), (_, (b, _))| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])))
                .map_or(n / 2, |(i, _)| i)
                .clamp(2, n - 2)
        } else {
            if flagged[0].0[0] > flagged[n - 1].0[0] {
                flagged.reverse();
            }
            n - 1
        };

        let mut u_vals = vec![0.0_f64; n];
        let mut outer_arc = vec![0.0_f64; right_edge + 1];
        for i in 0..right_edge {
            let dx = flagged[i + 1].0[0] - flagged[i].0[0];
            let dy = flagged[i + 1].0[1] - flagged[i].0[1];
            outer_arc[i + 1] = outer_arc[i] + pxfm::f_hypot(dx, dy);
        }
        let outer_total = outer_arc[right_edge];
        #[allow(clippy::cast_precision_loss)]
        for i in 0..=right_edge {
            u_vals[i] = if outer_total > 1e-12 {
                (outer_arc[i] / outer_total).clamp(0.0, 1.0)
            } else {
                (i as f64) / (right_edge as f64)
            };
        }
        if closed {
            let inner_steps = n - right_edge;
            let mut inner_arc = vec![0.0_f64; inner_steps + 1];
            for k in 0..inner_steps {
                let a = flagged[(right_edge + k) % n].0;
                let b = flagged[(right_edge + k + 1) % n].0;
                inner_arc[k + 1] = inner_arc[k] + pxfm::f_hypot(b[0] - a[0], b[1] - a[1]);
            }
            let inner_total = inner_arc[inner_steps];
            #[allow(clippy::cast_precision_loss)]
            for k in 1..inner_steps {
                let t = if inner_total > 1e-12 {
                    (inner_arc[k] / inner_total).clamp(0.0, 1.0)
                } else {
                    (k as f64) / (inner_steps as f64)
                };
                u_vals[right_edge + k] = 1.0 - t;
            }
        }

        let mut vertices = Vec::with_capacity(n);
        for (i, &([x, y], user_crease)) in flagged.iter().enumerate() {
            let is_outer = !closed || i <= right_edge;
            let crease = i == 0 || i == right_edge || user_crease;
            vertices.push(pv(x, y, u_vals[i], is_outer, crease));
        }
        let cap_faces = if closed {
            ear_clip_cap_faces(&vertices)
        } else {
            Vec::new()
        };
        Ok(Self {
            name: "custom".to_owned(),
            closed,
            right_edge,
            vertices,
            root_cap_faces: cap_faces.clone(),
            cap_faces,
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

    /// Number of longitudinal strips on one wall of a closed section, or on the only wall of an open one.
    #[must_use]
    pub const fn wall_strips(&self, wall: Wall) -> usize {
        match wall {
            Wall::Outer => self.right_edge,
            Wall::Inner => self.vertices.len() - self.right_edge,
        }
    }

    /// Section vertex at step `k` along a wall.
    #[must_use]
    pub const fn wall_vertex(&self, wall: Wall, k: usize) -> usize {
        match wall {
            Wall::Outer => k,
            Wall::Inner => (self.right_edge + k) % self.vertices.len(),
        }
    }

    /// Strip coordinate of every wall vertex, growing from 0 to 1 along the wall's walking direction.
    #[must_use]
    pub fn wall_u(&self, wall: Wall) -> Vec<f64> {
        (0..=self.wall_strips(wall))
            .map(|k| {
                let u_s = self.vertices[self.wall_vertex(wall, k)].u_s;
                if wall == Wall::Outer { u_s } else { 1.0 - u_s }
            })
            .collect()
    }

    /// Transverse position of vertex `j` between the left rim at -1 and the right rim at 1.
    #[must_use]
    pub fn lateral(&self, j: usize) -> f64 {
        let (left, right) = (self.vertices[0].x, self.vertices[self.right_edge].x);
        if j == 0 {
            -1.0
        } else if j == self.right_edge {
            1.0
        } else {
            (2.0f64.mul_add(self.vertices[j].x, -(left + right)) / (right - left)).clamp(-1.0, 1.0)
        }
    }

    /// Returns true if the strip face `j -> j+1` lies on the outer wall.
    #[must_use]
    pub const fn strip_is_outer(&self, j: usize) -> bool {
        !self.closed || j < self.right_edge
    }

    /// The walls the section has.
    #[must_use]
    pub const fn walls(&self) -> &'static [Wall] {
        if self.closed {
            &[Wall::Outer, Wall::Inner]
        } else {
            &[Wall::Outer]
        }
    }

    /// Point `[x, y]` of a wall at strip coordinate `u_s`, measured from the left rim on both walls, where the curve
    /// parameter is `curve_u`.
    #[must_use]
    pub fn sample_wall(&self, u_s: f64, wall: Wall, curve_u: f64) -> [f64; 2] {
        let last = self.wall_strips(wall) - 1;
        let edge = |k: usize| [k, k + 1].map(|k| self.vertices[self.wall_vertex(wall, k)]);
        let strip = (0..last)
            .find(|&k| {
                let [from, to] = edge(k);
                (from.u_s.min(to.u_s)..=from.u_s.max(to.u_s)).contains(&u_s)
            })
            .unwrap_or(last);
        let [from, to] = edge(strip);
        let along = (u_s - from.u_s) / (to.u_s - from.u_s);
        [
            (to.x - from.x).mul_add(along, from.x),
            (to.height(curve_u) - from.height(curve_u)).mul_add(along, from.height(curve_u)),
        ]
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
