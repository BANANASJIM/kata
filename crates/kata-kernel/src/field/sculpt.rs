//! Soft selection weights and sculpt brush displacements on a single mesh.
use glam::{Mat3, Vec3};
use kata_lib::{mesh::position_remap, project::Projector};
use kata_model::{Anchor, Mesh, area_sums_f64, mean};
use serde::{Deserialize, Serialize};

use super::{Axes, FieldError, Term, geodesic, mirror, referenced, smootherstep};
use crate::curves::Graph;
use crate::spec::point;

const MIX_SUM: f32 = 1e-4;

const fn round() -> [f32; 3] {
    [1.0; 3]
}

const fn falloff() -> [f32; 2] {
    [0., 1.]
}

const fn surface() -> bool {
    true
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Selection {
    pub at: Option<[f32; 3]>,
    pub anchor: Option<Anchor>,
    pub faces: Option<Vec<u32>>,
    pub extent: Option<f32>,
    #[serde(default = "round")]
    pub shape: [f32; 3],
    #[serde(default)]
    pub axes: Option<[[f32; 3]; 3]>,
    #[serde(default = "falloff")]
    pub falloff: [f32; 2],
    #[serde(default = "surface")]
    pub geodesic: bool,
    #[serde(default)]
    pub mirror: bool,
}

impl Selection {
    /// Per-vertex `(weights, mirror_share)` in `[0, 1]`. Unused vertices receive zero.
    pub fn select(&self, mesh: &Mesh) -> Result<(Vec<f32>, Vec<f32>), FieldError> {
        let twins = &position_remap(&mesh.positions);
        let used = referenced(mesh);
        let (weights, reflected) = match (self.at, self.anchor, self.faces.as_deref()) {
            (None, None, faces) => (self.patch(mesh, faces, twins)?, None),
            (at, anchor, None) if at.is_some() != anchor.is_some() => {
                let (term, seed) = self.term(mesh)?;
                let seeds = seed.as_ref().map(std::slice::from_ref);
                let evaluate = |term: &Term, faces: Option<&[u32]>| {
                    let detours = self
                        .geodesic
                        .then(|| geodesic::detours(mesh, twins, term.origin, faces));
                    mesh.positions
                        .iter()
                        .enumerate()
                        .map(|(v, &p)| {
                            detours
                                .as_ref()
                                .map_or(Some(1.), |d| d[v])
                                .map_or(0., |d| term.pull(p.into(), d).0)
                        })
                        .collect::<Vec<_>>()
                };
                let reflected = if self.mirror {
                    let other = term.mirrored();
                    // An interior hit can be closer to a vertex on a hidden sheet.
                    // Start on the reflected surface too, even on a coarse mesh.
                    let face = if self.geodesic && seed.is_some() {
                        Some(
                            Projector::new(mesh, None)
                                .map_err(FieldError)?
                                .closest(other.origin.to_array())
                                .anchor
                                .face,
                        )
                    } else {
                        None
                    };
                    Some(evaluate(&other, face.as_ref().map(std::slice::from_ref)))
                } else {
                    None
                };
                (evaluate(&term, seeds), reflected)
            }
            _ => return Err(FieldError("select by one of at, anchor or faces".into())),
        };
        let mut out_weights = vec![0.0_f32; mesh.positions.len()];
        let mut out_share = vec![0.0_f32; mesh.positions.len()];
        for (v, w) in weights.into_iter().enumerate() {
            let other = reflected.as_ref().map_or(0.0, |r| r[v]);
            if used[v] && w + other > 0.0 {
                out_weights[v] = w.max(other);
                out_share[v] = other / (w + other);
            }
        }
        Ok((out_weights, out_share))
    }

    fn term(&self, mesh: &Mesh) -> Result<(Term, Option<u32>), FieldError> {
        let (origin, seed) = if let Some(anchor) = self.anchor {
            let w = Vec3::from(anchor.barycentric);
            if anchor.face as usize >= mesh.indices.len() || !w.is_finite() || (w.element_sum() - 1.0).abs() > MIX_SUM {
                return Err(FieldError(
                    "give a valid face index and barycentric weights summing to one".into(),
                ));
            }
            (point(mesh, &mesh.positions, anchor), Some(anchor.face))
        } else {
            let at = Vec3::from(self.at.expect("at or anchor"));
            if !at.is_finite() {
                return Err(FieldError("selection center must be finite".into()));
            }
            (at, None)
        };
        let extent = self
            .extent
            .ok_or_else(|| FieldError("give extent around at or anchor".into()))?;
        if !extent.is_finite() || extent <= 0.0 {
            return Err(FieldError("extent must be finite and positive".into()));
        }
        let axes = self.axes.map_or(Axes::WORLD, |rows| Axes(rows.map(Vec3::from)));
        let term = Term {
            group: 0,
            axes,
            space: axes,
            origin,
            reach: Vec3::from(self.shape) * extent,
            falloff: self.falloff,
            pivot: origin,
            shift: Vec3::ZERO,
            scale: Vec3::ONE,
            turn: Mat3::IDENTITY,
        };
        term.validate()?;
        Ok((term, seed))
    }

    fn patch(&self, mesh: &Mesh, faces: Option<&[u32]>, twins: &[u32]) -> Result<Vec<f32>, FieldError> {
        if self.mirror || self.axes.is_some() || Vec3::from(self.shape) != Vec3::ONE {
            return Err(FieldError("give at or anchor for a mirrored or oriented field".into()));
        }
        if faces.is_some_and(|fs| fs.iter().any(|&f| f as usize >= mesh.indices.len())) {
            return Err(FieldError(format!("give face indices below {}", mesh.indices.len())));
        }
        let seeds = faces.map_or_else(
            || mesh.indices.as_flattened().iter().copied().collect(),
            |fs| mesh.face_vertices(fs),
        );
        let mut weights = vec![0.0_f32; twins.len()];
        if let Some(radius) = self.extent {
            let [low, high] = self.falloff;
            if !(radius > 0.0 && radius.is_finite() && low >= 0.0 && high > low && high.is_finite() && self.geodesic) {
                return Err(FieldError(
                    "feather a patch with positive extent, geodesic and ordered falloff".into(),
                ));
            }
            let distances = geodesic::distances(mesh, twins, seeds.into_iter().map(|v| (v as usize, 0.0)));
            for &v in twins {
                weights[v as usize] =
                    (1.0 - smootherstep(self.falloff, distances[v as usize] / radius)).clamp(0.0, 1.0);
            }
        } else {
            for v in seeds {
                weights[twins[v as usize] as usize] = 1.0;
            }
        }
        Ok(twins.iter().map(|&v| weights[v as usize]).collect())
    }
}

const fn default_crease_pinch() -> f32 {
    0.5
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Brush {
    Grab([f32; 3]),
    Smooth {
        iterations: usize,
        strength: f32,
    },
    Inflate(f32),
    Flatten {
        normal: Option<[f32; 3]>,
        through: Option<[f32; 3]>,
    },
    Pinch {
        strength: f32,
        #[serde(default)]
        toward: Option<[f32; 3]>,
    },
    Crease {
        depth_m: f32,
        #[serde(default = "default_crease_pinch")]
        pinch: f32,
        #[serde(default)]
        toward: Option<[f32; 3]>,
    },
}

pub(super) fn normals(points: &[[f32; 3]], faces: &[[u32; 3]], twins: &[u32]) -> Vec<Vec3> {
    let sums = area_sums_f64(faces, points);
    twins
        .iter()
        .map(|&v| sums[v as usize].normalize_or_zero().as_vec3())
        .collect()
}

pub(super) fn smooth_offsets(
    points: &[[f32; 3]],
    faces: &[[u32; 3]],
    twins: &[u32],
    active: &[(usize, f32)],
    iterations: usize,
    strength: f32,
) -> Vec<Vec3> {
    let n = points.len();
    let mut shift = vec![Vec3::ZERO; n];
    if iterations == 0 || active.is_empty() || strength == 0.0 {
        return shift;
    }
    let graph = Graph::from_faces(n, faces);
    let mut smooth = points.to_vec();
    for _ in 0..iterations {
        let directions = normals(&smooth, faces, twins);
        for &(v, w) in active {
            let neighbors = &graph.0[twins[v] as usize];
            if !neighbors.is_empty() {
                let delta = mean(neighbors.iter().map(|&j| Vec3::from(smooth[j]) - Vec3::from(smooth[v])));
                let dir = directions[v];
                shift[v] += dir * (delta.dot(dir) * strength * w);
            }
        }
        for &(v, _) in active {
            smooth[v] = (Vec3::from(points[v]) + shift[v]).to_array();
            smooth[twins[v] as usize] = smooth[v];
        }
    }
    shift
}

fn lobe_targets(points: &[[f32; 3]], mask: &[(usize, f32, f32)], toward: Option<[f32; 3]>) -> (Vec3, Vec3) {
    if let Some(t) = toward {
        let primary = Vec3::from(t);
        return (primary, mirror(primary));
    }
    let mut p_sum = Vec3::ZERO;
    let mut p_w = 0.0_f32;
    let mut m_sum = Vec3::ZERO;
    let mut m_w = 0.0_f32;
    let mut all_sum = Vec3::ZERO;
    let mut all_w = 0.0_f32;
    for &(v, w, share) in mask {
        let pos = Vec3::from(points[v]);
        all_sum += pos * w;
        all_w += w;
        if share < 0.5 {
            let lw = w * (1.0 - share);
            p_sum += pos * lw;
            p_w += lw;
        } else if share > 0.5 {
            let lw = w * share;
            m_sum += pos * lw;
            m_w += lw;
        }
    }
    let primary = (p_w > 0.0).then(|| p_sum / p_w);
    let mirrored = (m_w > 0.0).then(|| m_sum / m_w);
    match (primary, mirrored) {
        (Some(p), Some(m)) => (p, m),
        (Some(p), None) => (p, mirror(p)),
        (None, Some(m)) => (mirror(m), m),
        (None, None) => {
            let center = if all_w > 0.0 { all_sum / all_w } else { Vec3::ZERO };
            (center, mirror(center))
        }
    }
}

pub(super) fn tangential_pinch(pos: Vec3, normal: Vec3, target: Vec3, factor: f32) -> Vec3 {
    let to_target = target - pos;
    let tangent = to_target - normal * to_target.dot(normal);
    let clamped = if factor > 0.0 { factor.min(1.0) } else { factor };
    tangent * clamped
}

fn active_mask(weights: &[f32], mirror_share: &[f32], n: usize) -> Result<Vec<(usize, f32, f32)>, FieldError> {
    if weights.len() != n || mirror_share.len() != n {
        return Err(FieldError(format!(
            "weights ({}) and mirror_share ({}) must match vertex count ({n})",
            weights.len(),
            mirror_share.len()
        )));
    }
    weights
        .iter()
        .zip(mirror_share)
        .enumerate()
        .filter_map(|(v, (&w, &share))| {
            if !w.is_finite() || w < 0.0 || !share.is_finite() || share < 0.0 {
                Some(Err(FieldError(
                    "weights and mirror_share must be finite and non-negative".into(),
                )))
            } else if w > 0.0 {
                Some(Ok((v, w, share)))
            } else {
                None
            }
        })
        .collect()
}

fn validate_brush(brush: &Brush) -> Result<(), FieldError> {
    match *brush {
        Brush::Grab(delta) => {
            if !Vec3::from(delta).is_finite() {
                return Err(FieldError("grab delta must be finite".into()));
            }
        }
        Brush::Inflate(distance) => {
            if !distance.is_finite() {
                return Err(FieldError("inflate distance must be finite".into()));
            }
        }
        Brush::Flatten { normal, through } => {
            if normal.is_some_and(|n| !Vec3::from(n).is_finite()) {
                return Err(FieldError("flatten normal must be finite".into()));
            }
            if through.is_some_and(|p| !Vec3::from(p).is_finite()) {
                return Err(FieldError("flatten through point must be finite".into()));
            }
        }
        Brush::Smooth { strength, .. } => {
            if !strength.is_finite() {
                return Err(FieldError("smooth strength must be finite".into()));
            }
        }
        Brush::Pinch { strength, toward } => {
            if !strength.is_finite() {
                return Err(FieldError("pinch strength must be finite".into()));
            }
            if toward.is_some_and(|p| !Vec3::from(p).is_finite()) {
                return Err(FieldError("pinch toward point must be finite".into()));
            }
        }
        Brush::Crease { depth_m, pinch, toward } => {
            if !depth_m.is_finite() {
                return Err(FieldError("crease depth_m must be finite".into()));
            }
            if !pinch.is_finite() {
                return Err(FieldError("crease pinch must be finite".into()));
            }
            if toward.is_some_and(|p| !Vec3::from(p).is_finite()) {
                return Err(FieldError("crease toward point must be finite".into()));
            }
        }
    }
    Ok(())
}

/// Per-vertex displacement for one sculpt brush over weighted vertices.
pub fn brush_offsets(
    mesh: &Mesh,
    twins: &[u32],
    weights: &[f32],
    mirror_share: &[f32],
    brush: &Brush,
    scale: f32,
) -> Result<Vec<[f32; 3]>, FieldError> {
    let n = mesh.positions.len();
    if !scale.is_finite() {
        return Err(FieldError("give a finite sculpt scale".into()));
    }
    validate_brush(brush)?;
    let mask = active_mask(weights, mirror_share, n)?;
    if scale == 0.0 || mask.is_empty() {
        return Ok(vec![[0.0; 3]; n]);
    }
    let points = &mesh.positions;
    let faces: Vec<_> = mesh.indices.iter().map(|f| f.map(|v| twins[v as usize])).collect();
    let mut shift = vec![Vec3::ZERO; n];
    match *brush {
        Brush::Grab(delta) => {
            let delta = Vec3::from(delta);
            for &(v, w, share) in &mask {
                shift[v] = delta.lerp(mirror(delta), share) * (w * scale);
            }
        }
        Brush::Inflate(distance) => {
            let directions = normals(points, &faces, twins);
            for &(v, w, _) in &mask {
                shift[v] = directions[v] * (w * distance * scale);
            }
        }
        Brush::Flatten { normal, through } => {
            let directions = normals(points, &faces, twins);
            let sum: f32 = mask.iter().map(|&(_, w, _)| w).sum();
            if sum > 0.0 {
                let average =
                    |get: &dyn Fn(usize) -> Vec3| mask.iter().map(|&(v, w, _)| get(v) * w).sum::<Vec3>() / sum;
                let center = through.map_or_else(|| average(&|v| points[v].into()), Vec3::from);
                let axis = normal
                    .map_or_else(|| average(&|v| directions[v]), Vec3::from)
                    .try_normalize()
                    .ok_or_else(|| FieldError("give a nonzero flatten normal; the patch has no mean normal".into()))?;
                for &(v, w, _) in &mask {
                    shift[v] = axis * ((center - Vec3::from(points[v])).dot(axis) * w * scale);
                }
            }
        }
        Brush::Smooth { iterations, strength } => {
            let active: Vec<(usize, f32)> = mask.iter().map(|&(v, w, _)| (v, w)).collect();
            shift = smooth_offsets(points, &faces, twins, &active, iterations, strength);
            for d in &mut shift {
                *d *= scale;
            }
        }
        Brush::Pinch { strength, toward } => {
            let directions = normals(points, &faces, twins);
            let (target_primary, target_mirrored) = lobe_targets(points, &mask, toward);
            for &(v, w, share) in &mask {
                let target = target_primary.lerp(target_mirrored, share.clamp(0.0, 1.0));
                shift[v] = tangential_pinch(Vec3::from(points[v]), directions[v], target, strength * w * scale);
            }
        }
        Brush::Crease { depth_m, pinch, toward } => {
            let directions = normals(points, &faces, twins);
            let (target_primary, target_mirrored) = lobe_targets(points, &mask, toward);
            for &(v, w, share) in &mask {
                let pos = Vec3::from(points[v]);
                let dir = directions[v];
                let target = target_primary.lerp(target_mirrored, share.clamp(0.0, 1.0));
                let indent = -dir * (depth_m * w * scale);
                let pull = tangential_pinch(pos, dir, target, pinch * w * scale);
                shift[v] = indent + pull;
            }
        }
    }
    Ok(shift.iter().map(Vec3::to_array).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad_grid(side: usize, z_fn: impl Fn(f32, f32) -> f32) -> (Mesh, Vec<u32>) {
        let mut positions = Vec::with_capacity(side * side);
        for y in 0..side {
            for x in 0..side {
                #[allow(clippy::cast_precision_loss)]
                let (px, py) = ((x as f32).mul_add(0.1, -0.2), (y as f32).mul_add(0.1, -0.2));
                positions.push([px, py, z_fn(px, py)]);
            }
        }
        let mut indices = Vec::new();
        for y in 0..(side - 1) {
            for x in 0..(side - 1) {
                #[allow(clippy::cast_possible_truncation)]
                let a = (y * side + x) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let s = side as u32;
                indices.push([a, a + 1, a + s + 1]);
                indices.push([a, a + s + 1, a + s]);
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        let twins = (0..positions.len() as u32).collect();
        (
            Mesh {
                positions: positions.into(),
                indices: indices.into(),
                ..Mesh::default()
            },
            twins,
        )
    }

    #[test]
    fn pinch_is_tangential_and_never_overshoots() {
        let (mesh, twins) = quad_grid(5, |x, _| -0.5 * x * x);
        let n = mesh.positions.len();
        let weights = vec![1.0_f32; n];
        let share = vec![0.0_f32; n];
        let deltas = brush_offsets(
            &mesh,
            &twins,
            &weights,
            &share,
            &Brush::Pinch {
                strength: 1.5,
                toward: Some([0.0, 0.0, 0.0]),
            },
            1.0,
        )
        .expect("pinch");
        let faces: Vec<_> = mesh.indices.iter().copied().collect();
        let dirs = normals(&mesh.positions, &faces, &twins);
        for v in 0..n {
            let d = Vec3::from(deltas[v]);
            // Strictly tangential to the vertex normal.
            assert!(d.dot(dirs[v]).abs() < 1e-6);
            // Clamped so it never crosses past the projected target.
            let to_t = Vec3::ZERO - Vec3::from(mesh.positions[v]);
            let proj = to_t - dirs[v] * to_t.dot(dirs[v]);
            assert!((d - proj).length() < 1e-6);
        }
    }

    #[test]
    fn crease_indents_positive_raises_negative_and_pinches_per_mirror_lobe() {
        // Two symmetric patches centered around x = +0.5 and x = -0.5.
        let positions = vec![
            [0.4, 0.0, 0.0],
            [0.6, 0.0, 0.0],
            [0.5, 0.2, 0.0],
            [-0.4, 0.0, 0.0],
            [-0.6, 0.0, 0.0],
            [-0.5, 0.2, 0.0],
        ];
        let indices = vec![[0, 1, 2], [3, 5, 4]];
        let twins = vec![0, 1, 2, 3, 4, 5];
        let mesh = Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        };
        let weights = vec![1.0; 6];
        let share = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];

        // Positive depth_m indents along -normal (-Z); each lobe pinches toward its OWN centroid (±0.5), NOT x=0.
        let groove = brush_offsets(
            &mesh,
            &twins,
            &weights,
            &share,
            &Brush::Crease {
                depth_m: 0.02,
                pinch: 0.5,
                toward: None,
            },
            1.0,
        )
        .expect("groove");
        assert!((groove[0][2] + 0.02).abs() < 1e-6);
        assert!((groove[3][2] + 0.02).abs() < 1e-6);
        // Vertex 0 at x=0.4 pulls toward +0.5 (dx > 0), NOT toward 0.0!
        assert!(groove[0][0] > 0.04, "got {}", groove[0][0]);
        // Vertex 1 at x=0.6 pulls toward +0.5 (dx < 0).
        assert!(groove[1][0] < -0.04, "got {}", groove[1][0]);
        // Mirrored lobe is symmetric.
        assert!((groove[3][0] + groove[0][0]).abs() < 1e-6);
        assert!((groove[4][0] + groove[1][0]).abs() < 1e-6);

        // Negative depth_m raises an outward ridge along +normal (+Z).
        let ridge = brush_offsets(
            &mesh,
            &twins,
            &weights,
            &share,
            &Brush::Crease {
                depth_m: -0.015,
                pinch: 0.0,
                toward: None,
            },
            1.0,
        )
        .expect("ridge");
        assert!((ridge[0][2] - 0.015).abs() < 1e-6);
        assert!((ridge[3][2] - 0.015).abs() < 1e-6);
    }
}
