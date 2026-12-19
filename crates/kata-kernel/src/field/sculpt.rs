//! Soft selection weights and sculpt brush displacements on a single mesh.
use glam::{Mat3, Vec3};
use kata_model::{Anchor, Mesh, area_sums_f64};
use serde::{Deserialize, Serialize};

use super::{Axes, FieldError, Term, Tools, geodesic, mean, mirror, referenced, smootherstep};
use crate::curves::Graph;
use crate::spec::{self, point, round};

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
    pub fn select(&self, mesh: &Mesh, tools: Tools) -> Result<(Vec<f32>, Vec<f32>), FieldError> {
        let twins = &(tools.remap)(&mesh.positions);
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
                        Some((tools.project)(mesh).map_err(FieldError)?(other.origin).face)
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
            if anchor.face as usize >= mesh.indices.len()
                || !w.is_finite()
                || (w.element_sum() - 1.0).abs() > spec::MIX_SUM
            {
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
            parts: None,
            geodesic: Vec::new(),
            seeds: None,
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
}

fn normals(points: &[[f32; 3]], faces: &[[u32; 3]], twins: &[u32]) -> Vec<Vec3> {
    let sums = area_sums_f64(faces, points);
    twins
        .iter()
        .map(|&v| sums[v as usize].normalize_or_zero().as_vec3())
        .collect()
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
            if !w.is_finite() || w < 0.0 || !share.is_finite() {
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
    let mask = active_mask(weights, mirror_share, n)?;
    if scale == 0.0 || mask.is_empty() {
        return Ok(vec![[0.0; 3]; n]);
    }
    let mut points = mesh.positions.to_vec();
    let faces: Vec<_> = mesh.indices.iter().map(|f| f.map(|v| twins[v as usize])).collect();
    let mut shift = vec![Vec3::ZERO; n];
    match *brush {
        Brush::Grab(delta) => {
            let delta = Vec3::from(delta);
            if !delta.is_finite() {
                return Err(FieldError("grab delta must be finite".into()));
            }
            for &(v, w, share) in &mask {
                shift[v] = delta.lerp(mirror(delta), share) * w;
            }
        }
        Brush::Inflate(distance) => {
            if !distance.is_finite() {
                return Err(FieldError("inflate distance must be finite".into()));
            }
            let directions = normals(&points, &faces, twins);
            for &(v, w, _) in &mask {
                shift[v] = directions[v] * (w * distance);
            }
        }
        Brush::Flatten { normal, through } => {
            let directions = normals(&points, &faces, twins);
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
                    shift[v] = axis * ((center - Vec3::from(points[v])).dot(axis) * w);
                }
            }
        }
        Brush::Smooth { iterations, strength } => {
            if !strength.is_finite() {
                return Err(FieldError("smooth strength must be finite".into()));
            }
            let graph = Graph::from_faces(n, &faces);
            let mut smooth = points.clone();
            for _ in 0..iterations {
                let directions = normals(&smooth, &faces, twins);
                for &(v, w, _) in &mask {
                    let neighbors = &graph.0[twins[v] as usize];
                    if !neighbors.is_empty() {
                        let delta = mean(neighbors.iter().map(|&j| Vec3::from(smooth[j]) - Vec3::from(smooth[v])));
                        let n = directions[v];
                        shift[v] += n * (delta.dot(n) * strength * w);
                    }
                }
                for &(v, _, _) in &mask {
                    smooth[v] = (Vec3::from(points[v]) + shift[v]).to_array();
                    smooth[twins[v] as usize] = smooth[v];
                }
            }
        }
    }
    for &(v, _, _) in &mask {
        points[v] = (Vec3::from(points[v]) + shift[v] * scale).to_array();
    }
    // An unreferenced row can be the representative of a welded seam.
    for &(v, _, _) in &mask {
        points[twins[v] as usize] = points[v];
    }
    Ok(points
        .into_iter()
        .zip(mesh.positions.iter())
        .map(|(p, &base)| (Vec3::from(p) - Vec3::from(base)).to_array())
        .collect())
}
