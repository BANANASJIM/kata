//! Cage binding and deformation in f64: tetrahedral barycentric (with rigid polar or affine
//! exterior), local surface coordinates, closed-surface Mean Value Coordinates and Lipman 3D Green Coordinates.

mod green;
mod mvc;
mod surface;
#[cfg(test)]
mod tests;
mod tet;

use std::collections::BTreeMap;

use glam::DVec3;
use parry3d_f64::shape::TriMesh;

pub use crate::linalg::polar_rotation;
pub use green::{bind_green, eval_green};
pub use mvc::{bind_mvc, eval_mvc};
pub use surface::{SurfaceCoordinates, bind_surface};
pub use tet::{bind_tet, eval_tet};

const ON_FACE_EPS: f64 = 1e-10;
const DEGEN_EPS: f64 = 1e-15;
const AREA_EPS: f64 = 1e-18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExteriorMode {
    Rigid,
    Affine,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BindStats {
    pub inside: usize,
    pub exterior: usize,
    pub max_exterior_m: f64,
    pub max_abs_weight: f64,
}

#[derive(Clone, Debug)]
pub struct TetBinding {
    pub tet_verts: Vec<[u32; 4]>,
    pub weights: Vec<[f64; 4]>,
    pub exterior: Vec<u8>,
    pub offset: Vec<[f64; 3]>,
    pub stats: BindStats,
}

#[derive(Clone, Debug)]
pub struct MvcBinding {
    /// Row-major `(n_targets, n_cage_verts)`.
    pub weights: Vec<f32>,
    pub stats: BindStats,
}

#[derive(Clone, Debug)]
pub struct GreenBinding {
    /// Row-major `(n_targets, n_cage_verts)`.
    pub phi: Vec<f32>,
    /// Row-major `(n_targets, n_cage_tris)`.
    pub psi: Vec<f32>,
    pub exterior: Vec<u8>,
    pub ext_face: Vec<u32>,
    pub ext_bary: Vec<[f64; 3]>,
    pub ext_offset: Vec<[f64; 3]>,
    pub stats: BindStats,
}

fn as_dvecs(points: &[[f64; 3]], label: &str) -> Result<Vec<DVec3>, String> {
    let mut out = Vec::with_capacity(points.len());
    for (i, &p) in points.iter().enumerate() {
        let v = DVec3::from(p);
        if !v.is_finite() {
            return Err(format!("{label}[{i}] must be finite"));
        }
        out.push(v);
    }
    Ok(out)
}

fn build_trimesh(points: &[DVec3], tris: &[[u32; 3]]) -> Result<TriMesh, String> {
    TriMesh::new(points.to_vec(), tris.to_vec()).map_err(|e| format!("invalid cage surface: {e}"))
}

const fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn validate_surface(points: &[DVec3], tris: &[[u32; 3]]) -> Result<BTreeMap<[u32; 2], usize>, String> {
    if tris.is_empty() {
        return Err("surface cage requires at least one triangle".into());
    }
    let mut directed: BTreeMap<[u32; 2], usize> = BTreeMap::new();
    for (f_idx, &tri) in tris.iter().enumerate() {
        if tri.iter().any(|&v| v as usize >= points.len()) {
            return Err(format!("cage triangle {f_idx} references out-of-range vertex {tri:?}"));
        }
        let [a, b, c] = tri.map(|i| points[i as usize]);
        if (b - a).cross(c - a).length() <= AREA_EPS {
            return Err(format!("cage triangle {f_idx} is degenerate"));
        }
        for k in 0..3 {
            let edge = [tri[k], tri[(k + 1) % 3]];
            if directed.insert(edge, f_idx).is_some() {
                return Err(format!("cage surface is non-manifold along edge {edge:?}"));
            }
        }
    }
    Ok(directed)
}

/// Requires a closed, manifold, consistently outward-oriented surface with positive triangle areas.
fn validate_closed_surface(points: &[DVec3], tris: &[[u32; 3]]) -> Result<(), String> {
    let directed = validate_surface(points, tris)?;
    let mut parent: Vec<usize> = (0..tris.len()).collect();
    for (&[a, b], &face) in &directed {
        let Some(&twin) = directed.get(&[b, a]) else {
            return Err(format!("cage surface is open along edge [{a}, {b}]"));
        };
        let ra = root(&mut parent, face);
        let rb = root(&mut parent, twin);
        parent[ra] = rb;
    }
    let mut centers: BTreeMap<usize, (DVec3, usize)> = BTreeMap::new();
    for (f_idx, &tri) in tris.iter().enumerate() {
        let r = root(&mut parent, f_idx);
        let sum = points[tri[0] as usize] + points[tri[1] as usize] + points[tri[2] as usize];
        let entry = centers.entry(r).or_insert((DVec3::ZERO, 0));
        entry.0 += sum;
        entry.1 += 3;
    }
    let mut volumes: BTreeMap<usize, f64> = BTreeMap::new();
    for (f_idx, &tri) in tris.iter().enumerate() {
        let r = root(&mut parent, f_idx);
        let (sum, count) = centers[&r];
        #[allow(clippy::cast_precision_loss)]
        let center = sum / (count as f64);
        let [a, b, c] = tri.map(|i| points[i as usize] - center);
        *volumes.entry(r).or_default() += a.dot(b.cross(c)) / 6.0;
    }
    if volumes.values().any(|&v| v <= 0.0) {
        return Err("cage surface must be oriented outward with positive enclosed volume".into());
    }
    Ok(())
}

fn solid_angle(v0: DVec3, v1: DVec3, v2: DVec3) -> f64 {
    let r0 = v0.length();
    let r1 = v1.length();
    let r2 = v2.length();
    let num = v0.dot(v1.cross(v2));
    let den = (r0 * r1).mul_add(r2, v0.dot(v1).mul_add(r2, v1.dot(v2).mul_add(r0, v2.dot(v0) * r1)));
    2.0 * num.atan2(den)
}
