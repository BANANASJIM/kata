//! Displacement constraints on ordered surface landmarks, including non-vertex anchors.
use std::collections::BTreeMap;

use glam::Vec3;
use kata_model::{Anchor, Mesh};
use serde::{Deserialize, Serialize};

use crate::field::{FieldError, mean};
use crate::spec::{landmarks, mark_points, point};

#[derive(Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Target {
    pub basis: BTreeMap<String, f32>,
    pub curves: BTreeMap<String, Curve>,
    pub regions: BTreeMap<String, Transform>,
    pub offsets: Vec<[f32; 3]>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Curve {
    pub toward: Option<String>,
    pub amount: f32,
    pub offsets: Vec<[f32; 3]>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Transform {
    #[serde(rename = "move")]
    shift: [f32; 3],
    scale: [f32; 3],
}

// Parameterize by correspondence index, so reshaping cannot slide a pinned sample along the line.
#[allow(clippy::cast_precision_loss)]
fn sample<T: Into<Vec3> + Copy>(points: &[T], index: usize, count: usize) -> Vec3 {
    if points.is_empty() {
        return Vec3::ZERO;
    }
    let intervals = (count - 1).max(1);
    let at = index * (points.len() - 1);
    let low = at / intervals;
    let high = at.div_ceil(intervals);
    points[low]
        .into()
        .lerp(points[high].into(), (at % intervals) as f32 / intervals as f32)
}

struct Pin {
    anchor: Anchor,
    shift: Vec3,
}

fn pins(mesh: &Mesh, target: &Target) -> Result<Vec<Pin>, FieldError> {
    let mut pins = Vec::new();
    for (name, curve) in &target.curves {
        let chain = landmarks(mesh, name);
        if chain.is_empty() {
            return Err(FieldError(format!("no landmark chain {name}")));
        }
        let other = curve
            .toward
            .as_ref()
            .map(|k| mark_points(mesh, &mesh.positions, k))
            .transpose()?;
        if other.is_none() && curve.amount != 0.0 {
            return Err(FieldError(format!("give a toward chain for {name}")));
        }
        for (i, &(_, anchor)) in chain.iter().enumerate() {
            let rest = point(mesh, &mesh.positions, anchor);
            let motion = other
                .as_ref()
                .map_or(Vec3::ZERO, |v| (sample(v, i, chain.len()) - rest) * curve.amount);
            pins.push(Pin {
                anchor,
                shift: motion + sample(&curve.offsets, i, chain.len()),
            });
        }
    }
    Ok(pins)
}

fn project(mesh: &Mesh, pins: &[Pin], shifts: &mut [[f32; 3]]) {
    for pin in pins {
        let error = pin.shift - point(mesh, shifts, pin.anchor);
        let weights = pin.anchor.barycentric;
        let step = error / Vec3::from(weights).length_squared();
        for (v, w) in mesh.indices[pin.anchor.face as usize].into_iter().zip(weights) {
            let d = &mut shifts[v as usize];
            *d = (Vec3::from(*d) + step * w).to_array();
        }
    }
}

pub struct Graph(Vec<Vec<usize>>);

impl Graph {
    #[must_use]
    pub fn new(mesh: &Mesh) -> Self {
        let mut edges = vec![Vec::new(); mesh.positions.len()];
        for face in mesh.indices.iter() {
            for &a in face {
                for &b in face {
                    if a != b && !edges[a as usize].contains(&(b as usize)) {
                        edges[a as usize].push(b as usize);
                    }
                }
            }
        }
        Self(edges)
    }

    /// Jacobi relaxation of a harmonic extension, projecting the barycentric constraints after every pass.
    pub fn solve(&self, mesh: &Mesh, target: &Target, iterations: usize) -> Result<(Vec<[f32; 3]>, f32), FieldError> {
        let pins = pins(mesh, target)?;
        let mut shifts = vec![[0.; 3]; mesh.positions.len()];
        if !pins.is_empty() {
            project(mesh, &pins, &mut shifts);
            let mut next = shifts.clone();
            for _ in 0..iterations {
                for (i, neighbors) in self.0.iter().enumerate().filter(|(_, n)| !n.is_empty()) {
                    next[i] = mean(neighbors.iter().map(|&j| Vec3::from(shifts[j]))).to_array();
                }
                project(mesh, &pins, &mut next);
                std::mem::swap(&mut next, &mut shifts);
            }
        }
        for (name, transform) in &target.regions {
            let faces = mesh
                .regions
                .get(name)
                .ok_or_else(|| FieldError(format!("no region {name}")))?;
            let vertices = mesh.face_vertices(faces);
            let at = |v: u32| Vec3::from(mesh.positions[v as usize]);
            let center = mean(vertices.iter().map(|&v| at(v)));
            for v in vertices {
                let d = &mut shifts[v as usize];
                *d = (Vec3::from(*d) + Vec3::from(transform.shift) + (at(v) - center) * Vec3::from(transform.scale))
                    .to_array();
            }
        }
        if !target.offsets.is_empty() && target.offsets.len() != shifts.len() {
            return Err(FieldError(format!("give {} vertex offsets", shifts.len())));
        }
        for (d, &v) in shifts.iter_mut().zip(&target.offsets) {
            *d = (Vec3::from(*d) + Vec3::from(v)).to_array();
        }
        let residual = pins
            .iter()
            .map(|p| point(mesh, &shifts, p.anchor).distance(p.shift))
            .fold(0.0, f32::max);
        // Apply corrective vectors on top of the current, transported native targets.
        for (name, weight) in &target.basis {
            let (_, morph) = mesh
                .morphs
                .iter()
                .find(|(key, _)| key == name)
                .ok_or_else(|| FieldError(format!("unknown basis morph {name}")))?;
            for (d, &v) in shifts.iter_mut().zip(morph.positions.iter()) {
                *d = (Vec3::from(*d) + Vec3::from(v) * *weight).to_array();
            }
        }
        if !shifts.as_flattened().iter().all(|v| v.is_finite()) {
            return Err(FieldError(
                "non-finite curve solution, check anchors and offsets".into(),
            ));
        }
        Ok((shifts, residual))
    }
}
