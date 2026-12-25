//! Displacement constraints on ordered surface landmarks, including non-vertex anchors.
use std::collections::BTreeMap;

use glam::{DVec3, Vec3};
use kata_model::{Anchor, Mesh, mean};
use serde::{Deserialize, Serialize};

use crate::field::FieldError;
use crate::spec::{landmarks, mark_points, point};

#[derive(Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Target {
    pub min_area_ratio: Option<f32>,
    pub basis: BTreeMap<String, f32>,
    pub curves: BTreeMap<String, Curve>,
    pub regions: BTreeMap<String, Transform>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Curve {
    pub nearest: bool,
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

fn closest(points: &[Vec3], p: Vec3) -> Vec3 {
    let mut foot = points[0];
    for segment in points.windows(2) {
        let edge = segment[1] - segment[0];
        if edge.length_squared() > 0.0 {
            let t = (p - segment[0]).dot(edge) / edge.length_squared();
            let candidate = segment[0] + edge * t.clamp(0., 1.);
            if candidate.distance_squared(p) < foot.distance_squared(p) {
                foot = candidate;
            }
        }
    }
    foot
}

struct Pin {
    anchor: Anchor,
    shift: Vec3,
}

fn pins(mesh: &Mesh, positions: &[[f32; 3]], target: &Target) -> Result<Vec<Pin>, FieldError> {
    let mut pins = Vec::new();
    for (name, curve) in &target.curves {
        let chain = landmarks(mesh, name);
        if chain.is_empty() {
            return Err(FieldError(format!("no landmark chain {name}")));
        }
        let other = curve
            .toward
            .as_ref()
            .map(|k| mark_points(mesh, positions, k))
            .transpose()?;
        if other.is_none() && (curve.amount != 0.0 || curve.nearest) {
            return Err(FieldError(format!("give a toward chain for {name}")));
        }
        for (i, &(_, anchor)) in chain.iter().enumerate() {
            let rest = point(mesh, positions, anchor);
            let motion = other.as_ref().map_or(Vec3::ZERO, |v| {
                let goal = if curve.nearest {
                    closest(v, rest)
                } else {
                    sample(v, i, chain.len())
                };
                (goal - rest) * curve.amount
            });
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

// Along a linear morph, projected area is quadratic. Its minimum can be
// strictly inside the blend even when both endpoint windings agree.
fn minimum(rest: [DVec3; 3], delta: [DVec3; 3]) -> Option<(DVec3, f64, f64)> {
    let [first, second] = [rest[1] - rest[0], rest[2] - rest[0]];
    let [left, right] = [delta[1] - delta[0], delta[2] - delta[0]];
    let area = first.cross(second);
    let normal = area.try_normalize()?;
    let linear = (first.cross(right) + left.cross(second)).dot(normal);
    let quadratic = left.cross(right).dot(normal);
    let at = if quadratic > 0. {
        (-0.5 * linear / quadratic).clamp(0., 1.)
    } else if linear + quadratic < 0. {
        1.
    } else {
        0.
    };
    let signed = quadratic.mul_add(at, linear).mul_add(at, area.length());
    Some((area, at, signed))
}

#[must_use]
pub fn reversals(before: &Mesh, after: &Mesh) -> Vec<(usize, f64)> {
    before
        .indices
        .iter()
        .enumerate()
        .filter_map(|(id, face)| {
            let position = |mesh: &Mesh| face.map(|i| Vec3::from(mesh.positions[i as usize]).as_dvec3());
            let rest = position(before);
            let end = position(after);
            let (_, at, signed) = minimum(rest, std::array::from_fn(|i| end[i] - rest[i]))?;
            (signed <= 0.).then_some((id, at))
        })
        .collect()
}

/// Share of a triangle's own size below which its area stops answering to a corner.
const YIELD: f64 = 0.05;

// Each step is the least-norm correction of the linearized constraint.
// Conflicting constraints may remain.
fn area_pass(mesh: &Mesh, shifts: &mut [[f32; 3]], ratio: f32, free: impl Fn(usize) -> bool) -> bool {
    let mut changed = false;
    for face in mesh.indices.iter() {
        let ids = face.map(|v| v as usize);
        if !ids.iter().any(|&i| free(i)) || ids.iter().all(|&i| Vec3::from(shifts[i]) == Vec3::ZERO) {
            continue;
        }
        let rest = ids.map(|v| Vec3::from(mesh.positions[v]).as_dvec3());
        let delta = ids.map(|v| Vec3::from(shifts[v]).as_dvec3());
        let Some((area, at, signed)) = minimum(rest, delta) else {
            continue;
        };
        let deficit = f64::from(ratio).mul_add(area.length(), -signed);
        if deficit > 0. && at > 0. {
            let [x, y, z]: [_; 3] = std::array::from_fn(|i| rest[i] + delta[i] * at);
            let mut gradient = [y - z, z - x, x - y].map(|edge| edge.cross(area.normalize()) * at);
            for (id, g) in ids.into_iter().zip(&mut gradient) {
                if !free(id) {
                    *g = DVec3::ZERO;
                }
            }
            let moved: f64 = gradient.iter().map(|g| g.length_squared()).sum();
            if moved > 0. {
                // Where the pinned corners fall together the area no longer answers to the free one, and the least step
                // would be without bounds.
                let own = [rest[1] - rest[0], rest[2] - rest[1], rest[0] - rest[2]];
                let size: f64 = own.iter().map(|edge| edge.length_squared()).sum();
                let den = (YIELD * at).powi(2).mul_add(size, moved);
                for (id, g) in ids.into_iter().zip(gradient) {
                    shifts[id] = (Vec3::from(shifts[id]) + (g * (deficit / den)).as_vec3()).to_array();
                }
                changed = true;
            }
        }
    }
    changed
}

#[derive(Deserialize)]
pub struct Relaxation {
    pub smooth: usize,
    pub min_area_ratio: f32,
    pub iterations: usize,
}

pub struct Graph(pub(crate) Vec<Vec<usize>>);

impl Graph {
    #[must_use]
    pub fn new(mesh: &Mesh) -> Self {
        Self::from_faces(mesh.positions.len(), &mesh.indices)
    }

    pub(crate) fn from_faces(count: usize, faces: &[[u32; 3]]) -> Self {
        let mut edges = vec![Vec::new(); count];
        for face in faces {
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

    fn average(&self, shifts: &[[f32; 3]], next: &mut [[f32; 3]], free: impl Fn(usize) -> bool) {
        for (i, neighbors) in self.0.iter().enumerate() {
            if free(i) && !neighbors.is_empty() {
                next[i] = mean(neighbors.iter().map(|&j| Vec3::from(shifts[j]))).to_array();
            }
        }
    }

    /// Smooth an existing field away from its pins, then project area constraints
    /// over the entire linear blend without moving the pins.
    pub fn relax(&self, mesh: &Mesh, shifts: &mut Vec<[f32; 3]>, pinned: &[bool], settings: &Relaxation) {
        let free = |i: usize| !pinned[i];
        let mut next = shifts.clone();
        for _ in 0..settings.smooth {
            self.average(shifts, &mut next, free);
            std::mem::swap(shifts, &mut next);
        }
        for _ in 0..settings.iterations {
            if !area_pass(mesh, shifts, settings.min_area_ratio, free) {
                break;
            }
        }
    }

    /// Jacobi relaxation of a harmonic extension, projecting the barycentric constraints after every pass.
    pub fn solve(&self, mesh: &Mesh, target: &Target, iterations: usize) -> Result<(Vec<[f32; 3]>, f32), FieldError> {
        let mut basis = vec![[0.; 3]; mesh.positions.len()];
        // Establish the posed surface before resolving contact.
        for (name, weight) in &target.basis {
            let (_, morph) = mesh
                .morphs
                .iter()
                .find(|(key, _)| key == name)
                .ok_or_else(|| FieldError(format!("unknown basis morph {name}")))?;
            for (d, &v) in basis.iter_mut().zip(morph.positions.iter()) {
                *d = (Vec3::from(*d) + Vec3::from(v) * *weight).to_array();
            }
        }
        let base: Vec<_> = basis
            .iter()
            .zip(mesh.positions.iter())
            .map(|(&b, &p)| (Vec3::from(p) + Vec3::from(b)).to_array())
            .collect();
        let pins = pins(mesh, &base, target)?;
        let mut shifts = vec![[0.; 3]; mesh.positions.len()];
        if !pins.is_empty() {
            project(mesh, &pins, &mut shifts);
            let mut next = shifts.clone();
            for _ in 0..iterations {
                self.average(&shifts, &mut next, |_| true);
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
        for (d, &v) in shifts.iter_mut().zip(&basis) {
            *d = (Vec3::from(*d) + Vec3::from(v)).to_array();
        }
        let goals: Vec<_> = pins
            .iter()
            .map(|p| Pin {
                anchor: p.anchor,
                shift: p.shift + point(mesh, &basis, p.anchor),
            })
            .collect();
        if let Some(ratio) = target.min_area_ratio {
            for _ in 0..iterations {
                if !area_pass(mesh, &mut shifts, ratio, |_| true) {
                    break;
                }
                project(mesh, &goals, &mut shifts);
            }
        }
        let residual = goals
            .iter()
            .map(|p| point(mesh, &shifts, p.anchor).distance(p.shift))
            .fold(0.0, f32::max);
        if !shifts.as_flattened().iter().all(|v| v.is_finite()) {
            return Err(FieldError(
                "non-finite curve solution, check anchors and offsets".into(),
            ));
        }
        Ok((shifts, residual))
    }
}
