mod around;
mod carry;
pub mod geodesic;
mod joints;
mod mesh;
mod rings;
pub mod sculpt;
mod similarity;
pub mod stroke;

pub(crate) use carry::moved_to;
pub use carry::{
    Centres, Field, curve_edges, displace_mesh, displace_mesh_with_jacobian, morph_target, pose_mesh, referenced,
};
use glam::{Mat3, Vec3};
pub use joints::{SkeletonReport, follow_skeleton, move_joints, rebind, worlds as rest_worlds};
use kata_lib::project::Projector;
use kata_model::{Anchor, FORWARD, LEFT, Mesh, Skeleton, UP};
pub use mesh::{
    DEFAULT_GAP, MeshReport, MeshTerm, Transport, Unclosed, apply_mesh, carry_residual, carry_rest_with,
    displace_mesh_arrays, displace_mesh_field, displace_points_mesh, place_mesh,
};
pub use rings::ring_rotations;
pub use similarity::Similarity;

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct FieldError(pub String);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axes(pub [Vec3; 3]);

impl Axes {
    pub const WORLD: Self = Self([Vec3::from_array(LEFT), Vec3::from_array(UP), Vec3::from_array(FORWARD)]);

    #[must_use]
    pub fn along(lateral: Vec3, up: Vec3) -> Self {
        let lateral = lateral.normalize();
        let up = (up - lateral * up.dot(lateral)).normalize();
        let normal = lateral.cross(up);
        Self([lateral, up, normal])
    }

    #[must_use]
    pub fn local(&self, v: Vec3) -> Vec3 {
        let [a, b, c] = self.0;
        Vec3::new(v.dot(a), v.dot(b), v.dot(c))
    }

    #[must_use]
    pub fn world(&self, v: Vec3) -> Vec3 {
        let [a, b, c] = self.0;
        a * v.x + b * v.y + c * v.z
    }

    #[must_use]
    pub fn mirrored(&self) -> Self {
        Self(self.0.map(mirror))
    }
}

#[must_use]
pub(crate) fn mirror(v: Vec3) -> Vec3 {
    let left = Vec3::from(LEFT);
    v - left * (2.0 * v.dot(left))
}

fn smootherstep([low, high]: [f32; 2], x: f32) -> f32 {
    let t = ((x - low) / (high - low)).clamp(0.0, 1.0);
    t * t * t * t.mul_add(t.mul_add(6.0, -15.0), 10.0)
}

#[derive(Clone, Debug)]
struct Term {
    pub group: usize,
    pub axes: Axes,
    pub space: Axes,
    pub origin: Vec3,
    pub reach: Vec3,
    /// Dimensionless `[full, none]` multiples of `reach` (`0 <= full < none`).
    pub falloff: [f32; 2],
    pub pivot: Vec3,
    pub shift: Vec3,
    /// Per-axis multipliers about `pivot` in `space` (`Vec3::ONE` leaves size unchanged).
    pub scale: Vec3,
    pub turn: Mat3,
}

impl Term {
    pub fn validate(&self) -> Result<(), FieldError> {
        let [low, high] = self.falloff;
        if !self.reach.is_finite() || self.reach.min_element() <= 0.0 {
            return Err(FieldError("reach must be finite and positive on every axis".into()));
        }
        if !low.is_finite() || !high.is_finite() || low < 0.0 || low >= high {
            return Err(FieldError(
                "falloff needs finite, ordered endpoints 0 <= full < none".into(),
            ));
        }
        for axes in [self.axes, self.space] {
            let [a, b, c] = axes.0;
            let basis = Mat3::from_cols(a, b, c);
            if !basis.is_finite()
                || !(basis.transpose() * basis).abs_diff_eq(Mat3::IDENTITY, 1e-5)
                || basis.determinant() < 0.0
            {
                return Err(FieldError("axes must be orthonormal and right-handed".into()));
            }
        }
        if !self.origin.is_finite()
            || !self.pivot.is_finite()
            || !self.shift.is_finite()
            || !self.scale.is_finite()
            || !self.turn.is_finite()
        {
            return Err(FieldError("field parameters must be finite".into()));
        }
        Ok(())
    }

    fn radius(&self, p: Vec3) -> f32 {
        (self.axes.local(p - self.origin) / self.reach).length()
    }

    fn pull(&self, p: Vec3, detour: f32) -> (f32, Vec3) {
        let weight = (1.0 - smootherstep(self.falloff, self.radius(p) * detour)).clamp(0.0, 1.0);
        let local = self.space.local(p - self.pivot);
        let moved = self.turn * (local * self.scale) + self.shift;
        (weight, self.space.world(moved - local) * weight)
    }

    #[must_use]
    pub fn mirrored(&self) -> Self {
        Self {
            axes: self.axes.mirrored(),
            space: self.space.mirrored(),
            origin: mirror(self.origin),
            pivot: mirror(self.pivot),
            ..self.clone()
        }
    }
}

pub(crate) fn joint(skeleton: &Skeleton, name: &str) -> Result<usize, FieldError> {
    skeleton
        .index(name)
        .ok_or_else(|| FieldError(format!("no joint {name}; joints: {}", skeleton.names.join(", "))))
}

type Distances = Vec<Option<f32>>;
struct Local<'a> {
    terms: Vec<(&'a Term, Option<Distances>)>,
    surface: Option<(&'a Mesh, Projector)>,
    /// Which vertices belong to a face, where a term goes along the surface.
    used: Vec<bool>,
}

impl Local<'_> {
    fn displace(&self, vertex: Option<usize>, p: Vec3) -> Vec3 {
        let mut anchor = None;
        let detour = |distances: &Distances, anchor: &mut Option<Anchor>| -> Option<f32> {
            let (mesh, projector) = self.surface.as_ref()?;
            // No way leads to a vertex of no face, nor to where its morphs take it.
            if let Some(v) = vertex
                && (p == Vec3::from(mesh.positions[v]) || !self.used[v])
            {
                return distances[v];
            }
            let a = anchor.get_or_insert_with(|| projector.closest(p.to_array()).anchor);
            let mut ratio = 0.0;
            for (corner, w) in mesh.indices[a.face as usize].into_iter().zip(a.barycentric) {
                ratio = distances[corner as usize]?.mul_add(w, ratio);
            }
            Some(ratio.max(1.0))
        };
        let mut result = Vec3::ZERO;
        for group in self.terms.chunk_by(|(a, _), (b, _)| a.group == b.group) {
            let mut total = 0.0;
            // Weight the envelope by w/(1-w). It is smooth at ties,
            // equals w for equal weights, and saturates on a full plateau.
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            let mut full = false;
            let mut sum = Vec3::ZERO;
            for (term, distances) in group {
                if term.radius(p) >= term.falloff[1] {
                    continue;
                }
                let Some(d) = distances.as_ref().map_or(Some(1.0), |r| detour(r, &mut anchor)) else {
                    continue;
                };
                let (w, shift) = term.pull(p, d);
                total += w;
                if w >= 1.0 {
                    full = true;
                } else {
                    let odds = w / (1.0 - w);
                    numerator = w.mul_add(odds, numerator);
                    denominator += odds;
                }
                sum += shift;
            }
            if total > 0.0 {
                let envelope = if full { 1.0 } else { numerator / denominator };
                result += sum * (envelope / total);
            }
        }
        result
    }
}

/// Median, 95th percentile and maximum.
#[must_use]
pub fn spread(mut values: Vec<f64>) -> Option<[f64; 3]> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let at = |q: f64| values[((values.len() - 1) as f64 * q).round() as usize];
    Some([at(0.5), at(0.95), values[values.len() - 1]])
}

#[must_use]
pub fn radial_kernel(r2: f64, compact: bool) -> f64 {
    if compact {
        let r = r2.sqrt();
        return (1. - r).max(0.).powi(4) * r.mul_add(4., 1.);
    }
    if r2 == 0. { 0. } else { 0.5 * r2 * r2.ln() }
}
