//! Where a sliding point lands on its support. Its foot is a surface point (a face and barycentric
//! weights) that moves along the surface by tracing a straightest path, as geometry-central's
//! `traceGeodesic` does after Polthier and Schmies: walk the tangent displacement across the
//! face, and at an edge turn what is left into the next face's plane. The foot stays on the same
//! sheet whatever the triangulation, crosses vertices and only reaches a fold by walking over it.
use crate::anchors::Sample;
use glam::{DQuat, DVec3, Vec3};
use kata_lib::project::{Projector, triangle_weights};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Where a sliding point sat on its support when it started sliding: the face and weights of its
/// foot, the face normal there, and its offset from the foot.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Reference {
    pub face: u32,
    pub bary: [f32; 3],
    pub normal: [f32; 3],
    pub offset: [f32; 3],
}

/// The landing on a support: the foot, the face and normal there, a fold the path walked over
/// (the two faces), and a nearer face elsewhere with its distance, if there is one.
pub struct Landing {
    pub foot: Vec3,
    pub normal: Vec3,
    pub face: u32,
    pub fold: Option<(u32, u32)>,
    /// The path ran off the support's boundary and went on in the plane of its last face.
    pub beyond: bool,
    pub rival: Option<(u32, f32)>,
}

struct Surface<'a> {
    mesh: &'a Mesh,
    edges: HashMap<(u64, u64), Vec<u32>>,
    fans: HashMap<u64, Vec<u32>>,
    keys: Vec<u64>,
    projector: Option<Projector>,
}

// Weights this close below zero still count as inside, so a path along an edge does not bounce.
const INSIDE: f64 = 1e-9;

// A fold is a crossing whose faces turn by more than this, in radians.
const FOLD: f64 = std::f64::consts::FRAC_PI_2;

impl<'a> Surface<'a> {
    fn new(mesh: &'a Mesh) -> Self {
        let keys = mesh.point_keys().to_vec();
        let mut edges = HashMap::<_, Vec<u32>>::new();
        let mut fans = HashMap::<_, Vec<u32>>::new();
        for (f, face) in mesh.indices.iter().enumerate() {
            let f = u32::try_from(f).expect("face count fits u32");
            let ids = face.map(|v| keys[v as usize]);
            for (a, b) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
                edges.entry((a.min(b), a.max(b))).or_default().push(f);
            }
            for id in ids {
                fans.entry(id).or_default().push(f);
            }
        }
        Self {
            projector: Projector::new(mesh, None).ok(),
            mesh,
            edges,
            fans,
            keys,
        }
    }

    fn corners(&self, face: u32) -> [DVec3; 3] {
        self.mesh.indices[face as usize].map(|v| Vec3::from(self.mesh.positions[v as usize]).as_dvec3())
    }

    fn normal(&self, face: u32) -> DVec3 {
        let [a, b, c] = self.corners(face);
        (b - a).cross(c - a).normalize_or_zero()
    }

    fn point(&self, face: u32, bary: [f64; 3]) -> DVec3 {
        let c = self.corners(face);
        c[0] * bary[0] + c[1] * bary[1] + c[2] * bary[2]
    }

    // The weights of a point in a face's plane.
    fn weights(&self, face: u32, point: DVec3) -> [f64; 3] {
        let [origin, first, second] = self.corners(face);
        let (edge, other, offset) = (first - origin, second - origin, point - origin);
        let (ee, eo, oo) = (edge.dot(edge), edge.dot(other), other.dot(other));
        let (pe, po) = (offset.dot(edge), offset.dot(other));
        let det = ee.mul_add(oo, -(eo * eo));
        let s = oo.mul_add(pe, -(eo * po)) / det;
        let t = ee.mul_add(po, -(eo * pe)) / det;
        [1. - s - t, s, t]
    }

    fn across(&self, face: u32, a: u64, b: u64) -> Option<u32> {
        self.edges[&(a.min(b), a.max(b))].iter().copied().find(|&g| g != face)
    }

    // A face around the corner whose interior the direction points into, in stable order.
    fn around(&self, from: u32, corner: u64, at: DVec3, direction: DVec3) -> Option<u32> {
        let mut fan = self.fans[&corner].clone();
        fan.sort_unstable();
        fan.into_iter().filter(|&g| g != from).find(|&g| {
            let n = self.normal(g);
            let d = direction - n * direction.dot(n);
            let probe = self.weights(g, at + d.normalize_or_zero() * 1e-6 * self.size(g));
            probe.iter().all(|&w| w > 0.)
        })
    }

    fn size(&self, face: u32) -> f64 {
        let [a, b, c] = self.corners(face);
        a.distance(b).max(b.distance(c)).max(c.distance(a))
    }

    /// Walks `step` along the surface from the foot at `bary` on `face`.
    /// Past a boundary the path goes on in the last face's plane, so an in-plane move of the
    /// support never drags a sliding point along.
    fn trace(&self, mut face: u32, bary: [f32; 3], step: DVec3) -> (u32, DVec3, Option<(u32, u32)>, bool) {
        let mut at = self.point(face, bary.map(f64::from));
        let mut rest = step - self.normal(face) * step.dot(self.normal(face));
        let mut fold = None;
        for _ in 0..4 * self.mesh.indices.len().max(1) {
            if rest.length() <= 1e-12 {
                break;
            }
            let start = self.weights(face, at);
            let end = self.weights(face, at + rest);
            if end.iter().all(|&w| w >= -INSIDE) {
                at += rest;
                break;
            }
            // Leave through the side whose weight reaches zero first.
            let (side, t) = (0..3)
                .filter(|&k| end[k] < -INSIDE)
                .map(|k| (k, (start[k] / (start[k] - end[k])).clamp(0., 1.)))
                .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
                .expect("a side to leave by");
            at += rest * t;
            rest *= 1. - t;
            let ids = self.mesh.indices[face as usize].map(|v| self.keys[v as usize]);
            let exit = self.weights(face, at);
            let corner = (0..3).find(|&k| k != side && exit[k] <= INSIDE && exit[side] <= INSIDE);
            let next = corner.map_or_else(
                || self.across(face, ids[(side + 1) % 3], ids[(side + 2) % 3]),
                |k| self.around(face, ids[3 - k - side], at, rest),
            );
            let Some(next) = next else {
                return (face, at + rest, fold, true);
            };
            let turn = DQuat::from_rotation_arc(self.normal(face), self.normal(next));
            if self.normal(face).dot(self.normal(next)) < FOLD.cos() {
                fold = Some((face, next));
            }
            rest = turn * rest;
            face = next;
        }
        (face, at, fold, false)
    }

    fn land(&self, face: u32, bary: [f32; 3], step: DVec3, free: Vec3) -> Landing {
        let (face, foot, fold, beyond) = self.trace(face, bary, step);
        let own = {
            let corners = self.corners(face).map(DVec3::as_vec3);
            let w = triangle_weights(corners, free);
            (corners[0] * w[0] + corners[1] * w[1] + corners[2] * w[2]).distance(free)
        };
        let rival = self.projector.as_ref().and_then(|p| {
            let hit = p.closest(free.to_array());
            let other = hit.anchor.face;
            let corners = self.corners(other).map(DVec3::as_vec3);
            let w = triangle_weights(corners, free);
            let distance = (corners[0] * w[0] + corners[1] * w[1] + corners[2] * w[2]).distance(free);
            (other != face && 1e-6_f32.mul_add(own.max(1e-3), distance) < own).then_some((other, distance))
        });
        Landing {
            foot: foot.as_vec3(),
            normal: self.normal(face).as_vec3(),
            face,
            fold,
            beyond,
            rival,
        }
    }
}

/// Surfaces of the supports a follow reads, built once each.
#[derive(Default)]
pub struct Surfaces<'a>(HashMap<*const Mesh, Surface<'a>>);

impl<'a> Surfaces<'a> {
    /// Where a sliding point that the rest of its part places at `free` should sit: its foot
    /// walks along the surface by the tangent part of how far `free` lies from where the point
    /// sat, and the point keeps its offset, turned with the surface normal.
    pub fn target(&mut self, support: &'a Mesh, sample: &Sample, captured: Vec3, free: Vec3) -> (Vec3, Landing) {
        let surface = self
            .0
            .entry(std::ptr::from_ref(support))
            .or_insert_with(|| Surface::new(support));
        let r = reference(sample, captured);
        let start = surface.point(r.face, r.bary.map(f64::from));
        let turn = DQuat::from_rotation_arc(Vec3::from(r.normal).as_dvec3(), surface.normal(r.face));
        let offset = turn * Vec3::from(r.offset).as_dvec3();
        let landing = surface.land(r.face, r.bary, free.as_dvec3() - offset - start, free);
        let turn = DQuat::from_rotation_arc(Vec3::from(r.normal).as_dvec3(), landing.normal.as_dvec3());
        (
            (landing.foot.as_dvec3() + turn * Vec3::from(r.offset).as_dvec3()).as_vec3(),
            landing,
        )
    }
}

/// The reference the point was bound against, or its capture when none was recorded.
fn reference(sample: &Sample, captured: Vec3) -> Reference {
    sample.landed.unwrap_or_else(|| {
        let [a, b, c] = sample.rest.map(Vec3::from);
        let w = sample.anchor.barycentric;
        let foot = a * w[0] + b * w[1] + c * w[2];
        Reference {
            face: sample.anchor.face,
            bary: w,
            normal: (b - a).cross(c - a).normalize_or_zero().to_array(),
            offset: (captured - foot).to_array(),
        }
    })
}

/// Records where a point sits on its support's captured triangle `now` when its connection starts
/// sliding: the foot of its capture there, the normal, and its offset `point` from that foot.
pub fn record(sample: &mut Sample, now: [[f32; 3]; 3], point: Vec3) {
    let [a, b, c] = now.map(Vec3::from);
    let w = sample.anchor.barycentric;
    let foot = a * w[0] + b * w[1] + c * w[2];
    sample.landed = Some(Reference {
        face: sample.anchor.face,
        bary: w,
        normal: (b - a).cross(c - a).normalize_or_zero().to_array(),
        offset: (point - foot).to_array(),
    });
}
