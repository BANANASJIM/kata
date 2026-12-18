//! Where a sliding point lands on its support. Its foot is a surface point (a face and barycentric
//! weights) that walks along the support by geometry-central's `traceGeodesic` (through
//! `kata-geodesic`): the free tangent motion is traced as a straightest path, so the foot stays
//! on its sheet across folds and vertices whatever the triangulation, and reaches a fold only by
//! walking over it. Past a boundary it goes on in the plane of the last face. A support that is
//! not manifold cannot be traced; its sliding points hold where they are, with the reason.
use crate::anchors::Sample;
use glam::{DQuat, DVec3, Vec3};
use kata_lib::project::{Projector, triangle_weights};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Where a sliding point sat relative to its support when it started sliding: the face and
/// weights of its foot, the foot's position and the face normal then, its offset from the foot,
/// and the free position it had, from which later free motion is measured.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Reference {
    pub face: u32,
    pub bary: [f64; 3],
    pub foot: [f64; 3],
    pub normal: [f64; 3],
    pub offset: [f64; 3],
    pub base: [f64; 3],
}

impl Reference {
    /// The point where it sat, plus the free motion since.
    fn placed(&self, free: DVec3) -> DVec3 {
        DVec3::from(self.foot) + DVec3::from(self.offset) + free - DVec3::from(self.base)
    }
}

/// Where a sliding point lands: the target, the point as it would be without the support's
/// motion (to scale by the follow share), and how the foot got there.
pub struct Landing {
    pub target: DVec3,
    pub placed: DVec3,
    pub foot: DVec3,
    pub normal: DVec3,
    pub face: u32,
    pub fold: Option<(u32, u32)>,
    pub beyond: bool,
    pub rival: Option<(u32, f32)>,
}

struct Surface<'a> {
    mesh: &'a Mesh,
    traced: Result<kata_geodesic::Surface, String>,
    /// Faces whose winding was turned to orient the support consistently for geometry-central.
    flipped: Vec<bool>,
    projector: Option<Projector>,
}

impl<'a> Surface<'a> {
    // Seam copies of a point are one vertex, and faces are wound one way, as geometry-central needs.
    fn new(mesh: &'a Mesh) -> Self {
        let keys = mesh.point_keys();
        let mut welded = HashMap::new();
        let mut positions = Vec::new();
        let mut triangles: Vec<[u32; 3]> = mesh
            .indices
            .iter()
            .map(|face| {
                face.map(|row| {
                    *welded.entry(keys[row as usize]).or_insert_with(|| {
                        positions.push(Vec3::from(mesh.positions[row as usize]).as_dvec3().to_array());
                        u32::try_from(positions.len() - 1).expect("vertex count fits u32")
                    })
                })
            })
            .collect();
        let flipped = orient(&mut triangles);
        Self {
            traced: flipped
                .clone()
                .and_then(|_| kata_geodesic::Surface::new(&positions, &triangles)),
            flipped: flipped.unwrap_or_default(),
            projector: Projector::new(mesh, None).ok(),
            mesh,
        }
    }

    // Weights in a face's own corner order and in its oriented order swap the last two when it was turned.
    fn oriented(&self, face: u32, w: [f64; 3]) -> [f64; 3] {
        if self.flipped.get(face as usize).copied().unwrap_or(false) {
            [w[0], w[2], w[1]]
        } else {
            w
        }
    }

    // A face's normal wound as the reference face was, so it turns smoothly across the support.
    fn normal_like(&self, face: u32, reference: u32) -> DVec3 {
        let turned = |f: u32| self.flipped.get(f as usize).copied().unwrap_or(false);
        let normal = self.normal(face);
        if turned(face) == turned(reference) {
            normal
        } else {
            -normal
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

    fn size(&self, face: u32) -> f64 {
        let [a, b, c] = self.corners(face);
        a.distance(b).max(b.distance(c)).max(c.distance(a))
    }

    // A nearer face elsewhere on the support than the landing face, measured the same way.
    fn rival(&self, face: u32, free: DVec3) -> Option<(u32, f32)> {
        let distance = |f: u32| {
            let corners = self.corners(f).map(DVec3::as_vec3);
            let w = triangle_weights(corners, free.as_vec3());
            (corners[0] * w[0] + corners[1] * w[1] + corners[2] * w[2]).distance(free.as_vec3())
        };
        let own = distance(face);
        let other = self.projector.as_ref()?.closest(free.as_vec3().to_array()).anchor.face;
        let theirs = distance(other);
        (other != face && 1e-6_f32.mul_add(own.max(1e-3), theirs) < own).then_some((other, theirs))
    }

    // The face a point lies on, if it is on the surface.
    fn under(&self, point: DVec3, tiny: f64) -> Option<u32> {
        let face = self.projector.as_ref()?.closest(point.as_vec3().to_array()).anchor.face;
        let w = self.weights(face, point);
        let off = (point - self.point(face, w)).length();
        (w.iter().all(|&x| x >= -1e-9) && off <= tiny).then_some(face)
    }

    /// The foot walks from the reference by the free motion since, less the support's own motion.
    fn land(&self, r: &Reference, free: DVec3) -> Result<Landing, String> {
        let traced = self.traced.as_ref().map_err(Clone::clone)?;
        let start = self.point(r.face, r.bary);
        let start_normal = self.normal(r.face);
        let wanted = (free - DVec3::from(r.base)) - (start - DVec3::from(r.foot));
        let step = wanted - start_normal * wanted.dot(start_normal);
        let (mut face, mut foot, mut fold, mut beyond) = (r.face, start, None, false);
        // No free motion along the surface keeps the foot exactly where it is.
        let tiny = 1e-9 * self.size(r.face).max(1.);
        if step.length() > tiny {
            let to = self.weights(r.face, start + step);
            let shift = self.oriented(r.face, [0, 1, 2].map(|k| to[k] - r.bary[k]));
            let trace = traced
                .trace(r.face, self.oriented(r.face, r.bary), shift)
                .ok_or("geometry-central could not trace the path")?;
            face = trace.face;
            foot = DVec3::from(trace.point);
            fold = trace.fold;
            let rest = step.length() - trace.traced;
            if trace.hit_boundary && rest > tiny {
                let turn = DQuat::from_rotation_arc(start_normal, self.normal_like(face, r.face));
                foot += turn * step.normalize() * rest;
                // A path along the boundary itself can stop early and still end on the surface.
                match self.under(foot, tiny) {
                    Some(on) => face = on,
                    None => beyond = true,
                }
            }
        }
        let normal = self.normal_like(face, r.face);
        let turn = DQuat::from_rotation_arc(DVec3::from(r.normal), normal);
        Ok(Landing {
            target: foot + turn * DVec3::from(r.offset),
            placed: r.placed(free),
            foot,
            normal,
            face,
            fold,
            beyond,
            rival: self.rival(face, free),
        })
    }
}

/// Turns faces so that each shared edge runs opposite ways in its two faces, face by face from
/// the first of each connected piece; returns which faces turned. A piece that cannot be wound
/// one way, like a Moebius strip, is refused. Edges in more than two faces are left to
/// geometry-central to refuse.
fn orient(triangles: &mut [[u32; 3]]) -> Result<Vec<bool>, String> {
    let mut edges: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (f, t) in triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            edges.entry((a.min(b), a.max(b))).or_default().push(f);
        }
    }
    let runs = |t: &[u32; 3], a: u32, b: u32| (0..3).any(|k| t[k] == a && t[(k + 1) % 3] == b);
    let mut flipped = vec![false; triangles.len()];
    let mut seen = vec![false; triangles.len()];
    for first in 0..triangles.len() {
        if seen[first] {
            continue;
        }
        seen[first] = true;
        let mut stack = vec![first];
        while let Some(f) = stack.pop() {
            let t = triangles[f];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                let shared = &edges[&(a.min(b), a.max(b))];
                if shared.len() != 2 {
                    continue;
                }
                let g = if shared[0] == f { shared[1] } else { shared[0] };
                let agrees = !runs(&triangles[g], a, b);
                if seen[g] {
                    if !agrees {
                        return Err("it cannot be wound one way (it is not orientable)".into());
                    }
                    continue;
                }
                if !agrees {
                    triangles[g].swap(1, 2);
                    flipped[g] = true;
                }
                seen[g] = true;
                stack.push(g);
            }
        }
    }
    Ok(flipped)
}

/// Surfaces of the supports a follow reads, built once each.
#[derive(Default)]
pub struct Surfaces<'a>(HashMap<*const Mesh, Surface<'a>>);

impl<'a> Surfaces<'a> {
    /// Where a sliding point that the rest of its part places at `free` lands on its support.
    /// `start` is the point's position before its part followed anything.
    pub fn land(&mut self, support: &'a Mesh, sample: &Sample, start: Vec3, free: Vec3) -> Result<Landing, String> {
        let surface = self
            .0
            .entry(std::ptr::from_ref(support))
            .or_insert_with(|| Surface::new(support));
        surface.land(&reference(sample, start), free.as_dvec3())
    }
}

/// The reference the point was bound against, or its capture when none was recorded.
fn reference(sample: &Sample, start: Vec3) -> Reference {
    sample.landed.unwrap_or_else(|| {
        let captured = start + Vec3::from(sample.shift.unwrap_or_default());
        capture_reference(sample, sample.rest, captured.as_dvec3(), start.as_dvec3())
    })
}

fn capture_reference(sample: &Sample, triangle: [[f32; 3]; 3], point: DVec3, base: DVec3) -> Reference {
    let [a, b, c] = triangle.map(|p| Vec3::from(p).as_dvec3());
    let bary = sample.anchor.barycentric.map(f64::from);
    let foot = a * bary[0] + b * bary[1] + c * bary[2];
    Reference {
        face: sample.anchor.face,
        bary,
        foot: foot.to_array(),
        normal: (b - a).cross(c - a).normalize_or_zero().to_array(),
        offset: (point - foot).to_array(),
        base: base.to_array(),
    }
}

/// Records how a point sits on its support's captured triangle `now` when its connection starts
/// sliding: at `point`, with `base` its position before its part followed anything.
pub fn record(sample: &mut Sample, now: [[f32; 3]; 3], point: Vec3, base: Vec3) {
    sample.landed = Some(capture_reference(sample, now, point.as_dvec3(), base.as_dvec3()));
}

/// Where a rigid fit should put a sliding point it tries at `now`: the same along the surface,
/// at the normal distance from the landing face that the follow share asks for.
#[must_use]
pub fn rigid_goal(landing: &Landing, now: DVec3, start: DVec3, share: f64, gap: f64) -> DVec3 {
    let n = landing.normal;
    let held = (start - now).dot(n);
    let reached = gap - (now - landing.foot).dot(n);
    now + n * (1. - share).mul_add(held, share * reached)
}

/// The normal part of a point's offset from its foot.
#[must_use]
pub fn gap(sample: &Sample, start: Vec3) -> f64 {
    let r = reference(sample, start);
    DVec3::from(r.offset).dot(DVec3::from(r.normal))
}

/// Where a sliding point is with only its free motion, as when its support cannot be traced.
#[must_use]
pub fn placed(sample: &Sample, start: Vec3, free: Vec3) -> DVec3 {
    reference(sample, start).placed(free.as_dvec3())
}
