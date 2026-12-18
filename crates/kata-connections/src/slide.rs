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
/// the free position it had (where its part's other connections put it), from which later free
/// motion is measured, and its part's input then, from which earlier steps' motion is measured.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Reference {
    pub face: u32,
    pub bary: [f64; 3],
    pub foot: [f64; 3],
    pub normal: [f64; 3],
    pub offset: [f64; 3],
    pub base: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<[f64; 3]>,
    /// Where the part's other connections alone put it then under a rigid or translating
    /// follow, from which their later motion is measured for receipts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unslid: Option<[f64; 3]>,
    /// The follow (mode and primary) `unslid` was measured under, as a stable hash of its name;
    /// it compares only with that one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<u64>,
}

impl Reference {
    /// The point where it sat, plus the free motion since.
    fn placed(&self, free: DVec3) -> DVec3 {
        DVec3::from(self.foot) + DVec3::from(self.offset) + free - DVec3::from(self.base)
    }

    fn input(&self) -> DVec3 {
        DVec3::from(self.input.unwrap_or(self.base))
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
    /// Each face's welded corners, and the faces around each welded corner.
    welded: Vec<[u32; 3]>,
    around: Vec<Vec<u32>>,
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
        let mut around = vec![Vec::new(); positions.len()];
        for (f, t) in triangles.iter().enumerate() {
            for &v in t {
                around[v as usize].push(u32::try_from(f).expect("face count fits u32"));
            }
        }
        let welded = triangles.clone();
        let flipped = orient(&mut triangles);
        Self {
            welded,
            around,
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

    // The face a point lies on, searched only through faces joined corner to corner with `from`
    // and within `reach` of the point, so a point past an edge never lands on a separate sheet.
    fn under(&self, from: u32, point: DVec3, reach: f64, tiny: f64) -> Option<u32> {
        let near = |f: u32| {
            let corners = self.corners(f).map(DVec3::as_vec3);
            let w = triangle_weights(corners, point.as_vec3());
            f64::from((corners[0] * w[0] + corners[1] * w[1] + corners[2] * w[2]).distance(point.as_vec3()))
        };
        let mut seen = std::collections::HashSet::from([from]);
        let mut queue = std::collections::VecDeque::from([from]);
        while let Some(f) = queue.pop_front() {
            let w = self.weights(f, point);
            if w.iter().all(|&x| x >= -1e-9) && (point - self.point(f, w)).length() <= tiny {
                return Some(f);
            }
            for &v in &self.welded[f as usize] {
                for &g in &self.around[v as usize] {
                    if seen.insert(g) && near(g) <= reach {
                        queue.push_back(g);
                    }
                }
            }
        }
        None
    }

    /// One straightest walk of `step`, a vector in the plane of `face`, from the weights `bary`.
    /// Past a boundary it goes on in the direction the path arrived in, in the last face's plane,
    /// and comes back onto the support only through faces joined to that one.
    fn walk(&self, face: u32, bary: [f64; 3], step: DVec3, tiny: f64) -> Result<Walk, String> {
        let traced = self.traced.as_ref().map_err(Clone::clone)?;
        let from = self.point(face, bary);
        let to = self.weights(face, from + step);
        let shift = self.oriented(face, [0, 1, 2].map(|k| to[k] - bary[k]));
        let trace = traced
            .trace(face, self.oriented(face, bary), shift)
            .ok_or("geometry-central could not trace the path")?;
        let mut walk = Walk {
            face: trace.face,
            foot: DVec3::from(trace.point),
            fold: trace.fold,
            beyond: false,
        };
        let rest = step.length() - trace.traced;
        if trace.hit_boundary && rest > tiny {
            let direction = trace.exit.map_or_else(
                || DQuat::from_rotation_arc(self.normal(face), self.normal_like(walk.face, face)) * step.normalize(),
                DVec3::from,
            );
            walk.foot += direction * rest;
            // A path along the boundary itself can stop early and still end on the surface.
            match self.under(walk.face, walk.foot, rest + tiny, tiny) {
                Some(on) => walk.face = on,
                None => walk.beyond = true,
            }
        }
        Ok(walk)
    }

    /// The foot walks from the reference by the free motion since, less the support's own motion.
    fn land(&self, r: &Reference, free: DVec3) -> Result<Landing, String> {
        self.traced.as_ref().map_err(Clone::clone)?;
        let start = self.point(r.face, r.bary);
        let start_normal = self.normal(r.face);
        let wanted = (free - DVec3::from(r.base)) - (start - DVec3::from(r.foot));
        let step = wanted - start_normal * wanted.dot(start_normal);
        // No free motion along the surface keeps the foot exactly where it is.
        let tiny = 1e-9 * self.size(r.face).max(1.);
        let walk = if step.length() > tiny {
            self.walk(r.face, r.bary, step, tiny)?
        } else {
            Walk {
                face: r.face,
                foot: start,
                fold: None,
                beyond: false,
            }
        };
        Ok(self.landing(r, free, walk))
    }

    /// Where a point at `now` sits over the support, for a rigid fit and its checks. From its
    /// landing the foot walks on along the surface until the point is straight over it (less its
    /// offset), then takes the nearest surface point, staying in its face while that face has it
    /// and crossing only the edge or corner the nearest point lies on. Inside a face the face's
    /// normal is the gap's direction; on an inner edge or corner (a convex crest) the gap is
    /// measured straight from there. Nearest at the support's boundary, the foot stays in the
    /// last face's plane, beyond, unless the point is straight over the edge itself.
    fn settle(&self, r: &Reference, now: DVec3) -> Result<Landing, String> {
        let mut landing = self.land(r, now)?;
        let tiny = 1e-9 * self.size(r.face).max(1.);
        for _ in 0..SETTLE_ROUNDS {
            let step = Self::lateral(r, &landing, now);
            if step.length() <= tiny {
                break;
            }
            let walk = if landing.beyond {
                let foot = landing.foot + step;
                let w = self.weights(landing.face, foot);
                Walk {
                    face: landing.face,
                    foot,
                    fold: None,
                    beyond: !w.iter().all(|&x| x >= -1e-9),
                }
            } else {
                self.walk(landing.face, self.weights(landing.face, landing.foot), step, tiny)?
            };
            let fold = landing.fold.or(walk.fold);
            landing = self.landing(r, now, walk);
            landing.fold = fold;
            if landing.beyond {
                break;
            }
        }
        Ok(self.nearest(r, now, landing, tiny))
    }

    // How far the foot is from straight under the point (less its offset), along the surface.
    fn lateral(r: &Reference, landing: &Landing, now: DVec3) -> DVec3 {
        let off = DQuat::from_rotation_arc(DVec3::from(r.normal), landing.normal) * DVec3::from(r.offset);
        let wanted = now - off - landing.foot;
        wanted - landing.normal * wanted.dot(landing.normal)
    }

    // The nearest point of the surface to the point (less the along-surface part of its offset),
    // found from the landing face along the surface: across an edge or corner only where the
    // nearest point lies on it, so it never jumps to a sheet the path did not reach.
    fn nearest(&self, r: &Reference, now: DVec3, landing: Landing, tiny: f64) -> Landing {
        let off = DQuat::from_rotation_arc(DVec3::from(r.normal), landing.normal) * DVec3::from(r.offset);
        let q = now - (off - landing.normal * off.dot(landing.normal));
        let side = landing.normal;
        let closest = |f: u32| closest_on_triangle(q, self.corners(f));
        // Stay in the landing face while it has the nearest point; move only across the edge or
        // corner that nearest point lies on, to a face facing the same way that is nearer.
        let mut face = landing.face;
        let mut found = closest(face);
        let mut seen = std::collections::HashSet::from([face]);
        while found.1 != Feature::Face {
            let corners = self.welded[face as usize];
            let (around, also) = match found.1 {
                Feature::Edge(i, j) => (corners[i], Some(corners[j])),
                Feature::Corner(i) => (corners[i], None),
                Feature::Face => unreachable!("the loop stops inside a face"),
            };
            let next = self.around[around as usize]
                .iter()
                .copied()
                .filter(|&g| g != face && also.is_none_or(|b| self.welded[g as usize].contains(&b)))
                .filter(|&g| !seen.contains(&g) && self.normal_like(g, r.face).dot(side) > 0.)
                .map(|g| (g, closest(g)))
                .filter(|(_, c)| c.1 == Feature::Face || c.0.distance(q) < found.0.distance(q) - tiny)
                .min_by(|a, b| a.1.0.distance(q).total_cmp(&b.1.0.distance(q)));
            let Some((g, c)) = next else { break };
            seen.insert(g);
            (face, found) = (g, c);
        }
        let (foot, mut feature) = found;
        let corners = self.welded[face as usize];
        let n_face = self.normal_like(face, r.face);
        // Straight over an edge or corner of the face: on the surface, measured along its normal.
        if feature != Feature::Face && (q - n_face * (q - foot).dot(n_face) - foot).length() <= tiny {
            feature = Feature::Face;
        }
        let outer = match feature {
            Feature::Face => false,
            Feature::Edge(i, j) => self.shared(corners[i], corners[j]) < 2,
            Feature::Corner(i) => self.on_boundary(corners[i]),
        };
        if outer {
            if landing.beyond {
                return landing;
            }
            // Past the edge: in the plane of the nearest face, off the surface.
            let walk = Walk {
                face,
                foot: q - n_face * (q - self.corners(face)[0]).dot(n_face),
                fold: landing.fold,
                beyond: true,
            };
            return self.landing(r, now, walk);
        }
        let walk = Walk {
            face,
            foot,
            fold: landing.fold,
            beyond: false,
        };
        let mut settled = self.landing(r, now, walk);
        if feature != Feature::Face {
            let away = q - foot;
            if away.length() > tiny {
                let n = away.normalize() * away.dot(settled.normal).signum();
                let turn = DQuat::from_rotation_arc(DVec3::from(r.normal), n);
                settled.normal = n;
                settled.target = foot + turn * DVec3::from(r.offset);
            }
        }
        settled
    }

    // How many faces share the edge between two welded corners.
    fn shared(&self, a: u32, b: u32) -> usize {
        self.around[a as usize]
            .iter()
            .filter(|&&f| self.welded[f as usize].contains(&b))
            .count()
    }

    fn on_boundary(&self, v: u32) -> bool {
        self.around[v as usize]
            .iter()
            .any(|&f| self.welded[f as usize].iter().any(|&w| w != v && self.shared(v, w) < 2))
    }

    fn landing(&self, r: &Reference, free: DVec3, walk: Walk) -> Landing {
        let normal = self.normal_like(walk.face, r.face);
        let turn = DQuat::from_rotation_arc(DVec3::from(r.normal), normal);
        Landing {
            target: walk.foot + turn * DVec3::from(r.offset),
            placed: r.placed(free),
            foot: walk.foot,
            normal,
            face: walk.face,
            fold: walk.fold,
            beyond: walk.beyond,
            rival: self.rival(walk.face, free),
        }
    }
}

/// Where one walk ended.
#[derive(Clone, Copy)]
struct Walk {
    face: u32,
    foot: DVec3,
    fold: Option<(u32, u32)>,
    beyond: bool,
}

/// Which part of a triangle a nearest point lies on: inside, on the edge between two corners, or
/// at a corner.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Feature {
    Face,
    Edge(usize, usize),
    Corner(usize),
}

/// The nearest point of a triangle to `p` (Ericson, Real-Time Collision Detection 5.1.5).
fn closest_on_triangle(p: DVec3, [a, b, c]: [DVec3; 3]) -> (DVec3, Feature) {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0. && d2 <= 0. {
        return (a, Feature::Corner(0));
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0. && d4 <= d3 {
        return (b, Feature::Corner(1));
    }
    let vc = d1.mul_add(d4, -(d3 * d2));
    if vc <= 0. && d1 >= 0. && d3 <= 0. {
        return (a + ab * (d1 / (d1 - d3)), Feature::Edge(0, 1));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0. && d5 <= d6 {
        return (c, Feature::Corner(2));
    }
    let vb = d5.mul_add(d2, -(d1 * d6));
    if vb <= 0. && d2 >= 0. && d6 <= 0. {
        return (a + ac * (d2 / (d2 - d6)), Feature::Edge(0, 2));
    }
    let va = d3.mul_add(d6, -(d5 * d4));
    if va <= 0. && (d4 - d3) >= 0. && (d5 - d6) >= 0. {
        return (b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))), Feature::Edge(1, 2));
    }
    let denom = 1. / (va + vb + vc);
    (a + ab * (vb * denom) + ac * (vc * denom), Feature::Face)
}

/// Rounds a settling foot may take to come under its point.
const SETTLE_ROUNDS: usize = 32;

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

    /// Where a sliding point placed at `now` sits over its support, for a rigid fit and its checks.
    pub fn settle(&mut self, support: &'a Mesh, sample: &Sample, start: Vec3, now: DVec3) -> Result<Landing, String> {
        let surface = self
            .0
            .entry(std::ptr::from_ref(support))
            .or_insert_with(|| Surface::new(support));
        surface.settle(&reference(sample, start), now)
    }
}

/// The reference the point was bound against, or its capture when none was recorded.
fn reference(sample: &Sample, start: Vec3) -> Reference {
    sample.landed.unwrap_or_else(|| {
        let captured = start + Vec3::from(sample.shift.unwrap_or_default());
        capture_reference(
            sample,
            sample.rest,
            captured.as_dvec3(),
            (start.as_dvec3(), start.as_dvec3()),
        )
    })
}

fn capture_reference(
    sample: &Sample,
    triangle: [[f32; 3]; 3],
    point: DVec3,
    (base, input): (DVec3, DVec3),
) -> Reference {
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
        input: (input != base).then_some(input.to_array()),
        unslid: None,
        fit: None,
    }
}

/// Records how a point sits on its support's captured triangle `now` when its connection starts
/// sliding: at `point`, with `free` where its part's other connections put it and `input` where
/// its part's earlier steps put it.
pub fn record(sample: &mut Sample, now: [[f32; 3]; 3], point: Vec3, (free, input): (Vec3, Vec3)) {
    sample.landed = Some(capture_reference(
        sample,
        now,
        point.as_dvec3(),
        (free.as_dvec3(), input.as_dvec3()),
    ));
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

/// Where a sliding point starts a rigid fit: its free position at the reference, moved by what
/// its part's earlier steps have done since. The rigid fit decides what other connections do.
#[must_use]
pub fn reference_free(sample: &Sample, start: Vec3) -> Vec3 {
    let r = reference(sample, start);
    (DVec3::from(r.base) + start.as_dvec3() - r.input()).as_vec3()
}

/// Where a sliding point sits with none of its support's motion: its reference place moved by
/// what its part's earlier steps have done since.
#[must_use]
pub fn rest_place(sample: &Sample, start: Vec3) -> DVec3 {
    let r = reference(sample, start);
    DVec3::from(r.foot) + DVec3::from(r.offset) + start.as_dvec3() - r.input()
}

/// A sliding point's free motion since its reference, split into what earlier steps of its part
/// moved its start and what the part's other connections add, each since the reference.
#[must_use]
pub fn free_motion(sample: &Sample, start: Vec3, free: Vec3) -> (DVec3, DVec3) {
    let r = reference(sample, start);
    let earlier = start.as_dvec3() - r.input();
    let others = (free.as_dvec3() - start.as_dvec3()) - (DVec3::from(r.base) - r.input());
    (earlier, others)
}

/// The motion a rigid fit's other connections alone have given a sliding point since they were
/// recorded (`unslid`) under the same follow `fit`; `now` is where they put it now. Earlier
/// steps' motion since the reference is left out. None when there is no such record.
#[must_use]
pub fn unslid_motion(sample: &Sample, start: Vec3, now: DVec3, fit: &str) -> Option<DVec3> {
    let r = reference(sample, start);
    if r.fit != Some(fit_key(fit)) {
        return None;
    }
    Some(now - DVec3::from(r.unslid?) - (start.as_dvec3() - r.input()))
}

// FNV-1a: the same follow name gives the same key in every build and on every machine.
fn fit_key(fit: &str) -> u64 {
    fit.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Records where a rigid fit's other connections alone put a sliding point, under `fit`.
pub fn record_unslid(sample: &mut Sample, place: DVec3, fit: &str) {
    if let Some(r) = &mut sample.landed {
        r.unslid = Some(place.to_array());
        r.fit = Some(fit_key(fit));
    }
}

/// Where a sliding point is with only its free motion, as when its support cannot be traced.
#[must_use]
pub fn placed(sample: &Sample, start: Vec3, free: Vec3) -> DVec3 {
    reference(sample, start).placed(free.as_dvec3())
}
