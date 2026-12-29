//! Fit raised closures to the turning artwork without moving the resting support.
use glam::DVec3;
use kata_lib::intersect::{Surface, intersecting_faces_detailed, self_intersecting_faces, surface};
use kata_model::{Mesh, Morph};
use std::{collections::BTreeSet, sync::Arc};

use super::{
    FitReport, clearance_mm,
    frame::{Eye, skin_hit, standing_out},
    gaze,
    lids::{BLINK, sided},
    motion::{BLINK_ARC, falloff},
    opening::Opening,
    patch::disk_points,
};

fn shift(m: &Morph, i: usize) -> DVec3 {
    DVec3::from(m.positions[i].map(f64::from))
}

#[derive(Default)]
struct Crossing {
    depth: f64,
    pitch: f64,
    yaw: f64,
    weight: f64,
}

impl Crossing {
    fn record(&mut self, depth: f64, pitch: f64, yaw: f64, weight: f64) {
        if depth > self.depth {
            *self = Self {
                depth,
                pitch,
                yaw,
                weight,
            };
        }
    }

    fn warn(&self, report: &mut FitReport, side: &str, pose: &str, depth: &str) {
        if self.depth > 0. {
            let mm = clearance_mm(self.depth * f64::from(kata_model::MM_PER_M));
            report.warnings.push(format!(
                "eye.{side} optics protrude {mm} mm through the skin at {pose} ({:.0}%, yaw {}, pitch {}). Check the opening, pivot and {depth}.",
                self.weight * 100., self.yaw, self.pitch
            ));
        }
    }
}

impl Eye<'_> {
    /// World points that stay with the head and those that turn with the eye.
    fn probes(&self) -> (Vec<DVec3>, Vec<DVec3>) {
        let world = |p: DVec3| self.center + self.scale * p;
        if self.support.ahead().is_some() {
            let (turning, fixed): (Vec<_>, Vec<_>) = self.own.iter().partition(|(_, turns)| *turns);
            return (
                fixed.into_iter().map(|(p, _)| world(p)).collect(),
                turning.into_iter().map(|(p, _)| world(p)).collect(),
            );
        }
        let [samples, rings] = self.t.probe.iris;
        let disk = disk_points(samples, rings)
            .flat_map(|p| [world(self.iris(p)), world(self.cornea(p))])
            .collect();
        let white = self.sclera().xyz;
        let stride = self.t.mesh.socket_rows.div_ceil(self.t.motion.clearance_steps);
        let fixed = white[1..]
            .rchunks_exact(self.t.mesh.iris[0])
            .step_by(stride)
            .flatten()
            .chain(&white[..1])
            .map(|&p| world(p))
            .collect();
        (fixed, disk)
    }

    pub(super) fn gaze_transform(&self, yaw: f64, pitch: f64) -> impl Fn(DVec3) -> DVec3 {
        let pivot = self.world_pivot();
        let pole = self.pole();
        let turn = gaze::turn((pole - pivot).normalize(), yaw, pitch);
        let tilt = gaze::counter_tilt(pole, yaw);
        move |p| match self.d.gaze_mode {
            super::data::GazeMode::Bone => pivot + turn * (tilt(p, self.vertex_yaw_gain(p)) - pivot),
            super::data::GazeMode::Morph => self.slide(p, yaw, pitch),
        }
    }

    fn gazes(&self) -> [(f64, Vec<(DVec3, f64)>); gaze::TRAVEL.len()] {
        let (fixed, turning) = self.probes();
        let angles = gaze::TRAVEL.map(|f| f * self.d.turn_deg);
        angles.map(|pitch| {
            let mut points: Vec<_> = fixed.iter().map(|&p| (p, 0.)).collect();
            for yaw in angles {
                let transform = self.gaze_transform(yaw, pitch);
                points.extend(turning.iter().map(|&p| (transform(p), yaw)));
            }
            (pitch, points)
        })
    }

    fn depth_hint(&self) -> &'static str {
        if self.support.ahead().is_some() {
            "the depth of the support parts"
        } else {
            "iris depth"
        }
    }

    /// Warn where the eye shows through the lids on the way into a blink and into the states in `fixed`, the gaze
    /// following as in `eye_gaze`.
    pub fn check_closure(&self, mesh: &Mesh, influence: &[f64], fixed: &[&str], report: &mut FitReport) {
        let faces: Vec<_> = mesh
            .indices
            .iter()
            .map(|tri| tri.map(|v| v as usize))
            .filter(|tri| tri.iter().any(|&i| influence[i] > 0.))
            .collect();
        let rest = |i: usize| DVec3::from(mesh.positions[i].map(f64::from));
        let motion = |key: &str| mesh.morphs.iter().find(|(n, _)| n == key).map(|(_, m)| m);
        let steps = self.t.motion.clearance_steps;
        let look_up = format!("eye.look_up.{}", self.o.side);
        let look_down = format!("eye.look_down.{}", self.o.side);
        let arc = format!("eye.blink_arc.{}", self.o.side);
        let gazes = self.gazes();
        for &pose in std::iter::once(&BLINK).chain(fixed) {
            let mut shut = Crossing::default();
            let state = sided(pose, self.o.side);
            for (pitch, points) in &gazes {
                let pitch = *pitch;
                let follow: &[&str] = if pitch > 0. {
                    &[look_up.as_str()]
                } else if pitch < 0. {
                    &[look_down.as_str()]
                } else {
                    &[]
                };
                for step in 1..=steps {
                    let weight = step as f64 / steps as f64;
                    // Only a blink has a way of its own, and only it takes the lids off the gaze.
                    let (bend, along) = if pose == BLINK {
                        (4. * weight * (1. - weight), falloff(weight))
                    } else {
                        (0., 1.)
                    };
                    let mix = [(state.as_str(), weight), (arc.as_str(), bend)]
                        .into_iter()
                        .chain(follow.iter().map(|&name| (name, along * pitch.abs() / self.d.turn_deg)));
                    let shapes: Vec<_> = mix.filter_map(|(name, w)| Some((motion(name)?, w))).collect();
                    let point = |i: usize| shapes.iter().fold(rest(i), |p, (m, w)| p + *w * shift(m, i));
                    let skin: Vec<_> = faces.iter().map(|tri| tri.map(point)).collect();
                    for &(q, yaw) in points {
                        if let Some(depth) = standing_out(&skin, q) {
                            shut.record(depth, pitch, yaw, weight);
                        }
                    }
                }
            }
            shut.warn(report, self.o.side, pose, self.depth_hint());
        }
    }

    pub fn clear_raised_lids(&self, mesh: &mut Mesh, influence: &[f64], raised: &[&str], report: &mut FitReport) {
        let faces: Vec<_> = mesh
            .indices
            .iter()
            .map(|tri| tri.map(|v| v as usize))
            .filter(|tri| tri.iter().any(|&i| influence[i] > 0.))
            .collect();
        let rest = |i: usize| DVec3::from(mesh.positions[i].map(f64::from));
        let motion = |key: &str| &mesh.morphs.iter().find(|(n, _)| n == key).expect("installed motion").1;
        let mut open = Crossing::default();
        let look_up = format!("eye.look_up.{}", self.o.side);
        let look_down = format!("eye.look_down.{}", self.o.side);
        let gazes = self.gazes().map(|(pitch, points)| {
            let follow: &[&str] = if pitch > 0. {
                &[look_up.as_str()]
            } else if pitch < 0. {
                &[look_down.as_str()]
            } else {
                &[]
            };
            let offsets: Vec<_> = follow.iter().map(|name| motion(name)).collect();
            let share = pitch.abs() / self.d.turn_deg;
            let base = |i: usize| offsets.iter().fold(rest(i), |p, m| p + share * shift(m, i));
            let skin: Vec<_> = faces.iter().map(|tri| tri.map(base)).collect();
            let samples: Vec<_> = points
                .into_iter()
                .map(|(q, yaw)| {
                    let mut limit = q.z + self.o.width * self.d.lid_depth;
                    if let Some((z, _, _)) = skin_hit(&skin, q.truncate()) {
                        open.record(q.z - z, pitch, yaw, 0.);
                        limit = limit.min(z);
                    }
                    (q, yaw, limit)
                })
                .collect();
            (pitch, skin, samples)
        });
        let depth = self.depth_hint();
        open.warn(report, self.o.side, "open", depth);
        for &pose in raised {
            let name = format!("{pose}.{}", self.o.side);
            let (_, target) = mesh.morphs.iter_mut().find(|(n, _)| *n == name).expect("raised lid");
            let mut lift = vec![0.0_f64; influence.len()];
            let mut contacts = Vec::new();
            for (pitch, base, samples) in &gazes {
                let steps = self.t.motion.clearance_steps;
                for step in 1..=steps {
                    let weight = step as f64 / steps as f64;
                    let skin: Vec<_> = faces
                        .iter()
                        .zip(base)
                        .map(|(tri, start)| std::array::from_fn(|j| start[j] + weight * shift(target, tri[j])))
                        .collect();
                    for &(q, yaw, limit) in samples {
                        if let Some((z, face, bary)) = skin_hit(&skin, q.truncate())
                            && z < limit
                        {
                            // A point newly covered by the lid may start in the opening.
                            // Bound its correction by the local depth range over the sweep.
                            let start = bary.dot(DVec3::from(base[face].map(|p| p.z)));
                            let end = start + (z - start) / weight;
                            let amount = ((limit - z) / weight).min(limit - start.min(end));
                            for i in faces[face] {
                                if influence[i] > 0. {
                                    lift[i] = lift[i].max(amount);
                                }
                            }
                            if q.z > z {
                                contacts.push((face, bary, q.z - z, *pitch, yaw, weight));
                            }
                        }
                    }
                }
            }
            self.spread_lift(target, &mut lift, influence, rest);
            let peak = lift.iter().copied().fold(0., f64::max);
            if peak > 0. {
                report.readings.effect(
                    &format!("{name} lid clearance adjustment"),
                    0,
                    peak * f64::from(kata_model::MM_PER_M),
                    "mm",
                );
            }
            let mut residual = Crossing::default();
            for (face, bary, depth, pitch, yaw, weight) in contacts {
                let change = bary.dot(DVec3::from(faces[face].map(|i| lift[i])));
                residual.record(depth - weight * change, pitch, yaw, weight);
            }
            residual.warn(report, self.o.side, pose, depth);
        }
    }

    fn spread_lift(&self, target: &mut Morph, lift: &mut [f64], influence: &[f64], rest: impl Fn(usize) -> DVec3) {
        // A single smooth field in the closed pose gives both margins the same lift.
        let end = |i| rest(i) + shift(target, i);
        let sources: Vec<_> = lift
            .iter()
            .enumerate()
            .filter(|(_, d)| **d > 0.)
            .map(|(i, &d)| (end(i), d))
            .collect();
        for (i, delta) in Arc::make_mut(&mut target.positions).iter_mut().enumerate() {
            if influence[i] > 0. {
                let p = rest(i) + DVec3::from(delta.map(f64::from));
                let local = sources
                    .iter()
                    .map(|(q, d)| d * falloff(p.distance(*q) / (self.o.width * self.t.motion.spread)))
                    .fold(0., f64::max);
                lift[i] = lift[i].max(influence[i] * local);
                delta[2] += lift[i] as f32;
            }
        }
    }
}

fn directed_gap(points: &[DVec3], line: &[DVec3]) -> f64 {
    points
        .iter()
        .map(|&p| {
            line.windows(2)
                .map(|edge| {
                    let step = edge[1] - edge[0];
                    let len2 = step.length_squared();
                    let t = if len2 > 0. {
                        ((p - edge[0]).dot(step) / len2).clamp(0., 1.)
                    } else {
                        0.
                    };
                    p.distance(edge[0] + step * t)
                })
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0., f64::max)
}

#[derive(Default)]
struct BlinkAudit {
    gap: f64,
    counts: Vec<usize>,
    folds: BTreeSet<usize>,
}

pub(super) struct BlinkReport {
    max_bidirectional_gap_m: f64,
    closure_self_crossings: usize,
    blink_arc_self_crossings: Vec<usize>,
    blink_fold_vertices: Option<usize>,
}

impl BlinkReport {
    pub(super) fn annotate(&self, report: &mut serde_json::Value) {
        if let Some(folds) = self.blink_fold_vertices {
            report["blink_fold_vertices"] = folds.into();
        }
        report["max_bidirectional_gap_m"] = self.max_bidirectional_gap_m.into();
        report["closure_self_crossings"] = self.closure_self_crossings.into();
        report["blink_arc_self_crossings"] = serde_json::json!(self.blink_arc_self_crossings);
    }
}

fn local_rest_crossings(mesh: &Mesh, local_indices: &[[u32; 3]]) -> BTreeSet<[u32; 2]> {
    if local_indices.is_empty() {
        return BTreeSet::new();
    }
    let skin = surface(&mesh.positions, local_indices).expect("face with eye openings");
    self_intersecting_faces(&skin, 0.).crossing.into_iter().collect()
}

fn local_adjacency(vertex_count: usize, local_indices: &[[u32; 3]]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); vertex_count];
    for tri in local_indices {
        for &a in tri {
            let u = a as usize;
            for &b in tri {
                let v = b as usize;
                if u != v && !adj[u].contains(&v) {
                    adj[u].push(v);
                }
            }
        }
    }
    adj
}

fn smooth_region(adj: &[Vec<usize>], shifts: &mut [[f32; 3]], region: &[usize], passes: usize) {
    if region.is_empty() || passes == 0 {
        return;
    }
    let mut next = vec![[0.; 3]; region.len()];
    for _ in 0..passes {
        for (slot, &i) in next.iter_mut().zip(region) {
            let nbrs = &adj[i];
            if nbrs.is_empty() {
                *slot = shifts[i];
                continue;
            }
            let mut sum = glam::Vec3::ZERO;
            for &j in nbrs {
                sum += glam::Vec3::from(shifts[j]);
            }
            *slot = (sum / nbrs.len() as f32).to_array();
        }
        for (&i, &val) in region.iter().zip(&next) {
            shifts[i] = val;
        }
    }
}

fn damp_morph_around(mesh: &Mesh, target: &mut Morph, folds: &BTreeSet<usize>, rim: &BTreeSet<usize>, radius: f64) {
    let point = |i: usize| DVec3::from(mesh.positions[i].map(f64::from));
    for (i, delta) in Arc::make_mut(&mut target.positions).iter_mut().enumerate() {
        if *delta == [0.; 3] || rim.contains(&i) {
            continue;
        }
        let distance = folds
            .iter()
            .map(|&v| point(i).distance(point(v)))
            .fold(f64::INFINITY, f64::min);
        let scale = 1. - falloff(distance / radius);
        *delta = delta.map(|d| d * scale as f32);
    }
}

fn fold_region(
    mesh: &Mesh,
    shifts: &[[f32; 3]],
    folds: &BTreeSet<usize>,
    rim: &BTreeSet<usize>,
    radius: f64,
) -> Vec<usize> {
    let point = |i: usize| DVec3::from(mesh.positions[i].map(f64::from));
    shifts
        .iter()
        .enumerate()
        .filter(|&(i, delta)| {
            *delta != [0.; 3] && !rim.contains(&i) && folds.iter().any(|&v| point(i).distance(point(v)) <= radius)
        })
        .map(|(i, _)| i)
        .collect()
}

fn audit_blink(
    mesh: &Mesh,
    pair: &[Opening],
    local_indices: &[[u32; 3]],
    rest_hits: &BTreeSet<[u32; 2]>,
    steps: usize,
) -> BlinkAudit {
    let mut audit = BlinkAudit::default();
    let mut blink = vec![glam::Vec3::ZERO; mesh.positions.len()];
    let mut arc = blink.clone();
    let mut measured = Vec::new();
    for eye in pair {
        let motion = |key| mesh.morphs.iter().find(|(n, _)| *n == sided(key, eye.side));
        let Some((_, close)) = motion(BLINK) else { continue };
        measured.push(eye);
        let bend = motion(BLINK_ARC);
        for (i, delta) in close.positions.iter().enumerate() {
            blink[i] += glam::Vec3::from(*delta);
            if let Some((_, m)) = bend {
                arc[i] += glam::Vec3::from(m.positions[i]);
            }
        }
    }
    if measured.is_empty() {
        return audit;
    }
    // At full weight the arc vanishes and the endpoint is the direct linear morph.
    for step in 1..=steps {
        let w = step as f32 / steps as f32;
        let points: Vec<_> = mesh
            .positions
            .iter()
            .enumerate()
            .map(|(i, &p)| (glam::Vec3::from(p) + w * blink[i] + (4. * w * (1. - w)) * arc[i]).to_array())
            .collect();
        let hits: Vec<[u32; 2]> = if local_indices.is_empty() {
            Vec::new()
        } else {
            let skin = surface(&points, local_indices).expect("face with eye openings");
            self_intersecting_faces(&skin, 0.)
                .crossing
                .into_iter()
                .filter(|pair| !rest_hits.contains(pair))
                .collect()
        };
        audit.counts.push(hits.len());
        for face in hits.into_iter().flatten() {
            let ids = local_indices[face as usize].map(|i| i as usize);
            audit.folds.extend(
                ids.into_iter()
                    .filter(|&i| blink[i] != glam::Vec3::ZERO || arc[i] != glam::Vec3::ZERO),
            );
        }
        if step == steps {
            for eye in &measured {
                let [upper, lower] = [&eye.upper, &eye.lower].map(|ids| {
                    ids.iter()
                        .map(|&i| DVec3::from(points[i].map(f64::from)))
                        .collect::<Vec<_>>()
                });
                audit.gap = audit
                    .gap
                    .max(directed_gap(&upper, &lower))
                    .max(directed_gap(&lower, &upper));
            }
        }
    }
    audit
}

/// A tight fold outside a corner may catch on itself even when the rim
/// is sealed. Ease or locally fair the generated motion there, leaving every rim pinned.
pub(super) fn fit_blink(
    mesh: &mut Mesh,
    pair: &[Opening],
    made: &BTreeSet<String>,
    eye_vertices: &[bool],
    settings: &super::data::Motion,
) -> Option<BlinkReport> {
    let mut active = eye_vertices.to_vec();
    for eye in pair {
        for v in eye.ring() {
            active[v] = true;
        }
        for key in [BLINK, BLINK_ARC] {
            if let Some((_, m)) = mesh.morphs.iter().find(|(n, _)| *n == sided(key, eye.side)) {
                for (i, delta) in m.positions.iter().enumerate() {
                    if *delta != [0.; 3] {
                        active[i] = true;
                    }
                }
            }
        }
    }
    let local_indices: Vec<[u32; 3]> = mesh
        .indices
        .iter()
        .copied()
        .filter(|tri| tri.iter().any(|&v| active[v as usize]))
        .collect();
    let rest_hits = local_rest_crossings(mesh, &local_indices);
    let mut audit = audit_blink(mesh, pair, &local_indices, &rest_hits, settings.clearance_steps);
    if audit.counts.is_empty() {
        return None;
    }
    let rim: BTreeSet<_> = pair.iter().flat_map(Opening::ring).collect();
    audit.folds.retain(|i| !rim.contains(i));
    let mut blink_fold_vertices = None;
    if !audit.folds.is_empty() {
        let mut all_folds = audit.folds.clone();
        // Stage 1: iterative fold-radius damping on non-rim vertices (leaving rim sealed).
        for _ in 0..4 {
            let mut trial = mesh.clone();
            for eye in pair {
                let radius = eye.width * settings.fold_radius;
                for key in [BLINK, BLINK_ARC] {
                    let name = sided(key, eye.side);
                    if !made.contains(&name) {
                        continue;
                    }
                    if let Some((_, target)) = trial.morphs.iter_mut().find(|(n, _)| *n == name) {
                        damp_morph_around(mesh, target, &all_folds, &rim, radius);
                    }
                }
            }
            let mut fixed = audit_blink(&trial, pair, &local_indices, &rest_hits, settings.clearance_steps);
            if fixed.counts.iter().all(|&n| n == 0) {
                mesh.morphs = trial.morphs;
                blink_fold_vertices = Some(all_folds.len());
                audit = fixed;
                break;
            }
            fixed.folds.retain(|i| !rim.contains(i));
            let before = all_folds.len();
            all_folds.extend(fixed.folds);
            if all_folds.len() == before {
                break;
            }
        }
        // Stage 2: local harmonic smoothing around residual corner folds (e.g. dense rolled rims).
        if audit.counts.iter().any(|&n| n > 0) {
            let adj = local_adjacency(mesh.positions.len(), &local_indices);
            'smooth: for &passes in &[16, 48, 128] {
                for &damp_first in &[false, true] {
                    let mut trial = mesh.clone();
                    for eye in pair {
                        let radius = eye.width * settings.fold_radius;
                        for key in [BLINK, BLINK_ARC] {
                            let name = sided(key, eye.side);
                            if !made.contains(&name) {
                                continue;
                            }
                            if let Some((_, target)) = trial.morphs.iter_mut().find(|(n, _)| *n == name) {
                                if damp_first {
                                    damp_morph_around(mesh, target, &all_folds, &rim, radius);
                                }
                                let region = fold_region(mesh, &target.positions, &all_folds, &rim, radius);
                                smooth_region(&adj, Arc::make_mut(&mut target.positions), &region, passes);
                            }
                        }
                    }
                    let fixed = audit_blink(&trial, pair, &local_indices, &rest_hits, settings.clearance_steps);
                    if fixed.counts.iter().all(|&n| n == 0) {
                        mesh.morphs = trial.morphs;
                        blink_fold_vertices = Some(all_folds.len());
                        audit = fixed;
                        break 'smooth;
                    }
                }
            }
        }
    }
    Some(BlinkReport {
        max_bidirectional_gap_m: audit.gap,
        closure_self_crossings: audit.counts.iter().sum(),
        blink_arc_self_crossings: audit.counts,
        blink_fold_vertices,
    })
}

fn audit_single_morph(
    mesh: &Mesh,
    shifts: &[[f32; 3]],
    local_indices: &[[u32; 3]],
    rest_hits: &BTreeSet<[u32; 2]>,
) -> (usize, BTreeSet<usize>) {
    if local_indices.is_empty() {
        return (0, BTreeSet::new());
    }
    let mut total = 0;
    let mut verts = BTreeSet::new();
    for w in [0.5_f32, 1.0_f32] {
        let points: Vec<_> = mesh
            .positions
            .iter()
            .zip(shifts)
            .map(|(&p, &d)| (glam::Vec3::from(p) + w * glam::Vec3::from(d)).to_array())
            .collect();
        let skin = surface(&points, local_indices).expect("face with eye openings");
        for hit in self_intersecting_faces(&skin, 0.).crossing {
            if rest_hits.contains(&hit) {
                continue;
            }
            total += 1;
            for face in hit {
                for v in local_indices[face as usize] {
                    let i = v as usize;
                    if shifts[i] != [0.; 3] {
                        verts.insert(i);
                    }
                }
            }
        }
    }
    (total, verts)
}

/// Prevent self-crossings in generated non-blink lid expressions (e.g. smile, wink, sad)
/// while keeping rim vertices pinned wherever possible and leaving explicit 3D depth states intact.
pub(super) fn fit_lid_morphs(
    mesh: &mut Mesh,
    pair: &[Opening],
    made: &BTreeSet<String>,
    fixed_morphs: &BTreeSet<String>,
    eye_vertices: &[bool],
    settings: &super::data::Motion,
) {
    let mut active = eye_vertices.to_vec();
    for eye in pair {
        for v in eye.ring() {
            active[v] = true;
        }
    }
    let local_indices: Vec<[u32; 3]> = mesh
        .indices
        .iter()
        .copied()
        .filter(|tri| tri.iter().any(|&v| active[v as usize]))
        .collect();
    if local_indices.is_empty() {
        return;
    }
    let rest_hits = local_rest_crossings(mesh, &local_indices);
    let rim: BTreeSet<_> = pair.iter().flat_map(Opening::ring).collect();
    let mut adj: Option<Vec<Vec<usize>>> = None;
    for name in made {
        let (base, side) = super::lids::parted(name);
        if base == BLINK || base == BLINK_ARC {
            continue;
        }
        let Some(pos_idx) = mesh.morphs.iter().position(|(n, _)| n == name) else {
            continue;
        };
        let (hits, mut folds) = audit_single_morph(mesh, &mesh.morphs[pos_idx].1.positions, &local_indices, &rest_hits);
        if hits == 0 {
            continue;
        }
        let width = side
            .and_then(|s| pair.iter().find(|o| o.side == s))
            .map_or(pair[0].width, |o| o.width);
        let radius = width * settings.fold_radius;
        let orig = mesh.morphs[pos_idx].1.clone();
        folds.retain(|i| !rim.contains(i));
        let mut solved = false;
        if !folds.is_empty() {
            let graph = adj.get_or_insert_with(|| local_adjacency(mesh.positions.len(), &local_indices));
            // First try local smoothing on non-rim vertices (keeps sealed rims exact).
            for &passes in &[16, 64] {
                let mut trial = orig.clone();
                let region = fold_region(mesh, &trial.positions, &folds, &rim, radius);
                smooth_region(graph, Arc::make_mut(&mut trial.positions), &region, passes);
                if audit_single_morph(mesh, &trial.positions, &local_indices, &rest_hits).0 == 0 {
                    mesh.morphs[pos_idx].1 = trial;
                    solved = true;
                    break;
                }
            }
            // Next try iterative non-rim damping (and optional smoothing).
            if !solved {
                let mut all_folds = folds.clone();
                for _ in 0..4 {
                    let mut trial = orig.clone();
                    damp_morph_around(mesh, &mut trial, &all_folds, &rim, radius);
                    let (rem, mut next_folds) = audit_single_morph(mesh, &trial.positions, &local_indices, &rest_hits);
                    if rem == 0 {
                        mesh.morphs[pos_idx].1 = trial;
                        solved = true;
                        break;
                    }
                    let region = fold_region(mesh, &trial.positions, &all_folds, &rim, radius);
                    smooth_region(graph, Arc::make_mut(&mut trial.positions), &region, 32);
                    if audit_single_morph(mesh, &trial.positions, &local_indices, &rest_hits).0 == 0 {
                        mesh.morphs[pos_idx].1 = trial;
                        solved = true;
                        break;
                    }
                    next_folds.retain(|i| !rim.contains(i));
                    let before = all_folds.len();
                    all_folds.extend(next_folds);
                    if all_folds.len() == before {
                        break;
                    }
                }
            }
        }
        // Final fallback: smooth global backoff for non-fixed generated lids when rim vertices themselves pinch.
        if !solved && !fixed_morphs.contains(name) {
            let mut scale = 0.8_f32;
            for _ in 0..16 {
                let scaled: Vec<_> = orig.positions.iter().map(|d| d.map(|x| x * scale)).collect();
                if audit_single_morph(mesh, &scaled, &local_indices, &rest_hits).0 == 0 {
                    mesh.morphs[pos_idx].1 = Morph {
                        positions: scaled.into(),
                        normals: None,
                    };
                    break;
                }
                scale *= 0.8;
            }
        }
    }
}

#[derive(serde::Serialize)]
pub(super) struct WallSample {
    yaw_deg: f64,
    pitch_deg: f64,
    blink: f64,
    residual_m: Option<f64>,
}

fn triangles(points: &[DVec3], indices: &[[u32; 3]]) -> Surface {
    let xyz: Vec<_> = points.iter().map(|p| p.as_vec3().to_array()).collect();
    surface(&xyz, indices).expect("generated eye patch")
}

impl Eye<'_> {
    fn swept_front(&self, yaw: f64, pitch: f64) -> (Surface, Vec<[DVec3; 3]>) {
        let transform = self.gaze_transform(yaw, pitch);
        let mut front = self.sclera();
        for role in ["iris", "cornea"] {
            let disk = self.optics(role, None);
            let start = u32::try_from(front.xyz.len()).expect("eye disk");
            front.xyz.extend(
                disk.xyz
                    .into_iter()
                    .map(|p| (transform(self.center + self.scale * p) - self.center) / self.scale),
            );
            front
                .triangles
                .extend(disk.triangles.into_iter().map(|tri| tri.map(|i| start + i)));
        }
        let faces = front
            .triangles
            .iter()
            .map(|tri| tri.map(|i| front.xyz[i as usize]))
            .collect();
        (triangles(&front.xyz, &front.triangles), faces)
    }

    fn wall_gaps(&self, mesh: &Mesh) -> Vec<WallSample> {
        let motion = |key| {
            let name = sided(key, self.o.side);
            mesh.morphs.iter().find(|(n, _)| *n == name).map(|(_, m)| m)
        };
        let blink = motion(BLINK);
        let arc = motion(BLINK_ARC);
        let ring = self.o.ring();
        let indices = super::patch::strip(3, ring.len(), true);
        let mut samples = Vec::new();
        let steps = self.t.motion.clearance_steps;
        for vertical in gaze::TRAVEL {
            let pitch = vertical * self.d.turn_deg;
            let look = motion(if pitch > 0. { "eye.look_up" } else { "eye.look_down" });
            let poses: Vec<_> = (0..=steps)
                .map(|step| {
                    let w = step as f64 / steps as f64;
                    let rim: Vec<_> = ring
                        .iter()
                        .map(|&i| {
                            let delta = |m: Option<&Morph>| m.map_or(DVec3::ZERO, |m| shift(m, i));
                            let moved = w * delta(blink)
                                + 4. * w * (1. - w) * delta(arc)
                                + falloff(w) * vertical.abs() * delta(look);
                            self.xyz[i] + moved / self.scale
                        })
                        .collect();
                    let wall = self.wall_rows(&rim);
                    let surface = triangles(&wall, &indices);
                    (w, wall, surface)
                })
                .collect();
            for horizontal in gaze::TRAVEL {
                let yaw = horizontal * self.d.turn_deg;
                let (surface, front) = self.swept_front(yaw, pitch);
                for (blink, wall, skin) in &poses {
                    // A grazing limbus can cut a triangle between clear vertices.
                    let hits = intersecting_faces_detailed(skin, &surface, 0.);
                    let gap = wall
                        .iter()
                        .filter_map(|p| {
                            let (z, _, _) = skin_hit(&front, p.truncate())?;
                            Some(p.z - z)
                        })
                        .chain((!hits.crossing.is_empty()).then_some(-hits.max_penetration_m))
                        .reduce(f64::min);
                    samples.push(WallSample {
                        yaw_deg: yaw,
                        pitch_deg: pitch,
                        blink: *blink,
                        residual_m: gap.map(|v| v * self.o.width),
                    });
                }
            }
        }
        samples
    }

    /// Shorten both returns together so the margin, its flare and the inset
    /// keep their proportions through every sampled pose.
    pub(super) fn fit_wall(&mut self, mesh: &Mesh, report: &mut FitReport) -> Vec<WallSample> {
        if self.d.anatomy.is_none() || self.d.lid_depth == 0. {
            return Vec::new();
        }
        let mut samples = self.wall_gaps(mesh);
        for _ in 0..self.t.motion.clearance_steps {
            let minimum = samples
                .iter()
                .filter_map(|s| s.residual_m)
                .fold(f64::INFINITY, f64::min);
            if minimum >= self.d.seal_gap_m {
                break;
            }
            self.wall_scale *= 0.5;
            samples = self.wall_gaps(mesh);
        }
        let minimum = samples
            .iter()
            .filter_map(|s| s.residual_m)
            .fold(f64::INFINITY, f64::min);
        if minimum < 0. {
            let mm = clearance_mm(-minimum * f64::from(kata_model::MM_PER_M));
            report.warnings.push(format!(
                "eye.{} lid return still crosses swept optics by {mm} mm after fitting. Reduce lid_depth or turn_deg, or increase iris_depth.",
                self.o.side
            ));
        }
        samples
    }
}
