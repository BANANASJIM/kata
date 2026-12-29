use super::{
    data::{Data, Design},
    frame::{Eye, Skins, near_skin},
    lids::{self, BLINK, Ends, HALF, Lid, Lids, REST, State, sided},
    opening::Opening,
    support::Clearance,
    surfaces::Surfaces,
};
use crate::Error;
use glam::{DVec2, DVec3};
use kata_model::{Mesh, Morph};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

// Reuse the same closest upper/lower rim segments for rest fitting and every expression.
// A rim vertex gets its own displacement exactly, while surrounding skin blends smoothly
// across the corner bisector and fades to rest.
#[derive(Clone, Copy)]
struct ChainHit {
    a: usize,
    b: usize,
    t: f64,
}

struct Influence {
    vertex: usize,
    upper: ChainHit,
    lower: ChainHit,
    upper_share: f64,
    weight: f64,
}

pub(super) fn falloff(distance: f64) -> f64 {
    let s = (1. - distance).max(0.);
    s * s * (3. - 2. * s)
}

impl Eye<'_> {
    fn nearest_chain(&self, edges: &[(usize, usize)], p: DVec3) -> (ChainHit, f64) {
        let mut hit = ChainHit {
            a: edges[0].0,
            b: edges[0].1,
            t: 0.,
        };
        let mut best = f64::INFINITY;
        for &(a, b) in edges {
            let edge = self.xyz[b] - self.xyz[a];
            let len2 = edge.length_squared();
            let t = if len2 > 0. {
                ((p - self.xyz[a]).dot(edge) / len2).clamp(0., 1.)
            } else {
                0.
            };
            let d = p.distance_squared(self.xyz[a] + t * edge);
            if d < best {
                best = d;
                hit = ChainHit { a, b, t };
            }
        }
        (hit, best.sqrt())
    }

    fn field(&self) -> Vec<Influence> {
        let radius = self.t.motion.spread;
        let upper_edges: Vec<_> = self.o.upper.windows(2).map(|w| (w[0], w[1])).collect();
        let lower_edges: Vec<_> = self.o.lower.windows(2).map(|w| (w[0], w[1])).collect();
        self.xyz
            .iter()
            .enumerate()
            .filter_map(|(vertex, &p)| {
                if p.x < -self.o.spacing / (2. * self.o.width) {
                    return None;
                }
                let (upper, d_u) = self.nearest_chain(&upper_edges, p);
                let (lower, d_l) = self.nearest_chain(&lower_edges, p);
                let d_min = d_u.min(d_l);
                if d_min >= radius {
                    return None;
                }
                let upper_share = if d_u == 0. {
                    1.
                } else if d_l == 0. {
                    0.
                } else {
                    let wu = falloff(d_u / radius) * (d_min / d_u).powi(4);
                    let wl = falloff(d_l / radius) * (d_min / d_l).powi(4);
                    let total = wu + wl;
                    if total > 0. { wu / total } else { 0.5 }
                };
                Some(Influence {
                    vertex,
                    upper,
                    lower,
                    upper_share,
                    weight: falloff(d_min / radius),
                })
            })
            .collect()
    }

    fn spread(&self, field: &[Influence], delta: &[DVec3], out: &mut [DVec3]) {
        for row in field {
            let u = delta[row.upper.a].lerp(delta[row.upper.b], row.upper.t);
            let l = delta[row.lower.a].lerp(delta[row.lower.b], row.lower.t);
            out[row.vertex] += self.scale * l.lerp(u, row.upper_share) * row.weight;
        }
    }

    /// The displacement of each point in every state of this eye, and the way each lid follows the gaze.
    fn motions(&self, field: &[Influence], states: &BTreeMap<String, State>, mesh: &Mesh) -> Result<Moved, Error> {
        let count = self.xyz.len();
        let chains = [
            (&self.o.upper, self.d.lid_follow.upper),
            (&self.o.lower, self.d.lid_follow.lower),
        ];
        let mut moved = Moved::default();
        let mut offsets = BTreeMap::new();
        let mut shut = BTreeMap::new();
        for (name, state) in states {
            shut.insert(name.clone(), self.shut(name, state)?);
        }
        // Halfway through a blink that is the face's own.
        let own = mesh.morphs.iter().find(|(name, _)| *name == sided(BLINK, self.o.side));
        let own = own.filter(|_| states.contains_key(HALF)).map(|(_, target)| {
            move |v: usize| self.xyz[v] + DVec3::from(target.positions[v].map(f64::from)) / self.scale
        });
        for (edge, (ids, gain)) in chains.into_iter().enumerate() {
            let last = (ids.len() - 1) as f64;
            for (i, &v) in ids.iter().enumerate() {
                let p = self.xyz[v];
                let mut add = |name: &str, delta: DVec3| {
                    offsets
                        .entry(sided(name, self.o.side))
                        .or_insert_with(|| vec![DVec3::ZERO; count])[v] = delta;
                };
                let end = |name: &str| shut.get(name).and_then(|ends| ends[edge].as_ref()).map(|line| line[i]);
                for name in states.keys().filter(|name| *name != HALF) {
                    // The corners are on both lids and go with the one that moves.
                    if let Some(q) = end(name) {
                        add(name, q - p);
                    }
                }
                if let Some(close) = end(BLINK).or_else(|| own.as_ref().map(|own| own(v))) {
                    let way = end(HALF).map_or_else(|| self.support.arc(p, close), |half| half - p.lerp(close, 0.5));
                    add(BLINK_ARC, way);
                }
                let taper = (std::f64::consts::PI * i as f64 / last).sin();
                moved.follow.push((v, gain * taper));
            }
        }
        for (name, delta) in offsets {
            let mut out = vec![DVec3::ZERO; count];
            self.spread(field, &delta, &mut out);
            moved.morphs.insert(name, out);
        }
        moved.ends = shut;
        Ok(moved)
    }

    /// Add the lines of this eye to the report: one for both eyes where the right one mirrors the left.
    fn tell(
        &self,
        states: &BTreeMap<String, State>,
        ends: &BTreeMap<String, Ends>,
        told: &mut Told,
    ) -> Result<(), Error> {
        let rest = [&self.o.upper, &self.o.lower].map(|ids| Some(ids.iter().map(|&v| self.xyz[v]).collect()));
        let resting = std::iter::once((REST, None, &rest));
        let moving = states
            .iter()
            .map(|(name, state)| (name.as_str(), Some(state), &ends[name]));
        for (name, state, ends) in resting.chain(moving) {
            let left = sided(name, "L");
            if self.o.side == "R" && told.get(&left).is_some_and(|lid| self.mirrors(name, lid, ends)) {
                let lid = told.remove(&left).expect("the left line");
                told.insert(name.to_owned(), lid);
            } else {
                let lid = state.map_or_else(|| self.resting(), |state| self.lines(name, state, ends))?;
                told.insert(sided(name, self.o.side), lid);
            }
        }
        Ok(())
    }
}

impl Eye<'_> {
    /// How the lids follow a look up and down.
    fn looks(&self, follow: &[(usize, f64)], field: &[Influence]) -> [(String, Vec<DVec3>); 2] {
        let rise = self.gaze_rise();
        [("eye.look_up", 1.), ("eye.look_down", -1.)].map(|(name, sign)| {
            let mut delta = vec![DVec3::ZERO; self.xyz.len()];
            for &(v, share) in follow {
                delta[v] = self.support.look(self.xyz[v], sign * share, rise, self.d.turn_deg);
            }
            let mut out = vec![DVec3::ZERO; self.xyz.len()];
            self.spread(field, &delta, &mut out);
            (sided(name, self.o.side), out)
        })
    }
}

/// What an eye with a pivot of its own could have in place of it to stay behind the skin.
pub struct Reach {
    /// A pivot nearer to the iris on the same line, so that the eye goes on turning the way it was told.
    pub nearer: Option<DVec3>,
    /// How far the eye may turn about it, in degrees.
    pub turn: Option<f64>,
    /// The middle of the ball, as a pivot is written.
    pub middle: DVec3,
}

impl Eye<'_> {
    /// Whether the iris stays behind the skin about a pivot that lies elsewhere and with another turn.
    fn stays(&self, mesh: &Mesh, (follow, field): (&[(usize, f64)], &[Influence]), shift: DVec3, turn: f64) -> bool {
        let d = Design {
            turn_deg: turn,
            ..self.d.clone()
        };
        let mut support = self.support;
        support.pivot += shift;
        let eye = Eye {
            d: &d,
            support,
            xyz: self.xyz.clone(),
            own: Vec::new(),
            clearance: Clearance::default(),
            ..*self
        };
        let Some(mut skins) = Skins::new(mesh, &self.xyz, self.scale, self.o.side) else {
            return true;
        };
        let [up, down] = eye
            .looks(follow, field)
            .map(|(_, delta)| near_skin(mesh, &self.xyz, self.scale, |v| delta[v]));
        skins.follow([down, up]);
        // Half the way it may sink is left over, for one who follows a rounded number.
        support.optic_setback(self.t, &d, turn, &skins, 0.) <= self.t.motion.sink / 2.
    }

    /// What keeps the iris behind the skin in place of a given pivot.
    fn reach(&self, mesh: &Mesh, lids: (&[(usize, f64)], &[Influence]), rest: &[DVec3]) -> Result<Reach, Error> {
        // With no explicit pivot the ball moves back with the turning iris, even when this pivot cannot.
        let mut automatic = self.d.clone();
        let anatomy = automatic.anatomy.as_mut().expect("cap");
        let given = DVec3::from(anatomy.pivot.take().expect("custom pivot"));
        let fitted = Eye::new(rest, Some((mesh, &automatic)), self.o, &automatic, self.t, None)?;
        let middle = fitted.support.pivot - DVec3::Z * (self.support.pivot.z - given.z);
        let turn = self.d.turn_deg;
        let sight = self.iris(DVec2::ZERO) - self.support.pivot;
        // As far along the line of sight as brings it level with the middle of the ball.
        let level = (middle.z - given.z) / sight.z;
        Ok(Reach {
            nearer: (level > 0.)
                .then(|| super::math::limit(|k| self.stays(mesh, lids, sight * k, turn), level, 0.))
                .flatten()
                .map(|k| given + sight * k),
            turn: super::math::limit(|angle| self.stays(mesh, lids, DVec3::ZERO, angle), 1., turn),
            middle,
        })
    }
}

/// How far behind the turned iris the white is put, in opening widths.
pub(super) const CLEAR: f64 = 1e-3;
pub(super) const BLINK_ARC: &str = "eye.blink_arc";

#[derive(Default)]
struct Moved {
    morphs: BTreeMap<String, Vec<DVec3>>,
    /// Each rim vertex with its share of the iris's rise.
    follow: Vec<(usize, f64)>,
    /// Where the rim is in each state, upper lid first.
    ends: BTreeMap<String, Ends>,
}

/// The lines of every state in head space, as `lids` takes them.
pub type Told = BTreeMap<String, Lid>;

fn morph(delta: Vec<DVec3>) -> Morph {
    Morph {
        positions: delta.into_iter().map(|p| p.as_vec3().to_array()).collect(),
        normals: None,
    }
}

fn points(mesh: &Mesh) -> Vec<DVec3> {
    mesh.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect()
}

/// Move the resting lids onto the lines drawn for them. Without any, the face stays as it is.
pub fn reshape(
    mesh: &mut Mesh,
    openings: &[Opening],
    d: &Design,
    data: &Data,
    drawn: &Lids,
    surfaces: Option<&Surfaces>,
    report: &mut super::FitReport,
) -> Result<bool, Error> {
    let rest = points(mesh);
    let mut positions = rest.clone();
    let mut any = false;
    for o in openings {
        let Some(state) = lids::line(drawn, REST, o.side) else {
            continue;
        };
        let eye = Eye::new(&rest, None, o, d, data, surfaces)?;
        let mut delta = vec![DVec3::ZERO; rest.len()];
        let rims = eye.redrawn(&state)?;
        if let Some((x, most)) = eye.crossing(&rims) {
            report.crossed(o.side, x, most);
        }
        for (ids, ends) in [&o.upper, &o.lower].into_iter().zip(rims) {
            for (&v, p) in ids.iter().zip(ends) {
                delta[v] = p - eye.xyz[v];
            }
        }
        // The line the report has, given back, leaves the face as it is.
        if delta.iter().any(|d| d.truncate().length() * o.width > 2. * lids::CLOSE) {
            any = true;
            eye.spread(&eye.field(), &delta, &mut positions);
        }
    }
    if any {
        mesh.positions = positions.iter().map(|p| p.as_vec3().to_array()).collect();
        mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));
        // Lids that met in a target the face came with go on meeting there.
        for (name, target) in &mut mesh.morphs {
            let base = lids::parted(name).0;
            let share = match data.lids.get(base) {
                Some(Lid::Both(_)) => 1.,
                _ if base == BLINK_ARC => 0.5,
                _ => continue,
            };
            for ((delta, old), new) in Arc::make_mut(&mut target.positions)
                .iter_mut()
                .zip(&rest)
                .zip(&positions)
            {
                *delta = (DVec3::from(delta.map(f64::from)) + share * (*old - *new))
                    .as_vec3()
                    .to_array();
            }
        }
    }
    Ok(any)
}

pub struct Fitted {
    pub told: Told,
    /// The morphs written, by name.
    pub made: BTreeSet<String>,
    pub(super) blink: Option<super::clearance::BlinkReport>,
}

/// A custom pivot or counter-tilt can move the iris into the white, which can lie deeper unseen.
fn deepen_white(
    (rest, mesh): (&[DVec3], &Mesh),
    openings: &[Opening],
    d: &mut Design,
    data: &Data,
    surfaces: Option<&Surfaces>,
    report: &mut super::FitReport,
) -> Result<(), Error> {
    let Some(anatomy) = &d.anatomy else { return Ok(()) };
    let mut gap = 0_f64;
    for o in openings {
        let eye = Eye::new(rest, Some((mesh, d)), o, d, data, surfaces)?;
        if eye.clearance.astray {
            continue;
        }
        let overlap = eye.turn_gap();
        if overlap.worst() > 0. && d.sclera_depth + (overlap.worst() + CLEAR) >= anatomy.lid_radius {
            report.warnings.push(format!(
                "Clearing turn_deg {} would put sclera_depth at or beyond anatomy.lid_radius. Kept sclera_depth {}. Reduce turn_deg or adjust anatomy.pivot and anatomy.yaw_track.",
                d.turn_deg, d.sclera_depth
            ));
            return Ok(());
        }
        gap = gap.max(overlap.adjustment);
    }
    if gap > 0. {
        let depth = gap + CLEAR;
        d.sclera_depth += depth;
        report.white(depth * openings[0].width, anatomy.pivot.is_some());
    }
    Ok(())
}

struct MorphInstaller<'a> {
    graph: kata_kernel::curves::Graph,
    pinned: Vec<bool>,
    extra_smooth: usize,
    free_adj: Vec<(usize, Vec<usize>)>,
    relax: &'a kata_kernel::curves::Relaxation,
}

impl<'a> MorphInstaller<'a> {
    fn new(
        mesh: &Mesh,
        rest: &[DVec3],
        openings: &[Opening],
        pinned: Vec<bool>,
        relax: &'a kata_kernel::curves::Relaxation,
    ) -> Self {
        let graph = kata_kernel::curves::Graph::new(mesh);
        // Keep physical smoothing length invariant across coarse and high-subdivision (L3) eye meshes.
        let mean_edge = openings
            .iter()
            .map(|o| {
                let ring = o.ring();
                let perimeter: f64 = ring
                    .iter()
                    .zip(ring.iter().cycle().skip(1))
                    .map(|(&a, &b)| rest[a].distance(rest[b]))
                    .sum();
                perimeter / (ring.len() as f64 * o.width)
            })
            .fold(f64::INFINITY, f64::min);
        let scaled = (relax.smooth as f64 * (0.12 / mean_edge.max(1e-4)).powi(2)).round() as usize;
        let extra_smooth = scaled.saturating_sub(relax.smooth).min(256);
        let free_adj = if extra_smooth > 0 {
            let mut adj = vec![Vec::new(); rest.len()];
            for tri in mesh.indices.iter() {
                for &a in tri {
                    let u = a as usize;
                    if pinned[u] {
                        continue;
                    }
                    for &b in tri {
                        let v = b as usize;
                        if u != v && !adj[u].contains(&v) {
                            adj[u].push(v);
                        }
                    }
                }
            }
            adj.into_iter()
                .enumerate()
                .filter(|(i, nbrs)| !pinned[*i] && !nbrs.is_empty())
                .collect()
        } else {
            Vec::new()
        };
        Self {
            graph,
            pinned,
            extra_smooth,
            free_adj,
            relax,
        }
    }

    fn install(&self, mesh: &mut Mesh, made: &mut BTreeSet<String>, name: String, delta: Vec<DVec3>) {
        let mut shifts: Vec<[f32; 3]> = delta.into_iter().map(|p| p.as_vec3().to_array()).collect();
        if self.extra_smooth > 0 && !self.free_adj.is_empty() {
            let mut next = vec![[0.; 3]; self.free_adj.len()];
            for _ in 0..self.extra_smooth {
                for (slot, &(_i, ref nbrs)) in next.iter_mut().zip(&self.free_adj) {
                    let mut sum = glam::Vec3::ZERO;
                    for &j in nbrs {
                        sum += glam::Vec3::from(shifts[j]);
                    }
                    *slot = (sum / nbrs.len() as f32).to_array();
                }
                for (&(i, _), &val) in self.free_adj.iter().zip(&next) {
                    shifts[i] = val;
                }
            }
        }
        self.graph.relax(mesh, &mut shifts, &self.pinned, self.relax);
        mesh.morphs.retain(|(n, _)| *n != name);
        made.insert(name.clone());
        mesh.morphs.push((
            name,
            Morph {
                positions: shifts.into(),
                normals: None,
            },
        ));
    }
}

pub fn fit(
    mesh: &mut Mesh,
    openings: &[Opening],
    d: &mut Design,
    data: &Data,
    drawn: &Lids,
    surfaces: Option<&Surfaces>,
    report: &mut super::FitReport,
) -> Result<Fitted, Error> {
    let rest = points(mesh);
    let mut pinned = vec![true; rest.len()];
    let mut moves = Vec::new();
    let mut kept = Vec::new();
    let mut told = Told::new();
    for o in openings {
        let eye = Eye::new(&rest, None, o, d, data, surfaces)?;
        eye.support.check(&eye.rim(), d)?;
        let field = eye.field();
        for row in &field {
            pinned[row.vertex] = false;
        }
        // A target the face came with belongs to its author, unless a line is drawn for it here.
        let own = |name: &str| mesh.morphs.iter().any(|(n, _)| *n == name || *n == sided(name, o.side));
        let states = lids::states(&data.lids, drawn, o.side, own);
        let stay = data.lids.keys().filter(|name| own(name) && !states.contains_key(*name));
        kept.extend(stay.map(|name| sided(name, o.side)));
        let motion = eye.motions(&field, &states, mesh)?;
        eye.tell(&states, &motion.ends, &mut told)?;
        moves.push((motion, states, field));
    }
    let mut eye_vertices: Vec<bool> = pinned.iter().map(|&p| !p).collect();
    for v in openings.iter().flat_map(Opening::ring) {
        pinned[v] = true;
        eye_vertices[v] = true;
    }
    report.kept(&kept);
    let installer = MorphInstaller::new(mesh, &rest, openings, pinned, &data.motion.relax);
    let mut made = BTreeSet::new();
    // Closure depends only on the rim. Fit and fold-repair the closed skin before
    // setback, lid follow, and closure checks read it.
    for (o, (moved, ..)) in openings.iter().zip(&mut moves) {
        for key in [BLINK, BLINK_ARC] {
            if let Some((name, delta)) = moved.morphs.remove_entry(&sided(key, o.side)) {
                installer.install(mesh, &mut made, name, delta);
            }
        }
    }
    let blink = super::clearance::fit_blink(mesh, openings, &made, &eye_vertices, &data.motion);
    if let Some(anatomy) = &d.anatomy {
        // A concentric pivot moves with the iris, so its gaze rise is independent of setback.
        for (o, (moved, _, field)) in openings.iter().zip(&moves) {
            let skin = anatomy.pivot.map(|_| (&*mesh, &*d));
            let eye = Eye::new(&rest, skin, o, d, data, surfaces)?;
            for (name, delta) in eye.looks(&moved.follow, field) {
                installer.install(mesh, &mut made, name, delta);
            }
        }
    }
    deepen_white((&rest, mesh), openings, d, data, surfaces, report)?;
    let d = &*d;
    let mut astray = Vec::new();
    let mut fixed_morphs = BTreeSet::new();
    for (o, (mut moved, states, field)) in openings.iter().zip(moves) {
        let eye = Eye::new(&rest, Some((mesh, d)), o, d, data, surfaces)?;
        eye.support.check(&eye.rim(), d)?;
        report.setback(&eye);
        report.deviation(&eye);
        report.iris(&eye);
        for (name, delta) in eye.looks(&moved.follow, &field) {
            moved.morphs.entry(name).or_insert(delta);
        }
        for (name, delta) in moved.morphs {
            installer.install(mesh, &mut made, name, delta);
        }
        let mut influence = vec![0.; rest.len()];
        for row in &field {
            influence[row.vertex] = row.weight;
        }
        let fixed: Vec<_> = states
            .iter()
            .filter(|(n, s)| s.fixed(n))
            .map(|(n, _)| n.as_str())
            .collect();
        fixed_morphs.extend(fixed.iter().map(|n| sided(n, o.side)));
        if d.anatomy.is_some() || d.support.is_some() {
            let raised: Vec<_> = states
                .iter()
                .filter(|(n, s)| s.raises(n))
                .map(|(n, _)| n.as_str())
                .collect();
            eye.clear_raised_lids(mesh, &influence, &raised, report);
            eye.check_closure(mesh, &influence, &fixed, report);
        }
        if eye.clearance.astray {
            astray.push((o.side, eye.reach(mesh, (&moved.follow, &field), &rest)?));
        }
    }
    super::clearance::fit_lid_morphs(mesh, openings, &made, &fixed_morphs, &eye_vertices, &data.motion);
    report.astray(&astray);
    Ok(Fitted { told, made, blink })
}

#[must_use]
pub fn yaw_controls(side: &str) -> [String; 2] {
    [format!("eye.yaw_sin.{side}"), format!("eye.yaw_arc.{side}")]
}

fn turn(mesh: &mut Mesh, eye: &Eye<'_>, range: std::ops::Range<usize>) {
    let n = mesh.positions.len();
    if eye.d.gaze_mode == super::data::GazeMode::Morph {
        let angle = eye.d.turn_deg;
        for (direction, yaw, pitch) in [
            ("left", angle, 0.),
            ("right", -angle, 0.),
            ("up", 0., angle),
            ("down", 0., -angle),
        ] {
            let mut delta = vec![DVec3::ZERO; n];
            for i in range.clone() {
                let p = DVec3::from(mesh.positions[i].map(f64::from));
                delta[i] = eye.slide(p, yaw, pitch) - p;
            }
            mesh.morphs
                .push((format!("expression.eye.slide_{direction}.{}", eye.o.side), morph(delta)));
        }
        return;
    }
    if eye.support.moving_white() {
        let mut delta = vec![DVec3::ZERO; n];
        let axis = glam::DQuat::from_rotation_y(eye.o.sign * eye.d.toe_out.to_radians()) * DVec3::Z;
        delta[range.clone()].fill(-axis * (eye.t.motion.retract * eye.o.width));
        mesh.morphs.push((format!("retract.{}", eye.o.side), morph(delta)));
    }

    // The pole follows the joint. Blend the remaining horizontal tilt back toward the socket frame.
    if eye.d.yaw_gain() == 0. {
        return;
    }
    let pole = eye.pole();
    let weights = mesh.weights.as_ref().expect("eye skin");
    let mut tangent = vec![DVec3::ZERO; n];
    let mut radial = vec![DVec3::ZERO; n];
    for i in range {
        let pos = DVec3::from(mesh.positions[i].map(f64::from));
        let gain = eye.vertex_yaw_gain(pos) * f64::from(weights[i][0]);
        [tangent[i], radial[i]] = super::gaze::yaw_deltas(pos - pole, gain);
    }
    let [sin, arc] = yaw_controls(eye.o.side);
    mesh.morphs.extend([(sin, morph(tangent)), (arc, morph(radial))]);
}

pub(super) fn optics(mesh: &mut Mesh, role: &str, eyes: &[Eye<'_>], head: u16) {
    let n = mesh.positions.len();
    let data = eyes[0].t;
    if role == "sclera" {
        // The limbus turns with the globe. Anchor the periphery inside the socket.
        let joints = mesh.joints.as_mut().expect("eye skin").iter_mut();
        let weights = mesh.weights.as_mut().expect("eye skin").iter_mut();
        for (i, (j, w)) in joints.zip(weights).enumerate() {
            let row = (i % (n / 2)) / data.mesh.iris[0];
            if row == 0 {
                continue;
            }
            let t = row as f32 / data.mesh.socket_rows as f32;
            // Keep the eye weight in slot zero for turn(), padding unused joint indices with zero.
            if row == data.mesh.socket_rows {
                j[0] = 0;
            }
            j[1] = head;
            w.fill(0.);
            w[..2].copy_from_slice(&[1. - t, t]);
        }
    }
    for (i, eye) in eyes.iter().enumerate() {
        turn(mesh, eye, i * n / eyes.len()..(i + 1) * n / eyes.len());
    }
    if role == "pupil" {
        let delta = mesh
            .positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let center = mesh.positions[if i < n / 2 { 0 } else { n / 2 }];
                let v = DVec3::from(center.map(f64::from)) - DVec3::from(p.map(f64::from));
                let toward_center = if eyes[0].support.moving_white() {
                    v.truncate().extend(0.)
                } else {
                    v
                };
                toward_center * (1. - data.motion.pupil_small)
            })
            .collect();
        mesh.morphs.push(("eye.pupil_small".into(), morph(delta)));
    }
}
