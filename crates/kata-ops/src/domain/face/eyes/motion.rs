use super::{
    data::{Anatomy, Data, Design},
    frame::Eye,
    opening::Opening,
};
use crate::Error;
use glam::DVec3;
use kata_model::{Mesh, Morph};
use std::collections::BTreeMap;

// Reuse the same closest segment for rest fitting and every expression. A rim vertex
// gets its own displacement exactly, while the surrounding skin fades to rest.
struct Influence {
    vertex: usize,
    a: usize,
    b: usize,
    t: f64,
    weight: f64,
}

impl Anatomy {
    pub fn sag(&self, xy: glam::DVec2) -> f64 {
        xy.length_squared() / (2. * self.lid_radius)
    }

    fn vertical(&self, cap: Option<super::cap::Cap>, p: DVec3, dy: f64) -> DVec3 {
        let height = |xy| cap.map_or_else(|| -self.sag(xy), |c| c.front(xy, 0.));
        let dz = height((p + DVec3::Y * dy).truncate()) - height(p.truncate());
        DVec3::new(0., dy, dz)
    }
}

impl Eye<'_> {
    fn field(&self) -> Vec<Influence> {
        let ring = self.o.ring();
        let radius = self.t.motion.spread;
        let edges: Vec<_> = ring.iter().copied().zip(ring.iter().copied().cycle().skip(1)).collect();
        self.xyz
            .iter()
            .enumerate()
            .filter_map(|(vertex, &p)| {
                if p.x < -self.o.spacing / (2. * self.o.width) {
                    return None;
                }
                let mut nearest = None;
                let mut best = radius * radius;
                for &(a, b) in &edges {
                    let edge = self.xyz[b] - self.xyz[a];
                    let t = ((p - self.xyz[a]).dot(edge) / edge.length_squared()).clamp(0., 1.);
                    let d = p.distance_squared(self.xyz[a] + t * edge);
                    if d < best {
                        let s = 1. - d.sqrt() / radius;
                        best = d;
                        nearest = Some(Influence {
                            vertex,
                            a,
                            b,
                            t,
                            weight: s * s * (3. - 2. * s),
                        });
                    }
                }
                nearest
            })
            .collect()
    }

    fn spread(&self, field: &[Influence], delta: &[DVec3], out: &mut [DVec3]) {
        for row in field {
            out[row.vertex] += self.scale * delta[row.a].lerp(delta[row.b], row.t) * row.weight;
        }
    }

    fn motions(&self, field: &[Influence], morphs: &mut BTreeMap<String, Vec<DVec3>>) {
        let motion = &self.t.motion;
        let mut offsets = BTreeMap::new();
        let count = self.xyz.len();
        let pivot = self.pivot();
        for (ids, upper) in [(&self.o.upper, true), (&self.o.lower, false)] {
            let gain = if upper {
                self.d.lid_follow.upper
            } else {
                self.d.lid_follow.lower
            };
            let ts: Vec<_> = (0..ids.len()).map(|i| i as f64 / (ids.len() - 1) as f64).collect();
            let other = if upper { &self.o.lower } else { &self.o.upper };
            let opposite = self.basis(other, &ts);
            for ((&v, &t), row) in ids.iter().zip(&ts).zip(opposite).skip(1).take(ids.len() - 2) {
                let p = self.xyz[v];
                let q: DVec3 = other.iter().zip(row).map(|(&id, w)| self.xyz[id] * w).sum();
                let taper = (std::f64::consts::PI * t).sin();
                let (top, bottom) = if upper { (p, q) } else { (q, p) };
                let mut close = top.lerp(bottom, motion.closure);
                let sweep = |p: DVec3, y: f64| {
                    ((p.y - pivot.y).powi(2) - (y - pivot.y).powi(2)) * self.d.ball_flatten / (2. * (p.z - pivot.z))
                };
                if let Some(cap) = self.cap {
                    close.z += cap.rise(top, bottom, motion.closure);
                } else if let Some(a) = &self.d.anatomy {
                    // On a parabolic cap, the height above the chord depends only on its span.
                    close.z += a.sag((q - p).truncate()) * motion.closure * (1. - motion.closure);
                } else {
                    close.z = top.z + sweep(top, close.y);
                }
                let mut add = |name: &str, delta: DVec3| {
                    offsets
                        .entry(name.to_owned())
                        .or_insert_with(|| vec![DVec3::ZERO; count])[v] = delta;
                };
                add("eye.blink", close - p);
                add(&format!("eye.blink.{}", self.o.side), close - p);
                let height = taper.powi(2);
                let arc = if upper { self.d.blink_arc * height } else { 0. };
                if let Some(a) = &self.d.anatomy {
                    // eye_gaze weights this correction by 4b(1-b), peaking at half closure.
                    let mid = p.lerp(close, 0.5);
                    let rise = self
                        .cap
                        .map_or_else(|| a.sag((mid - p).truncate()), |c| c.rise(p, close, 0.5));
                    add("eye.blink_arc", a.vertical(self.cap, mid, arc) + DVec3::Z * rise);
                } else if upper {
                    add("eye.blink_arc", DVec3::Y * arc);
                }
                if !upper {
                    let lift = self.d.lower_lift * height;
                    add(
                        "eye.lower_lift",
                        self.d
                            .anatomy
                            .as_ref()
                            .map_or(DVec3::Y * lift, |a| a.vertical(self.cap, p, lift)),
                    );
                }
                for (name, sign) in [("eye.look_up", 1.), ("eye.look_down", -1.)] {
                    let angle = sign * gain * motion.pitch.to_radians() * taper;
                    let delta = self.d.anatomy.as_ref().map_or_else(
                        || {
                            let dy = (p.z - pivot.z) * angle.sin() + (p.y - pivot.y) * (angle.cos() - 1.);
                            DVec3::new(0., dy, sweep(p, p.y + dy))
                        },
                        |a| a.vertical(self.cap, p, angle.sin()),
                    );
                    add(name, delta);
                }
            }
        }
        for (name, delta) in offsets {
            let out = morphs.entry(name).or_insert_with(|| vec![DVec3::ZERO; count]);
            self.spread(field, &delta, out);
        }
    }
}

fn morph(delta: Vec<DVec3>) -> Morph {
    Morph {
        positions: delta.into_iter().map(|p| p.as_vec3().to_array()).collect(),
        normals: None,
    }
}

pub(super) fn fit(
    mesh: &mut Mesh,
    openings: &[Opening],
    d: &Design,
    data: &Data,
    drivers: &BTreeMap<String, String>,
) -> Result<(), Error> {
    let rest: Vec<_> = mesh.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
    let mut positions = rest.clone();
    let mut fields = Vec::new();
    for o in openings {
        let eye = Eye::new(&rest, &[], o, d, data);
        let field = eye.field();
        if !drivers.contains_key(o.side) {
            let mut delta = vec![DVec3::ZERO; rest.len()];
            for (ids, upper) in [(&o.upper, true), (&o.lower, false)] {
                for (&v, p) in ids.iter().zip(eye.fitted(ids, upper)?) {
                    delta[v] = p - eye.xyz[v];
                }
            }
            eye.spread(&field, &delta, &mut positions);
        }
        fields.push(field);
    }
    mesh.positions = positions.iter().map(|p| p.as_vec3().to_array()).collect();
    mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));
    let mut morphs = BTreeMap::new();
    let mut pinned = vec![true; rest.len()];
    for row in fields.iter().flatten() {
        pinned[row.vertex] = false;
    }
    for (o, field) in super::opening::openings(mesh)?.iter().zip(&fields) {
        let eye = Eye::new(&positions, &[], o, d, data);
        eye.check_cap()?;
        if !eye.valid_pivot() {
            return Err(crate::input(if d.anatomy.is_some() {
                "anatomy.pivot must be behind the iris"
            } else {
                "ball_depth must place the pivot behind the iris and lids"
            }));
        }
        for id in o.ring() {
            pinned[id] = true;
        }
        eye.motions(field, &mut morphs);
    }
    mesh.morphs.retain(|(name, _)| !morphs.contains_key(name));
    let graph = kata_kernel::curves::Graph::new(mesh);
    for (name, delta) in morphs {
        let mut shifts = delta.into_iter().map(|p| p.as_vec3().to_array()).collect();
        graph.relax(mesh, &mut shifts, &pinned, &data.motion.relax);
        mesh.morphs.push((
            name,
            Morph {
                positions: shifts.into(),
                normals: None,
            },
        ));
    }
    Ok(())
}

pub(super) fn yaw_controls(side: &str) -> [String; 2] {
    [format!("eye.yaw_sin.{side}"), format!("eye.yaw_arc.{side}")]
}

fn turn(mesh: &mut Mesh, eye: &Eye<'_>, side: usize) {
    // Concentric artwork clears the white by rotation alone.
    if eye.cap.is_some() {
        return;
    }
    let n = mesh.positions.len();
    let range = side * n / 2..(side + 1) * n / 2;
    let mut delta = vec![DVec3::ZERO; n];
    let axis = glam::DQuat::from_rotation_y(eye.o.sign * eye.d.toe_out.to_radians()) * DVec3::Z;
    delta[range.clone()].fill(-axis * (eye.t.motion.retract * eye.o.width));
    mesh.morphs.push((format!("retract.{}", eye.o.side), morph(delta)));

    // The pole follows the joint. At the pole, sag curvature is flatten² times
    // spherical curvature. Blend the remaining tilt back toward the socket frame.
    let gain = 1. - eye.d.ball_flatten.powi(2);
    if gain == 0. {
        return;
    }
    let pole = eye.pole();
    let weights = mesh.weights.as_ref().expect("eye skin");
    let mut tangent = vec![DVec3::ZERO; n];
    let mut radial = vec![DVec3::ZERO; n];
    for i in range {
        let offset = DVec3::from(mesh.positions[i].map(f64::from)) - pole;
        tangent[i] = DVec3::Y.cross(offset) * (gain * f64::from(weights[i][0]));
        radial[i] = DVec3::Y.cross(tangent[i]);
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
            let row = (i % (n / 2)) / data.disk.iris[0];
            if row == 0 {
                continue;
            }
            let t = row as f32 / data.socket.rows as f32;
            // Keep the eye weight in slot zero for turn(), padding unused joint indices with zero.
            if row == data.socket.rows {
                j[0] = 0;
            }
            j[1] = head;
            w.fill(0.);
            w[..2].copy_from_slice(&[1. - t, t]);
        }
    }
    for (i, eye) in eyes.iter().enumerate() {
        turn(mesh, eye, i);
    }
    if role == "pupil" {
        let delta = mesh
            .positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let center = mesh.positions[if i < n / 2 { 0 } else { n / 2 }];
                let v = DVec3::from(center.map(f64::from)) - DVec3::from(p.map(f64::from));
                let toward_center = if eyes[0].d.anatomy.is_some() {
                    v
                } else {
                    v.truncate().extend(0.)
                };
                toward_center * (1. - data.motion.pupil_small)
            })
            .collect();
        mesh.morphs.push(("eye.pupil_small".into(), morph(delta)));
    }
}
