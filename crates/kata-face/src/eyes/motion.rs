use super::{
    data::{Data, Design},
    frame::Eye,
    opening::Opening,
    surfaces::Surfaces,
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

pub(super) fn falloff(distance: f64) -> f64 {
    let s = (1. - distance).max(0.);
    s * s * (3. - 2. * s)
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
                        best = d;
                        nearest = Some(Influence {
                            vertex,
                            a,
                            b,
                            t,
                            weight: falloff(d.sqrt() / radius),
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

    fn motions(&self, field: &[Influence], morphs: &mut BTreeMap<String, Vec<DVec3>>) -> Vec<(usize, f64)> {
        let mut pitch = Vec::new();
        let motion = &self.t.motion;
        let mut offsets = BTreeMap::new();
        let count = self.xyz.len();
        for (ids, upper) in [(&self.o.upper, true), (&self.o.lower, false)] {
            let gain = if upper {
                self.d.lid_follow.upper
            } else {
                self.d.lid_follow.lower
            };
            let ts: Vec<_> = (0..ids.len()).map(|i| i as f64 / (ids.len() - 1) as f64).collect();
            let other = if upper { &self.o.lower } else { &self.o.upper };
            let opposite = self.basis(other, &ts);
            for ((&v, &t), row) in ids.iter().zip(&ts).zip(opposite) {
                let corner = t == 0. || t == 1.;
                let end = self.d.blink_corners[usize::from(t > 0.5)];
                if corner && end == 0. {
                    continue;
                }
                let p = self.xyz[v];
                let q: DVec3 = other.iter().zip(row).map(|(&id, w)| self.xyz[id] * w).sum();
                let taper = if corner { 0. } else { (std::f64::consts::PI * t).sin() };
                let height = taper.powi(2);
                let shift = end * (1. - height);
                let (top, bottom) = if upper { (p, q) } else { (q, p) };
                let mut close = self.support.close(top, bottom, motion.closure);
                close += self.support.lift(close, shift);
                let mut add = |name: &str, delta: DVec3| {
                    offsets
                        .entry(name.to_owned())
                        .or_insert_with(|| vec![DVec3::ZERO; count])[v] = delta;
                };
                add("eye.blink", close - p);
                add(&format!("eye.blink.{}", self.o.side), close - p);
                if let Some(poses) = &self.d.lid_poses {
                    let gap = top.y - bottom.y;
                    for (name, [high, low, tilt]) in [
                        ("eye.wide", poses.wide),
                        ("eye.squint", poses.squint),
                        ("eye.angry", poses.angry),
                        ("eye.sad", poses.sad),
                    ] {
                        let fraction = if upper { high + tilt * (2. * t - 1.) } else { low };
                        add(name, self.support.lift(p, fraction * gap));
                    }
                    // Both margins must travel to the very same raised seam.
                    let smile = self.support.raised(bottom, close, poses.smile * gap * taper) - p;
                    let wink = self.support.raised(bottom, close, poses.wink * gap * height) - p;
                    add(&format!("eye.smile.{}", self.o.side), smile);
                    add(&format!("eye.wink.{}", self.o.side), wink);
                }
                let arc = if upper {
                    self.d.blink_arc
                } else {
                    self.d.lower_blink_arc
                };
                add(
                    &format!("eye.blink_arc.{}", self.o.side),
                    self.support.arc(p, close, arc * height),
                );
                if !upper {
                    add(
                        &format!("eye.lower_lift.{}", self.o.side),
                        self.support.lift(p, self.d.lower_lift * height),
                    );
                }
                pitch.push((v, gain * motion.pitch.to_radians() * taper));
            }
        }
        for (name, delta) in offsets {
            let out = morphs.entry(name).or_insert_with(|| vec![DVec3::ZERO; count]);
            self.spread(field, &delta, out);
        }
        pitch
    }
}

fn morph(delta: Vec<DVec3>) -> Morph {
    Morph {
        positions: delta.into_iter().map(|p| p.as_vec3().to_array()).collect(),
        normals: None,
    }
}

pub fn fit(
    mesh: &mut Mesh,
    openings: &[Opening],
    d: &Design,
    data: &Data,
    drivers: &BTreeMap<String, String>,
    surfaces: Option<&Surfaces>,
) -> Result<super::FitReport, Error> {
    let rest: Vec<_> = mesh.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
    let mut positions = rest.clone();
    let mut fields = Vec::new();
    for o in openings {
        let eye = Eye::new(&rest, None, o, d, data, surfaces)?;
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
    let openings = super::opening::openings(mesh)?;
    let mut pitch = Vec::new();
    for (o, field) in openings.iter().zip(&fields) {
        let eye = Eye::new(&positions, None, o, d, data, surfaces)?;
        eye.support.check(&eye.rim(), d)?;
        for id in o.ring() {
            pinned[id] = true;
        }
        pitch.push(eye.motions(field, &mut morphs));
    }
    let graph = kata_kernel::curves::Graph::new(mesh);
    let install = |mesh: &mut Mesh, name: String, delta: Vec<DVec3>| {
        let mut shifts = delta.into_iter().map(|p| p.as_vec3().to_array()).collect();
        graph.relax(mesh, &mut shifts, &pinned, &data.motion.relax);
        mesh.morphs.retain(|(n, _)| *n != name);
        mesh.morphs.push((
            name,
            Morph {
                positions: shifts.into(),
                normals: None,
            },
        ));
    };
    // Closure depends only on the rim. Fit under the closed skin before
    // computing lid follow, which also depends on the final pivot depth.
    let (blink, delta) = morphs.remove_entry("eye.blink").expect("paired lids");
    install(mesh, blink, delta);
    let mut report = super::FitReport::default();
    let mut frames = Vec::new();
    for ((o, field), angles) in openings.iter().zip(&fields).zip(pitch) {
        let eye = Eye::new(&positions, Some((mesh, d)), o, d, data, surfaces)?;
        eye.support.check(&eye.rim(), d)?;
        report.setback(&eye);
        report.deviation(&eye);
        report.iris(&eye);
        for (name, sign) in [("eye.look_up", 1.), ("eye.look_down", -1.)] {
            let mut delta = vec![DVec3::ZERO; rest.len()];
            for &(v, angle) in &angles {
                delta[v] = eye.support.look(eye.xyz[v], sign * angle);
            }
            let out = morphs
                .entry(format!("{name}.{}", o.side))
                .or_insert_with(|| vec![DVec3::ZERO; rest.len()]);
            eye.spread(field, &delta, out);
        }
        frames.push(eye);
    }
    // A pre-rig target with the same name belongs to the author, including
    // its depth trajectory. The clearance pass only fits new presets.
    let authored: Vec<_> = super::POSES
        .into_iter()
        .filter(|key| mesh.morphs.iter().any(|(name, _)| name == key))
        .collect();
    morphs.retain(|name, _| !authored.contains(&name.as_str()));
    for (name, delta) in morphs {
        install(mesh, name, delta);
    }
    for (eye, field) in frames.iter().zip(&fields) {
        let mut influence = vec![0.; positions.len()];
        for row in field {
            influence[row.vertex] = row.weight;
        }
        if d.lid_poses.is_some() && (d.anatomy.is_some() || d.support.is_some()) {
            eye.clear_raised_lids(mesh, &influence, &authored, &mut report);
        }
        if d.support.is_some() {
            eye.check_closure(mesh, &influence, &mut report);
        }
    }
    Ok(report)
}

#[must_use]
pub fn yaw_controls(side: &str) -> [String; 2] {
    [format!("eye.yaw_sin.{side}"), format!("eye.yaw_arc.{side}")]
}

fn turn(mesh: &mut Mesh, eye: &Eye<'_>, side: usize) {
    // Artwork over a fixed white turns rigidly about the eye joint.
    let Some(flatten) = eye.support.flatten() else { return };
    let n = mesh.positions.len();
    let range = side * n / 2..(side + 1) * n / 2;
    let mut delta = vec![DVec3::ZERO; n];
    let axis = glam::DQuat::from_rotation_y(eye.o.sign * eye.d.toe_out.to_radians()) * DVec3::Z;
    delta[range.clone()].fill(-axis * (eye.t.motion.retract * eye.o.width));
    mesh.morphs.push((format!("retract.{}", eye.o.side), morph(delta)));

    // The pole follows the joint. At the pole, sag curvature is flatten² times
    // spherical curvature. Blend the remaining tilt back toward the socket frame.
    let gain = 1. - flatten.powi(2);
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
