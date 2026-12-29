use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_kernel::{curves::reversals, field::geodesic::distances};
use kata_lib::{
    curve::{smoothstep, to_f32},
    mesh::position_remap,
    project::Projector,
};
use kata_model::{Mesh, Morph, protocol::protocol};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    curves::{self, Lines, Ridge, mark},
    data::{Design, Pose, data},
};
use crate::{
    Error,
    eyes::{lids::parted, opening::SIDES},
    input,
};

#[derive(Default, Deserialize, Serialize)]
pub struct Known {
    design: Value,
    lines: Lines,
    morphs: BTreeSet<String>,
}

pub struct Rigged {
    pub expressions: Vec<String>,
    pub report: Value,
    pub known: Known,
}

struct Skin<'a> {
    face: &'a Mesh,
    twins: Vec<u32>,
    rim: Vec<f32>,
}

impl<'a> Skin<'a> {
    fn new(face: &'a Mesh) -> Self {
        let twins = position_remap(&face.positions);
        let rim = distances(face, &twins, curves::pins(face).into_iter().map(|i| (i, 0.0)));
        Self { face, twins, rim }
    }

    fn weights(&self, seeds: &[usize], radius: f32) -> Vec<f32> {
        let distance = distances(self.face, &self.twins, seeds.iter().map(|&i| (i, 0.0)));
        self.twins
            .iter()
            .map(|&v| {
                let i = v as usize;
                if self.rim[i] == 0. || distance[i] >= radius {
                    return 0.;
                }
                let reach = smoothstep(1., 0., f64::from(distance[i] / radius));
                let near_lid = distance[i] / (distance[i] + self.rim[i]);
                to_f32(reach * smoothstep(1., 0., f64::from(near_lid)))
            })
            .collect()
    }

    fn cheek(&self, ridge: &Ridge, design: &Design) -> Option<Vec<Vec3>> {
        let side = ridge.side;
        let eye = mark(self.face, &format!("eye.{side}.outer"))?;
        let nose = mark(self.face, &format!("nose.{side}.wing"))
            .or_else(|| mark(self.face, &format!("nose.wing.{side}")))
            .or_else(|| mark(self.face, "nose.tip"))?;
        let center = curves::nearest(self.face, eye.lerp(nose, design.cheek_station), |v| {
            self.rim[self.twins[v] as usize] > 0.
        })?;
        let weights = self.weights(&[center], ridge.width * design.cheek_spread);
        Some(
            weights
                .into_iter()
                .map(|w| Vec3::Y * (w * design.cheek_lift * ridge.width))
                .collect(),
        )
    }
}

struct Field {
    side: &'static str,
    sign: f32,
    samples: Vec<(f32, f32)>,
}

impl Field {
    fn new(skin: &Skin<'_>, ridge: &Ridge, design: &Design) -> Self {
        let start = ridge.line[0];
        let axis = ridge.line[ridge.line.len() - 1] - start;
        let weights = skin.weights(&ridge.chain, design.spread * ridge.width);
        let sign = axis.x.signum();
        let samples = weights
            .into_iter()
            .zip(skin.face.positions.iter())
            .map(|(w, &p)| {
                let t = ((Vec3::from(p) - start).dot(axis) / axis.length_squared()).clamp(0., 1.);
                // Partition the bridge continuously so both brows can pull on the glabella.
                let span = f64::from(start.x.abs());
                let share = smoothstep(-span, span, f64::from(sign * p[0]));
                (t, w * ridge.width * to_f32(share))
            })
            .collect();
        Self {
            side: ridge.side,
            sign,
            samples,
        }
    }

    fn add(&self, shifts: &mut [Vec3], pose: &Pose, d: &Design) {
        let [inner, mid, outer] = pose.lift;
        for (shift, &(t, weight)) in shifts.iter_mut().zip(&self.samples) {
            let u = t.mul_add(2., -1.);
            let end = if u < 0. { inner } else { outer };
            let lift = (end - mid).mul_add(to_f32(smoothstep(0., 1., f64::from(u.abs()))), mid);
            let y = (pose.tilt * d.tilt).mul_add(u, lift * d.lift);
            let x = -self.sign * pose.furrow * d.furrow * (1. - t);
            *shift += Vec3::new(x, y, 0.) * weight;
        }
    }
}

fn safe_morph(face: &Mesh, shifts: &[Vec3], backoff: f32) -> Result<(Morph, f32, BTreeSet<u64>), Error> {
    if shifts.iter().any(|v| !v.is_finite()) {
        return Err(input("brow motion is not finite, reduce the design scales"));
    }
    let mut scale = 1.;
    let mut limiting = BTreeSet::new();
    let mut after = Mesh::default();
    loop {
        let delta: Vec<_> = shifts.iter().map(|&v| (v * scale).to_array()).collect();
        after.positions = face
            .positions
            .iter()
            .zip(&delta)
            .map(|(&p, &d)| (Vec3::from(p) + Vec3::from(d)).to_array())
            .collect();
        let reversed = reversals(face, &after);
        if reversed.is_empty() {
            return Ok((
                Morph {
                    positions: delta.into(),
                    normals: None,
                },
                scale,
                limiting,
            ));
        }
        if limiting.is_empty() {
            let ids = face.triangle_face_ids();
            limiting.extend(reversed.into_iter().map(|(i, _)| ids[i]));
        }
        scale *= backoff;
    }
}

pub fn rig(
    mut face: Mesh,
    known: Option<Known>,
    patch: Option<&Value>,
    lines: Lines,
    cheek_lift: bool,
) -> Result<(Mesh, Rigged), Error> {
    let config = data()?;
    let (d, design) = config.resolve(known.as_ref().map(|k| &k.design), patch)?;
    let mut state = known.unwrap_or_default();
    face.morphs.retain(|(key, _)| !state.morphs.contains(key));
    state.morphs.clear();
    state.design = design;
    if let Some(key) = lines.keys().find(|name| parted(name).0 != "rest") {
        return Err(input(format!("unknown brow curve {key}, give rest, rest.L or rest.R")));
    }
    if lines.contains_key("rest") {
        state.lines.clear();
    }
    state.lines.extend(lines);
    let mut told = BTreeMap::new();
    let mut warnings = Vec::new();
    let mut fields = Vec::new();
    let mut targets = BTreeMap::new();
    let mut ridges = Vec::new();
    let surface = Projector::new(&face, None).map_err(input)?;
    let skin = Skin::new(&face);
    for (side, _) in SIDES {
        let ridge = curves::resolve(&face, &surface, side, &state.lines)?;
        told.insert(
            format!("rest.{side}"),
            ridge.line.iter().map(Vec3::to_array).collect::<Vec<_>>(),
        );
        fields.push(Field::new(&skin, &ridge, &d));
        if cheek_lift {
            if let Some(delta) = skin.cheek(&ridge, &d) {
                targets.insert(format!("cheek.squint.{side}"), delta);
            } else {
                warnings.push(format!(
                    "Skipped cheek.squint.{side}. Set eye.{side}.outer and nose.{side}.wing or nose.tip landmarks."
                ));
            }
        }
        ridges.push(ridge);
    }
    if let (Some(left), Some(right)) = (targets.get("cheek.squint.L"), targets.get("cheek.squint.R")) {
        targets.insert(
            "cheek.squint".into(),
            left.iter().zip(right).map(|(a, b)| *a + *b).collect(),
        );
    }
    for ridge in &ridges {
        curves::tag(&mut face, &surface, ridge);
    }
    for name in &protocol().expressions.controls["brow"] {
        let (base, side) = parted(name);
        let pose = &config.poses[base];
        let mut shifts = vec![Vec3::ZERO; face.positions.len()];
        for field in fields.iter().filter(|f| side.is_none_or(|s| s == f.side)) {
            field.add(&mut shifts, pose, &d);
        }
        targets.insert(name.clone(), shifts);
    }
    let mut controls = BTreeMap::new();
    let expressions = targets.keys().cloned().collect();
    for (name, shifts) in targets {
        if face.morphs.iter().any(|(key, _)| *key == name) {
            warnings.push(format!("Kept the existing {name} morph."));
            continue;
        }
        let (morph, scale, limiting) = safe_morph(&face, &shifts, config.backoff)?;
        if scale < 1. {
            controls.insert(
                name.clone(),
                json!({"effective_scale": scale, "limiting_faces": limiting}),
            );
            warnings.push(format!(
                "Reduced {name} to {scale} of its motion to prevent a face reversal."
            ));
        }
        state.morphs.insert(name.clone());
        face.morphs.push((name, morph));
    }
    let mut report = json!({"controls":controls,"design":state.design,"brows":told,"width_m":ridges[0].width});
    if !warnings.is_empty() {
        report["warnings"] = json!(warnings);
    }
    Ok((
        face,
        Rigged {
            expressions,
            report,
            known: state,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_reversing_fan_triangles_name_one_stable_polygon() {
        let id = u64::MAX - 1;
        let mesh = Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]].into(),
            indices: vec![[0, 1, 2], [0, 2, 3]].into(),
            polygon_sizes: Some(vec![4].into()),
            face_ids: Some(vec![id].into()),
            ..Mesh::default()
        };
        let shifts = [Vec3::ZERO, Vec3::ZERO, -Vec3::Y * 2., -Vec3::Y * 2.];
        let (_, scale, faces) = safe_morph(&mesh, &shifts, 0.5).expect("finite shifts");
        assert_eq!(scale, 0.25);
        assert_eq!(faces, BTreeSet::from([id]));
    }
}
