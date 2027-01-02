use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_kernel::{curves::reversals, field::geodesic::distances};
use kata_lib::{
    curve::{smoothstep, to_f32},
    intersect::{self_intersecting_faces, surface},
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
    fn new(skin: &Skin<'_>, ridge: &Ridge, mid_x: f32, design: &Design) -> Self {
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
                let span = f64::from((start.x - mid_x).abs());
                let share = smoothstep(-span, span, f64::from(sign * (p[0] - mid_x)));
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

fn local_crossings(
    positions: &[[f32; 3]],
    local_indices: &[[u32; 3]],
    tri_moved: &[bool],
    rest_hits: &BTreeSet<[u32; 2]>,
) -> Vec<[u32; 2]> {
    let Some(skin) = surface(positions, local_indices) else {
        return Vec::new();
    };
    self_intersecting_faces(&skin, 0.)
        .crossing
        .into_iter()
        .filter(|pair| (tri_moved[pair[0] as usize] || tri_moved[pair[1] as usize]) && !rest_hits.contains(pair))
        .collect()
}

struct LocalScope {
    orig: Vec<usize>,
    indices: Vec<[u32; 3]>,
    tri_moved: Vec<bool>,
    rest_hits: BTreeSet<[u32; 2]>,
}

fn local_scope(face: &Mesh, shifts: &[Vec3], moved: &[bool]) -> LocalScope {
    let mut swept_min = Vec3::splat(f32::INFINITY);
    let mut swept_max = Vec3::splat(f32::NEG_INFINITY);
    for tri in face.indices.iter() {
        if tri.iter().any(|&v| moved[v as usize]) {
            for &v in tri {
                let p = Vec3::from(face.positions[v as usize]);
                let q = p + shifts[v as usize];
                swept_min = swept_min.min(p).min(q);
                swept_max = swept_max.max(p).max(q);
            }
        }
    }
    let mut orig = Vec::new();
    let mut indices = Vec::new();
    let mut tri_moved = Vec::new();
    for (idx, &tri) in face.indices.iter().enumerate() {
        let has_moved = tri.iter().any(|&v| moved[v as usize]);
        let mut t_min = Vec3::splat(f32::INFINITY);
        let mut t_max = Vec3::splat(f32::NEG_INFINITY);
        for &v in &tri {
            let p = Vec3::from(face.positions[v as usize]);
            t_min = t_min.min(p);
            t_max = t_max.max(p);
        }
        if has_moved || (t_max.cmpge(swept_min).all() && t_min.cmple(swept_max).all()) {
            orig.push(idx);
            indices.push(tri);
            tri_moved.push(has_moved);
        }
    }
    let rest_hits: BTreeSet<[u32; 2]> = surface(&face.positions, &indices).map_or_default(|skin| {
        self_intersecting_faces(&skin, 0.)
            .crossing
            .into_iter()
            .filter(|pair| tri_moved[pair[0] as usize] || tri_moved[pair[1] as usize])
            .collect()
    });
    LocalScope {
        orig,
        indices,
        tri_moved,
        rest_hits,
    }
}

const fn backoff_reason(had_reversal: bool, had_crossing: bool) -> &'static str {
    match (had_reversal, had_crossing) {
        (false, true) => "self-crossing",
        (true, true) => "reversal or self-crossing",
        _ => "reversal",
    }
}

fn safe_morph(face: &Mesh, shifts: &[Vec3], backoff: f32) -> Result<(Morph, f32, BTreeSet<u64>, &'static str), Error> {
    if shifts.iter().any(|v| !v.is_finite()) {
        return Err(input("brow motion is not finite, reduce the design scales"));
    }
    let moved: Vec<bool> = shifts.iter().map(|&v| v != Vec3::ZERO).collect();
    if !moved.iter().any(|&m| m) {
        return Ok((
            Morph {
                positions: vec![[0.; 3]; face.positions.len()].into(),
                normals: None,
            },
            1.,
            BTreeSet::new(),
            "reversal",
        ));
    }
    let scope = local_scope(face, shifts, &moved);
    let mut scale = 1.;
    let mut limiting = BTreeSet::new();
    let mut had_reversal = false;
    let mut had_crossing = false;
    let mut after = Mesh::default();
    let mut mid_positions = Vec::new();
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
            let mut crossings = local_crossings(&after.positions, &scope.indices, &scope.tri_moved, &scope.rest_hits);
            if crossings.is_empty() {
                mid_positions.clear();
                mid_positions.extend(
                    face.positions
                        .iter()
                        .zip(&delta)
                        .map(|(&p, &d)| (Vec3::from(p) + 0.5 * Vec3::from(d)).to_array()),
                );
                crossings = local_crossings(&mid_positions, &scope.indices, &scope.tri_moved, &scope.rest_hits);
            }
            if crossings.is_empty() {
                return Ok((
                    Morph {
                        positions: delta.into(),
                        normals: None,
                    },
                    scale,
                    limiting,
                    backoff_reason(had_reversal, had_crossing),
                ));
            }
            had_crossing = true;
            if limiting.is_empty() {
                let ids = face.triangle_face_ids();
                for [a, b] in crossings {
                    limiting.insert(ids[scope.orig[a as usize]]);
                    limiting.insert(ids[scope.orig[b as usize]]);
                }
            }
        } else {
            had_reversal = true;
            if limiting.is_empty() {
                let ids = face.triangle_face_ids();
                limiting.extend(reversed.into_iter().map(|(i, _)| ids[i]));
            }
        }
        scale *= backoff;
        if scale < 1e-4 {
            return Ok((
                Morph {
                    positions: vec![[0.; 3]; face.positions.len()].into(),
                    normals: None,
                },
                0.,
                limiting,
                backoff_reason(had_reversal, had_crossing),
            ));
        }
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
    let surface = Projector::new(&face, None).map_err(input)?;
    let skin = Skin::new(&face);
    let ridges: Vec<_> = SIDES
        .iter()
        .map(|&(side, _)| curves::resolve(&face, &surface, side, &state.lines))
        .collect::<Result<_, _>>()?;
    let mid_x = f32::midpoint(ridges[0].line[0].x, ridges[1].line[0].x);
    for ridge in &ridges {
        let side = ridge.side;
        told.insert(
            format!("rest.{side}"),
            ridge.line.iter().map(Vec3::to_array).collect::<Vec<_>>(),
        );
        fields.push(Field::new(&skin, ridge, mid_x, &d));
        if cheek_lift {
            if let Some(delta) = skin.cheek(ridge, &d) {
                targets.insert(format!("cheek.squint.{side}"), delta);
            } else {
                warnings.push(format!(
                    "Skipped cheek.squint.{side}. Set eye.{side}.outer and nose.{side}.wing or nose.tip landmarks."
                ));
            }
        }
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
        let (morph, scale, limiting, reason) = safe_morph(&face, &shifts, config.backoff)?;
        if scale < 1. {
            controls.insert(
                name.clone(),
                json!({"effective_scale": scale, "limiting_faces": limiting}),
            );
            warnings.push(format!(
                "Reduced {name} to {scale} of its motion to prevent a face {reason}."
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
        let (_, scale, faces, reason) = safe_morph(&mesh, &shifts, 0.5).expect("finite shifts");
        assert_eq!(scale, 0.25);
        assert_eq!(faces, BTreeSet::from([id]));
        assert_eq!(reason, "reversal");
    }

    #[test]
    fn self_crossing_without_reversal_backs_off_and_names_limiting_faces() {
        // Quad 0 (id=101) translates rigidly downward across stationary horizontal Quad 1 (id=202):
        // no triangle reverses its normal, yet the two quads intersect in 3D at full shift.
        let mesh = Mesh {
            positions: vec![
                [0., 0.01, -0.002],
                [0.01, 0.01, -0.002],
                [0.01, 0.02, 0.002],
                [0., 0.02, 0.002],
                [-0.005, 0.005, -0.005],
                [0.015, 0.005, -0.005],
                [0.015, 0.005, 0.005],
                [-0.005, 0.005, 0.005],
            ]
            .into(),
            indices: vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]].into(),
            polygon_sizes: Some(vec![4, 4].into()),
            face_ids: Some(vec![101, 202].into()),
            ..Mesh::default()
        };
        let down = Vec3::new(0., -0.01, 0.);
        let shifts = [down, down, down, down, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO];
        let (morph, scale, faces, reason) = safe_morph(&mesh, &shifts, 0.5).expect("finite shifts");
        assert!(scale > 0. && scale < 1., "expected backoff scale, got {scale}");
        assert_eq!(reason, "self-crossing");
        assert_eq!(faces, BTreeSet::from([101, 202]));
        let posed: Vec<_> = mesh
            .positions
            .iter()
            .zip(morph.positions.iter())
            .map(|(&p, &d)| (Vec3::from(p) + Vec3::from(d)).to_array())
            .collect();
        let skin = surface(&posed, &mesh.indices).expect("surface");
        assert_eq!(self_intersecting_faces(&skin, 0.).crossing, [] as [[u32; 2]; 0]);
    }
}
