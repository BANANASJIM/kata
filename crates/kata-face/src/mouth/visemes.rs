use std::collections::{BTreeMap, BTreeSet};

use glam::{DQuat, DVec3};
use kata_kernel::curves::reversals;
use kata_lib::intersect::{self_intersecting_faces, surface};
use kata_model::{Mesh, Morph};
use serde::Serialize;

use super::{
    data::{Data, Design, LipSpec, Lips, VisemeSpec},
    frame::MouthFrame,
    lips::{
        MouthField, REST, chain_params, enforce_non_crossing, eval_polyline, evaluate_lip_spec, measure_profile,
        report_lip_pair,
    },
    opening::MouthOpening,
};
use crate::Error;

/// Diagnostic measurements for one authored viseme or mouth expression.
#[derive(Clone, Debug, Serialize)]
pub struct VisemeMeasurement {
    pub opening_height_m: f64,
    pub opening_width_m: f64,
    pub lip_crossings: usize,
    pub self_intersections: usize,
    pub reversed_triangles: usize,
}

/// Result of synthesizing all mouth viseme & expression morphs.
pub struct AuthoredVisemes {
    pub warnings: Vec<String>,
    pub made: BTreeSet<String>,
    pub kept: Vec<String>,
    pub told: BTreeMap<String, LipSpec>,
    pub measurements: BTreeMap<String, VisemeMeasurement>,
}

/// Compute target upper and lower rim positions for a parametric viseme specification.
fn parametric_targets(
    rest_up: &[DVec3],
    rest_lo: &[DVec3],
    frame: &MouthFrame,
    d: &Design,
    spec: &VisemeSpec,
    sealed_sep_ratio: f64,
    scale: f64,
) -> (Vec<DVec3>, Vec<DVec3>) {
    let u_params = chain_params(rest_up, frame.right);
    let l_params = chain_params(rest_lo, frame.right);
    let w = frame.width;
    let jaw_rot = DQuat::from_axis_angle(frame.right, (spec.jaw_deg * scale).to_radians());
    let sep = if spec.sealed {
        d.seal_gap_m.max(w * sealed_sep_ratio * scale)
    } else {
        d.seal_gap_m
    };

    let mut target_up = Vec::with_capacity(rest_up.len());
    for (&p, &t) in rest_up.iter().zip(&u_params) {
        let side = 2.0 * t - 1.0; // -1 at right corner, +1 at left corner
        let bell = (std::f64::consts::PI * t).sin().max(0.0).powf(spec.pinch);
        let corner_blend = 1.0 - bell;
        let dx = side * spec.corner_dx * scale * 0.5 * w;
        let dy = (spec.corner_dy * corner_blend + spec.upper_dy * bell) * scale * w;
        let dz = (spec.corner_dz * corner_blend + spec.upper_dz * bell) * scale * w;
        target_up.push(p + frame.right * dx + frame.up * dy + frame.forward * dz);
    }

    let mut target_lo = Vec::with_capacity(rest_lo.len());
    for (&p, &t) in rest_lo.iter().zip(&l_params) {
        let side = 2.0 * t - 1.0;
        let bell = (std::f64::consts::PI * t).sin().max(0.0).powf(spec.pinch);
        let corner_blend = 1.0 - bell;
        // Blend jaw-pivot arc rotation smoothly into the lower lip interior for anatomical depth travel.
        let jaw_pos = frame.jaw_pivot + jaw_rot * (p - frame.jaw_pivot);
        let jaw_delta = (jaw_pos - p) * (0.45 * bell);
        let dx = side * spec.corner_dx * scale * 0.5 * w;
        let dy = (spec.corner_dy * corner_blend + spec.lower_dy * bell) * scale * w;
        let dz = (spec.corner_dz * corner_blend + spec.lower_dz * bell) * scale * w;
        let q = if spec.sealed {
            // Move the sealed lower lip in lockstep with the opposing upper lip station so the
            // resting seal is preserved smoothly and scale -> 0 converges identically to rest.
            let opp_rest = eval_polyline(&u_params, rest_up, t);
            let opp_target = eval_polyline(&u_params, &target_up, t);
            p + (opp_target - opp_rest)
        } else {
            p + frame.right * dx + frame.up * dy + frame.forward * dz + jaw_delta
        };
        target_lo.push(q);
    }

    // Share exact corner vertices between upper and lower targets.
    let r_corner = target_up[0].midpoint(target_lo[0]);
    let l_corner = target_up[target_up.len() - 1].midpoint(target_lo[target_lo.len() - 1]);
    target_up[0] = r_corner;
    target_lo[0] = r_corner;
    *target_up.last_mut().expect("nonempty upper chain") = l_corner;
    *target_lo.last_mut().expect("nonempty lower chain") = l_corner;

    enforce_non_crossing(&mut target_up, &mut target_lo, frame, sep);
    (target_up, target_lo)
}

type EvaluatedPose = (Vec<[f32; 3]>, Vec<[f32; 3]>, super::lips::LipMeasurement, usize);

fn eval_shifts(face: &Mesh, opening: &MouthOpening, frame: &MouthFrame, shifts: Vec<[f32; 3]>) -> EvaluatedPose {
    let posed_positions: Vec<[f32; 3]> = face
        .positions
        .iter()
        .zip(&shifts)
        .map(|(p, s)| [p[0] + s[0], p[1] + s[1], p[2] + s[2]])
        .collect();

    let profile = measure_profile(&posed_positions, &face.indices, opening, frame);
    let posed_mesh = Mesh {
        positions: posed_positions.clone().into(),
        indices: face.indices.clone(),
        ..Mesh::default()
    };
    let reversed_triangles = reversals(face, &posed_mesh).len();
    (shifts, posed_positions, profile, reversed_triangles)
}

#[allow(clippy::too_many_arguments)]
fn eval_pose(
    face: &Mesh,
    field: &MouthField,
    opening: &MouthOpening,
    frame: &MouthFrame,
    rest_up: &[DVec3],
    rest_lo: &[DVec3],
    target_up: &[DVec3],
    target_lo: &[DVec3],
    relax: &kata_kernel::curves::Relaxation,
) -> EvaluatedPose {
    let upper_deltas: Vec<DVec3> = target_up.iter().zip(rest_up).map(|(&a, &b)| a - b).collect();
    let lower_deltas: Vec<DVec3> = target_lo.iter().zip(rest_lo).map(|(&a, &b)| a - b).collect();

    let delta = field.spread_and_relax(face, opening, frame, &upper_deltas, &lower_deltas, relax);
    let shifts: Vec<[f32; 3]> = delta.iter().map(|p| p.as_vec3().to_array()).collect();
    eval_shifts(face, opening, frame, shifts)
}

#[allow(clippy::too_many_arguments)]
fn solve_parametric_pose(
    face: &Mesh,
    field: &MouthField,
    opening: &MouthOpening,
    frame: &MouthFrame,
    d: &Design,
    data: &Data,
    rest_up: &[DVec3],
    rest_lo: &[DVec3],
    spec: &VisemeSpec,
) -> EvaluatedPose {
    let (target_up, target_lo) =
        parametric_targets(rest_up, rest_lo, frame, d, spec, data.motion.sealed_sep_ratio, 1.0);
    let mut best = eval_pose(
        face,
        field,
        opening,
        frame,
        rest_up,
        rest_lo,
        &target_up,
        &target_lo,
        &data.motion.relax,
    );
    if best.2.lip_crossings > 0 || best.2.self_intersections > 0 || best.3 > 0 {
        for scale in [0.85, 0.70, 0.55, 0.40, 0.25] {
            let (tu, tl) = parametric_targets(rest_up, rest_lo, frame, d, spec, data.motion.sealed_sep_ratio, scale);
            let cand = eval_pose(
                face,
                field,
                opening,
                frame,
                rest_up,
                rest_lo,
                &tu,
                &tl,
                &data.motion.relax,
            );
            let cand_issues = cand.2.lip_crossings + cand.2.self_intersections + cand.3;
            let best_issues = best.2.lip_crossings + best.2.self_intersections + best.3;
            if cand_issues < best_issues {
                best = cand;
            }
            if best.2.lip_crossings == 0 && best.2.self_intersections == 0 && best.3 == 0 {
                break;
            }
        }
    }
    if best.2.lip_crossings > 0 || best.2.self_intersections > 0 || best.3 > 0 {
        let base_shifts = best.0.clone();
        let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
        let mut clean: Option<EvaluatedPose> = None;
        for _ in 0..6 {
            let mid = f32::midpoint(lo, hi);
            let scaled: Vec<[f32; 3]> = base_shifts
                .iter()
                .map(|s| [s[0] * mid, s[1] * mid, s[2] * mid])
                .collect();
            let cand = eval_shifts(face, opening, frame, scaled);
            if cand.2.lip_crossings == 0 && cand.2.self_intersections == 0 && cand.3 == 0 {
                lo = mid;
                clean = Some(cand);
            } else {
                hi = mid;
            }
        }
        if let Some(cand) = clean {
            best = cand;
        }
    }
    best
}

fn crossing_warnings(face: &Mesh, frame: &MouthFrame, data: &Data, made: &BTreeSet<String>) -> Vec<String> {
    let ids = face.triangle_face_ids();
    let radius = frame.width * data.clearance.skin_zone_radius;
    let mut warnings = Vec::new();
    for (name, morph) in &face.morphs {
        if !made.contains(name) && !name.starts_with("mouth.") {
            continue;
        }
        for weight in data.motion.audit_weights {
            let positions: Vec<[f32; 3]> = face
                .positions
                .iter()
                .zip(morph.positions.iter())
                .map(|(p, d)| std::array::from_fn(|i| p[i] + weight * d[i]))
                .collect();
            let (rows, triangles): (Vec<_>, Vec<_>) = face
                .indices
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, tri)| {
                    tri.iter()
                        .any(|&v| DVec3::from(positions[v as usize].map(f64::from)).distance(frame.center) <= radius)
                })
                .unzip();
            if let Some(mesh) = surface(&positions, &triangles) {
                let hits = self_intersecting_faces(&mesh, 0.0).crossing;
                if !hits.is_empty() {
                    let faces: BTreeSet<_> = hits.iter().flatten().map(|&row| ids[rows[row as usize]]).collect();
                    warnings.push(format!(
                        "{name} at weight {weight} has {} self-intersections on face IDs {faces:?}",
                        hits.len()
                    ));
                }
            }
        }
    }
    warnings
}

/// Author all active VRM viseme & mouth expression morphs onto `face`, measuring geometry quality on each.
pub fn author(
    face: &mut Mesh,
    opening: &MouthOpening,
    frame: &MouthFrame,
    d: &Design,
    data: &Data,
    drawn: &Lips,
    keep_existing: bool,
) -> Result<AuthoredVisemes, Error> {
    let field = MouthField::build(face, opening, frame, d);
    let rest_pos: Vec<DVec3> = face.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
    let rest_up: Vec<DVec3> = opening.upper.iter().map(|&v| rest_pos[v]).collect();
    let rest_lo: Vec<DVec3> = opening.lower.iter().map(|&v| rest_pos[v]).collect();

    let mut made = BTreeSet::new();
    let mut kept = Vec::new();
    let mut told = BTreeMap::new();
    let mut measurements = BTreeMap::new();

    told.insert(REST.to_owned(), report_lip_pair(&face.positions, opening));

    // Collect ordered state names: bundled defaults (unless explicitly removed or already owned by face) + custom.
    let mut states: Vec<String> = data.visemes.keys().cloned().collect();
    for name in drawn.keys() {
        if name != REST && !states.contains(name) {
            states.push(name.clone());
        }
    }

    let existing_morphs: BTreeSet<String> = face.morphs.iter().map(|(n, _)| n.clone()).collect();

    for name in states {
        match drawn.get(&name) {
            Some(None) => {
                // Explicitly omitted by caller.
                face.morphs.retain(|(n, _)| n != &name);
                continue;
            }
            None if keep_existing && existing_morphs.contains(&name) => {
                // Preserve morphs the face already brought along unless explicitly overridden.
                kept.push(name.clone());
                continue;
            }
            _ => {}
        }

        let (shifts, posed_positions, profile, reversed_triangles) = if let Some(Some(custom)) = drawn.get(&name) {
            let (target_up, target_lo) = evaluate_lip_spec(&name, custom, &rest_up, &rest_lo, frame, d.seal_gap_m)?;
            eval_pose(
                face,
                &field,
                opening,
                frame,
                &rest_up,
                &rest_lo,
                &target_up,
                &target_lo,
                &data.motion.relax,
            )
        } else if let Some(spec) = data.visemes.get(&name) {
            solve_parametric_pose(face, &field, opening, frame, d, data, &rest_up, &rest_lo, spec)
        } else {
            continue;
        };

        told.insert(name.clone(), report_lip_pair(&posed_positions, opening));
        measurements.insert(
            name.clone(),
            VisemeMeasurement {
                opening_height_m: profile.opening_height_m,
                opening_width_m: profile.opening_width_m,
                lip_crossings: profile.lip_crossings,
                self_intersections: profile.self_intersections,
                reversed_triangles,
            },
        );

        face.morphs.retain(|(n, _)| n != &name);
        face.morphs.push((
            name.clone(),
            Morph {
                positions: shifts.into(),
                normals: None,
            },
        ));
        made.insert(name);
    }

    Ok(AuthoredVisemes {
        warnings: crossing_warnings(face, frame, data, &made),
        made,
        kept,
        told,
        measurements,
    })
}
