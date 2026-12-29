use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use glam::{DVec2, DVec3};
use kata_lib::intersect::{intersecting_faces, self_intersecting_faces, surface};
use kata_model::Mesh;
use serde::Serialize;

use super::{
    data::{ClearanceConfig, Design, Motion},
    frame::MouthFrame,
};

/// Pure per-pose clearance and crossing measurements (Decision 0009 compliant).
#[derive(Clone, Debug, Default, Serialize)]
pub struct PoseClearance {
    pub weight: f32,
    pub cavity_self_crossings: usize,
    pub teeth_upper_self_crossings: usize,
    pub teeth_lower_self_crossings: usize,
    pub tongue_self_crossings: usize,
    pub cavity_skin_crossings: usize,
    pub teeth_upper_skin_crossings: usize,
    pub teeth_lower_skin_crossings: usize,
    pub tongue_skin_crossings: usize,
    pub teeth_teeth_crossings: usize,
    pub tongue_teeth_crossings: usize,
    pub cavity_teeth_crossings: usize,
    pub cavity_tongue_crossings: usize,
    pub min_skin_clearance_m: f64,
    pub max_poke_through_m: f64,
}

/// Structured clearance report returned under `report["clearance"]`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ClearanceReport {
    pub poses: BTreeMap<String, PoseClearance>,
    pub total_crossings: usize,
    pub max_poke_through_m: f64,
    pub setback_applied_m: f64,
    pub poses_checked: Vec<String>,
}

/// Front-most Z hit of anterior, front-facing face skin at local XY point `xy` (in head coordinates via `frame`).
fn skin_z_at(skin_local: &[[DVec3; 3]], xy: DVec2, min_anterior_z: f64) -> Option<f64> {
    let mut hit: Option<f64> = None;
    for &[a, b, c] in skin_local {
        let ab = b.truncate() - a.truncate();
        let ac = c.truncate() - a.truncate();
        let det = ab.perp_dot(ac);
        // Reject degenerate and back-facing triangles (rear skull / underside of jaw).
        if det <= 1e-14 {
            continue;
        }
        let ap = xy - a.truncate();
        let u = ap.perp_dot(ac) / det;
        let v = ab.perp_dot(ap) / det;
        if u >= -1e-6 && v >= -1e-6 && u + v <= 1.0 + 1e-6 {
            let z = a.z + u * (b.z - a.z) + v * (c.z - a.z);
            if z > min_anterior_z {
                hit = Some(hit.map_or(z, |best| best.max(z)));
            }
        }
    }
    hit
}

#[derive(Clone, Copy)]
struct Pose<'a> {
    name: Option<&'a str>,
    weight: f32,
}

fn posed_positions(mesh: &Mesh, pose: Pose<'_>) -> Vec<[f32; 3]> {
    let Some(name) = pose.name else {
        return mesh.positions.to_vec();
    };
    let Some((_, morph)) = mesh.morphs.iter().find(|(n, _)| n == name) else {
        return mesh.positions.to_vec();
    };
    mesh.positions
        .iter()
        .zip(morph.positions.iter())
        .map(|(p, d)| std::array::from_fn(|i| p[i] + pose.weight * d[i]))
        .collect()
}

/// Collect anterior, front-facing face skin triangles in local mouth coordinates for setback and poke-through checks.
fn anterior_skin_triangles(
    face: &Mesh,
    pos: &[[f32; 3]],
    frame: &MouthFrame,
    d: &Design,
    cfg: &ClearanceConfig,
) -> Vec<[DVec3; 3]> {
    let radius = frame.width * cfg.skin_zone_radius;
    let min_anterior_z = -(d.cavity_inset + d.cavity_depth * cfg.anterior_depth_factor);
    let mut out = Vec::new();
    for &tri in face.indices.iter() {
        let world = tri.map(|v| DVec3::from(pos[v as usize].map(f64::from)));
        if !world.iter().any(|p| p.distance(frame.center) <= radius) {
            continue;
        }
        let local = world.map(|p| frame.to_local(p));
        let n = (local[1] - local[0]).cross(local[2] - local[0]);
        let n_len = n.length();
        if n_len <= 1e-14 || (n.z / n_len) <= cfg.anterior_normal_min_z {
            continue;
        }
        let centroid_z = (local[0].z + local[1].z + local[2].z) / 3.0;
        if centroid_z <= min_anterior_z {
            continue;
        }
        out.push(local);
    }
    out
}

/// Collect all face triangles (front and back) overlapping the mouth and posed oral layer bounding box.
fn crossing_zone_triangles(
    face: &Mesh,
    fpos: &[[f32; 3]],
    frame: &MouthFrame,
    cfg: &ClearanceConfig,
    layer_positions: &[&[[f32; 3]]],
) -> Vec<[u32; 3]> {
    let pad = frame.width * 0.25;
    let radius = frame.width * cfg.skin_zone_radius;
    let mut lo = frame.center - DVec3::splat(radius);
    let mut hi = frame.center + DVec3::splat(radius);
    for lpos in layer_positions {
        for &p in *lpos {
            let v = DVec3::from(p.map(f64::from));
            lo = lo.min(v - DVec3::splat(pad));
            hi = hi.max(v + DVec3::splat(pad));
        }
    }
    face.indices
        .iter()
        .copied()
        .filter(|tri| {
            let mut t_lo = DVec3::splat(f64::INFINITY);
            let mut t_hi = DVec3::splat(f64::NEG_INFINITY);
            for &v in tri {
                let p = DVec3::from(fpos[v as usize].map(f64::from));
                t_lo = t_lo.min(p);
                t_hi = t_hi.max(p);
            }
            t_hi.x >= lo.x && t_lo.x <= hi.x && t_hi.y >= lo.y && t_lo.y <= hi.y && t_hi.z >= lo.z && t_lo.z <= hi.z
        })
        .collect()
}

fn recompute_welded_normals(mesh: &mut Mesh) {
    let Some(ids) = mesh.point_ids.as_ref() else {
        mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));
        return;
    };
    let mut id_to_logical: HashMap<u64, u32> = HashMap::with_capacity(ids.len());
    let mut welded_pos = Vec::new();
    let mut vert_to_logical = Vec::with_capacity(ids.len());
    for (v, &pid) in ids.iter().enumerate() {
        let logical = *id_to_logical.entry(pid).or_insert_with(|| {
            let idx = u32::try_from(welded_pos.len()).expect("fits u32");
            welded_pos.push(mesh.positions[v]);
            idx
        });
        vert_to_logical.push(logical);
    }
    let welded_idx: Vec<[u32; 3]> = mesh
        .indices
        .iter()
        .map(|tri| tri.map(|v| vert_to_logical[v as usize]))
        .collect();
    let welded_normals = kata_lib::mesh::vertex_normals(&welded_pos, &welded_idx);
    let split_normals: Vec<[f32; 3]> = vert_to_logical.iter().map(|&l| welded_normals[l as usize]).collect();
    mesh.normals = Some(split_normals.into());
}

type PosedRole<'a> = (Vec<[f32; 3]>, &'a [[u32; 3]]);

/// Adjust oral layers behind exterior face skin and audit clearance across rest and visemes.
pub fn verify_and_adjust(
    face: &Mesh,
    frame: &MouthFrame,
    d: &Design,
    cfg: &ClearanceConfig,
    layers: &mut BTreeMap<String, Mesh>,
    motion: &Motion,
) -> ClearanceReport {
    let mut poses = vec![Pose {
        name: None,
        weight: 0.0,
    }];
    for (name, _) in &face.morphs {
        poses.extend(motion.audit_weights.map(|weight| Pose {
            name: Some(name),
            weight,
        }));
    }
    let skin_local_per_pose: Vec<Vec<[DVec3; 3]>> = poses
        .iter()
        .map(|pose| {
            let fpos = posed_positions(face, *pose);
            anterior_skin_triangles(face, &fpos, frame, d, cfg)
        })
        .collect();

    let setback_applied_m = apply_skin_setback(
        frame,
        d,
        cfg,
        layers,
        &poses,
        &skin_local_per_pose,
        motion.clearance_iters,
    );
    audit_clearance(
        face,
        frame,
        d,
        cfg,
        layers,
        &poses,
        &skin_local_per_pose,
        setback_applied_m,
    )
}

/// Identify open boundary (lip collar) vertices of `cavity` topologically on welded logical point IDs.
fn cavity_collar_mask(mesh: &Mesh) -> Vec<bool> {
    let n = mesh.positions.len();
    let logical: Vec<u64> = mesh
        .point_ids
        .as_ref()
        .map_or_else(|| (0..n as u64).collect(), |ids| ids.to_vec());
    let mut edge_counts: HashMap<(u64, u64), usize> = HashMap::new();
    for tri in mesh.indices.iter() {
        for k in 0..3 {
            let a = logical[tri[k] as usize];
            let b = logical[tri[(k + 1) % 3] as usize];
            if a != b {
                let key = if a < b { (a, b) } else { (b, a) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
    }
    let mut boundary_ids = std::collections::HashSet::new();
    for (&(a, b), &count) in &edge_counts {
        if count == 1 {
            boundary_ids.insert(a);
            boundary_ids.insert(b);
        }
    }
    logical.iter().map(|id| boundary_ids.contains(id)).collect()
}

#[allow(clippy::too_many_arguments)]
fn measure_layer_needed_back(
    role: &str,
    mesh: &Mesh,
    frame: &MouthFrame,
    cfg: &ClearanceConfig,
    poses: &[Pose<'_>],
    skin_local_per_pose: &[Vec<[DVec3; 3]>],
    cavity_is_collar: &[bool],
    margin_local: f64,
    min_anterior_z: f64,
) -> Vec<f64> {
    let mut needed_back = vec![0.0_f64; mesh.positions.len()];
    for (pose, skin_local) in poses.iter().zip(skin_local_per_pose) {
        let lpos = posed_positions(mesh, *pose);
        for (i, &p) in lpos.iter().enumerate() {
            let loc = frame.to_local(DVec3::from(p.map(f64::from)));
            if let Some(z_skin) = skin_z_at(skin_local, loc.truncate(), min_anterior_z) {
                let gap = z_skin - loc.z;
                let is_collar = role == "cavity" && cavity_is_collar[i];
                let req = if is_collar {
                    margin_local * cfg.collar_margin_scale
                } else {
                    margin_local
                };
                if gap < req {
                    needed_back[i] = needed_back[i].max(req - gap);
                }
            }
        }
        // Sample cavity triangle edge midpoints and centroids so convex chin curves cannot slice
        // through vestibule triangles whose endpoints barely clear.
        if role == "cavity" {
            for tri in mesh.indices.iter() {
                let ids = tri.map(|v| v as usize);
                let pts = ids.map(|v| DVec3::from(lpos[v].map(f64::from)));
                let samples = [
                    pts[0].midpoint(pts[1]),
                    pts[1].midpoint(pts[2]),
                    pts[2].midpoint(pts[0]),
                    (pts[0] + pts[1] + pts[2]) / 3.0,
                ];
                let mut tri_deficit = 0.0_f64;
                for s in samples {
                    let loc = frame.to_local(s);
                    if let Some(z_skin) = skin_z_at(skin_local, loc.truncate(), min_anterior_z) {
                        let gap = z_skin - loc.z;
                        if gap < margin_local {
                            tri_deficit = tri_deficit.max(margin_local - gap);
                        }
                    }
                }
                if tri_deficit > 1e-7 {
                    for &v in &ids {
                        needed_back[v] = needed_back[v].max(tri_deficit);
                    }
                }
            }
        }
    }
    needed_back
}

#[allow(clippy::too_many_arguments)]
fn apply_skin_setback(
    frame: &MouthFrame,
    d: &Design,
    cfg: &ClearanceConfig,
    layers: &mut BTreeMap<String, Mesh>,
    poses: &[Pose<'_>],
    skin_local_per_pose: &[Vec<[DVec3; 3]>],
    iterations: usize,
) -> f64 {
    let margin_local = d.clearance_margin_m / frame.width;
    let min_anterior_z = -(d.cavity_inset + d.cavity_depth * cfg.anterior_depth_factor);
    let mut setback_applied_m = 0.0_f64;

    let cavity_is_collar: Vec<bool> = layers.get("cavity").map_or_else(Vec::new, cavity_collar_mask);

    for _ in 0..iterations {
        let mut rigid_push = 0.0_f64;
        let mut cavity_collar_push: Option<Vec<f64>> = None;

        for (role, mesh) in layers.iter() {
            let needed_back = measure_layer_needed_back(
                role,
                mesh,
                frame,
                cfg,
                poses,
                skin_local_per_pose,
                &cavity_is_collar,
                margin_local,
                min_anterior_z,
            );
            if role == "cavity" {
                let mut chamber_peak = 0.0_f64;
                let mut collar_only = vec![0.0_f64; needed_back.len()];
                for (i, &need) in needed_back.iter().enumerate() {
                    if cavity_is_collar[i] {
                        collar_only[i] = need;
                    } else {
                        chamber_peak = chamber_peak.max(need);
                    }
                }
                rigid_push = rigid_push.max(chamber_peak);
                if collar_only.iter().any(|&v| v > 1e-7) {
                    cavity_collar_push = Some(collar_only);
                }
            } else {
                let peak = needed_back.iter().copied().fold(0.0_f64, f64::max);
                rigid_push = rigid_push.max(peak);
            }
        }

        let mut iter_push_m = 0.0_f64;
        // Coordinated rigid shift preserves exact anatomical front-to-back ordering across
        // cavity chamber, tongue, lower teeth, and upper teeth.
        if rigid_push > 1e-7 {
            let delta = frame.forward * (rigid_push * frame.width);
            for (role, mesh) in layers.iter_mut() {
                let positions = Arc::make_mut(&mut mesh.positions);
                if role == "cavity" {
                    for (i, p) in positions.iter_mut().enumerate() {
                        if !cavity_is_collar[i] {
                            let world = DVec3::from(p.map(f64::from)) - delta;
                            *p = world.as_vec3().to_array();
                        }
                    }
                    recompute_welded_normals(mesh);
                } else {
                    for p in positions.iter_mut() {
                        let world = DVec3::from(p.map(f64::from)) - delta;
                        *p = world.as_vec3().to_array();
                    }
                }
            }
            iter_push_m = iter_push_m.max(rigid_push * frame.width);
        }

        if let Some(collar_only) = cavity_collar_push
            && let Some(cavity) = layers.get_mut("cavity")
        {
            let mut synced = collar_only;
            if let Some(ids) = cavity.point_ids.as_ref() {
                let mut by_id: HashMap<u64, f64> = HashMap::new();
                for (&pid, &push) in ids.iter().zip(&synced) {
                    let entry = by_id.entry(pid).or_insert(0.0);
                    *entry = entry.max(push);
                }
                for (&pid, push) in ids.iter().zip(&mut synced) {
                    *push = by_id[&pid];
                }
            }
            let mut collar_peak = 0.0_f64;
            let positions = Arc::make_mut(&mut cavity.positions);
            for (i, p) in positions.iter_mut().enumerate() {
                let push = synced[i];
                if push > 1e-7 {
                    let world = DVec3::from(p.map(f64::from)) - frame.forward * (push * frame.width);
                    *p = world.as_vec3().to_array();
                    collar_peak = collar_peak.max(push);
                }
            }
            if collar_peak > 1e-7 {
                recompute_welded_normals(cavity);
                iter_push_m = iter_push_m.max(collar_peak * frame.width);
            }
        }

        setback_applied_m += iter_push_m;
        if iter_push_m < 1e-6 {
            break;
        }
    }
    setback_applied_m
}

#[allow(clippy::too_many_arguments)]
fn audit_clearance(
    face: &Mesh,
    frame: &MouthFrame,
    d: &Design,
    cfg: &ClearanceConfig,
    layers: &BTreeMap<String, Mesh>,
    poses: &[Pose<'_>],
    skin_local_per_pose: &[Vec<[DVec3; 3]>],
    setback_applied_m: f64,
) -> ClearanceReport {
    let min_anterior_z = -(d.cavity_inset + d.cavity_depth * cfg.anterior_depth_factor);
    let mut report = ClearanceReport {
        setback_applied_m,
        ..ClearanceReport::default()
    };

    for (pose, skin_local) in poses.iter().zip(skin_local_per_pose) {
        let label = match pose.name {
            None => "rest".to_owned(),
            Some(name) if pose.weight == 1.0 => name.to_owned(),
            Some(name) => format!("{name}@{}", pose.weight),
        };
        let fpos = posed_positions(face, *pose);

        let posed_roles: BTreeMap<&str, PosedRole<'_>> = layers
            .iter()
            .map(|(role, m)| (role.as_str(), (posed_positions(m, *pose), m.indices.as_ref())))
            .collect();
        let layer_pos_refs: Vec<&[[f32; 3]]> = posed_roles.values().map(|(lp, _)| lp.as_slice()).collect();
        let ftris = crossing_zone_triangles(face, &fpos, frame, cfg, &layer_pos_refs);

        let mut min_clear = f64::INFINITY;
        let mut max_poke = 0.0_f64;
        for (lpos, _) in posed_roles.values() {
            for &p in lpos {
                let loc = frame.to_local(DVec3::from(p.map(f64::from)));
                if let Some(z_skin) = skin_z_at(skin_local, loc.truncate(), min_anterior_z) {
                    let gap_m = (z_skin - loc.z) * frame.width;
                    min_clear = min_clear.min(gap_m);
                    if gap_m < 0.0 {
                        max_poke = max_poke.max(-gap_m);
                    }
                }
            }
        }
        if !min_clear.is_finite() {
            min_clear = 0.0;
        }

        let mut surfaces: BTreeMap<_, _> = posed_roles
            .iter()
            .filter_map(|(&role, (positions, indices))| Some((role, surface(positions, indices)?)))
            .collect();
        if let Some(skin) = surface(&fpos, &ftris) {
            surfaces.insert("skin", skin);
        }
        let pair_hits = |a: &str, b: &str| match (surfaces.get(a), surfaces.get(b)) {
            (Some(first), Some(second)) => intersecting_faces(first, second, 0.0).crossing.len(),
            _ => 0,
        };
        let self_hits = |role: &str| {
            surfaces
                .get(role)
                .map_or(0, |layer| self_intersecting_faces(layer, 0.0).crossing.len())
        };
        let cavity_self_crossings = self_hits("cavity");
        let teeth_upper_self_crossings = self_hits("teeth_upper");
        let teeth_lower_self_crossings = self_hits("teeth_lower");
        let tongue_self_crossings = self_hits("tongue");
        let cavity_skin = pair_hits("skin", "cavity");
        let upper_teeth_skin = pair_hits("skin", "teeth_upper");
        let lower_teeth_skin = pair_hits("skin", "teeth_lower");
        let tongue_skin = pair_hits("skin", "tongue");

        let teeth_teeth = pair_hits("teeth_upper", "teeth_lower");
        let tongue_teeth = pair_hits("tongue", "teeth_upper") + pair_hits("tongue", "teeth_lower");
        let cavity_teeth = pair_hits("cavity", "teeth_upper") + pair_hits("cavity", "teeth_lower");
        let cavity_tongue = pair_hits("cavity", "tongue");

        let pose_total = cavity_self_crossings
            + teeth_upper_self_crossings
            + teeth_lower_self_crossings
            + tongue_self_crossings
            + cavity_skin
            + upper_teeth_skin
            + lower_teeth_skin
            + tongue_skin
            + teeth_teeth
            + tongue_teeth
            + cavity_teeth
            + cavity_tongue;
        report.total_crossings += pose_total;
        report.max_poke_through_m = report.max_poke_through_m.max(max_poke);
        report.poses_checked.push(label.clone());
        report.poses.insert(
            label,
            PoseClearance {
                weight: pose.weight,
                cavity_self_crossings,
                teeth_upper_self_crossings,
                teeth_lower_self_crossings,
                tongue_self_crossings,
                cavity_skin_crossings: cavity_skin,
                teeth_upper_skin_crossings: upper_teeth_skin,
                teeth_lower_skin_crossings: lower_teeth_skin,
                tongue_skin_crossings: tongue_skin,
                teeth_teeth_crossings: teeth_teeth,
                tongue_teeth_crossings: tongue_teeth,
                cavity_teeth_crossings: cavity_teeth,
                cavity_tongue_crossings: cavity_tongue,
                min_skin_clearance_m: min_clear,
                max_poke_through_m: max_poke,
            },
        );
    }

    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mouth::data::data;
    use kata_model::Morph;

    #[test]
    fn cavity_folds_only_between_endpoints() {
        let data = data().expect("mouth data");
        let design = data.resolve(None, None).expect("defaults");
        let frame = MouthFrame {
            center: DVec3::ZERO,
            width: 1.,
            corner_r: -DVec3::X,
            corner_l: DVec3::X,
            upper_mid: DVec3::Y,
            lower_mid: -DVec3::Y,
            jaw_pivot: -DVec3::Z,
            right: DVec3::X,
            up: DVec3::Y,
            forward: DVec3::Z,
        };
        let face = Mesh {
            morphs: vec![(
                "open".to_owned(),
                Morph {
                    positions: Arc::default(),
                    normals: None,
                },
            )],
            ..Mesh::default()
        };
        let layer = Mesh {
            positions: vec![
                [-1., -1., 0.],
                [1., -1., 0.],
                [0., 1., 0.],
                [-0.25, 0., 1.75],
                [0.25, 0., 1.75],
                [0., 0., 2.25],
            ]
            .into(),
            indices: vec![[0, 1, 2], [3, 4, 5]].into(),
            morphs: vec![(
                "open".to_owned(),
                Morph {
                    positions: [[0.; 3]; 3].into_iter().chain([[0., 0., -4.]; 3]).collect(),
                    normals: None,
                },
            )],
            ..Mesh::default()
        };
        let mut layers = BTreeMap::from([("cavity".to_owned(), layer)]);
        let report = verify_and_adjust(&face, &frame, &design, &data.clearance, &mut layers, &data.motion);
        assert_eq!(report.poses["rest"].cavity_self_crossings, 0);
        assert_eq!(report.poses["open"].cavity_self_crossings, 0);
        assert_eq!(report.poses["open@0.5"].cavity_self_crossings, 1);
        assert_eq!(report.total_crossings, 1);
    }
}
