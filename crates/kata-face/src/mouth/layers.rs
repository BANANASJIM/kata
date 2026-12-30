use std::collections::{BTreeMap, HashMap};
use std::f64::consts::FRAC_PI_2;

use glam::{DQuat, DVec2, DVec3};
use kata_model::{Column, Mesh, Morph, element_id, skin_columns};

use super::{
    data::{Design, LayersConfig, Tessellation},
    frame::MouthFrame,
    lips::chain_params,
    opening::MouthOpening,
};

/// All-quad mesh builder separating welded logical 3D points from UV-seam-split vertices.
///
/// Seam-split vertices share the logical point's stable `point_id`, smooth welded normal,
/// skinning weights, and morph deltas while carrying distinct per-island UVs.
struct QuadBuilder {
    tag: u64,
    points: Vec<DVec3>,
    skin: Vec<Vec<(u16, f32)>>,
    verts: Vec<(usize, DVec2)>,
    vert_map: HashMap<(usize, u32, u32), u32>,
    quads: Vec<[u32; 4]>,
}

impl QuadBuilder {
    fn new(tag: [u8; 8]) -> Self {
        Self {
            tag: u64::from_le_bytes(tag),
            points: Vec::new(),
            skin: Vec::new(),
            verts: Vec::new(),
            vert_map: HashMap::new(),
            quads: Vec::new(),
        }
    }

    fn push_point(&mut self, pos: DVec3, skin: Vec<(u16, f32)>) -> usize {
        let id = self.points.len();
        self.points.push(pos);
        self.skin.push(skin);
        id
    }

    fn intern_vert(&mut self, pt: usize, uv: DVec2) -> u32 {
        let uv32 = uv.as_vec2();
        let key = (pt, uv32.x.to_bits(), uv32.y.to_bits());
        if let Some(&vid) = self.vert_map.get(&key) {
            return vid;
        }
        let vid = u32::try_from(self.verts.len()).expect("mouth layer fits u32");
        self.verts.push((pt, uv));
        self.vert_map.insert(key, vid);
        vid
    }

    fn push_quad_uv(&mut self, pts: [usize; 4], uvs: [DVec2; 4]) {
        let a = self.intern_vert(pts[0], uvs[0]);
        let b = self.intern_vert(pts[1], uvs[1]);
        let c = self.intern_vert(pts[2], uvs[2]);
        let d = self.intern_vert(pts[3], uvs[3]);
        self.quads.push([a, b, c, d]);
    }

    fn finish(self, region_name: &str, logical_morphs: Vec<(String, Vec<[f32; 3]>)>) -> Mesh {
        let positions: Vec<[f32; 3]> = self
            .verts
            .iter()
            .map(|&(pt, _)| self.points[pt].as_vec3().to_array())
            .collect();
        // Flip V into image-space / glTF UV convention (v = 0 top, v = 1 bottom) so all triangles have positive
        // orientation under Kata's UV inspection (`tri_signed_area_2d >= 0`).
        let uvs: Vec<[f32; 2]> = self
            .verts
            .iter()
            .map(|&(_, uv)| [uv.x as f32, (1.0 - uv.y) as f32])
            .collect();

        let mut indices = Vec::with_capacity(self.quads.len() * 2);
        let mut welded_indices = Vec::with_capacity(self.quads.len() * 2);
        for &[a, b, c, d] in &self.quads {
            indices.push([a, b, c]);
            indices.push([a, c, d]);
            let [pa, pb, pc, pd] = [a, b, c, d].map(|v| u32::try_from(self.verts[v as usize].0).expect("fits u32"));
            welded_indices.push([pa, pb, pc]);
            welded_indices.push([pa, pc, pd]);
        }

        let welded_positions: Vec<[f32; 3]> = self.points.iter().map(|p| p.as_vec3().to_array()).collect();
        let welded_normals = kata_lib::mesh::vertex_normals(&welded_positions, &welded_indices);
        let normals: Vec<[f32; 3]> = self.verts.iter().map(|&(pt, _)| welded_normals[pt]).collect();

        let polygon_sizes: Column<u32> = vec![4_u32; self.quads.len()].into();
        let point_ids: Vec<u64> = self
            .verts
            .iter()
            .map(|&(pt, _)| element_id(&[self.tag, pt as u64]))
            .collect();
        let face_ids: Vec<u64> = self
            .quads
            .iter()
            .map(|q| {
                element_id(&[
                    self.tag,
                    point_ids[q[0] as usize],
                    point_ids[q[1] as usize],
                    point_ids[q[2] as usize],
                    point_ids[q[3] as usize],
                ])
            })
            .collect();

        let split_skin: Vec<Vec<(u16, f32)>> = self.verts.iter().map(|&(pt, _)| self.skin[pt].clone()).collect();
        let (joints, weights) = skin_columns(split_skin, 4);

        let morphs: Vec<(String, Morph)> = logical_morphs
            .into_iter()
            .map(|(name, pt_deltas)| {
                let deltas: Vec<[f32; 3]> = self.verts.iter().map(|&(pt, _)| pt_deltas[pt]).collect();
                (
                    name,
                    Morph {
                        positions: deltas.into(),
                        normals: None,
                    },
                )
            })
            .collect();

        let mut regions = BTreeMap::new();
        let all_tris: Column<u32> = (0..u32::try_from(indices.len()).expect("triangles fit u32")).collect();
        regions.insert(region_name.to_owned(), all_tris);

        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            polygon_sizes: Some(polygon_sizes),
            point_ids: Some(point_ids.into()),
            face_ids: Some(face_ids.into()),
            normals: Some(normals.into()),
            uvs: Some(uvs.into()),
            joints: Some(joints),
            weights: Some(weights),
            regions,
            morphs,
            ..Mesh::default()
        }
    }
}

/// Evaluate the effective jaw rotation angle for a face morph from lower-lip midpoint motion.
fn morph_jaw_angle(morph: &Morph, opening: &MouthOpening, frame: &MouthFrame) -> (f64, DVec3) {
    let mid_lo_v = opening.lower[opening.lower.len() / 2];
    let d_lo = DVec3::from(morph.positions[mid_lo_v].map(f64::from));
    let drop = (-d_lo.dot(frame.up)).max(0.0);
    let arm = (frame.lower_mid - frame.jaw_pivot).length().max(frame.width);
    let angle = (drop / arm).atan().min(0.45);
    let retract = (-d_lo.dot(frame.forward)).max(0.0);
    (angle, DVec3::new(0.0, drop, retract))
}

/// Sampled lip rim ring with linear interpolation weights back to `face` vertices.
struct RimSample {
    pos: DVec3,
    /// `(vertex_a, vertex_b, frac)` on `face`.
    source: (usize, usize, f64),
    is_lower: bool,
}

fn sample_lip_ring(face: &Mesh, opening: &MouthOpening, frame: &MouthFrame, cols: usize) -> Vec<RimSample> {
    let pos = |v: usize| DVec3::from(face.positions[v].map(f64::from));
    let up_pts: Vec<DVec3> = opening.upper.iter().map(|&v| pos(v)).collect();
    let lo_pts: Vec<DVec3> = opening.lower.iter().map(|&v| pos(v)).collect();
    let up_params = chain_params(&up_pts, frame.right);
    let lo_params = chain_params(&lo_pts, frame.right);

    let sample_chain = |ids: &[usize], pts: &[DVec3], params: &[f64], t: f64| -> (DVec3, (usize, usize, f64)) {
        let t = t.clamp(0.0, 1.0);
        let idx = params.partition_point(|&u| u <= t).clamp(1, params.len() - 1);
        let span = params[idx] - params[idx - 1];
        let f = if span > 1e-12 {
            ((t - params[idx - 1]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (pts[idx - 1].lerp(pts[idx], f), (ids[idx - 1], ids[idx], f))
    };

    // Total perimeter P = 2 * cols:
    // 0..=cols: upper lip from right corner (t=0) to left corner (t=1)
    // cols+1..2*cols: lower lip interior from left (t=(cols-1)/cols) back to right (t=1/cols)
    let mut ring = Vec::with_capacity(2 * cols);
    for i in 0..=cols {
        let t = i as f64 / cols as f64;
        let (p, src) = sample_chain(&opening.upper, &up_pts, &up_params, t);
        ring.push(RimSample {
            pos: p,
            source: src,
            is_lower: false,
        });
    }
    for i in 1..cols {
        let t = (cols - i) as f64 / cols as f64;
        let (p, src) = sample_chain(&opening.lower, &lo_pts, &lo_params, t);
        ring.push(RimSample {
            pos: p,
            source: src,
            is_lower: true,
        });
    }
    ring
}

fn signed_pow(x: f64, exp: f64) -> f64 {
    x.signum() * x.abs().powf(exp)
}

/// Mirror-average a perimeter ring (0..=c upper R->L, c+1..2c lower L->R) across local X=0.
fn symmetrize_collar_ring(ring: &mut [DVec3], c: usize) {
    for i in 0..=c / 2 {
        let j = c - i;
        if i == j {
            ring[i].x = 0.0;
        } else {
            let a = ring[i];
            let b = ring[j];
            let x = 0.5 * (b.x - a.x);
            let y = f64::midpoint(a.y, b.y);
            let z = f64::midpoint(a.z, b.z);
            ring[i] = DVec3::new(-x, y, z);
            ring[j] = DVec3::new(x, y, z);
        }
    }
    for i in 1..=c / 2 {
        let a_idx = c + i;
        let b_idx = 2 * c - i;
        if a_idx == b_idx {
            ring[a_idx].x = 0.0;
        } else {
            let a = ring[a_idx];
            let b = ring[b_idx];
            let x = 0.5 * (a.x - b.x);
            let y = f64::midpoint(a.y, b.y);
            let z = f64::midpoint(a.z, b.z);
            ring[a_idx] = DVec3::new(x, y, z);
            ring[b_idx] = DVec3::new(-x, y, z);
        }
    }
}

fn collar_inward(s: &RimSample, normals: &[[f32; 3]], frame: &MouthFrame) -> DVec3 {
    let (va, vb, f) = s.source;
    let n = DVec3::from(normals[va].map(f64::from))
        .lerp(DVec3::from(normals[vb].map(f64::from)), f)
        .normalize_or(frame.forward);
    DVec3::new(
        -n.dot(frame.right) * 0.35,
        -n.dot(frame.up) * 0.70,
        -n.dot(frame.forward).max(0.50),
    )
    .normalize()
}

fn compute_collar_local(
    face: &Mesh,
    opening: &MouthOpening,
    frame: &MouthFrame,
    d: &Design,
    rim: &[RimSample],
    c: usize,
) -> Vec<DVec3> {
    let normals = kata_lib::mesh::vertex_normals(&face.positions, &face.indices);
    let mut collar_local: Vec<DVec3> = rim
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let rise = (std::f64::consts::PI * i as f64 / c as f64).sin() * d.collar_vertical_trim;
            frame.to_local(s.pos)
                + collar_inward(s, &normals, frame) * d.cavity_inset
                + DVec3::new(0.0, rise, -d.collar_depth_trim)
        })
        .collect();
    if opening.is_symmetric {
        symmetrize_collar_ring(&mut collar_local, c);
    }
    // Keep upper collar vertices strictly above opposing lower collar vertices so tightly sealed
    // lips with opposing rim normals cannot invert the cavity vestibule behind the mouth slit.
    let base_sep = (d.seal_gap_m / frame.width).max(2e-3);
    for i in 1..c {
        let j = 2 * c - i;
        let taper = (std::f64::consts::PI * i as f64 / c as f64).sin().max(0.0).sqrt();
        let min_sep = base_sep * taper;
        if collar_local[i].y - collar_local[j].y < min_sep {
            let mid = f64::midpoint(collar_local[i].y, collar_local[j].y);
            collar_local[i].y = mid + 0.5 * min_sep;
            collar_local[j].y = mid - 0.5 * min_sep;
        }
    }
    collar_local
}

/// Build the closed, all-quad oral cavity pouch anchored behind the inner lip rim.
///
/// Normals point inward toward the oral chamber so it renders cleanly when viewed through the open mouth.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_cavity(
    face: &Mesh,
    opening: &MouthOpening,
    frame: &MouthFrame,
    d: &Design,
    cfg: &LayersConfig,
    tess: &Tessellation,
    head_joint: u16,
    jaw_joint: u16,
) -> Mesh {
    let c = tess.cavity_cols;
    let r_count = tess.cavity_rings;
    let p_count = 2 * c;
    let rim = sample_lip_ring(face, opening, frame, c);

    let mut qb = QuadBuilder::new(*b"m_cavity");
    let mut follow_meta: Vec<(usize, Option<usize>, f64)> = Vec::new();
    let collar_local = compute_collar_local(face, opening, frame, d, &rim, c);

    // Chamber cross-section strictly encloses upper teeth, lower teeth, and tongue with comfortable margins.
    let chamber_width = (0.5 * d.teeth_width + cfg.cavity_chamber_width_pad).max(cfg.cavity_chamber_width_min);
    let upper_teeth_top = cfg.teeth_upper_y_base + d.teeth_height;
    let lower_teeth_bot = -cfg.teeth_lower_y_top + cfg.teeth_lower_height_scale * d.teeth_height;
    let tongue_bot = -cfg.tongue_y_base + cfg.tongue_y_teeth_scale * d.teeth_height + 0.5 * d.tongue_thickness;
    let chamber_height_up = (upper_teeth_top + cfg.cavity_chamber_height_pad_up).max(cfg.cavity_chamber_height_min);
    let chamber_height_dn =
        (lower_teeth_bot.max(tongue_bot) + cfg.cavity_chamber_height_pad_dn).max(cfg.cavity_chamber_height_min);

    // Place the front vestibule flare (r = 1) strictly behind the collar and strictly in front of teeth_upper.
    let z_vest_mid = -(d.cavity_inset + cfg.cavity_vestibule_blend * (d.teeth_setback - d.cavity_inset).max(0.02));
    let z_back_ring = -(d.cavity_inset + d.cavity_depth);
    let chamber_rings = (r_count - 1).max(1) as f64;

    let mut rings: Vec<Vec<usize>> = Vec::with_capacity(r_count + 1);
    for r in 0..=r_count {
        let mut ring_ids = Vec::with_capacity(p_count);
        for (k, sample) in rim.iter().enumerate() {
            let col = collar_local[k];
            let theta = std::f64::consts::TAU * (k as f64 / p_count as f64);
            let (lx, ly, lz, jaw_w) = if r == 0 {
                (col.x, col.y, col.z, 0.0_f32)
            } else {
                let frac_chamber = (r - 1) as f64 / chamber_rings;
                let t_back = ((frac_chamber - cfg.cavity_rear_taper_start)
                    / (1.0 - cfg.cavity_rear_taper_start).max(1e-3))
                .clamp(0.0, 1.0);
                let back_taper = 1.0 + (d.cavity_back_scale - 1.0) * t_back * t_back;

                let sx = signed_pow(-theta.cos(), cfg.cavity_superellipse_exp);
                let sy = signed_pow(theta.sin(), cfg.cavity_superellipse_exp);
                let h = if sy >= 0.0 {
                    chamber_height_up
                } else {
                    chamber_height_dn
                };
                let arch_back = cfg.cavity_arch_curve * d.teeth_depth * sx * sx;
                let lower_recess = if sy < 0.0 { 0.55 * d.overbite * (-sy) } else { 0.0 };
                let z_front_ring = (z_vest_mid - arch_back - lower_recess)
                    .min(col.z - 0.005)
                    .max(z_back_ring + 0.08);
                let lz = z_front_ring + (z_back_ring - z_front_ring) * frac_chamber;

                let jaw_w = if sample.is_lower {
                    let s = (-theta.sin()).max(0.0);
                    s.powf(cfg.cavity_floor_exp).clamp(0.0, 1.0) as f32
                } else {
                    0.0
                };
                (sx * chamber_width * back_taper, sy * h * back_taper, lz, jaw_w)
            };

            let world = frame.to_world(DVec3::new(lx, ly, lz));
            let skin = if jaw_w > 1e-4 {
                vec![(head_joint, 1.0 - jaw_w), (jaw_joint, jaw_w)]
            } else {
                vec![(head_joint, 1.0)]
            };
            let pt = qb.push_point(world, skin);
            ring_ids.push(pt);
            follow_meta.push((r, Some(k), f64::from(jaw_w)));
        }
        rings.push(ring_ids);
    }

    // Barrel UV chart in [0.04, 0.96] x [0.04, 0.66], seam-split at k = 0 / k = p_count.
    // Quad winding [r,k], [r+1,k], [r+1,kn], [r,kn] has positive UV area when u increases with k and v decreases with r.
    let barrel_uv = |r: usize, k: usize| -> DVec2 {
        let u = 0.04 + 0.92 * (k as f64 / p_count as f64);
        let v = 0.66 - 0.62 * (r as f64 / r_count as f64);
        DVec2::new(u, v)
    };
    for r in 0..r_count {
        for k in 0..p_count {
            let kn = (k + 1) % p_count;
            let quad = [rings[r][k], rings[r + 1][k], rings[r + 1][kn], rings[r][kn]];
            let uvs = [
                barrel_uv(r, k),
                barrel_uv(r + 1, k),
                barrel_uv(r + 1, k + 1),
                barrel_uv(r, k + 1),
            ];
            // Mirror quad diagonals across X=0 so corner-to-vestibule triangulation is bilaterally symmetric.
            if (k % c) >= c / 2 {
                qb.push_quad_uv([quad[1], quad[2], quad[3], quad[0]], [uvs[1], uvs[2], uvs[3], uvs[0]]);
            } else {
                qb.push_quad_uv(quad, uvs);
            }
        }
    }

    append_cavity_rear_cap(
        &mut qb,
        &mut follow_meta,
        &rings[r_count],
        c,
        r_count,
        frame,
        d,
        cfg,
        head_joint,
        jaw_joint,
    );
    let morphs = build_cavity_morphs(face, opening, frame, d, cfg, &rim, &qb.points, &follow_meta);
    qb.finish("mouth.cavity", morphs)
}

#[allow(clippy::too_many_arguments)]
fn append_cavity_rear_cap(
    qb: &mut QuadBuilder,
    follow_meta: &mut Vec<(usize, Option<usize>, f64)>,
    back_ring: &[usize],
    c: usize,
    r_count: usize,
    frame: &MouthFrame,
    d: &Design,
    cfg: &LayersConfig,
    head_joint: u16,
    jaw_joint: u16,
) {
    let nx = c - 2;
    let ny = 2_usize;
    let mut grid = vec![vec![0_usize; ny + 1]; nx + 1];
    grid[0][1] = back_ring[0];
    for ix in 0..=nx {
        grid[ix][2] = back_ring[1 + ix];
    }
    grid[nx][1] = back_ring[c];
    for ix in 0..=nx {
        grid[nx - ix][0] = back_ring[c + 1 + ix];
    }

    let rear_z = -d.cavity_inset - d.cavity_depth * (1.0 + cfg.cavity_rear_cap_depth);
    for ix in 1..nx {
        let top_p = qb.points[grid[ix][2]];
        let bot_p = qb.points[grid[ix][0]];
        let mid_loc = frame.to_local(top_p.midpoint(bot_p));
        let u_frac = ix as f64 / nx as f64;
        let dome = (std::f64::consts::PI * u_frac).sin();
        let world = frame.to_world(DVec3::new(
            mid_loc.x,
            mid_loc.y,
            rear_z - cfg.cavity_rear_dome_depth * dome * d.cavity_depth,
        ));
        let jaw_w = (0.45 * dome) as f32;
        let skin = if jaw_w > 1e-4 {
            vec![(head_joint, 1.0 - jaw_w), (jaw_joint, jaw_w)]
        } else {
            vec![(head_joint, 1.0)]
        };
        let pt = qb.push_point(world, skin);
        grid[ix][1] = pt;
        follow_meta.push((r_count + 1, None, f64::from(jaw_w)));
    }

    // Disjoint rear-cap UV island in [0.08, 0.92] x [0.72, 0.96].
    let cap_uv = |gx: usize, gy: usize| -> DVec2 {
        let u = 0.08 + 0.84 * (gx as f64 / nx as f64);
        let v = 0.72 + 0.24 * (gy as f64 / ny as f64);
        DVec2::new(u, v)
    };
    for gx in 0..nx {
        for gy in 0..ny {
            qb.push_quad_uv(
                [grid[gx][gy], grid[gx + 1][gy], grid[gx + 1][gy + 1], grid[gx][gy + 1]],
                [
                    cap_uv(gx, gy),
                    cap_uv(gx + 1, gy),
                    cap_uv(gx + 1, gy + 1),
                    cap_uv(gx, gy + 1),
                ],
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_cavity_morphs(
    face: &Mesh,
    opening: &MouthOpening,
    frame: &MouthFrame,
    d: &Design,
    cfg: &LayersConfig,
    rim: &[RimSample],
    positions: &[DVec3],
    follow_meta: &[(usize, Option<usize>, f64)],
) -> Vec<(String, Vec<[f32; 3]>)> {
    let rest_normals = kata_lib::mesh::vertex_normals(&face.positions, &face.indices);
    let mut morphs = Vec::new();
    for (name, face_morph) in &face.morphs {
        let (jaw_angle, _) = morph_jaw_angle(face_morph, opening, frame);
        let jaw_rot = DQuat::from_axis_angle(frame.right, jaw_angle * cfg.cavity_jaw_gain);

        let rim_deltas: Vec<DVec3> = rim
            .iter()
            .map(|s| {
                let (va, vb, f) = s.source;
                let da = DVec3::from(face_morph.positions[va].map(f64::from));
                let db = DVec3::from(face_morph.positions[vb].map(f64::from));
                da.lerp(db, f)
            })
            .collect();

        let mut deltas = vec![[0.0_f32; 3]; positions.len()];
        let posed_face_pos: Vec<[f32; 3]> = face
            .positions
            .iter()
            .zip(face_morph.positions.iter())
            .map(|(p, d)| [p[0] + d[0], p[1] + d[1], p[2] + d[2]])
            .collect();
        let posed_normals = kata_lib::mesh::vertex_normals(&posed_face_pos, &face.indices);
        let mut collar_dn_local: Vec<DVec3> = rim
            .iter()
            .map(|s| {
                (collar_inward(s, &posed_normals, frame) - collar_inward(s, &rest_normals, frame))
                    * d.cavity_inset
                    * frame.width
            })
            .collect();
        if opening.is_symmetric {
            symmetrize_collar_ring(&mut collar_dn_local, rim.len() / 2);
        }

        for (vid, (&pos, &(ring_idx, rim_idx, jaw_w))) in positions.iter().zip(follow_meta).enumerate() {
            let d_vec = if ring_idx == 0 {
                rim_idx.map_or(DVec3::ZERO, |k| {
                    let rd = rim_deltas[k];
                    let dn_loc = collar_dn_local[k];
                    let dn_world = frame.right * dn_loc.x + frame.up * dn_loc.y + frame.forward * dn_loc.z;
                    rd + dn_world
                })
            } else if jaw_w > 0.0 && jaw_angle > 1e-6 {
                let rotated = frame.jaw_pivot + jaw_rot * (pos - frame.jaw_pivot);
                (rotated - pos) * jaw_w
            } else {
                DVec3::ZERO
            };
            deltas[vid] = d_vec.as_vec3().to_array();
        }
        morphs.push((name.clone(), deltas));
    }
    morphs
}

/// Build a closed, all-quad stylized U-shaped dental arch (`upper = true` or `false`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_teeth(
    face: &Mesh,
    opening: &MouthOpening,
    frame: &MouthFrame,
    d: &Design,
    cfg: &LayersConfig,
    tess: &Tessellation,
    upper: bool,
    joint_id: u16,
) -> Mesh {
    let cols = tess.teeth_cols;
    let rows = tess.teeth_rows;
    let tag = if upper { *b"m_teethu" } else { *b"m_teethl" };
    let region = if upper {
        "mouth.teeth_upper"
    } else {
        "mouth.teeth_lower"
    };
    let mut qb = QuadBuilder::new(tag);

    let width_scale = if upper { 1.0 } else { cfg.teeth_lower_width_scale };
    let half_w = 0.5 * d.teeth_width * width_scale;
    let arch_depth = d.teeth_depth * (if upper { 1.0 } else { cfg.teeth_lower_depth_scale });
    let thick = d.teeth_thickness.min(half_w * 0.45);
    let z_front = -(d.teeth_setback + if upper { 0.0 } else { d.overbite });
    let height = d.teeth_height * (if upper { 1.0 } else { cfg.teeth_lower_height_scale });
    let (y_bottom_base, y_top_base) = if upper {
        (cfg.teeth_upper_y_base, cfg.teeth_upper_y_base + height)
    } else {
        (cfg.teeth_lower_y_top - height, cfg.teeth_lower_y_top)
    };

    let mut front = vec![vec![0_usize; rows + 1]; cols + 1];
    let mut back = vec![vec![0_usize; rows + 1]; cols + 1];

    for c in 0..=cols {
        let u = 2.0 * (c as f64 / cols as f64) - 1.0;
        let theta = u * FRAC_PI_2 * 0.92;
        let (sx, cx) = theta.sin_cos();
        let x_out = half_w * sx;
        let z_out = z_front - arch_depth * (1.0 - cx);
        let (inward_x, inward_z) = (-sx, -cx);
        let (x_in, z_in) = (x_out + inward_x * thick, z_out + inward_z * thick);

        let rear_taper = 1.0 - 0.18 * u * u;
        let canine = if upper && d.fang_drop > 0.0 {
            let peak = ((-(u.abs() - 0.42).powi(2)) / (2.0 * 0.09_f64.powi(2))).exp();
            d.fang_drop * peak
        } else {
            0.0
        };
        let (y0, y1) = if upper {
            (
                y_bottom_base - canine,
                y_bottom_base + (y_top_base - y_bottom_base) * rear_taper,
            )
        } else {
            (y_top_base - (y_top_base - y_bottom_base) * rear_taper, y_top_base)
        };

        for r in 0..=rows {
            let v_frac = r as f64 / rows as f64;
            let y = y0 + (y1 - y0) * v_frac;
            let bite_bevel = if upper {
                (1.0 - v_frac).powi(2) * 0.18 * thick
            } else {
                v_frac.powi(2) * 0.18 * thick
            };
            let pf = frame.to_world(DVec3::new(
                x_out + inward_x * bite_bevel,
                y,
                z_out + inward_z * bite_bevel,
            ));
            let pb = frame.to_world(DVec3::new(x_in, y, z_in));
            front[c][r] = qb.push_point(pf, vec![(joint_id, 1.0)]);
            back[c][r] = qb.push_point(pb, vec![(joint_id, 1.0)]);
        }
    }

    append_teeth_quads(&mut qb, &front, &back, cols, rows);

    let morphs = if upper {
        Vec::new()
    } else {
        jaw_rotation_morphs(face, opening, frame, &qb.points, cfg.teeth_lower_jaw_gain)
    };
    qb.finish(region, morphs)
}

fn append_teeth_quads(qb: &mut QuadBuilder, front: &[Vec<usize>], back: &[Vec<usize>], cols: usize, rows: usize) {
    // Disjoint positively wound UV charts inside [0.04, 0.96]^2:
    // - Front wall:  [0.04, 0.96] x [0.04, 0.34]
    // - Back wall:   [0.04, 0.96] x [0.40, 0.70]
    // - Top band:    [0.04, 0.76] x [0.75, 0.83]
    // - Bottom band: [0.04, 0.76] x [0.88, 0.96]
    // - Right cap:   [0.80, 0.86] x [0.75, 0.96]
    // - Left cap:    [0.90, 0.96] x [0.75, 0.96]
    let fc = cols as f64;
    let fr = rows as f64;
    for c in 0..cols {
        let u0 = 0.04 + 0.92 * (c as f64 / fc);
        let u1 = 0.04 + 0.92 * ((c + 1) as f64 / fc);
        // Back wall runs c+1 -> c along +U so UV orientation stays positive.
        let bu0 = 0.96 - 0.92 * ((c + 1) as f64 / fc);
        let bu1 = 0.96 - 0.92 * (c as f64 / fc);
        for r in 0..rows {
            let v0 = 0.04 + 0.30 * (r as f64 / fr);
            let v1 = 0.04 + 0.30 * ((r + 1) as f64 / fr);
            qb.push_quad_uv(
                [front[c][r], front[c + 1][r], front[c + 1][r + 1], front[c][r + 1]],
                [
                    DVec2::new(u0, v0),
                    DVec2::new(u1, v0),
                    DVec2::new(u1, v1),
                    DVec2::new(u0, v1),
                ],
            );
            let bv0 = 0.40 + 0.30 * (r as f64 / fr);
            let bv1 = 0.40 + 0.30 * ((r + 1) as f64 / fr);
            qb.push_quad_uv(
                [back[c + 1][r], back[c][r], back[c][r + 1], back[c + 1][r + 1]],
                [
                    DVec2::new(bu0, bv0),
                    DVec2::new(bu1, bv0),
                    DVec2::new(bu1, bv1),
                    DVec2::new(bu0, bv1),
                ],
            );
        }
        let tu0 = 0.04 + 0.72 * (c as f64 / fc);
        let tu1 = 0.04 + 0.72 * ((c + 1) as f64 / fc);
        qb.push_quad_uv(
            [front[c][rows], front[c + 1][rows], back[c + 1][rows], back[c][rows]],
            [
                DVec2::new(tu0, 0.75),
                DVec2::new(tu1, 0.75),
                DVec2::new(tu1, 0.83),
                DVec2::new(tu0, 0.83),
            ],
        );
        qb.push_quad_uv(
            [back[c][0], back[c + 1][0], front[c + 1][0], front[c][0]],
            [
                DVec2::new(tu0, 0.88),
                DVec2::new(tu1, 0.88),
                DVec2::new(tu1, 0.96),
                DVec2::new(tu0, 0.96),
            ],
        );
    }
    for r in 0..rows {
        let ev0 = 0.75 + 0.21 * (r as f64 / fr);
        let ev1 = 0.75 + 0.21 * ((r + 1) as f64 / fr);
        qb.push_quad_uv(
            [back[0][r], front[0][r], front[0][r + 1], back[0][r + 1]],
            [
                DVec2::new(0.80, ev0),
                DVec2::new(0.86, ev0),
                DVec2::new(0.86, ev1),
                DVec2::new(0.80, ev1),
            ],
        );
        qb.push_quad_uv(
            [front[cols][r], back[cols][r], back[cols][r + 1], front[cols][r + 1]],
            [
                DVec2::new(0.90, ev0),
                DVec2::new(0.96, ev0),
                DVec2::new(0.96, ev1),
                DVec2::new(0.90, ev1),
            ],
        );
    }
}

pub(super) fn jaw_rotation(morph: &Morph, opening: &MouthOpening, frame: &MouthFrame, gain: f64) -> DQuat {
    let (angle, _) = morph_jaw_angle(morph, opening, frame);
    if angle <= 1e-6 {
        DQuat::IDENTITY
    } else {
        DQuat::from_axis_angle(frame.right, angle * gain)
    }
}

fn jaw_rotation_morphs(
    face: &Mesh,
    opening: &MouthOpening,
    frame: &MouthFrame,
    positions: &[DVec3],
    gain: f64,
) -> Vec<(String, Vec<[f32; 3]>)> {
    face.morphs
        .iter()
        .map(|(name, face_morph)| {
            let rotation = jaw_rotation(face_morph, opening, frame, gain);
            let deltas: Vec<[f32; 3]> = positions
                .iter()
                .map(|&p| {
                    let arm = p - frame.jaw_pivot;
                    (rotation * arm - arm).as_vec3().to_array()
                })
                .collect();
            (name.clone(), deltas)
        })
        .collect()
}

/// Build a closed, all-quad stylized rounded tongue nestled cleanly inside the lower dental arch.
#[must_use]
pub fn build_tongue(
    face: &Mesh,
    opening: &MouthOpening,
    frame: &MouthFrame,
    d: &Design,
    cfg: &LayersConfig,
    tess: &Tessellation,
    jaw_joint: u16,
) -> Mesh {
    let nx = tess.tongue_cols;
    let nz = tess.tongue_rows;
    let ny = 2_usize;
    let mut qb = QuadBuilder::new(*b"m_tongue");

    // Ensure tongue fits strictly inside the lower dental arch width and behind its front inner wall.
    let max_half_w =
        0.5 * (d.teeth_width * cfg.teeth_lower_width_scale - 2.0 * d.teeth_thickness) * cfg.tongue_width_clearance;
    let half_w = (0.5 * d.tongue_width).min(max_half_w).max(0.05);
    let half_h = 0.5 * d.tongue_thickness;
    let z_tip = -(d
        .tongue_setback
        .max(d.teeth_setback + d.overbite + d.teeth_thickness + 0.04));
    let length = d.tongue_length.min((d.cavity_depth - (-z_tip) - 0.06).max(0.15));
    let y_center = cfg.tongue_y_base - d.teeth_height * cfg.tongue_y_teeth_scale;

    // Map topological box grid `(gx in 0..=nx, gy in 0..=ny, gz in 0..=nz)` boundary onto a smooth rounded tongue.
    let mut index_of: BTreeMap<(usize, usize, usize), usize> = BTreeMap::new();
    for gz in 0..=nz {
        let vz = gz as f64 / nz as f64; // 0 = front tip, 1 = rear root
        for gy in 0..=ny {
            let vy = 2.0 * (gy as f64 / ny as f64) - 1.0; // -1 = bottom, +1 = top
            for gx in 0..=nx {
                let is_surface = gx == 0 || gx == nx || gy == 0 || gy == ny || gz == 0 || gz == nz;
                if !is_surface {
                    continue;
                }
                let vx = 2.0 * (gx as f64 / nx as f64) - 1.0; // -1 = right, +1 = left
                // Rounded tongue tip & lateral silhouette using superellipse tapering.
                let tip_round = (1.0 - (1.0 - vz).powf(2.4)).sqrt().max(0.18);
                let edge_round = (1.0 - 0.35 * vy * vy).sqrt();
                let lx = vx * half_w * tip_round * edge_round;

                // Rounded vertical cross-section + subtle dorsal median sulcus groove.
                let side_taper = (1.0 - 0.72 * vx * vx).max(0.05).sqrt();
                let tip_taper = (1.0 - 0.65 * (1.0 - vz).powi(2)).max(0.25);
                let sulcus = if vy > 0.0 {
                    -0.16 * half_h * (-(vx / 0.25).powi(2)).exp() * (1.0 - 0.5 * vz)
                } else {
                    0.0
                };
                // Slight natural upward arch toward the back of the tongue.
                let arch_y = 0.025 * (vz * (1.0 - 0.4 * vz));
                let ly = y_center + arch_y + vy * half_h * side_taper * tip_taper + sulcus;

                let tip_curve = 0.14 * length * vx * vx * (1.0 - vz);
                let lz = z_tip - vz * length - tip_curve;

                let world = frame.to_world(DVec3::new(lx, ly, lz));
                let pt = qb.push_point(world, vec![(jaw_joint, 1.0)]);
                index_of.insert((gx, gy, gz), pt);
            }
        }
    }

    append_tongue_quads(&mut qb, &index_of, nx, ny, nz);

    let morphs = jaw_rotation_morphs(face, opening, frame, &qb.points, cfg.tongue_jaw_gain);
    qb.finish("mouth.tongue", morphs)
}

fn append_tongue_quads(
    qb: &mut QuadBuilder,
    index_of: &BTreeMap<(usize, usize, usize), usize>,
    nx: usize,
    ny: usize,
    nz: usize,
) {
    let v = |gx: usize, gy: usize, gz: usize| index_of[&(gx, gy, gz)];
    let fnx = nx as f64;
    let fny = ny as f64;
    let fnz = nz as f64;

    // Disjoint positively wound UV charts inside [0.04, 0.96]^2:
    // - Dorsal (+Y):  [0.04, 0.46] x [0.04, 0.66]
    // - Ventral (-Y): [0.54, 0.96] x [0.04, 0.66]
    // - Continuous side-skirt band (front -> left -> rear -> right, gy = 0..=ny): [0.04, 0.96] x [0.74, 0.94]
    for gx in 0..nx {
        let du0 = 0.04 + 0.42 * (gx as f64 / fnx);
        let du1 = 0.04 + 0.42 * ((gx + 1) as f64 / fnx);
        // Ventral face runs gx+1 -> gx along +U so UV orientation stays positive.
        let vu0 = 0.96 - 0.42 * ((gx + 1) as f64 / fnx);
        let vu1 = 0.96 - 0.42 * (gx as f64 / fnx);
        for gz in 0..nz {
            let v0 = 0.04 + 0.62 * (gz as f64 / fnz);
            let v1 = 0.04 + 0.62 * ((gz + 1) as f64 / fnz);
            qb.push_quad_uv(
                [
                    v(gx, ny, gz),
                    v(gx + 1, ny, gz),
                    v(gx + 1, ny, gz + 1),
                    v(gx, ny, gz + 1),
                ],
                [
                    DVec2::new(du0, v0),
                    DVec2::new(du1, v0),
                    DVec2::new(du1, v1),
                    DVec2::new(du0, v1),
                ],
            );
            qb.push_quad_uv(
                [v(gx + 1, 0, gz), v(gx, 0, gz), v(gx, 0, gz + 1), v(gx + 1, 0, gz + 1)],
                [
                    DVec2::new(vu0, v0),
                    DVec2::new(vu1, v0),
                    DVec2::new(vu1, v1),
                    DVec2::new(vu0, v1),
                ],
            );
        }
    }

    let perim = (2 * (nx + nz)) as f64;
    let skirt_uv = |step: usize, gy: usize| -> DVec2 {
        let u = 0.04 + 0.92 * (step as f64 / perim);
        let vy = 0.74 + 0.20 * (gy as f64 / fny);
        DVec2::new(u, vy)
    };
    let push_skirt = |qb: &mut QuadBuilder, step: usize, a_col: (usize, usize), b_col: (usize, usize)| {
        for gy in 0..ny {
            qb.push_quad_uv(
                [
                    v(a_col.0, gy, a_col.1),
                    v(b_col.0, gy, b_col.1),
                    v(b_col.0, gy + 1, b_col.1),
                    v(a_col.0, gy + 1, a_col.1),
                ],
                [
                    skirt_uv(step, gy),
                    skirt_uv(step + 1, gy),
                    skirt_uv(step + 1, gy + 1),
                    skirt_uv(step, gy + 1),
                ],
            );
        }
    };

    let mut step = 0_usize;
    for gx in 0..nx {
        push_skirt(qb, step, (gx, 0), (gx + 1, 0));
        step += 1;
    }
    for gz in 0..nz {
        push_skirt(qb, step, (nx, gz), (nx, gz + 1));
        step += 1;
    }
    for gx in (0..nx).rev() {
        push_skirt(qb, step, (gx + 1, nz), (gx, nz));
        step += 1;
    }
    for gz in (0..nz).rev() {
        push_skirt(qb, step, (0, gz + 1), (0, gz));
        step += 1;
    }
}
