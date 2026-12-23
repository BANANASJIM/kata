//! Deterministic BFS quad-strip and quad-grid arc-length UV rectification.

use super::{PolyMesh, compute_hv_aligned_fraction, is_flipped_area, tri_signed_area_2d, validate_poly_mesh};
use glam::DVec3;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

const HV_REPORT_DEG: f64 = 10.0;

/// Major-axis selection policy for [`uv_rectify`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RectifyAxis {
    #[default]
    Longest,
    WorldY,
    EdgeLoop,
}

/// UV grid coordinate spacing policy for [`uv_rectify`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RectifySpacing {
    #[default]
    ArcLength,
    Uniform,
}

/// Configuration for [`uv_rectify`].
#[derive(Clone, Copy, Debug)]
pub struct UvRectifyOptions {
    pub axis: RectifyAxis,
    pub spacing: RectifySpacing,
    pub preserve_aspect: bool,
    pub handle_tri_tips: bool,
}

impl Default for UvRectifyOptions {
    fn default() -> Self {
        Self {
            axis: RectifyAxis::Longest,
            spacing: RectifySpacing::ArcLength,
            preserve_aspect: true,
            handle_tri_tips: true,
        }
    }
}

/// Quality metrics and diagnostics returned by [`uv_rectify`].
#[derive(Clone, Debug, Serialize)]
pub struct UvRectifyReport {
    pub rectified_islands: usize,
    pub rectified_quads: usize,
    pub rectified_tri_tips: usize,
    pub skipped_faces: usize,
    pub flipped_triangles: usize,
    pub hv_aligned_fraction: f64,
    pub needs_pack: bool,
    pub warnings: Vec<String>,
}

/// Per-corner UV coordinates and quality report produced by [`uv_rectify`].
#[derive(Clone, Debug)]
pub struct UvRectifyOutput {
    pub corner_uvs: Vec<[f32; 2]>,
    pub report: UvRectifyReport,
}

#[derive(Clone, Copy)]
struct EdgeLink {
    other_face: usize,
    other_edge: usize,
}

#[derive(Clone, Copy)]
struct QuadPlacement {
    rot: usize,
    gi: i32,
    gj: i32,
}

type IncidenceList = Vec<(usize, usize, bool)>;

fn build_selected_adjacency(
    poly: &PolyMesh<'_>,
    selected: &[bool],
    seam_set: &HashSet<(u32, u32)>,
) -> Vec<Vec<Option<EdgeLink>>> {
    let n_faces = poly.face_sizes.len();
    let mut incidences: HashMap<(u32, u32), IncidenceList> = HashMap::new();
    for f in 0..n_faces {
        if !selected[f] {
            continue;
        }
        let sz = poly.face_sizes[f] as usize;
        let start = poly.face_starts[f];
        for e in 0..sz {
            let u = poly.corners[start + e];
            let v = poly.corners[start + (e + 1) % sz];
            let key = (u.min(v), u.max(v));
            incidences.entry(key).or_default().push((f, e, u < v));
        }
    }

    let mut adj: Vec<Vec<Option<EdgeLink>>> = (0..n_faces).map(|f| vec![None; poly.face_sizes[f] as usize]).collect();
    for (key, list) in &incidences {
        if seam_set.contains(key) || list.len() != 2 {
            continue;
        }
        let (f0, e0, d0) = list[0];
        let (f1, e1, d1) = list[1];
        if f0 != f1 && d0 != d1 {
            adj[f0][e0] = Some(EdgeLink {
                other_face: f1,
                other_edge: e1,
            });
            adj[f1][e1] = Some(EdgeLink {
                other_face: f0,
                other_edge: e0,
            });
        }
    }
    adj
}

fn bfs_quad_grid(
    seed: usize,
    poly: &PolyMesh<'_>,
    adj: &[Vec<Option<EdgeLink>>],
    visited_quad: &mut [bool],
) -> (Vec<(usize, QuadPlacement)>, usize) {
    let mut placements = Vec::new();
    let mut occupied: HashSet<(i32, i32)> = HashSet::from([(0, 0)]);
    let mut pole_collisions = 0_usize;
    let mut queue = VecDeque::new();
    visited_quad[seed] = true;
    queue.push_back((seed, QuadPlacement { rot: 0, gi: 0, gj: 0 }));

    while let Some((f, pl)) = queue.pop_front() {
        placements.push((f, pl));
        for local_dir in 0..4 {
            let raw_edge = (pl.rot + local_dir) % 4;
            let Some(link) = adj[f][raw_edge] else {
                continue;
            };
            let nb = link.other_face;
            if poly.face_sizes[nb] != 4 || visited_quad[nb] {
                continue;
            }
            let opp_dir = (local_dir + 2) % 4;
            let nb_rot = (link.other_edge + 4 - opp_dir) % 4;
            let (di, dj) = match local_dir {
                0 => (0, -1),
                1 => (1, 0),
                2 => (0, 1),
                3 => (-1, 0),
                _ => unreachable!(),
            };
            let next_cell = (pl.gi + di, pl.gj + dj);
            if !occupied.insert(next_cell) {
                pole_collisions += 1;
                continue;
            }
            visited_quad[nb] = true;
            queue.push_back((
                nb,
                QuadPlacement {
                    rot: nb_rot,
                    gi: next_cell.0,
                    gj: next_cell.1,
                },
            ));
        }
    }
    (placements, pole_collisions)
}

fn pos3(positions: &[[f32; 3]], idx: u32) -> DVec3 {
    let p = positions[idx as usize];
    DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
}

#[derive(Clone, Copy)]
struct GridCorner {
    face: usize,
    raw_k: usize,
    u_idx: usize,
    v_idx: usize,
}

fn choose_grid_rotation(len_i: f64, len_j: f64, dy_i: f64, dy_j: f64, axis: RectifyAxis) -> usize {
    match axis {
        RectifyAxis::EdgeLoop => 0,
        RectifyAxis::Longest => {
            if len_i > len_j + 1e-12 {
                if dy_i >= 0.0 { 1 } else { 3 }
            } else if dy_j >= 0.0 {
                0
            } else {
                2
            }
        }
        RectifyAxis::WorldY => {
            if dy_i.abs() > dy_j.abs() + 1e-12 {
                if dy_i >= 0.0 { 1 } else { 3 }
            } else if dy_j >= 0.0 {
                0
            } else {
                2
            }
        }
    }
}

fn rotate_grid_coords(
    quads: &[(usize, QuadPlacement)],
    poly: &PolyMesh<'_>,
    axis: RectifyAxis,
) -> (usize, usize, Vec<[GridCorner; 4]>) {
    let mut min_i = i32::MAX;
    let mut max_i = i32::MIN;
    let mut min_j = i32::MAX;
    let mut max_j = i32::MIN;
    for &(_, pl) in quads {
        min_i = min_i.min(pl.gi);
        max_i = max_i.max(pl.gi);
        min_j = min_j.min(pl.gj);
        max_j = max_j.max(pl.gj);
    }
    #[allow(clippy::cast_sign_loss)]
    let raw_w = (max_i - min_i + 1) as usize;
    #[allow(clippy::cast_sign_loss)]
    let raw_h = (max_j - min_j + 1) as usize;

    let mut step_len_i = vec![(0.0_f64, 0_usize); raw_w];
    let mut step_len_j = vec![(0.0_f64, 0_usize); raw_h];
    let mut dy_i = 0.0_f64;
    let mut dy_j = 0.0_f64;
    for &(f, pl) in quads {
        let start = poly.face_starts[f];
        let q = [0, 1, 2, 3].map(|d| poly.corners[start + (pl.rot + d) % 4]);
        let p = q.map(|v| pos3(poly.positions, v));
        #[allow(clippy::cast_sign_loss)]
        let ci = (pl.gi - min_i) as usize;
        #[allow(clippy::cast_sign_loss)]
        let cj = (pl.gj - min_j) as usize;
        let e_bot = p[1] - p[0];
        let e_top = p[2] - p[3];
        let e_left = p[3] - p[0];
        let e_right = p[2] - p[1];
        step_len_i[ci].0 += f64::midpoint(e_bot.length(), e_top.length());
        step_len_i[ci].1 += 1;
        step_len_j[cj].0 += f64::midpoint(e_left.length(), e_right.length());
        step_len_j[cj].1 += 1;
        dy_i += f64::midpoint(e_bot.y, e_top.y);
        dy_j += f64::midpoint(e_left.y, e_right.y);
    }
    #[allow(clippy::cast_precision_loss)]
    let len_i: f64 = step_len_i
        .iter()
        .map(|&(s, c)| if c > 0 { s / (c as f64) } else { 0.0 })
        .sum();
    #[allow(clippy::cast_precision_loss)]
    let len_j: f64 = step_len_j
        .iter()
        .map(|&(s, c)| if c > 0 { s / (c as f64) } else { 0.0 })
        .sum();

    let qrot = choose_grid_rotation(len_i, len_j, dy_i, dy_j, axis);
    let (w, h) = if qrot.is_multiple_of(2) {
        (raw_w, raw_h)
    } else {
        (raw_h, raw_w)
    };
    let map_pt = |i: usize, j: usize| -> (usize, usize) {
        match qrot {
            0 => (i, j),
            1 => (raw_h - j, i),
            2 => (raw_w - i, raw_h - j),
            3 => (j, raw_w - i),
            _ => unreachable!(),
        }
    };

    let mut quad_corners = Vec::with_capacity(quads.len());
    for &(f, pl) in quads {
        #[allow(clippy::cast_sign_loss)]
        let ci = (pl.gi - min_i) as usize;
        #[allow(clippy::cast_sign_loss)]
        let cj = (pl.gj - min_j) as usize;
        let offsets = [(ci, cj), (ci + 1, cj), (ci + 1, cj + 1), (ci, cj + 1)];
        let corners_arr = std::array::from_fn(|d| {
            let raw_k = (pl.rot + d) % 4;
            let (u_idx, v_idx) = map_pt(offsets[d].0, offsets[d].1);
            GridCorner {
                face: f,
                raw_k,
                u_idx,
                v_idx,
            }
        });
        quad_corners.push(corners_arr);
    }
    (w, h, quad_corners)
}

fn compute_axis_coords(
    w: usize,
    h: usize,
    quad_corners: &[[GridCorner; 4]],
    poly: &PolyMesh<'_>,
    spacing: RectifySpacing,
) -> (Vec<f64>, Vec<f64>, f64, f64) {
    let mut col_sums = vec![(0.0_f64, 0_usize); w];
    let mut row_sums = vec![(0.0_f64, 0_usize); h];
    for qc in quad_corners {
        let start = poly.face_starts[qc[0].face];
        for d in 0..4 {
            let a = qc[d];
            let b = qc[(d + 1) % 4];
            let pa = pos3(poly.positions, poly.corners[start + a.raw_k]);
            let pb = pos3(poly.positions, poly.corners[start + b.raw_k]);
            let len = (pb - pa).length();
            if a.v_idx == b.v_idx && a.u_idx != b.u_idx {
                let step = a.u_idx.min(b.u_idx);
                col_sums[step].0 += len;
                col_sums[step].1 += 1;
            } else if a.u_idx == b.u_idx && a.v_idx != b.v_idx {
                let step = a.v_idx.min(b.v_idx);
                row_sums[step].0 += len;
                row_sums[step].1 += 1;
            }
        }
    }

    #[allow(clippy::cast_precision_loss)]
    let col_lens: Vec<f64> = col_sums
        .iter()
        .map(|&(s, c)| if c > 0 { s / (c as f64) } else { 0.0 })
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let row_lens: Vec<f64> = row_sums
        .iter()
        .map(|&(s, c)| if c > 0 { s / (c as f64) } else { 0.0 })
        .collect();

    let avg_positive = |vals: &[f64]| -> f64 {
        let pos: Vec<f64> = vals.iter().copied().filter(|&x| x > 1e-12).collect();
        #[allow(clippy::cast_precision_loss)]
        if pos.is_empty() {
            1.0
        } else {
            pos.iter().sum::<f64>() / (pos.len() as f64)
        }
    };
    let mean_col = avg_positive(&col_lens);
    let mean_row = avg_positive(&row_lens);

    let width_3d: f64 = col_lens.iter().map(|&x| if x > 1e-12 { x } else { mean_col }).sum();
    let height_3d: f64 = row_lens.iter().map(|&x| if x > 1e-12 { x } else { mean_row }).sum();

    let mut u_coords = vec![0.0_f64; w + 1];
    let mut v_coords = vec![0.0_f64; h + 1];
    match spacing {
        RectifySpacing::ArcLength => {
            for i in 0..w {
                let step = if col_lens[i] > 1e-12 { col_lens[i] } else { mean_col };
                u_coords[i + 1] = u_coords[i] + step;
            }
            for j in 0..h {
                let step = if row_lens[j] > 1e-12 { row_lens[j] } else { mean_row };
                v_coords[j + 1] = v_coords[j] + step;
            }
        }
        RectifySpacing::Uniform => {
            #[allow(clippy::cast_precision_loss)]
            for (i, slot) in u_coords.iter_mut().enumerate() {
                *slot = (i as f64) * (width_3d / (w as f64));
            }
            #[allow(clippy::cast_precision_loss)]
            for (j, slot) in v_coords.iter_mut().enumerate() {
                *slot = (j as f64) * (height_3d / (h as f64));
            }
        }
    }
    (u_coords, v_coords, width_3d, height_3d)
}

#[derive(Clone, Copy)]
struct TriTipAttachment {
    tri_face: usize,
    edge_in_tri: usize,
    apex_pt: u32,
    uv_a: [f64; 2],
    uv_b: [f64; 2],
    height_3d: f64,
    side_tag: u8,
}

fn collect_tri_tips(
    quad_corners: &[[GridCorner; 4]],
    u_coords: &[f64],
    v_coords: &[f64],
    poly: &PolyMesh<'_>,
    adj: &[Vec<Option<EdgeLink>>],
    visited_tri: &mut [bool],
) -> Vec<TriTipAttachment> {
    let mut tips = Vec::new();
    for qc in quad_corners {
        let qf = qc[0].face;
        for d in 0..4 {
            let ca = qc[d];
            let cb = qc[(d + 1) % 4];
            let Some(link) = adj[qf][ca.raw_k] else {
                continue;
            };
            let tf = link.other_face;
            if poly.face_sizes[tf] != 3 || visited_tri[tf] {
                continue;
            }
            // Shared edge in quad goes ca -> cb; in adjacent CCW triangle it goes cb -> ca.
            let uv_q_a = [u_coords[ca.u_idx], v_coords[ca.v_idx]];
            let uv_q_b = [u_coords[cb.u_idx], v_coords[cb.v_idx]];
            let edge_uv = [uv_q_b[0] - uv_q_a[0], uv_q_b[1] - uv_q_a[1]];
            let edge_uv_len = edge_uv[0].hypot(edge_uv[1]);
            if edge_uv_len <= 1e-12 {
                continue;
            }
            // Outward normal from quad (right-hand side of ca->cb = outward): (dy, -dx) / len.
            let out_normal = [edge_uv[1] / edge_uv_len, -edge_uv[0] / edge_uv_len];
            let side_tag: u8 = if out_normal[1] > 0.5 {
                0
            } else if out_normal[1] < -0.5 {
                1
            } else if out_normal[0] > 0.5 {
                2
            } else {
                3
            };

            let t_start = poly.face_starts[tf];
            let te = link.other_edge;
            let base0_pt = poly.corners[t_start + te];
            let base1_pt = poly.corners[t_start + (te + 1) % 3];
            let apex_pt = poly.corners[t_start + (te + 2) % 3];
            let p_a = pos3(poly.positions, base0_pt);
            let p_b = pos3(poly.positions, base1_pt);
            let p_tip = pos3(poly.positions, apex_pt);
            let base_3d = (p_b - p_a).length();
            let area_3d = 0.5 * (p_b - p_a).cross(p_tip - p_a).length();
            let height_3d = if base_3d > 1e-12 {
                (2.0 * area_3d / base_3d).max(base_3d * 0.1)
            } else {
                0.01
            };

            visited_tri[tf] = true;
            tips.push(TriTipAttachment {
                tri_face: tf,
                edge_in_tri: te,
                apex_pt,
                uv_a: uv_q_b,
                uv_b: uv_q_a,
                height_3d,
                side_tag,
            });
        }
    }
    tips
}

fn assign_tri_tip_uvs(tips: &[TriTipAttachment], poly: &PolyMesh<'_>, local_uvs: &mut HashMap<usize, [f64; 2]>) {
    // Group attached triangles by (apex 3D point, boundary side) so a tapered fan shares one centered apex UV.
    let mut groups: BTreeMap<(u32, u8), Vec<&TriTipAttachment>> = BTreeMap::new();
    for tip in tips {
        groups.entry((tip.apex_pt, tip.side_tag)).or_default().push(tip);
    }

    for ((_, side), group) in groups {
        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let mut height_sum = 0.0_f64;
        for t in &group {
            for uv in [t.uv_a, t.uv_b] {
                min_u = min_u.min(uv[0]);
                max_u = max_u.max(uv[0]);
                min_v = min_v.min(uv[1]);
                max_v = max_v.max(uv[1]);
            }
            height_sum += t.height_3d;
        }
        #[allow(clippy::cast_precision_loss)]
        let mean_h = height_sum / (group.len() as f64);
        let apex_uv = match side {
            0 => [f64::midpoint(min_u, max_u), max_v + mean_h],
            1 => [f64::midpoint(min_u, max_u), min_v - mean_h],
            2 => [max_u + mean_h, f64::midpoint(min_v, max_v)],
            _ => [min_u - mean_h, f64::midpoint(min_v, max_v)],
        };

        for t in group {
            let start = poly.face_starts[t.tri_face];
            let te = t.edge_in_tri;
            local_uvs.insert(start + te, t.uv_a);
            local_uvs.insert(start + (te + 1) % 3, t.uv_b);
            local_uvs.insert(start + (te + 2) % 3, apex_uv);
        }
    }
}

fn normalize_component_uvs(local_uvs: &mut HashMap<usize, [f64; 2]>, preserve_aspect: bool) {
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &[u, v] in local_uvs.values() {
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let span_u = (max_u - min_u).max(1e-12);
    let span_v = (max_v - min_v).max(1e-12);
    let (scale_u, scale_v) = if preserve_aspect {
        let denom = span_u.max(span_v);
        (1.0 / denom, 1.0 / denom)
    } else {
        (1.0 / span_u, 1.0 / span_v)
    };
    for uv in local_uvs.values_mut() {
        uv[0] = ((uv[0] - min_u) * scale_u).clamp(0.0, 1.0);
        // Flip V into canonical top-left V-down (`+Y -> -V`, `det(u, v) < 0`).
        uv[1] = ((max_v - uv[1]) * scale_v).clamp(0.0, 1.0);
    }
}

fn count_rectified_flips(
    out_uvs: &[[f32; 2]],
    face_starts: &[usize],
    face_sizes: &[u32],
    rectified_face: &[bool],
) -> usize {
    let mut flipped = 0_usize;
    for (f, &is_rect) in rectified_face.iter().enumerate() {
        if !is_rect {
            continue;
        }
        let sz = face_sizes[f] as usize;
        let start = face_starts[f];
        let poly_uvs: Vec<[f64; 2]> = (0..sz)
            .map(|k| [f64::from(out_uvs[start + k][0]), f64::from(out_uvs[start + k][1])])
            .collect();
        for k in 1..(sz - 1) {
            #[allow(clippy::cast_possible_truncation)]
            let a2 = tri_signed_area_2d(&poly_uvs, [0, k as u32, (k + 1) as u32]);
            if is_flipped_area(a2) {
                flipped += 1;
            }
        }
    }
    flipped
}

fn validate_rectify_inputs(
    positions: &[[f32; 3]],
    face_sizes: &[u32],
    corners: &[u32],
    existing_uvs: Option<&[[f32; 2]]>,
    selected_faces: Option<&[bool]>,
) -> Result<(Vec<usize>, Vec<bool>), String> {
    let face_starts = validate_poly_mesh(positions, face_sizes, corners)?;
    let n_faces = face_sizes.len();
    if let Some(uvs) = existing_uvs
        && uvs.len() != corners.len()
    {
        return Err(format!(
            "existing_uvs length ({}) does not match corner count ({})",
            uvs.len(),
            corners.len()
        ));
    }
    let selected: Vec<bool> = match selected_faces {
        Some(mask) => {
            if mask.len() != n_faces {
                return Err(format!(
                    "selected_faces length ({}) does not match face count ({n_faces})",
                    mask.len()
                ));
            }
            mask.to_vec()
        }
        None => vec![true; n_faces],
    };
    for (f, &is_sel) in selected.iter().enumerate() {
        if is_sel && face_sizes[f] > 4 {
            return Err(format!(
                "uv_rectify supports quads and optional triangle tips, but selected face {f} has {} sides",
                face_sizes[f]
            ));
        }
    }
    Ok((face_starts, selected))
}

/// Rectifies selected quad strips/grids (and optional tapered triangle tips) into axis-aligned UV rectangles.
pub fn uv_rectify(
    positions: &[[f32; 3]],
    face_sizes: &[u32],
    corners: &[u32],
    existing_uvs: Option<&[[f32; 2]]>,
    selected_faces: Option<&[bool]>,
    seam_edges: &[[u32; 2]],
    options: UvRectifyOptions,
) -> Result<UvRectifyOutput, String> {
    let (face_starts, selected) =
        validate_rectify_inputs(positions, face_sizes, corners, existing_uvs, selected_faces)?;
    let n_faces = face_sizes.len();

    let poly = PolyMesh {
        positions,
        face_sizes,
        face_starts: &face_starts,
        corners,
    };
    let seam_set: HashSet<(u32, u32)> = seam_edges
        .iter()
        .filter(|&&[u, v]| u != v)
        .map(|&[u, v]| (u.min(v), u.max(v)))
        .collect();
    let adj = build_selected_adjacency(&poly, &selected, &seam_set);

    let mut out_uvs = existing_uvs.map_or_else(|| vec![[0.0_f32, 0.0_f32]; corners.len()], <[[f32; 2]]>::to_vec);
    let mut visited_quad = vec![false; n_faces];
    let mut visited_tri = vec![false; n_faces];
    let mut rectified_face = vec![false; n_faces];
    let mut rectified_islands = 0_usize;
    let mut rectified_quads = 0_usize;
    let mut rectified_tri_tips = 0_usize;
    let mut total_pole_collisions = 0_usize;
    let mut warnings = Vec::new();

    for seed in 0..n_faces {
        if !selected[seed] || face_sizes[seed] != 4 || visited_quad[seed] {
            continue;
        }
        let (placements, pole_collisions) = bfs_quad_grid(seed, &poly, &adj, &mut visited_quad);
        total_pole_collisions += pole_collisions;
        let (w, h, quad_corners) = rotate_grid_coords(&placements, &poly, options.axis);
        let (u_coords, v_coords, _, _) = compute_axis_coords(w, h, &quad_corners, &poly, options.spacing);

        let mut local_uvs: HashMap<usize, [f64; 2]> = HashMap::with_capacity(placements.len() * 4);
        for qc in &quad_corners {
            let start = poly.face_starts[qc[0].face];
            rectified_face[qc[0].face] = true;
            for c in qc {
                local_uvs.insert(start + c.raw_k, [u_coords[c.u_idx], v_coords[c.v_idx]]);
            }
        }
        rectified_quads += placements.len();

        if options.handle_tri_tips {
            let tips = collect_tri_tips(&quad_corners, &u_coords, &v_coords, &poly, &adj, &mut visited_tri);
            for t in &tips {
                rectified_face[t.tri_face] = true;
            }
            rectified_tri_tips += tips.len();
            assign_tri_tip_uvs(&tips, &poly, &mut local_uvs);
        }

        normalize_component_uvs(&mut local_uvs, options.preserve_aspect);
        for (c_idx, [u, v]) in local_uvs {
            #[allow(clippy::cast_possible_truncation)]
            {
                out_uvs[c_idx] = [u as f32, v as f32];
            }
        }
        rectified_islands += 1;
    }

    if rectified_quads == 0 {
        return Err("uv_rectify found no quad faces in the selected region".into());
    }

    if total_pole_collisions > 0 {
        warnings.push(format!(
            "split {total_pole_collisions} extraordinary-pole grid collision(s) into separate rectified islands to prevent UV overlap"
        ));
    }

    let skipped_faces = (0..n_faces).filter(|&f| selected[f] && !rectified_face[f]).count();
    if skipped_faces > 0 {
        warnings.push(format!(
            "{skipped_faces} selected non-quad face(s) were not adjacent to a quad strip and kept existing UVs"
        ));
    }

    let has_unselected = selected.iter().any(|&s| !s);
    let needs_pack = rectified_islands > 1 || (has_unselected && existing_uvs.is_some());
    if rectified_islands > 1 {
        warnings.push(format!(
            "{rectified_islands} rectified islands were each normalized to [0, 1]^2 and overlap; follow with uv_pack"
        ));
    } else if has_unselected && existing_uvs.is_some() {
        warnings.push(
            "rectified region was normalized to [0, 1]^2 and may overlap unselected islands; follow with uv_pack"
                .into(),
        );
    }

    let flipped_triangles = count_rectified_flips(&out_uvs, &face_starts, face_sizes, &rectified_face);
    let hv_aligned_fraction =
        compute_hv_aligned_fraction(&out_uvs, &face_starts, face_sizes, Some(&rectified_face), HV_REPORT_DEG);

    Ok(UvRectifyOutput {
        corner_uvs: out_uvs,
        report: UvRectifyReport {
            rectified_islands,
            rectified_quads,
            rectified_tri_tips,
            skipped_faces,
            flipped_triangles,
            hv_aligned_fraction,
            needs_pack,
            warnings,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curved_ribbon_with_tapered_tri_tip_rectifies_cleanly() {
        // Build a 2-column, 8-row curved ribbon with a 2-triangle welded tapered tip at the top.
        let rows = 8_usize;
        let cols = 2_usize;
        let mut pts = Vec::new();
        for r in 0..=rows {
            #[allow(clippy::cast_precision_loss)]
            let t = (r as f32) / (rows as f32);
            let angle = t * 1.1;
            let cx = 0.25 * angle.sin();
            let cy = 0.6 * t;
            let cz = 0.25 * (1.0 - angle.cos());
            let width = 0.12 * 0.5_f32.mul_add(-t, 1.0);
            for c in 0..=cols {
                #[allow(clippy::cast_precision_loss)]
                let s = (c as f32) / (cols as f32) - 0.5;
                pts.push([s.mul_add(width, cx), cy, cz]);
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        let tip_idx = pts.len() as u32;
        pts.push([0.25 * 1.25_f32.sin(), 0.72, 0.25 * (1.0 - 1.25_f32.cos())]);

        let stride = cols + 1;
        let mut sizes = Vec::new();
        let mut corners = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                #[allow(clippy::cast_possible_truncation)]
                let a = (r * stride + c) as u32;
                let b = a + 1;
                #[allow(clippy::cast_possible_truncation)]
                let d = ((r + 1) * stride + c) as u32;
                let e = d + 1;
                sizes.push(4);
                corners.extend_from_slice(&[a, b, e, d]);
            }
        }
        // Tapered triangle tip fan across the top row.
        for c in 0..cols {
            #[allow(clippy::cast_possible_truncation)]
            let a = (rows * stride + c) as u32;
            let b = a + 1;
            sizes.push(3);
            corners.extend_from_slice(&[a, b, tip_idx]);
        }

        let out = uv_rectify(&pts, &sizes, &corners, None, None, &[], UvRectifyOptions::default())
            .expect("rectify ribbon with tip");
        assert_eq!(out.report.rectified_islands, 1);
        assert_eq!(out.report.rectified_quads, rows * cols);
        assert_eq!(out.report.rectified_tri_tips, cols);
        assert_eq!(out.report.flipped_triangles, 0);
        assert!(
            out.report.hv_aligned_fraction > 0.62,
            "expected hv > 0.62, got {}",
            out.report.hv_aligned_fraction
        );
    }
}
