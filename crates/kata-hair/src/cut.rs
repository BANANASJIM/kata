//! Ends that are not cut straight: slanted, hollow between two points, or split into feathered or blunt sub-tips.

use glam::{DVec3, Vec3};
use kata_lib::loft::step;

use crate::builder::{CardBuilder, map_v0};
use crate::report::Zone;
use crate::section::{SectionProfile, Wall, hair_config};
use crate::sheet::row::{RowGroups, WallRow, WallSpan};
use crate::sweep::{BranchState, SweepContext, SweepRing};

/// The outline of an end: shares of the width from the left rim to the right one, each with the share of the length that
/// the strand reaches there.
pub type Outline = Vec<[f64; 2]>;

/// Welded razor-edge terminal polyline plus an aligned pre-tip collar produced by [`draw_back_feathered`].
pub struct FeatheredEdge {
    pub collar_outer: Vec<u64>,
    pub collar_inner: Vec<u64>,
    pub collar_v: Vec<f64>,
    pub collar_v_uv: f64,
    pub points: Vec<u64>,
    pub x: Vec<f64>,
    pub outer_u_s: Vec<f64>,
    pub inner_u_s: Vec<f64>,
    pub prev_x: Vec<f64>,
    pub prev_v: Vec<f64>,
}

fn at(line: &[[f64; 2]], x: f64) -> f64 {
    let i = line.partition_point(|p| p[0] < x).clamp(1, line.len() - 1);
    let [[x0, y0], [x1, y1]] = [line[i - 1], line[i]];
    let span = x1 - x0;
    let t = if span.abs() > 1e-12 {
        ((x - x0) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (y1 - y0).mul_add(t, y0)
}

fn share(section: &SectionProfile, vertex: usize) -> f64 {
    f64::midpoint(section.lateral(vertex), 1.0)
}

/// Where across the width each vertex of the section goes so that every corner of the outline has one in the outer wall,
/// and in the inner one if that has enough of them.
pub fn columns(section: &SectionProfile, outline: &[[f64; 2]]) -> Result<Vec<f64>, String> {
    let [outer, inner] = section
        .wall_vertices()
        .map(|wall| wall.iter().map(|&j| share(section, j)).collect::<Vec<_>>());
    if outline.len() > outer.len() {
        return Err(format!(
            "a `cut` has {} corners, and the section {:?} has {} points across for them",
            outline.len(),
            section.name,
            outer.len()
        ));
    }
    let drift = held(&outer, outline);
    let within = if inner.len() >= outline.len() {
        held(&inner, outline)
    } else {
        drift.clone()
    };
    Ok((0..section.vertices.len())
        .map(|j| at(if j > section.right_edge { &within } else { &drift }, share(section, j)))
        .collect())
}

/// The places along a wall that go to the corners of the outline, each with that of its corner.
fn held(own: &[f64], outline: &[[f64; 2]]) -> Outline {
    let mut held = vec![[own[0], outline[0][0]]];
    let mut next = 1;
    for (k, corner) in outline.iter().enumerate().skip(1) {
        // Leave a column for every corner to come.
        let last = own.len() - (outline.len() - k);
        let nearest = (next..=last)
            .min_by(|&a, &b| (own[a] - corner[0]).abs().total_cmp(&(own[b] - corner[0]).abs()))
            .unwrap_or(last);
        let column = if k + 1 == outline.len() { own.len() - 1 } else { nearest };
        held.push([own[column], corner[0]]);
        next = column + 1;
    }
    held
}

/// The share of the length down to which each vertex of the section goes.
///
/// The inner wall may have fewer vertices than the outline has corners. It then stays back far enough to leave the
/// hollows open that the outer one has.
fn reach(walls: &[Vec<usize>; 2], ends: &[f64], outline: &[[f64; 2]]) -> Vec<f64> {
    let mut reach: Vec<f64> = ends.iter().map(|&x| at(outline, x)).collect();
    let [outer, inner] = walls;
    let free = |j: usize| !outer.contains(&j);
    for pair in inner.windows(2).chain(inner.windows(2).rev()) {
        let [a, b] = [pair[0], pair[1]];
        for &[x, y] in outline {
            let t = (x - ends[a]) / (ends[b] - ends[a]);
            let over = reach[b].mul_add(t, reach[a] * (1.0 - t)) - y;
            if !(0.0..=1.0).contains(&t) || over <= 0.0 {
                continue;
            }
            // Only the vertices that the outer wall does not share give way.
            let give = f64::from(u8::from(free(a))).mul_add(1.0 - t, f64::from(u8::from(free(b))) * t);
            for j in [a, b] {
                if free(j) && give > 0.0 {
                    reach[j] -= over / give;
                }
            }
        }
    }
    reach
}

/// Draws the end of a swept strand back to its outline (used for blunt cuts and open sections).
///
/// Every column runs down the same card, but ends where the outline says. Those with a corner of the outline drift there.
pub fn draw_back(
    builder: &mut CardBuilder,
    section: &SectionProfile,
    rings: &[SweepRing],
    outline: &[[f64; 2]],
    ends: &[f64],
) {
    let felt_depths = hair_config().cut.felt_depths;
    let (first, last) = (rings[0].v, rings[rings.len() - 1].v);
    let deepest = outline.iter().map(|corner| 1.0 - corner[1]).fold(0.0, f64::max);
    let from = felt_depths.mul_add(-deepest, last).max(first);
    if last <= from {
        return;
    }
    let felt_pow = if last - from >= 2.2 * deepest { 2.0 } else { 1.0 };
    let places: Vec<Vec<DVec3>> = rings
        .iter()
        .map(|ring| ring.points.iter().map(|&id| builder.point(id)).collect())
        .collect();
    let walls = section.wall_vertices();
    let reached = reach(&walls, ends, outline);
    let on_wall = |ring: usize, wall: &[usize], x: f64| {
        let k = wall
            .partition_point(|&j| share(section, j) < x)
            .clamp(1, wall.len() - 1);
        let [a, b] = [wall[k - 1], wall[k]];
        let t = (x - share(section, a)) / (share(section, b) - share(section, a));
        places[ring][a].lerp(places[ring][b], t.clamp(0.0, 1.0))
    };
    for ring in rings.iter().filter(|ring| ring.v > from) {
        let down = (ring.v - from) / (last - from);
        let felt = pxfm::f_pow(down, felt_pow);
        // The columns are in place before the strand reaches down to the deepest corner, so none bridges a hollow.
        let aside = step(0.0, 1.0 - 1.0 / felt_depths, down);
        for (j, &id) in ring.points.iter().enumerate() {
            let own = share(section, j);
            let x = (ends[j] - own).mul_add(aside, own);
            let v = (1.0 - reached[j]).mul_add(-felt, ring.v).max(first);
            let k = rings.partition_point(|other| other.v < v).clamp(1, rings.len() - 1);
            let t = (v - rings[k - 1].v) / (rings[k].v - rings[k - 1].v);
            let wall = &walls[usize::from(j > section.right_edge)];
            let place = on_wall(k - 1, wall, x).lerp(on_wall(k, wall, x), t);
            builder.reseat(id, place, [rings[k - 1].points[0], rings[k].points[0]], t);
        }
    }
}

fn lerp_morphs(a: &[[f32; 3]], b: &[[f32; 3]], t: f64) -> Vec<[f32; 3]> {
    #[allow(clippy::cast_possible_truncation)]
    let tf = t as f32;
    a.iter()
        .zip(b)
        .map(|(&ma, &mb)| Vec3::from(ma).lerp(Vec3::from(mb), tf).to_array())
        .collect()
}

fn lerp_uv2(a: [f32; 2], b: [f32; 2], t: f64) -> [f32; 2] {
    #[allow(clippy::cast_possible_truncation)]
    let tf = t as f32;
    [(b[0] - a[0]).mul_add(tf, a[0]), (b[1] - a[1]).mul_add(tf, a[1])]
}

fn merged_edge_xs(walls: &[Vec<usize>; 2], ends: &[f64]) -> Vec<f64> {
    let mut xs: Vec<f64> = walls[0]
        .iter()
        .chain(&walls[1])
        .map(|&j| ends[j].clamp(0.0, 1.0))
        .collect();
    xs.sort_by(f64::total_cmp);
    let mut unique: Vec<f64> = Vec::with_capacity(xs.len());
    for x in xs {
        if unique.last().is_none_or(|&prev| (x - prev).abs() > 1e-6) {
            unique.push(x);
        }
    }
    if let Some(first) = unique.first_mut() {
        *first = 0.0;
    }
    if let Some(last) = unique.last_mut() {
        *last = 1.0;
    }
    unique
}

fn map_u_along(wall: &[usize], ends: &[f64], section: &SectionProfile, x: f64) -> f64 {
    let pairs: Vec<[f64; 2]> = wall.iter().map(|&j| [ends[j], section.vertices[j].u_s]).collect();
    at(&pairs, x).clamp(0.0, 1.0)
}

fn sample_ring_wall(section: &SectionProfile, places: &[Vec<DVec3>], ring_idx: usize, wall: &[usize], x: f64) -> DVec3 {
    let idx = wall
        .partition_point(|&j| share(section, j) < x)
        .clamp(1, wall.len() - 1);
    let [v_lo, v_hi] = [wall[idx - 1], wall[idx]];
    let span = share(section, v_hi) - share(section, v_lo);
    let alpha = if span.abs() > 1e-12 {
        ((x - share(section, v_lo)) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    places[ring_idx][v_lo].lerp(places[ring_idx][v_hi], alpha)
}

fn sample_wall_at(
    section: &SectionProfile,
    places: &[Vec<DVec3>],
    v_list: &[f64],
    v: f64,
    wall: &[usize],
    x: f64,
) -> (DVec3, usize, f64) {
    let idx = v_list.partition_point(|&rv| rv < v).clamp(1, v_list.len() - 1);
    let span = v_list[idx] - v_list[idx - 1];
    let alpha = if span.abs() > 1e-12 {
        ((v - v_list[idx - 1]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pos_lo = sample_ring_wall(section, places, idx - 1, wall, x);
    let pos_hi = sample_ring_wall(section, places, idx, wall, x);
    (pos_lo.lerp(pos_hi, alpha), idx, alpha)
}

fn build_ungrooved_places(
    section: &SectionProfile,
    rings: &[SweepRing],
    places: &[Vec<DVec3>],
    final_ungrooved_pos: &[DVec3],
) -> Vec<Vec<DVec3>> {
    let has_grooves = section.vertices.iter().any(|v| v.groove > 0.0);
    if !has_grooves {
        return places.to_vec();
    }
    let ref_j = section
        .vertices
        .iter()
        .enumerate()
        .filter(|(_, v)| v.groove == 0.0)
        .max_by(|(_, a), (_, b)| {
            (a.y - section.vertices[0].y)
                .abs()
                .total_cmp(&(b.y - section.vertices[0].y).abs())
        })
        .map_or(0, |(idx, _)| idx);
    let ref_dy = section.vertices[ref_j].y - section.vertices[0].y;
    let mut out = Vec::with_capacity(places.len());
    for (ring, ring_pos) in rings.iter().zip(places.iter()) {
        let r_i = ring.t.cross(ring.s).normalize_or_zero();
        let hth_i = if ref_dy.abs() > 1e-9 {
            (ring_pos[ref_j] - ring_pos[0]).dot(r_i) / ref_dy
        } else {
            0.0
        };
        let row: Vec<DVec3> = section
            .vertices
            .iter()
            .zip(ring_pos.iter())
            .map(|(pv, &pos)| {
                let delta_y = pv.y - pv.height(ring.v);
                if delta_y.abs() > 1e-12 {
                    pos + r_i * (delta_y * hth_i)
                } else {
                    pos
                }
            })
            .collect();
        out.push(row);
    }
    out.push(final_ungrooved_pos.to_vec());
    out
}

/// Shapes a closed strand's body rings toward its `cut` outline while fading any outer grooves and tapering
/// thickness smoothly through an aligned pre-tip collar to a welded razor-sharp feathered knife-edge polyline.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn draw_back_feathered(
    builder: &mut CardBuilder,
    section: &SectionProfile,
    rings: &[SweepRing],
    final_ring_pos: &[DVec3],
    final_ungrooved_pos: &[DVec3],
    final_morphs: &[[f32; 3]],
    final_root_uv: [f32; 2],
    outline: &[[f64; 2]],
    ends: &[f64],
) -> FeatheredEdge {
    let cut_cfg = hair_config().cut;
    let felt_depths = cut_cfg.felt_depths;
    let blade_bias = cut_cfg.blade_bias;
    let body_count = rings.len();
    let mut places: Vec<Vec<DVec3>> = Vec::with_capacity(body_count + 1);
    let mut v_list: Vec<f64> = Vec::with_capacity(body_count + 1);
    let mut ring_morphs: Vec<Vec<[f32; 3]>> = Vec::with_capacity(body_count + 1);
    let mut ring_root_uvs: Vec<[f32; 2]> = Vec::with_capacity(body_count + 1);
    for ring in rings {
        places.push(ring.points.iter().map(|&id| builder.point(id)).collect());
        v_list.push(ring.v);
        ring_morphs.push(builder.point_morphs(ring.points[0]));
        ring_root_uvs.push(builder.point_root_uv(ring.points[0]));
    }
    places.push(final_ring_pos.to_vec());
    v_list.push(1.0);
    ring_morphs.push(final_morphs.to_vec());
    ring_root_uvs.push(final_root_uv);
    let ungrooved = build_ungrooved_places(section, rings, &places, final_ungrooved_pos);

    let first = v_list[0];
    let last = v_list[body_count];
    let deepest = outline.iter().map(|corner| 1.0 - corner[1]).fold(0.0, f64::max);
    let from = felt_depths.mul_add(-deepest, last).max(first);
    let feather_from = (last - cut_cfg.taper_u).min(from).max(first);
    let felt_pow = if last - from >= 2.2 * deepest { 2.0 } else { 1.0 };

    let walls = section.wall_vertices();
    let reached = reach(&walls, ends, outline);

    let mut prev_x: Vec<f64> = (0..section.vertices.len()).map(|j| share(section, j)).collect();
    let mut prev_v = vec![rings[body_count - 1].v; section.vertices.len()];
    let mut last_keep = 1.0_f64;
    for (ri, ring) in rings.iter().enumerate().skip(1) {
        let in_cut = last > from && ring.v > from;
        let in_feather = last > feather_from && ring.v > feather_from;
        if !in_cut && !in_feather {
            continue;
        }
        let down_cut = if in_cut {
            ((ring.v - from) / (last - from)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let felt = pxfm::f_pow(down_cut, felt_pow);
        let aside = if in_cut {
            step(0.0, 1.0 - 1.0 / felt_depths, down_cut)
        } else {
            0.0
        };
        let down_feather = if in_feather {
            ((ring.v - feather_from) / (last - feather_from)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let feather_t = step(0.0, 1.0, down_feather);
        let keep = (1.0 - cut_cfg.edge_thickness).mul_add(1.0 - feather_t, cut_cfg.edge_thickness);
        let groove_keep = 1.0 - step(0.0, 0.75, down_feather);
        if ri + 1 == body_count {
            last_keep = keep;
        }
        for (j, &id) in ring.points.iter().enumerate() {
            let own = share(section, j);
            let x = (ends[j] - own).mul_add(aside, own);
            let v = (1.0 - reached[j]).mul_add(-felt, ring.v).max(first);
            if ri + 1 == body_count {
                prev_x[j] = x;
                prev_v[j] = v;
            }
            let (p_out_g, k, t) = sample_wall_at(section, &places, &v_list, v, &walls[0], x);
            let (p_out_s, _, _) = sample_wall_at(section, &ungrooved, &v_list, v, &walls[0], x);
            let (p_in, _, _) = sample_wall_at(section, &places, &v_list, v, &walls[1], x);
            let p_out = p_out_s.lerp(p_out_g, groove_keep);
            let p_blade = p_in.lerp(p_out_s, blade_bias);
            let place = if j == 0 || j == section.right_edge {
                p_out_s
            } else if j < section.right_edge {
                p_blade.lerp(p_out, keep)
            } else {
                p_blade.lerp(p_in, keep)
            };
            let morphs = lerp_morphs(&ring_morphs[k - 1], &ring_morphs[k], t);
            builder.reseat_with_morphs(id, place, &morphs);
        }
    }

    let edge_xs = merged_edge_xs(&walls, ends);
    let min_v = 1e-4_f64.mul_add((last - first).max(1e-4), first);
    let prev_outer_xv: Vec<[f64; 2]> = walls[0].iter().map(|&j| [prev_x[j], prev_v[j]]).collect();
    let prev_inner_xv: Vec<[f64; 2]> = walls[1].iter().map(|&j| [prev_x[j], prev_v[j]]).collect();
    let collar_v_uv = (last - rings[body_count - 1].v).mul_add(cut_cfg.collar_place, rings[body_count - 1].v);
    let keep_collar = (last_keep * cut_cfg.collar_thickness).max(cut_cfg.collar_least);

    let mut collar_outer = Vec::with_capacity(edge_xs.len());
    let mut collar_inner = Vec::with_capacity(edge_xs.len());
    let mut collar_v = Vec::with_capacity(edge_xs.len());
    let mut reached_v = Vec::with_capacity(edge_xs.len());
    builder.begin_ring(rings[body_count - 1].station + 1);
    for (idx, &x) in edge_xs.iter().enumerate() {
        let v_edge = at(outline, x).max(min_v);
        let v_top = at(&prev_outer_xv, x).max(at(&prev_inner_xv, x));
        let v_col = (v_edge - v_top)
            .max(0.0)
            .mul_add(cut_cfg.collar_place, v_top)
            .min(v_edge);
        let (p_out_s, k, t) = sample_wall_at(section, &ungrooved, &v_list, v_col, &walls[0], x);
        let (p_in, _, _) = sample_wall_at(section, &places, &v_list, v_col, &walls[1], x);
        let p_blade = p_in.lerp(p_out_s, blade_bias);
        let morphs = lerp_morphs(&ring_morphs[k - 1], &ring_morphs[k], t);
        builder.set_active_root_uv(lerp_uv2(ring_root_uvs[k - 1], ring_root_uvs[k], t));
        if idx == 0 || idx + 1 == edge_xs.len() {
            let rim_id = builder.alloc_point(p_out_s, collar_v_uv, &morphs);
            collar_outer.push(rim_id);
            collar_inner.push(rim_id);
        } else {
            let outer_pos = p_blade.lerp(p_out_s, keep_collar);
            let inner_pos = p_blade.lerp(p_in, keep_collar);
            collar_outer.push(builder.alloc_point(outer_pos, collar_v_uv, &morphs));
            collar_inner.push(builder.alloc_point(inner_pos, collar_v_uv, &morphs));
        }
        collar_v.push(v_col);
        reached_v.push(v_edge);
    }

    let mut points = Vec::with_capacity(edge_xs.len());
    let mut outer_u_s = Vec::with_capacity(edge_xs.len());
    let mut inner_u_s = Vec::with_capacity(edge_xs.len());
    builder.begin_ring(rings[body_count - 1].station + 2);
    for (&x, &v_edge) in edge_xs.iter().zip(&reached_v) {
        let (p_out_s, k, t) = sample_wall_at(section, &ungrooved, &v_list, v_edge, &walls[0], x);
        let (p_in, _, _) = sample_wall_at(section, &places, &v_list, v_edge, &walls[1], x);
        let p_blade = p_in.lerp(p_out_s, blade_bias);
        let morphs = lerp_morphs(&ring_morphs[k - 1], &ring_morphs[k], t);
        builder.set_active_root_uv(lerp_uv2(ring_root_uvs[k - 1], ring_root_uvs[k], t));
        points.push(builder.alloc_point(p_blade, last, &morphs));
        outer_u_s.push(map_u_along(&walls[0], ends, section, x));
        inner_u_s.push(map_u_along(&walls[1], ends, section, x));
    }

    FeatheredEdge {
        collar_outer,
        collar_inner,
        collar_v,
        collar_v_uv,
        points,
        x: edge_xs,
        outer_u_s,
        inner_u_s,
        prev_x,
        prev_v,
    }
}

/// Signed 2D `(x, v)` area check matching `[top[a], bot[b], next]` outward orientation (`+v` down, `+x` along wall).
fn positive_xv_tri(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let e1 = [b[0] - a[0], b[1] - a[1]];
    let e2 = [c[0] - a[0], c[1] - a[1]];
    e1[1].mul_add(e2[0], -(e1[0] * e2[1])) > 1e-12
}

/// Bridges `top` to `bottom` on one wall of a feathered cut: pure quads when column counts match,
/// or notch-safe monotonic triangles comparing drifted `(x, v)` coordinates when counts differ.
#[allow(clippy::too_many_arguments)]
fn emit_feathered_wall(
    builder: &mut CardBuilder,
    span: &WallSpan<'_>,
    top: &WallRow<'_>,
    bottom: &WallRow<'_>,
    x_top: &[f64],
    v_top: &[f64],
    x_bot: &[f64],
    v_bot: &[f64],
) {
    if top.points.len() == bottom.points.len() && x_top.iter().zip(x_bot).all(|(a, b)| (a - b).abs() <= 1e-6) {
        span.bridge(builder, top, bottom);
        return;
    }
    let (end_a, end_b) = (top.points.len() - 1, bottom.points.len() - 1);
    let columns = span.section.wall_u(span.wall);
    let protect_rims = end_a >= 2;
    let (mut a, mut b) = (0, 0);
    while a < end_a || b < end_b {
        let mut along_bottom = if a == end_a || b == end_b {
            a == end_a
        } else if protect_rims && a == 0 && b == 0 {
            // Anchor both outer and inner rim diagonals at the thinner collar rim vertex (`bot[0] -> top[1]`).
            false
        } else if protect_rims && a + 1 == end_a {
            // Anchor both outer and inner rim diagonals at the thinner collar rim vertex (`bot[end_b] -> top[end_a-1]`).
            true
        } else {
            // Advance `top` first on equal drifted x so inner chords never bridge across an adjacent notch.
            x_bot[b + 1] < x_top[a + 1] - 1e-6
        };
        let can_flip = !(protect_rims && ((a == 0 && b == 0) || a + 1 == end_a));
        if can_flip && a < end_a && b < end_b {
            let pa = [x_top[a], v_top[a]];
            let pb = [x_bot[b], v_bot[b]];
            let bot_ok = positive_xv_tri(pa, pb, [x_bot[b + 1], v_bot[b + 1]]);
            let top_ok = positive_xv_tri(pa, pb, [x_top[a + 1], v_top[a + 1]]);
            if along_bottom && !bot_ok && top_ok {
                along_bottom = false;
            } else if !along_bottom && !top_ok && bot_ok {
                along_bottom = true;
            }
        }
        let (row, from) = if along_bottom { (bottom, b) } else { (top, a) };
        let middle = f64::midpoint(row.u_s[from], row.u_s[from + 1]);
        let strip = (1..columns.len() - 1).take_while(|&k| columns[k] <= middle).count();
        let corners = [
            top.corner(a, strip),
            bottom.corner(b, strip),
            row.corner(from + 1, strip),
        ];
        if along_bottom {
            b += 1;
        } else {
            a += 1;
        }
        let col = span.section.wall_vertex(span.wall, strip);
        builder.set_zone(span.zone, None);
        builder.set_column(col);
        builder.push_tri(corners, span.regions, span.wall == Wall::Outer, span.strand);
    }
}

/// Bridges the column-aligned pre-tip collar into the welded knife-edge using matched-diagonal quads so every
/// outer/inner pair shares its knife-edge seam and separates strictly along `+r / -r` with zero self-intersection.
fn emit_feathered_wedge(builder: &mut CardBuilder, span: &WallSpan<'_>, collar: &WallRow<'_>, edge: &WallRow<'_>) {
    let strips = collar.points.len() - 1;
    let columns = span.section.wall_u(span.wall);
    let is_outer = span.wall == Wall::Outer;
    for k in 0..strips {
        let middle = f64::midpoint(collar.u_s[k], collar.u_s[k + 1]);
        let strip = (1..columns.len() - 1).take_while(|&c| columns[c] <= middle).count();
        let col = span.section.wall_vertex(span.wall, strip);
        builder.set_zone(span.zone, None);
        builder.set_column(col);
        let c00 = collar.corner(k, strip);
        let c10 = edge.corner(k, strip);
        let c11 = edge.corner(k + 1, strip);
        let c01 = collar.corner(k + 1, strip);
        // Outer strip 0 (left rim) rotates to anchor on edge[0] -> collar_outer[1]; outer strips 1.. use default
        // diagonal (collar_outer[p], edge[p+1]). Inner walks reversed, so strips 0..strips-1 rotate to match
        // (edge[p+1], collar_inner[p]), and inner strip strips-1 (left rim) uses default (collar_inner[1], edge[0]).
        let rotate = if is_outer { k == 0 } else { k + 1 < strips };
        if rotate {
            builder.push_quad([c10, c11, c01, c00], span.regions, is_outer, span.strand);
        } else {
            builder.push_quad([c00, c10, c11, c01], span.regions, is_outer, span.strand);
        }
    }
}

/// Closes a feathered cut by bridging the penultimate ring to the aligned pre-tip collar and closing the collar
/// cleanly into the welded knife-edge `edge` on both walls.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn finish_feathered_cut(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    last_ring: &SweepRing,
    edge: &FeatheredEdge,
    tip_frame: (DVec3, DVec3), // (tangent, binormal)
    state: &BranchState,
    regions: &[usize],
) {
    let section = &ctx.section;
    let (t_tip, s_tip) = tip_frame;
    let collar_place = hair_config().cut.collar_place;
    let collar_s = last_ring.s.lerp(s_tip, collar_place).try_normalize().unwrap_or(s_tip);
    let collar_t = last_ring.t.lerp(t_tip, collar_place).try_normalize().unwrap_or(t_tip);
    let (outer_groups, inner_groups) = state.strip_groups.split_at(section.right_edge);

    for wall in [Wall::Outer, Wall::Inner] {
        let strips = section.wall_strips(wall);
        let is_outer = wall == Wall::Outer;
        let top_pts: Vec<u64> = (0..=strips)
            .map(|k| last_ring.points[section.wall_vertex(wall, k)])
            .collect();
        let top_across: Vec<f64> = (0..=strips)
            .map(|k| {
                let x = edge.prev_x[section.wall_vertex(wall, k)];
                if is_outer { x } else { 1.0 - x }
            })
            .collect();
        let top_along: Vec<f64> = (0..=strips)
            .map(|k| edge.prev_v[section.wall_vertex(wall, k)])
            .collect();
        let (col_pts, bot_pts, aligned_u_s, aligned_across, col_along) = if is_outer {
            (
                edge.collar_outer.clone(),
                edge.points.clone(),
                edge.outer_u_s.clone(),
                edge.x.clone(),
                edge.collar_v.clone(),
            )
        } else {
            (
                edge.collar_inner.iter().copied().rev().collect(),
                edge.points.iter().copied().rev().collect(),
                edge.inner_u_s.iter().rev().map(|&u| 1.0 - u).collect(),
                edge.x.iter().rev().map(|&x| 1.0 - x).collect(),
                edge.collar_v.iter().copied().rev().collect(),
            )
        };
        let (groups, uv1_across, uv1_along, sign) = if is_outer {
            (outer_groups, state.uv1_outer_u, state.uv1_v_range, 1.0)
        } else {
            (inner_groups, state.uv1_inner_u, state.uv1_inner_v_range, -1.0)
        };
        let top_row = WallRow {
            points: &top_pts,
            u_s: &ctx.wall_u[wall as usize],
            groups: RowGroups::PerStrip(groups),
            u0_range: state.u0_range,
            u1_range: uv1_across,
            v0: map_v0(state.v0_range, last_ring.v),
            v1: map_v0(uv1_along, last_ring.v),
            across: last_ring.s * sign,
            t: last_ring.t,
        };
        let collar_row = WallRow {
            points: &col_pts,
            u_s: &aligned_u_s,
            groups: RowGroups::PerStrip(groups),
            u0_range: state.u0_range,
            u1_range: uv1_across,
            v0: map_v0(state.v0_range, edge.collar_v_uv),
            v1: map_v0(uv1_along, edge.collar_v_uv),
            across: collar_s * sign,
            t: collar_t,
        };
        let bot_row = WallRow {
            points: &bot_pts,
            u_s: &aligned_u_s,
            groups: RowGroups::PerStrip(groups),
            u0_range: state.u0_range,
            u1_range: uv1_across,
            v0: map_v0(state.v0_range, 1.0),
            v1: map_v0(uv1_along, 1.0),
            across: s_tip * sign,
            t: t_tip,
        };
        let span = WallSpan {
            section,
            wall,
            strand: state.strand_index,
            regions,
            zone: Zone::Tip,
            events: [None; 2],
        };
        emit_feathered_wall(
            builder,
            &span,
            &top_row,
            &collar_row,
            &top_across,
            &top_along,
            &aligned_across,
            &col_along,
        );
        emit_feathered_wedge(builder, &span, &collar_row, &bot_row);
    }
}
