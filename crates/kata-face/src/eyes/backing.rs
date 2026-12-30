use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec2, DVec3};
use kata_lib::intersect::{Surface, intersecting_faces, self_intersecting_faces, surface};
use kata_model::{Mesh, protocol::protocol};

use super::frame::Eye;
use super::patch::{Follow, Patch, strip};

const BACKING_COLS: usize = 10;
const GRID_DIM: usize = 32;
const CLEAR_ROUNDS: usize = 48;
const SHIFT_EPS_SQ: f64 = 1e-12;
const BLINK_ARC_WEIGHTS: [f64; 7] = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875];
const DERIVED_COMPOUNDS: &[(&str, &[(&str, f64)])] = &[
    ("mouth.open_smile", &[("mouth.open", 0.5), ("mouth.smile", 0.5)]),
    (
        super::lids::HALF,
        &[(super::lids::BLINK, 0.5), (super::motion::BLINK_ARC, 1.0)],
    ),
];

struct SkinGrid {
    tris: Vec<[DVec3; 3]>,
    lo: DVec2,
    hi: DVec2,
    inv_span: DVec2,
    offsets: Vec<u32>,
    entries: Vec<u32>,
}

impl SkinGrid {
    fn new(tris: Vec<[DVec3; 3]>, x: [f64; 2], y: [f64; 2]) -> Self {
        let pad = 1e-6;
        let lo = DVec2::new(x[0] - pad, y[0] - pad);
        let hi = DVec2::new(x[1] + pad, y[1] + pad);
        let inv_span = DVec2::splat(GRID_DIM as f64) / (hi - lo).max(DVec2::splat(1e-9));
        let cell_count = GRID_DIM * GRID_DIM;
        let mut counts = vec![0_u32; cell_count];
        let to_cell = |v: f64, origin: f64, inv: f64| -> usize {
            ((v - origin) * inv).floor().clamp(0., (GRID_DIM - 1) as f64) as usize
        };
        for tri in &tris {
            let [a, b, c] = *tri;
            let gx0 = to_cell(a.x.min(b.x).min(c.x) - 1e-9, lo.x, inv_span.x);
            let gx1 = to_cell(a.x.max(b.x).max(c.x) + 1e-9, lo.x, inv_span.x);
            let gy0 = to_cell(a.y.min(b.y).min(c.y) - 1e-9, lo.y, inv_span.y);
            let gy1 = to_cell(a.y.max(b.y).max(c.y) + 1e-9, lo.y, inv_span.y);
            for gy in gy0..=gy1 {
                let row = gy * GRID_DIM;
                for gx in gx0..=gx1 {
                    counts[row + gx] += 1;
                }
            }
        }
        let mut offsets = Vec::with_capacity(cell_count + 1);
        let mut total = 0_u32;
        for count in counts {
            offsets.push(total);
            total += count;
        }
        offsets.push(total);
        let mut cursor = offsets[..cell_count].to_vec();
        let mut entries = vec![0_u32; total as usize];
        for (ti, tri) in tris.iter().enumerate() {
            let [a, b, c] = *tri;
            let gx0 = to_cell(a.x.min(b.x).min(c.x) - 1e-9, lo.x, inv_span.x);
            let gx1 = to_cell(a.x.max(b.x).max(c.x) + 1e-9, lo.x, inv_span.x);
            let gy0 = to_cell(a.y.min(b.y).min(c.y) - 1e-9, lo.y, inv_span.y);
            let gy1 = to_cell(a.y.max(b.y).max(c.y) + 1e-9, lo.y, inv_span.y);
            let idx = u32::try_from(ti).expect("triangle count fits u32");
            for gy in gy0..=gy1 {
                let row = gy * GRID_DIM;
                for gx in gx0..=gx1 {
                    let slot = &mut cursor[row + gx];
                    entries[*slot as usize] = idx;
                    *slot += 1;
                }
            }
        }
        Self {
            tris,
            lo,
            hi,
            inv_span,
            offsets,
            entries,
        }
    }

    fn hit(&self, p: DVec2) -> Option<f64> {
        if self.tris.is_empty() || p.x < self.lo.x || p.x > self.hi.x || p.y < self.lo.y || p.y > self.hi.y {
            return None;
        }
        let gx = ((p.x - self.lo.x) * self.inv_span.x)
            .floor()
            .clamp(0., (GRID_DIM - 1) as f64) as usize;
        let gy = ((p.y - self.lo.y) * self.inv_span.y)
            .floor()
            .clamp(0., (GRID_DIM - 1) as f64) as usize;
        let cell = gy * GRID_DIM + gx;
        let mut top: Option<f64> = None;
        for &ti in &self.entries[self.offsets[cell] as usize..self.offsets[cell + 1] as usize] {
            let [a, b, c] = self.tris[ti as usize];
            if (p.y < a.y && p.y < b.y && p.y < c.y) || (p.y > a.y && p.y > b.y && p.y > c.y) {
                continue;
            }
            let (e, f) = (b - a, c - a);
            let det = e.x * f.y - e.y * f.x;
            let (dx, dy) = (p.x - a.x, p.y - a.y);
            let (u, v) = ((dx * f.y - dy * f.x) / det, (dy * e.x - dx * e.y) / det);
            if u >= 0. && v >= 0. && u + v <= 1. {
                let z = a.z + u * e.z + v * f.z;
                if top.is_none_or(|depth| z > depth) {
                    top = Some(z);
                }
            }
        }
        top
    }

    fn column_tris(&self, x: f64) -> Vec<[DVec3; 3]> {
        if self.tris.is_empty() || x < self.lo.x || x > self.hi.x {
            return Vec::new();
        }
        let gx = ((x - self.lo.x) * self.inv_span.x)
            .floor()
            .clamp(0., (GRID_DIM - 1) as f64) as usize;
        let mut ids = Vec::new();
        for gy in 0..GRID_DIM {
            let cell = gy * GRID_DIM + gx;
            ids.extend_from_slice(&self.entries[self.offsets[cell] as usize..self.offsets[cell + 1] as usize]);
        }
        ids.sort_unstable();
        ids.dedup();
        ids.into_iter().map(|ti| self.tris[ti as usize]).collect()
    }
}

fn plane_slice(tri: [DVec3; 3], axis: usize, value: f64, [lo, hi]: [f64; 2]) -> Option<[(f64, f64); 2]> {
    let other = 1 - axis;
    let mut hits = [DVec2::ZERO; 4];
    let mut count = 0;
    for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
        let (du, dv) = (u[axis] - value, v[axis] - value);
        if du == 0. && dv == 0. {
            if count + 2 <= hits.len() {
                hits[count] = DVec2::new(u[other], u.z);
                hits[count + 1] = DVec2::new(v[other], v.z);
                count += 2;
            }
        } else if du * dv <= 0. {
            let t = (value - u[axis]) / (v[axis] - u[axis]);
            let p = u.lerp(v, t);
            if count < hits.len() {
                hits[count] = DVec2::new(p[other], p.z);
                count += 1;
            }
        }
    }
    if count < 2 {
        return None;
    }
    let mut p0 = hits[0];
    let mut p1 = hits[0];
    for &p in &hits[1..count] {
        if p.x < p0.x || (p.x == p0.x && p.y < p0.y) {
            p0 = p;
        }
        if p.x > p1.x || (p.x == p1.x && p.y > p1.y) {
            p1 = p;
        }
    }
    if p1.x < lo || p0.x > hi {
        return None;
    }
    let clip = |coord: f64| {
        if (p1.x - p0.x).abs() <= f64::EPSILON {
            p0.y.min(p1.y)
        } else {
            let s = ((coord - p0.x) / (p1.x - p0.x)).clamp(0., 1.);
            p0.y + (p1.y - p0.y) * s
        }
    };
    let a = p0.x.max(lo);
    let b = p1.x.min(hi);
    Some([(a, clip(a)), (b, clip(b))])
}

fn clip_segment_z([(a_c, a_z), (b_c, b_z)]: [(f64, f64); 2], z_min: f64) -> Option<[(f64, f64); 2]> {
    if a_z < z_min && b_z < z_min {
        return None;
    }
    if a_z >= z_min && b_z >= z_min {
        return Some([(a_c, a_z), (b_c, b_z)]);
    }
    let t = ((z_min - a_z) / (b_z - a_z)).clamp(0., 1.);
    let mid = (a_c + (b_c - a_c) * t, z_min);
    if a_z < z_min {
        Some([mid, (b_c, b_z)])
    } else {
        Some([(a_c, a_z), mid])
    }
}

fn clip_poly_plane(poly: &mut Vec<DVec3>, axis: usize, bound: f64, keep_above: bool) {
    if poly.is_empty() {
        return;
    }
    let inside = |p: DVec3| if keep_above { p[axis] >= bound } else { p[axis] <= bound };
    let mut out = Vec::with_capacity(poly.len() + 1);
    let mut prev = *poly.last().expect("non-empty polygon");
    let mut prev_in = inside(prev);
    for &curr in poly.iter() {
        let curr_in = inside(curr);
        if curr_in != prev_in {
            let denom = curr[axis] - prev[axis];
            if denom.abs() > f64::EPSILON {
                let t = ((bound - prev[axis]) / denom).clamp(0., 1.);
                out.push(prev.lerp(curr, t));
            }
        }
        if curr_in {
            out.push(curr);
        }
        prev = curr;
        prev_in = curr_in;
    }
    *poly = out;
}

fn clip_tri_box(tri: [DVec3; 3], x: [f64; 2], y: [f64; 2], z: [f64; 2]) -> Vec<DVec3> {
    let mut poly = tri.to_vec();
    clip_poly_plane(&mut poly, 0, x[0], true);
    clip_poly_plane(&mut poly, 0, x[1], false);
    clip_poly_plane(&mut poly, 1, y[0], true);
    clip_poly_plane(&mut poly, 1, y[1], false);
    if z[0].is_finite() {
        clip_poly_plane(&mut poly, 2, z[0], true);
    }
    if z[1].is_finite() {
        clip_poly_plane(&mut poly, 2, z[1], false);
    }
    poly
}

fn eval_segment([(c0, z0), (c1, z1)]: [(f64, f64); 2], coord: f64) -> Option<f64> {
    if coord < c0 - 1e-9 || coord > c1 + 1e-9 {
        return None;
    }
    if (c1 - c0).abs() <= f64::EPSILON {
        return Some(z0.max(z1));
    }
    let s = ((coord - c0) / (c1 - c0)).clamp(0., 1.);
    Some(z0 + (z1 - z0) * s)
}

struct BackingBox {
    x: [f64; 2],
    height: f64,
    orbit_floor: f64,
    margin: f64,
}

struct LocalZone {
    verts: Vec<usize>,
    rest: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
    remap: Vec<u32>,
}

struct OpticsContext {
    low: DVec3,
    raw_right: f64,
    points: Vec<DVec3>,
    grid: SkinGrid,
    lid_poses: Vec<Vec<[DVec3; 3]>>,
}

struct BackingRowSpec<'a> {
    left: f64,
    right: f64,
    left_target: f64,
    right_target: f64,
    far_medial: f64,
    far_lateral: f64,
    medial_rear_z: Option<f64>,
    lateral_rear_z: Option<f64>,
    optics: &'a SkinGrid,
    lid_poses: &'a [Vec<[DVec3; 3]>],
    row_band: f64,
    margin: f64,
    skin_clear: f64,
}

#[derive(Clone, Copy)]
enum ColliderKind {
    Anterior(DVec3),
    Rear,
    Lid,
    Optics,
}

struct PoseCollider {
    positions: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
    kinds: Vec<ColliderKind>,
}

struct ClearParams<'a> {
    poses: &'a [SkinGrid],
    ys: &'a [f64],
    x_targets: [f64; 2],
    core_x: [f64; 2],
    floor_ceil: [f64; 2],
    margin: f64,
    skin_clear: f64,
}

#[derive(Default, Clone, Copy)]
struct VertexPush {
    dx_neg: f64,
    dx_pos: f64,
    dz_neg: f64,
    dz_pos: f64,
    block_dz_pos: bool,
}

impl VertexPush {
    fn push_dx(&mut self, delta: f64) {
        if delta < 0. {
            self.dx_neg = self.dx_neg.max(-delta);
        } else if delta > 0. {
            self.dx_pos = self.dx_pos.max(delta);
        }
    }

    fn push_dz(&mut self, delta: f64) {
        if delta < 0. {
            self.dz_neg = self.dz_neg.max(-delta);
        } else if delta > 0. {
            self.dz_pos = self.dz_pos.max(delta);
        }
    }
}

fn clears_optics(optics: &SkinGrid, xy: DVec2, z: f64, margin: f64) -> bool {
    optics.hit(xy).is_none_or(|oz| z > oz + margin)
}

fn lid_max_x_at_y(lid_poses: &[Vec<[DVec3; 3]>], y: f64, band: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    for tris in lid_poses {
        for &tri in tris {
            let [a, b, c] = tri;
            if a.y.max(b.y).max(c.y) < y - band || a.y.min(b.y).min(c.y) > y + band {
                continue;
            }
            for p in tri {
                if (p.y - y).abs() <= band && p.x > 0. {
                    best = Some(best.map_or(p.x, |cur| cur.max(p.x)));
                }
            }
            if let Some([(x0, _), (x1, _)]) = plane_slice(tri, 1, y, [0., f64::INFINITY]) {
                let hi = x0.max(x1);
                if hi > 0. {
                    best = Some(best.map_or(hi, |cur| cur.max(hi)));
                }
            }
        }
    }
    best
}

fn nondegenerate_strip(xyz: &[DVec3], rows: usize, cols: usize) -> Vec<[u32; 3]> {
    strip(rows, cols, false)
        .into_iter()
        .filter(|&[a, b, c]| {
            let (pa, pb, pc) = (xyz[a as usize], xyz[b as usize], xyz[c as usize]);
            (pb - pa).cross(pc - pa).length_squared() > 1e-20
        })
        .collect()
}

fn min_anterior_z(poses: &[SkinGrid], xy: DVec2) -> Option<f64> {
    let mut z_min = f64::INFINITY;
    for grid in poses {
        let z = grid.hit(xy)?;
        z_min = z_min.min(z);
    }
    z_min.is_finite().then_some(z_min)
}

fn min_any_anterior_z(poses: &[SkinGrid], xy: DVec2) -> Option<f64> {
    poses.iter().filter_map(|grid| grid.hit(xy)).reduce(f64::min)
}

fn shrink_skirt_x(poses: &[SkinGrid], anchor: f64, target: f64, y: f64, skin_clear: f64, floor_z: f64) -> f64 {
    if (target - anchor).abs() <= 1e-4 {
        return anchor;
    }
    let valid = |t: f64| -> bool {
        let x = anchor + t * (target - anchor);
        [0.5, 0.75, 1.0].into_iter().all(|s| {
            let xs = anchor + s * (x - anchor);
            min_anterior_z(poses, DVec2::new(xs, y)).is_some_and(|z| z - skin_clear > floor_z)
        })
    };
    if valid(1.0) {
        return target;
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..16 {
        let mid = f64::midpoint(lo, hi);
        if valid(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    anchor + lo * (target - anchor)
}

fn classify_face_point(raw_n: DVec3, p: DVec3, grid: &SkinGrid, orbit_floor: f64) -> ColliderKind {
    let n = raw_n.normalize_or_zero();
    if let Some(top) = grid.hit(p.truncate()) {
        // Deeply occluded behind anterior skin (>= 0.15 eye widths) -> rear obstacle (cavity, ear, skull).
        if top - p.z >= 0.15 {
            return ColliderKind::Rear;
        }
        // Within 0.15 eye widths of the frontmost skin (including smile/blink creases on the outer skin).
        return ColliderKind::Anterior(DVec3::new(n.x, n.y, n.z.max(0.)).normalize_or_zero());
    }
    if p.z < orbit_floor || n.z <= -0.35 {
        ColliderKind::Rear
    } else {
        ColliderKind::Anterior(DVec3::new(n.x, n.y, n.z.max(0.)).normalize_or_zero())
    }
}

fn project_backing_row(row: &mut [DVec3], y: f64, params: &ClearParams<'_>) {
    let [left_lim, right_lim] = params.x_targets;
    let [core_left, core_right] = params.core_x;
    let poses = params.poses;
    let skin_clear = params.skin_clear;

    // Keep core medial/lateral anchors strictly outside the optics/lid envelope (no inward ratchet).
    let x2 = f64::midpoint(row[2].x, row[3].x).clamp(left_lim, core_left);
    let x4 = row[4].x.clamp(core_right, right_lim);
    row[2].x = x2;
    row[3].x = x2;
    row[4].x = x4;

    // Medial skirt strictly monotone: c0.x <= c1.x <= c2.x.
    row[0].x = row[0].x.clamp(left_lim, x2);
    row[1].x = f64::midpoint(row[0].x, x2);

    // Lateral vertical wall aligned and >= c4.x, with monotone return lip c9.x <= c8.x <= c7.x <= c6.x.
    let mut rx = row[5].x.min(row[6].x).clamp(x4, right_lim);
    row[5].x = rx;
    row[6].x = rx;
    let mut x9 = row[9].x.clamp(x2 + 1e-3, rx);
    row[9].x = x9;
    row[7].x = rx + (x9 - rx) / 3.;
    row[8].x = rx + 2. * (x9 - rx) / 3.;

    // Clamp anterior roof behind all posed skin surfaces while preserving extra pullback.
    for c in [0, 1, 2, 6, 7, 8, 9] {
        if let Some(z_skin) = min_any_anterior_z(poses, DVec2::new(row[c].x, y)) {
            row[c].z = row[c].z.min(z_skin - skin_clear);
        }
    }

    // If steep lateral temple squeezes c6 down to the lateral floor, retract rx inward without resetting Z upward.
    for _ in 0..4 {
        if row[6].z > row[5].z + 2e-4 || rx <= x4 + 1e-4 {
            break;
        }
        rx = (x4 + 0.75 * (rx - x4)).max(x4);
        x9 = x9.min(rx);
        row[5].x = rx;
        row[6].x = rx;
        row[9].x = x9;
        row[7].x = rx + (x9 - rx) / 3.;
        row[8].x = rx + 2. * (x9 - rx) / 3.;
        if let Some(z_skin) = min_any_anterior_z(poses, DVec2::new(rx, y)) {
            row[6].z = row[6].z.max(row[5].z + 2e-4).min(z_skin - skin_clear);
        }
        for c in [7, 8, 9] {
            if let Some(z_skin) = min_any_anterior_z(poses, DVec2::new(row[c].x, y)) {
                row[c].z = row[c].z.min(z_skin - skin_clear);
            }
        }
    }

    // Keep floor strictly behind both the optics envelope and the anterior roof walls.
    row[3].z = row[3].z.min(params.floor_ceil[0]).min(row[2].z - 2e-4);
    row[4].z = row[4].z.min(params.floor_ceil[1]).min(row[6].z - 2e-4);
    row[5].z = row[5].z.min(row[6].z - 2e-4);
    if (rx - x4).abs() <= 2e-3 {
        row[5].z = row[5].z.min(params.floor_ceil[1]).min(row[4].z);
    }

    if row[0].z <= row[3].z + 2e-4 && row[0].x < x2 - 1e-4 {
        row[0].x = f64::midpoint(row[0].x, x2);
        row[1].x = f64::midpoint(row[0].x, x2);
        for c in [0, 1] {
            if let Some(z_skin) = min_any_anterior_z(poses, DVec2::new(row[c].x, y)) {
                row[c].z = row[c].z.min(z_skin - skin_clear);
            }
        }
    }
    row[0].z = row[0].z.max(row[3].z + 2e-4);
    row[1].z = row[1].z.max(row[3].z + 2e-4);

    let lat_floor = row[4].z.max(row[5].z);
    for c in [7, 8, 9] {
        row[c].z = row[c].z.max(lat_floor + 2e-4);
    }
}

fn push_vertex(pushes: &mut [VertexPush], xyz: &[DVec3], vi: usize, kind: ColliderKind, step: f64, core_x: [f64; 2]) {
    let col = vi % BACKING_COLS;
    let r0 = (vi / BACKING_COLS) * BACKING_COLS;
    match kind {
        ColliderKind::Anterior(n) => {
            pushes[vi].block_dz_pos = true;
            match col {
                0..=1 => {
                    pushes[vi].push_dz(-step * n.z.max(0.35));
                    if n.x < -0.25 || xyz[vi].z <= xyz[r0 + 3].z + 2. * step {
                        pushes[r0].push_dx(step * (-n.x).max(0.5));
                    }
                }
                2..=4 => {
                    // Never push core anchors (c2..c4) inward into the optics/lid envelope; clear via -Z only.
                    pushes[vi].push_dz(-step * n.z.max(0.5));
                }
                5..=9 => {
                    pushes[vi].push_dz(-step * n.z.max(0.35));
                    let near_floor = xyz[vi].z <= xyz[r0 + 5].z + 2. * step;
                    if (n.x > 0.25 || near_floor) && col != 9 {
                        pushes[vi].push_dx(-step * n.x.max(0.5));
                    }
                    if col >= 7 && n.x > 0.35 {
                        pushes[r0 + 5].push_dx(-step * n.x);
                        pushes[r0 + 6].push_dx(-step * n.x);
                    }
                }
                _ => {}
            }
        }
        ColliderKind::Rear => match col {
            0..=2 => {
                pushes[r0].push_dx(step);
                pushes[vi].push_dz(step);
                if col == 2 {
                    pushes[r0 + 3].push_dz(step);
                }
            }
            3 => {
                if xyz[r0].x < core_x[0] - 1e-4 {
                    pushes[r0].push_dx(step);
                }
                pushes[vi].push_dz(step);
            }
            4 => {
                // If the lateral skirt still extends past core_right into a lateral ear, retract the skirt
                // inward first instead of driving c4 forward toward sclera.
                if xyz[r0 + 5].x > core_x[1] + 1e-4 {
                    pushes[r0 + 5].push_dx(-step);
                    pushes[r0 + 6].push_dx(-step);
                } else {
                    pushes[vi].push_dz(step);
                }
            }
            5 => {
                pushes[r0 + 5].push_dx(-step);
                pushes[r0 + 6].push_dx(-step);
                if xyz[r0 + 5].x > core_x[1] + 1e-4 {
                    pushes[vi].push_dz(step);
                }
            }
            6..=9 => {
                pushes[r0 + 5].push_dx(-step);
                pushes[r0 + 6].push_dx(-step);
            }
            _ => {}
        },
        ColliderKind::Lid => {
            pushes[vi].block_dz_pos = true;
            if col >= 7 {
                pushes[r0 + 9].push_dx(step);
                pushes[vi].push_dz(-0.5 * step);
            } else if col <= 3 {
                pushes[r0 + 2].push_dx(-step);
                pushes[r0 + 3].push_dx(-step);
                pushes[vi].push_dz(-0.5 * step);
            }
        }
        ColliderKind::Optics => {
            pushes[vi].block_dz_pos = true;
            match col {
                3..=5 => pushes[vi].push_dz(-step),
                6..=9 => {
                    pushes[r0 + 9].push_dx(step);
                    pushes[vi].push_dz(0.5 * step);
                }
                _ => {
                    pushes[r0 + 2].push_dx(-step);
                    pushes[r0 + 3].push_dx(-step);
                }
            }
        }
    }
}

fn build_patch_collider(tris: &[[DVec3; 3]], kind: ColliderKind) -> PoseCollider {
    let mut positions = Vec::with_capacity(tris.len() * 3);
    let mut indices = Vec::with_capacity(tris.len());
    for tri in tris {
        let base = u32::try_from(positions.len()).expect("collider fits u32");
        positions.extend(tri.map(|p| p.as_vec3().to_array()));
        indices.push([base, base + 1, base + 2]);
    }
    PoseCollider {
        positions,
        indices,
        kinds: vec![kind; tris.len()],
    }
}

#[derive(Clone, Copy)]
enum ExpandSide<'a> {
    Bilateral(&'a str, &'a str),
    Single(&'a str),
}

type ShiftRecipe = Vec<(usize, f64)>;

struct MorphCatalog<'a> {
    canon_to_face: Vec<usize>,
    canon_names: Vec<&'a str>,
    name_to_canon: BTreeMap<&'a str, usize>,
}

impl<'a> MorphCatalog<'a> {
    fn new(face: &'a Mesh, side: &str) -> Self {
        // Canonical side-symmetric order keeps L/R deduplication, term summation, and collider iteration mirrored.
        let mut entries: Vec<(&str, u8, &str, usize)> = face
            .morphs
            .iter()
            .enumerate()
            .map(|(idx, (name, _))| {
                let (base, morph_side) = super::lids::parted(name);
                let rank = match morph_side {
                    None => 0,
                    Some(s) if s == side => 1,
                    Some(_) => 2,
                };
                (base, rank, name.as_str(), idx)
            })
            .collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(b.2)));
        let mut canon_to_face = Vec::with_capacity(entries.len());
        let mut canon_names = Vec::with_capacity(entries.len());
        let mut name_to_canon = BTreeMap::new();
        for (canon, (_, _, name, face_idx)) in entries.into_iter().enumerate() {
            canon_to_face.push(face_idx);
            canon_names.push(name);
            name_to_canon.insert(name, canon);
        }
        Self {
            canon_to_face,
            canon_names,
            name_to_canon,
        }
    }

    fn expand_term(&self, expr: &str, weight: f64, mode: ExpandSide<'_>, out: &mut ShiftRecipe) {
        if weight == 0. {
            return;
        }
        match mode {
            ExpandSide::Single(side) => {
                let sided = super::lids::sided(expr, side);
                if let Some(&idx) = self
                    .name_to_canon
                    .get(sided.as_str())
                    .or_else(|| self.name_to_canon.get(expr))
                {
                    out.push((idx, weight));
                    return;
                }
            }
            ExpandSide::Bilateral(same, other) => {
                if let Some(&idx) = self.name_to_canon.get(expr) {
                    out.push((idx, weight));
                    return;
                }
                let mut found = false;
                for side in [same, other] {
                    if let Some(&idx) = self.name_to_canon.get(super::lids::sided(expr, side).as_str()) {
                        out.push((idx, weight));
                        found = true;
                    }
                }
                if found {
                    return;
                }
            }
        }
        if expr == super::lids::HALF {
            let mut blink = Vec::new();
            self.expand_term(super::lids::BLINK, 1.0, mode, &mut blink);
            if blink.is_empty() {
                return;
            }
        }
        if let Some((_, subs)) = DERIVED_COMPOUNDS.iter().find(|&&(name, _)| name == expr) {
            for &(sub, factor) in *subs {
                self.expand_term(sub, weight * factor, mode, out);
            }
        }
    }

    fn merge_groups(groups: &[ShiftRecipe]) -> ShiftRecipe {
        let mut totals: BTreeMap<usize, f64> = BTreeMap::new();
        for group in groups {
            for &(canon, weight) in group {
                *totals.entry(canon).or_insert(0.) += weight;
            }
        }
        totals
            .into_iter()
            .filter(|&(_, w)| w.abs() > 1e-12)
            .map(|(canon, w)| (canon, if w == 0. { 0. } else { w }))
            .collect()
    }

    fn push_recipe(&self, recipe: &ShiftRecipe, seen: &mut BTreeSet<Vec<(usize, u64)>>, out: &mut Vec<ShiftRecipe>) {
        if recipe.is_empty() {
            return;
        }
        let key: Vec<(usize, u64)> = recipe.iter().map(|&(canon, w)| (canon, w.to_bits())).collect();
        if seen.insert(key) {
            out.push(
                recipe
                    .iter()
                    .map(|&(canon, w)| (self.canon_to_face[canon], w))
                    .collect(),
            );
        }
    }

    fn push_compound_variants(
        &self,
        recipe: &BTreeMap<String, f32>,
        mode: ExpandSide<'_>,
        unit_clamp: bool,
        seen: &mut BTreeSet<Vec<(usize, u64)>>,
        out: &mut Vec<ShiftRecipe>,
    ) {
        let mut groups = Vec::new();
        for (expr, &raw_weight) in recipe {
            if raw_weight == 0. {
                continue;
            }
            let w = if unit_clamp {
                f64::from(raw_weight).abs().max(1.0).copysign(f64::from(raw_weight))
            } else {
                f64::from(raw_weight)
            };
            let mut terms = Vec::new();
            self.expand_term(expr, w, mode, &mut terms);
            if !terms.is_empty() {
                groups.push(terms);
            }
        }
        if groups.len() < 2 {
            return;
        }
        let full = Self::merge_groups(&groups);
        self.push_recipe(&full, seen, out);
        if groups.len() >= 3 {
            for i in 0..groups.len() {
                for j in (i + 1)..groups.len() {
                    let pair = Self::merge_groups(&[groups[i].clone(), groups[j].clone()]);
                    self.push_recipe(&pair, seen, out);
                }
            }
        }
    }
}

fn push_distinct_shift(shifts: &mut Vec<Vec<DVec3>>, candidate: Vec<DVec3>, eps_sq: f64) {
    let duplicate = shifts.iter().any(|existing| {
        existing
            .iter()
            .zip(&candidate)
            .all(|(a, b)| (*a - *b).length_squared() <= eps_sq)
    });
    if !duplicate {
        shifts.push(candidate);
    }
}

fn shift_recipes(face: &Mesh, side: &str) -> Vec<ShiftRecipe> {
    let other = if side == "L" { "R" } else { "L" };
    let modes = [
        ExpandSide::Bilateral(side, other),
        ExpandSide::Single(side),
        ExpandSide::Single(other),
    ];
    let catalog = MorphCatalog::new(face, side);
    let mut seen = BTreeSet::new();
    let mut recipes = Vec::new();

    for (canon, name) in catalog.canon_names.iter().enumerate() {
        if super::lids::parted(name).0 == super::motion::BLINK_ARC {
            continue;
        }
        catalog.push_recipe(&vec![(canon, 1.0)], &mut seen, &mut recipes);
    }

    for mode in modes {
        for w in BLINK_ARC_WEIGHTS {
            let mut blink = Vec::new();
            let mut arc = Vec::new();
            catalog.expand_term(super::lids::BLINK, w, mode, &mut blink);
            catalog.expand_term(super::motion::BLINK_ARC, 4. * w * (1. - w), mode, &mut arc);
            if !blink.is_empty() && !arc.is_empty() {
                let pose = MorphCatalog::merge_groups(&[blink, arc]);
                catalog.push_recipe(&pose, &mut seen, &mut recipes);
            }
        }
    }

    for recipe in protocol().expressions.compounds.values() {
        let has_partial = recipe.values().any(|&w| w != 0. && w.abs() < 1.);
        for mode in modes {
            catalog.push_compound_variants(recipe, mode, false, &mut seen, &mut recipes);
            if has_partial {
                catalog.push_compound_variants(recipe, mode, true, &mut seen, &mut recipes);
            }
        }
    }

    for brow in &protocol().expressions.blink_blend {
        for mode in modes {
            let mut blink = Vec::new();
            let mut brow_terms = Vec::new();
            catalog.expand_term(super::lids::BLINK, 1.0, mode, &mut blink);
            catalog.expand_term(brow, 1.0, mode, &mut brow_terms);
            if !blink.is_empty() && !brow_terms.is_empty() {
                let pair = MorphCatalog::merge_groups(&[blink, brow_terms]);
                catalog.push_recipe(&pair, &mut seen, &mut recipes);
            }
        }
    }
    recipes
}

impl Eye<'_> {
    fn backing_shift_recipes(&self, face: &Mesh) -> Vec<ShiftRecipe> {
        shift_recipes(face, self.o.side)
    }

    fn local_zone(&self, face: &Mesh, recipes: &[ShiftRecipe], bounds: &BackingBox) -> LocalZone {
        let inv = DVec3::ONE / self.scale;
        let mut min_xy = vec![DVec2::ZERO; self.xyz.len()];
        let mut max_xy = vec![DVec2::ZERO; self.xyz.len()];
        for recipe in recipes {
            match recipe.as_slice() {
                [] => {}
                &[(idx, w)] => {
                    let scale = DVec2::new(w * inv.x, w * inv.y);
                    for ((lo, hi), p) in min_xy
                        .iter_mut()
                        .zip(&mut max_xy)
                        .zip(face.morphs[idx].1.positions.iter())
                    {
                        let disp = DVec2::new(f64::from(p[0]), f64::from(p[1])) * scale;
                        *lo = lo.min(disp);
                        *hi = hi.max(disp);
                    }
                }
                terms => {
                    for (v, (lo, hi)) in min_xy.iter_mut().zip(&mut max_xy).enumerate() {
                        let mut disp = DVec2::ZERO;
                        for &(idx, w) in terms {
                            let p = face.morphs[idx].1.positions[v];
                            disp.x += f64::from(p[0]) * (w * inv.x);
                            disp.y += f64::from(p[1]) * (w * inv.y);
                        }
                        *lo = lo.min(disp);
                        *hi = hi.max(disp);
                    }
                }
            }
        }
        let x_lo = bounds.x[0] - bounds.margin;
        let x_hi = bounds.x[1] + bounds.margin;
        let y_lo = -bounds.height - bounds.margin;
        let y_hi = bounds.height + bounds.margin;
        let mut remap = vec![u32::MAX; self.xyz.len()];
        let mut verts = Vec::new();
        let mut rest = Vec::new();
        let mut tris = Vec::new();
        for &tri in face.indices.iter() {
            let [a, b, c] = tri.map(|v| v as usize);
            let lo = (self.xyz[a].truncate() + min_xy[a])
                .min(self.xyz[b].truncate() + min_xy[b])
                .min(self.xyz[c].truncate() + min_xy[c]);
            let hi = (self.xyz[a].truncate() + max_xy[a])
                .max(self.xyz[b].truncate() + max_xy[b])
                .max(self.xyz[c].truncate() + max_xy[c]);
            if hi.x < x_lo || lo.x > x_hi || hi.y < y_lo || lo.y > y_hi {
                continue;
            }
            let local_tri = tri.map(|v| {
                let idx = v as usize;
                if remap[idx] == u32::MAX {
                    remap[idx] = u32::try_from(verts.len()).expect("local zone fits u32");
                    verts.push(idx);
                    rest.push(self.xyz[idx]);
                }
                remap[idx]
            });
            tris.push(local_tri);
        }
        LocalZone {
            verts,
            rest,
            tris,
            remap,
        }
    }

    fn backing_pose_shifts(&self, face: &Mesh, zone: &LocalZone, recipes: &[ShiftRecipe]) -> Vec<Vec<DVec3>> {
        let n = zone.verts.len();
        let inv = DVec3::ONE / self.scale;
        let mut shifts = vec![vec![DVec3::ZERO; n]];
        for recipe in recipes {
            if let &[(idx, w)] = recipe.as_slice() {
                let positions = &face.morphs[idx].1.positions;
                let scale = inv * w;
                if !zone
                    .verts
                    .iter()
                    .any(|&v| (DVec3::from(positions[v].map(f64::from)) * scale).length_squared() > SHIFT_EPS_SQ)
                {
                    continue;
                }
            }
            let mut shift = vec![DVec3::ZERO; n];
            for &(idx, w) in recipe {
                let positions = &face.morphs[idx].1.positions;
                let scale = inv * w;
                for (acc, &v) in shift.iter_mut().zip(&zone.verts) {
                    *acc += DVec3::from(positions[v].map(f64::from)) * scale;
                }
            }
            push_distinct_shift(&mut shifts, shift, SHIFT_EPS_SQ);
        }
        shifts
    }

    fn backing_poses(&self, zone: &LocalZone, shifts: &[Vec<DVec3>], bounds: &BackingBox) -> Vec<SkinGrid> {
        let [left, right] = bounds.x;
        shifts
            .iter()
            .map(|shift| {
                let mut tris = Vec::new();
                for tri in &zone.tris {
                    let pts = tri.map(|v| zone.rest[v as usize] + shift[v as usize]);
                    let [a, b, c] = pts;
                    if a.x.max(b.x).max(c.x) < left
                        || a.x.min(b.x).min(c.x) > right
                        || a.y.max(b.y).max(c.y) < -bounds.height
                        || a.y.min(b.y).min(c.y) > bounds.height
                        || a.z.max(b.z).max(c.z) < bounds.orbit_floor
                    {
                        continue;
                    }
                    let det = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                    if det * self.o.sign > 0. {
                        tris.push(pts);
                    }
                }
                SkinGrid::new(tris, [left, right], [-bounds.height, bounds.height])
            })
            .collect()
    }

    fn rear_obstacle_z(
        &self,
        zone: &LocalZone,
        shifts: &[Vec<DVec3>],
        poses: &[SkinGrid],
        bounds: &BackingBox,
        z_range: [f64; 2],
    ) -> Option<f64> {
        let [left, right] = bounds.x;
        let [z_lo, z_hi] = z_range;
        let mut highest: Option<f64> = None;
        for (grid, shift) in poses.iter().zip(shifts) {
            for tri in &zone.tris {
                let pts = tri.map(|v| zone.rest[v as usize] + shift[v as usize]);
                let [a, b, c] = pts;
                if a.x.max(b.x).max(c.x) < left
                    || a.x.min(b.x).min(c.x) > right
                    || a.y.max(b.y).max(c.y) < -bounds.height
                    || a.y.min(b.y).min(c.y) > bounds.height
                    || a.z.max(b.z).max(c.z) <= z_lo
                    || a.z.min(b.z).min(c.z) >= z_hi
                {
                    continue;
                }
                let clipped = clip_tri_box(pts, [left, right], [-bounds.height, bounds.height], [z_lo, z_hi]);
                if clipped.is_empty()
                    || !clipped.iter().any(|p| p.z < z_hi - 1e-9)
                    || !clipped.iter().any(|p| p.z > z_lo + 1e-9)
                {
                    continue;
                }
                let raw_n = (b - a).cross(c - a) * self.o.sign;
                for p in clipped {
                    if p.z <= z_lo + 1e-9 {
                        continue;
                    }
                    if matches!(
                        classify_face_point(raw_n, p, grid, bounds.orbit_floor),
                        ColliderKind::Rear
                    ) {
                        highest = Some(highest.map_or(p.z, |h| h.max(p.z)));
                    }
                }
            }
        }
        highest
    }

    fn column_front_z(
        &self,
        poses: &[SkinGrid],
        x: f64,
        ys: &[f64],
        offset: f64,
        margin: f64,
        orbit_floor: f64,
    ) -> Vec<f64> {
        let plane_z = |y: f64| offset + self.slope.dot(DVec2::new(x, y)) - self.clearance.setback - self.d.sclera_depth;
        let mut zs: Vec<f64> = ys
            .iter()
            .map(|&y| min_anterior_z(poses, DVec2::new(x, y)).map_or_else(|| plane_z(y), |z| z - margin))
            .collect();
        let y_lo = ys[0];
        let y_hi = *ys.last().expect("rows");
        for grid in poses {
            let segs: Vec<[(f64, f64); 2]> = grid
                .column_tris(x)
                .into_iter()
                .filter_map(|tri| {
                    let ends = plane_slice(tri, 0, x, [y_lo, y_hi])?;
                    clip_segment_z(ends, orbit_floor)
                })
                .collect();
            let mut probe_ys: Vec<f64> = segs.iter().flat_map(|&[(y0, _), (y1, _)]| [y0, y1]).collect();
            for (i, &a) in segs.iter().enumerate() {
                for &b in &segs[i + 1..] {
                    let lo = a[0].0.max(b[0].0);
                    let hi = a[1].0.min(b[1].0);
                    if hi - lo <= f64::EPSILON {
                        continue;
                    }
                    if let (Some(za0), Some(za1), Some(zb0), Some(zb1)) = (
                        eval_segment(a, lo),
                        eval_segment(a, hi),
                        eval_segment(b, lo),
                        eval_segment(b, hi),
                    ) {
                        let d0 = za0 - zb0;
                        let d1 = za1 - zb1;
                        if d0 * d1 < 0. {
                            let s = d0 / (d0 - d1);
                            probe_ys.push(lo + (hi - lo) * s);
                        }
                    }
                }
            }
            for y in probe_ys {
                let Some(z_front) = segs.iter().filter_map(|&seg| eval_segment(seg, y)).reduce(f64::max) else {
                    continue;
                };
                let lim = z_front - margin;
                let idx = ys.partition_point(|&yr| yr < y);
                if idx == 0 {
                    zs[0] = zs[0].min(lim);
                } else if idx >= ys.len() {
                    let last = ys.len() - 1;
                    zs[last] = zs[last].min(lim);
                } else {
                    let (y0, y1) = (ys[idx - 1], ys[idx]);
                    let t = ((y - y0) / (y1 - y0).max(f64::EPSILON)).clamp(0., 1.);
                    let interp = (1. - t) * zs[idx - 1] + t * zs[idx];
                    if interp > lim {
                        let shift = interp - lim;
                        zs[idx - 1] -= shift;
                        zs[idx] -= shift;
                    }
                }
            }
        }
        zs
    }

    fn tuck_lateral_lip(poses: &[SkinGrid], spec: &BackingRowSpec<'_>, y: f64) -> f64 {
        let edge_pad = super::motion::CLEAR;
        let Some(z_at_right) = min_anterior_z(poses, DVec2::new(spec.right, y)) else {
            return spec.right;
        };
        if !clears_optics(
            spec.optics,
            DVec2::new(spec.right, y),
            z_at_right - spec.skin_clear,
            spec.margin,
        ) {
            return spec.right;
        }
        // Only tuck inside `right` when the resting eye opening sits strictly to the left at this row.
        let Some(rest) = poses.first() else {
            return spec.right;
        };
        let Some(start_x) = [0.5 * spec.right, 0.25 * spec.right, 0.]
            .into_iter()
            .find(|&x| rest.hit(DVec2::new(x, y)).is_none())
        else {
            return spec.right;
        };
        let (mut lo, mut hi) = (start_x, spec.right);
        for _ in 0..16 {
            let mid = f64::midpoint(lo, hi);
            if min_anterior_z(poses, DVec2::new(mid, y)).is_some() {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        if let Some(lid_x) = lid_max_x_at_y(spec.lid_poses, y, spec.row_band) {
            hi = hi.max(lid_x);
        }
        let tucked = (hi + edge_pad).min(spec.right);
        let mid_x = f64::midpoint(tucked, spec.right);
        let ok_tucked = min_anterior_z(poses, DVec2::new(tucked, y))
            .is_some_and(|z| clears_optics(spec.optics, DVec2::new(tucked, y), z - spec.skin_clear, spec.margin));
        let ok_mid = min_anterior_z(poses, DVec2::new(mid_x, y))
            .is_some_and(|z| clears_optics(spec.optics, DVec2::new(mid_x, y), z - spec.skin_clear, spec.margin));
        if ok_tucked && ok_mid { tucked } else { spec.right }
    }

    fn tuck_lateral_lips(poses: &[SkinGrid], spec: &BackingRowSpec<'_>, ys: &[f64]) -> Vec<f64> {
        let mut lips: Vec<f64> = ys.iter().map(|&y| Self::tuck_lateral_lip(poses, spec, y)).collect();
        // Prevent a straight segment between tucked rows from cutting inside a convex outer rim or lid wall.
        for r in 0..ys.len().saturating_sub(1) {
            for t in [0.25, 0.5, 0.75] {
                let ym = ys[r] + t * (ys[r + 1] - ys[r]);
                let xm = lips[r] + t * (lips[r + 1] - lips[r]);
                let lid_x = lid_max_x_at_y(spec.lid_poses, ym, spec.row_band * 0.5).unwrap_or(f64::NEG_INFINITY);
                if min_anterior_z(poses, DVec2::new(xm, ym)).is_none() || xm < lid_x + super::motion::CLEAR {
                    let needed =
                        Self::tuck_lateral_lip(poses, spec, ym).max((lid_x + super::motion::CLEAR).min(spec.right));
                    let bump = (needed - xm).max(0.);
                    lips[r] = (lips[r] + bump).min(spec.right);
                    lips[r + 1] = (lips[r + 1] + bump).min(spec.right);
                }
            }
        }
        for (x, &y) in lips.iter_mut().zip(ys) {
            if *x < spec.right
                && !min_anterior_z(poses, DVec2::new(*x, y))
                    .is_some_and(|z| clears_optics(spec.optics, DVec2::new(*x, y), z - spec.skin_clear, spec.margin))
            {
                *x = spec.right;
            }
        }
        lips
    }

    fn backing_row_profile(
        poses: &[SkinGrid],
        spec: &BackingRowSpec<'_>,
        y: f64,
        right_lip: f64,
        z_left: f64,
        z_right: f64,
    ) -> [(f64, f64); BACKING_COLS] {
        let med_floor = spec.far_medial + 2e-4;
        let lat_floor = spec.far_lateral + 2e-4;
        let left_z = z_left.max(med_floor);
        let right_z = z_right.max(lat_floor);

        let med_rear = spec
            .medial_rear_z
            .map_or(spec.far_medial, |rz| spec.far_medial.max(rz + spec.margin));
        let medial_x = shrink_skirt_x(
            poses,
            spec.left,
            spec.left_target,
            y,
            spec.skin_clear,
            med_rear + spec.skin_clear,
        );
        let medial_mid = f64::midpoint(medial_x, spec.left);
        let medial_z = min_anterior_z(poses, DVec2::new(medial_x, y))
            .map_or(left_z, |z| z - spec.skin_clear)
            .max(med_floor);
        let medial_mid_z = min_anterior_z(poses, DVec2::new(medial_mid, y))
            .map_or_else(|| f64::midpoint(medial_z, left_z), |z| z - spec.skin_clear)
            .max(med_floor);

        let lat_rear = spec
            .lateral_rear_z
            .map_or(spec.far_lateral, |rz| spec.far_lateral.max(rz + spec.margin));
        let lateral_x = shrink_skirt_x(
            poses,
            spec.right,
            spec.right_target,
            y,
            spec.skin_clear,
            lat_rear + spec.skin_clear,
        );
        let lip_x = right_lip.min(lateral_x);
        let lip_z = min_anterior_z(poses, DVec2::new(lip_x, y))
            .map_or(right_z, |z| z - spec.skin_clear)
            .max(lat_floor);
        let lateral_z = min_anterior_z(poses, DVec2::new(lateral_x, y))
            .map_or(right_z, |z| z - spec.skin_clear)
            .max(lat_floor);
        let outer_third_x = lateral_x + (lip_x - lateral_x) / 3.;
        let inner_third_x = lateral_x + 2. * (lip_x - lateral_x) / 3.;
        let outer_third_z = min_anterior_z(poses, DVec2::new(outer_third_x, y))
            .map_or_else(|| lateral_z + (lip_z - lateral_z) / 3., |z| z - spec.skin_clear)
            .max(lat_floor);
        let inner_third_z = min_anterior_z(poses, DVec2::new(inner_third_x, y))
            .map_or_else(|| lateral_z + 2. * (lip_z - lateral_z) / 3., |z| z - spec.skin_clear)
            .max(lat_floor);
        let far_lat = if (lateral_x - spec.right).abs() <= 1e-3 {
            spec.far_lateral
        } else {
            lat_rear.min(lateral_z - 2e-4).max(spec.far_lateral)
        };

        [
            (medial_x, medial_z),
            (medial_mid, medial_mid_z),
            (spec.left, left_z),
            (spec.left, spec.far_medial),
            (spec.right, spec.far_lateral),
            (lateral_x, far_lat),
            (lateral_x, lateral_z),
            (outer_third_x, outer_third_z),
            (inner_third_x, inner_third_z),
            (lip_x, lip_z),
        ]
    }

    fn backing_colliders(
        &self,
        zone: &LocalZone,
        shifts: &[Vec<DVec3>],
        poses: &[SkinGrid],
        optics: &OpticsContext,
        xyz: &[DVec3],
        bounds: &BackingBox,
    ) -> Vec<PoseCollider> {
        let m = bounds.margin;
        let x_lo = xyz.iter().map(|p| p.x).fold(f64::INFINITY, f64::min) - m;
        let x_hi = xyz.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max) + m;
        let y_lo = xyz.iter().map(|p| p.y).fold(f64::INFINITY, f64::min) - m;
        let y_hi = xyz.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max) + m;
        let z_lo = xyz.iter().map(|p| p.z).fold(f64::INFINITY, f64::min) - 4. * m;
        let z_hi = xyz.iter().map(|p| p.z).fold(f64::NEG_INFINITY, f64::max) + m;

        let mut colliders: Vec<PoseCollider> = shifts
            .iter()
            .zip(poses)
            .enumerate()
            .filter_map(|(pose_idx, (shift, grid))| {
                let mut positions = Vec::new();
                let mut indices = Vec::new();
                let mut kinds = Vec::new();
                for tri in &zone.tris {
                    if pose_idx > 0 && tri.iter().all(|&v| shift[v as usize] == DVec3::ZERO) {
                        continue;
                    }
                    let pts = tri.map(|v| zone.rest[v as usize] + shift[v as usize]);
                    let [a, b, c] = pts;
                    if a.x.max(b.x).max(c.x) < x_lo
                        || a.x.min(b.x).min(c.x) > x_hi
                        || a.y.max(b.y).max(c.y) < y_lo
                        || a.y.min(b.y).min(c.y) > y_hi
                        || a.z.max(b.z).max(c.z) < z_lo
                        || a.z.min(b.z).min(c.z) > z_hi
                    {
                        continue;
                    }
                    let base = u32::try_from(positions.len()).expect("face box fits u32");
                    positions.extend(pts.map(|p| p.as_vec3().to_array()));
                    indices.push([base, base + 1, base + 2]);
                    let raw_n = (b - a).cross(c - a) * self.o.sign;
                    let centroid = (a + b + c) / 3.;
                    kinds.push(classify_face_point(raw_n, centroid, grid, bounds.orbit_floor));
                }
                (!indices.is_empty()).then_some(PoseCollider {
                    positions,
                    indices,
                    kinds,
                })
            })
            .collect();
        for lid_tris in &optics.lid_poses {
            if !lid_tris.is_empty() {
                colliders.push(build_patch_collider(lid_tris, ColliderKind::Lid));
            }
        }
        if !optics.grid.tris.is_empty() {
            colliders.push(build_patch_collider(&optics.grid.tris, ColliderKind::Optics));
        }
        colliders
    }

    fn apply_backing_pushes(xyz: &mut [DVec3], pushes: &[VertexPush], params: &ClearParams<'_>) {
        for (vi, push) in pushes.iter().enumerate() {
            xyz[vi].x += push.dx_pos - push.dx_neg;
            xyz[vi].z += if push.block_dz_pos {
                -push.dz_neg
            } else {
                push.dz_pos - push.dz_neg
            };
        }
        for (r, &y) in params.ys.iter().enumerate() {
            let row = &mut xyz[r * BACKING_COLS..(r + 1) * BACKING_COLS];
            project_backing_row(row, y, params);
        }
    }

    fn polish_anterior_headroom(
        colliders: &[PoseCollider],
        pose_surfs: &[Option<Surface>],
        xyz: &mut [DVec3],
        params: &ClearParams<'_>,
        base_step: f64,
    ) {
        let rows = params.ys.len();
        let has_exact_crossing = |pts: &[DVec3]| -> bool {
            let tris = nondegenerate_strip(pts, rows, BACKING_COLS);
            let pos: Vec<[f32; 3]> = pts.iter().map(|p| p.as_vec3().to_array()).collect();
            let Some(surf) = surface(&pos, &tris) else {
                return false;
            };
            if !self_intersecting_faces(&surf, 0.0).crossing.is_empty() {
                return true;
            }
            pose_surfs
                .iter()
                .flatten()
                .any(|f_surf| !intersecting_faces(&surf, f_surf, 0.0).crossing.is_empty())
        };
        let pad = super::motion::CLEAR;
        let pad_step = base_step.max(pad);
        for _ in 0..4 {
            let active_tris = nondegenerate_strip(xyz, rows, BACKING_COLS);
            let pad_pos: Vec<[f32; 3]> = xyz
                .iter()
                .enumerate()
                .map(|(vi, p)| {
                    let col = vi % BACKING_COLS;
                    let dz = if matches!(col, 0..=2 | 6..=9) { pad } else { 0. };
                    DVec3::new(p.x, p.y, p.z + dz).as_vec3().to_array()
                })
                .collect();
            let Some(pad_surf) = surface(&pad_pos, &active_tris) else {
                break;
            };
            let mut pushes = vec![VertexPush::default(); xyz.len()];
            let mut any_hit = false;
            for (surf_opt, collider) in pose_surfs.iter().zip(colliders) {
                let Some(f_surf) = surf_opt.as_ref() else {
                    continue;
                };
                for [bi, fi] in intersecting_faces(&pad_surf, f_surf, 0.0).crossing {
                    let kind = collider.kinds[fi as usize];
                    if matches!(kind, ColliderKind::Anterior(_)) {
                        any_hit = true;
                        for v in active_tris[bi as usize] {
                            push_vertex(&mut pushes, xyz, v as usize, kind, pad_step, params.core_x);
                        }
                    }
                }
            }
            if !any_hit {
                break;
            }
            let mut cand = xyz.to_vec();
            Self::apply_backing_pushes(&mut cand, &pushes, params);
            if cand
                .iter()
                .zip(xyz.iter())
                .all(|(a, b)| (*a - *b).length_squared() <= 1e-16)
                || has_exact_crossing(&cand)
            {
                break;
            }
            xyz.copy_from_slice(&cand);
        }
    }

    fn clear_backing_crossings(colliders: &[PoseCollider], xyz: &mut [DVec3], params: &ClearParams<'_>) {
        let rows = params.ys.len();
        let pose_surfs: Vec<_> = colliders.iter().map(|c| surface(&c.positions, &c.indices)).collect();
        let base_step = super::motion::CLEAR.min(params.margin * 0.5).max(5e-4);

        let mut phase1_clear = false;
        for iter in 0..CLEAR_ROUNDS {
            let active_tris = nondegenerate_strip(xyz, rows, BACKING_COLS);
            let b_pos: Vec<[f32; 3]> = xyz.iter().map(|p| p.as_vec3().to_array()).collect();
            let Some(b_surf) = surface(&b_pos, &active_tris) else {
                break;
            };
            let step = (base_step * (1. + 0.18 * iter as f64)).min(0.08);
            let mut pushes = vec![VertexPush::default(); xyz.len()];
            let mut any_hit = false;

            for (surf_opt, collider) in pose_surfs.iter().zip(colliders) {
                let Some(f_surf) = surf_opt.as_ref() else {
                    continue;
                };
                for [bi, fi] in intersecting_faces(&b_surf, f_surf, 0.0).crossing {
                    any_hit = true;
                    let kind = collider.kinds[fi as usize];
                    for v in active_tris[bi as usize] {
                        push_vertex(&mut pushes, xyz, v as usize, kind, step, params.core_x);
                    }
                }
            }
            let self_hits = self_intersecting_faces(&b_surf, 0.0).crossing;
            for [bi, bj] in &self_hits {
                any_hit = true;
                for &tri_idx in &[bi, bj] {
                    for v in active_tris[*tri_idx as usize] {
                        let vi = v as usize;
                        let r0 = (vi / BACKING_COLS) * BACKING_COLS;
                        let col = vi % BACKING_COLS;
                        if col >= 5 {
                            pushes[r0 + 5].push_dx(-step);
                            pushes[r0 + 6].push_dx(-step);
                        } else if col <= 1 {
                            pushes[r0].push_dx(step);
                        }
                    }
                }
            }
            if !any_hit {
                phase1_clear = true;
                break;
            }
            Self::apply_backing_pushes(xyz, &pushes, params);
        }
        if phase1_clear {
            // Keep at least `CLEAR` anterior headroom behind sampled poses so quadratic arc bulges stay clear.
            Self::polish_anterior_headroom(colliders, &pose_surfs, xyz, params, base_step);
        }
    }

    fn optics_context(&self, white: &Patch, rim: &[DVec3]) -> OpticsContext {
        let mut low = white.xyz.iter().chain(rim).copied().reduce(DVec3::min).expect("white");
        let mut high = white.xyz.iter().chain(rim).copied().reduce(DVec3::max).expect("white");
        let mut points: Vec<DVec3> = white.xyz.iter().chain(rim).copied().collect();
        let mut tris: Vec<[DVec3; 3]> = white
            .triangles
            .iter()
            .map(|tri| tri.map(|v| white.xyz[v as usize]))
            .collect();
        let iris = self.optics("iris", None);
        let cornea = self.optics("cornea", None);
        let angles = super::gaze::TRAVEL.map(|v| v * self.d.turn_deg);
        for yaw in angles {
            for pitch in angles {
                let turn = self.gaze_transform(yaw, pitch);
                for patch in [&iris, &cornea] {
                    let turned: Vec<DVec3> = patch
                        .xyz
                        .iter()
                        .map(|p| (turn(self.center + *p * self.scale) - self.center) / self.scale)
                        .collect();
                    for &q in &turned {
                        low = low.min(q);
                        high = high.max(q);
                        points.push(q);
                    }
                    tris.extend(patch.triangles.iter().map(|tri| tri.map(|v| turned[v as usize])));
                }
            }
        }
        let grid = SkinGrid::new(tris, [low.x, high.x], [low.y, high.y]);
        OpticsContext {
            low,
            raw_right: high.x,
            points,
            grid,
            lid_poses: Vec::new(),
        }
    }

    fn wall_lid_poses(&self, zone: &LocalZone, shifts: &[Vec<DVec3>]) -> Vec<Vec<[DVec3; 3]>> {
        if self.d.lid_depth <= 0. {
            return Vec::new();
        }
        let wall = self.wall();
        let follow_ids = match &wall.follow {
            Follow::Vertex(ids) => ids.as_slice(),
            Follow::Curve { .. } => &[],
        };
        let local_follow: Vec<Option<usize>> = follow_ids
            .iter()
            .map(|opt| opt.and_then(|v| (zone.remap[v] != u32::MAX).then_some(zone.remap[v] as usize)))
            .collect();
        let mut seen: Vec<Vec<DVec3>> = Vec::new();
        let mut lid_poses = Vec::new();
        for shift in shifts {
            let rim_shifts: Vec<DVec3> = local_follow
                .iter()
                .map(|opt| opt.map_or(DVec3::ZERO, |li| shift[li]))
                .collect();
            if seen.iter().any(|prev| {
                prev.iter()
                    .zip(&rim_shifts)
                    .all(|(a, b)| (*a - *b).length_squared() <= SHIFT_EPS_SQ)
            }) {
                continue;
            }
            let pts: Vec<DVec3> = wall.xyz.iter().zip(&rim_shifts).map(|(&p, &s)| p + s).collect();
            seen.push(rim_shifts);
            lid_poses.push(wall.triangles.iter().map(|tri| tri.map(|v| pts[v as usize])).collect());
        }
        lid_poses
    }

    fn anterior_box_min(poses: &[SkinGrid], bounds: &BackingBox, initial: f64) -> f64 {
        let mut anterior_min = initial;
        for grid in poses {
            for &tri in &grid.tris {
                for p in clip_tri_box(
                    tri,
                    bounds.x,
                    [-bounds.height, bounds.height],
                    [bounds.orbit_floor, f64::INFINITY],
                ) {
                    if grid.hit(p.truncate()).is_none_or(|top| top <= p.z + 1e-4) {
                        anterior_min = anterior_min.min(p.z);
                    }
                }
            }
        }
        anterior_min
    }

    fn optics_floor_ceiling(points: &[DVec3], [left, right]: [f64; 2], pad: f64) -> [f64; 2] {
        let x_mid = f64::midpoint(left, right);
        let mut medial = points
            .iter()
            .filter(|p| p.x <= x_mid)
            .map(|p| p.z)
            .fold(f64::INFINITY, f64::min)
            - pad;
        let mut lateral = points
            .iter()
            .filter(|p| p.x >= x_mid)
            .map(|p| p.z)
            .fold(f64::INFINITY, f64::min)
            - pad;
        let span_x = (right - left).max(1e-6);
        for _ in 0..3 {
            for &q in points {
                let t = ((q.x - left) / span_x).clamp(0., 1.);
                let line_z = (1. - t) * medial + t * lateral;
                if line_z > q.z - pad {
                    let excess = line_z - (q.z - pad);
                    medial -= (1. - t) * excess;
                    lateral -= t * excess;
                }
            }
        }
        [medial, lateral]
    }

    fn backing_floor_depths(
        &self,
        zone: &LocalZone,
        shifts: &[Vec<DVec3>],
        poses: &[SkinGrid],
        optics: &OpticsContext,
        bounds: &BackingBox,
        [left, right]: [f64; 2],
    ) -> (f64, f64, Option<f64>, Option<f64>) {
        let margin = bounds.margin;
        let (left_target, right_target) = (bounds.x[0] + margin, bounds.x[1] - margin);
        let box_for = |x: [f64; 2]| BackingBox {
            x,
            height: bounds.height,
            orbit_floor: bounds.orbit_floor,
            margin,
        };
        let anterior_min = Self::anterior_box_min(poses, &box_for([left, right]), f64::INFINITY);
        let front_limit = optics.low.z.min(anterior_min);

        let x_mid = f64::midpoint(left, right);
        let low_medial = optics
            .points
            .iter()
            .filter(|p| p.x <= x_mid)
            .map(|p| p.z)
            .fold(f64::INFINITY, f64::min);
        let low_lateral = optics
            .points
            .iter()
            .filter(|p| p.x >= x_mid)
            .map(|p| p.z)
            .fold(f64::INFINITY, f64::min)
            .min(front_limit);
        let base_depth = self.d.sclera_depth.max(margin);
        let mut far_medial = (low_medial - base_depth).min(low_medial - margin);
        let mut far_lateral = (low_lateral - base_depth).min(low_lateral - margin);

        let med_box = box_for([left_target, left]);
        let medial_rear_z = self.rear_obstacle_z(
            zone,
            shifts,
            poses,
            &med_box,
            [far_medial.min(bounds.orbit_floor) - margin, f64::INFINITY],
        );
        if let Some(rz) = medial_rear_z {
            let ceil = low_medial - margin;
            far_medial = far_medial.max(if rz + margin <= ceil {
                rz + margin
            } else {
                f64::midpoint(rz, low_medial)
            });
        }
        let core_rear_box = box_for([left + margin, right]);
        if far_lateral < front_limit - 1e-4
            && let Some(rz) = self.rear_obstacle_z(
                zone,
                shifts,
                poses,
                &core_rear_box,
                [far_lateral - margin, front_limit - 1e-4],
            )
        {
            let ceil = front_limit - margin;
            far_lateral = far_lateral.max(if rz + margin <= ceil {
                rz + margin
            } else {
                f64::midpoint(rz, front_limit)
            });
        }
        // Keep the sloped floor line strictly behind every optics and rim point.
        let span_x = (right - left).max(1e-6);
        for &q in &optics.points {
            let t = ((q.x - left) / span_x).clamp(0., 1.);
            let line_z = (1. - t) * far_medial + t * far_lateral;
            if line_z > q.z - margin {
                let excess = line_z - (q.z - margin);
                far_medial -= (1. - t) * excess;
                far_lateral -= t * excess;
            }
        }
        let lat_box = box_for([right, right_target]);
        let lateral_rear_z = self.rear_obstacle_z(
            zone,
            shifts,
            poses,
            &lat_box,
            [far_lateral.min(bounds.orbit_floor) - margin, f64::INFINITY],
        );
        (far_medial, far_lateral, medial_rear_z, lateral_rear_z)
    }

    // Recessed curved socket cup with medial/lateral skirts that intercept 3/4 and profile sightlines
    // while staying strictly behind anterior facial skin and ahead of rear-skull/ear obstacles.
    pub(super) fn backing(&self, face: &Mesh, white: &Patch) -> Patch {
        let d = self.d;
        let rim = self.rim();
        let mut optics = self.optics_context(white, &rim);
        let margin = d.lid_depth.max(super::motion::CLEAR);
        let skin_clear = 2. * super::motion::CLEAR;
        let (left, right) = (optics.low.x - margin, optics.raw_right + margin);
        let follow = d.lid_follow.upper.max(d.lid_follow.lower);
        let height = rim.iter().map(|p| p.y.abs()).fold(0., f64::max) + follow * self.gaze_rise() + margin;
        let rim_back = rim.iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
        let orbit_depth = (2. * d.sclera_depth).max(self.t.motion.spread * 0.75);
        let orbit_floor = optics.low.z.min(rim_back) - orbit_depth;

        let x_midline = -self.center.x / self.scale.x;
        let left_target = (left - 0.35).max(x_midline + margin).min(left);
        let right_target = right + 0.35;
        let wide_box = BackingBox {
            x: [left_target - margin, right_target + margin],
            height,
            orbit_floor,
            margin,
        };

        let recipes = self.backing_shift_recipes(face);
        let zone = self.local_zone(face, &recipes, &wide_box);
        let shifts = self.backing_pose_shifts(face, &zone, &recipes);
        optics.lid_poses = self.wall_lid_poses(&zone, &shifts);
        let poses = self.backing_poses(&zone, &shifts, &wide_box);
        let (offset, _) = super::frame::surface_plane(&rim);
        let rows = self.t.mesh.socket_rows.max(7);
        let ys: Vec<f64> = (0..rows)
            .map(|r| -height + 2. * height * r as f64 / (rows - 1) as f64)
            .collect();
        let row_band = (2. * height / (rows - 1) as f64) * 0.75;
        let z_left_col = self.column_front_z(&poses, left, &ys, offset, skin_clear, orbit_floor);
        let z_right_col = self.column_front_z(&poses, right, &ys, offset, skin_clear, orbit_floor);
        let (mut far_medial, mut far_lateral, medial_rear_z, lateral_rear_z) =
            self.backing_floor_depths(&zone, &shifts, &poses, &optics, &wide_box, [left, right]);
        let z_left_min = z_left_col.iter().copied().fold(f64::INFINITY, f64::min);
        let z_right_min = z_right_col.iter().copied().fold(f64::INFINITY, f64::min);
        far_medial = far_medial.min(z_left_min - margin);
        far_lateral = far_lateral.min(z_right_min - margin);

        let spec = BackingRowSpec {
            left,
            right,
            left_target,
            right_target,
            far_medial,
            far_lateral,
            medial_rear_z,
            lateral_rear_z,
            optics: &optics.grid,
            lid_poses: &optics.lid_poses,
            row_band,
            margin,
            skin_clear,
        };
        let right_lips = Self::tuck_lateral_lips(&poses, &spec, &ys);
        let mut xyz = Vec::with_capacity(rows * BACKING_COLS);
        for (r, &y) in ys.iter().enumerate() {
            for (x, z) in Self::backing_row_profile(&poses, &spec, y, right_lips[r], z_left_col[r], z_right_col[r]) {
                xyz.push(DVec3::new(x, y, z));
            }
        }
        let colliders = self.backing_colliders(&zone, &shifts, &poses, &optics, &xyz, &wide_box);
        let floor_ceil = Self::optics_floor_ceiling(&optics.points, [left, right], super::motion::CLEAR);
        let clear = ClearParams {
            poses: &poses,
            ys: &ys,
            x_targets: [left_target, right_target],
            core_x: [left, right],
            floor_ceil,
            margin,
            skin_clear,
        };
        Self::clear_backing_crossings(&colliders, &mut xyz, &clear);
        let mut uv = Vec::with_capacity(rows * BACKING_COLS);
        for (r, &y) in ys.iter().enumerate() {
            let row = &xyz[r * BACKING_COLS..(r + 1) * BACKING_COLS];
            let mut s = [0.0_f64; BACKING_COLS];
            for c in 1..BACKING_COLS {
                s[c] = s[c - 1] + row[c].distance(row[c - 1]);
            }
            let total = s[BACKING_COLS - 1];
            let v = 0.5 - y / (2. * height);
            for (c, &dist) in s.iter().enumerate() {
                let u = if total > 1e-12 {
                    dist / total
                } else {
                    c as f64 / (BACKING_COLS - 1) as f64
                };
                uv.push(DVec2::new(u, v));
            }
        }
        Patch {
            follow: Follow::Vertex(vec![None; xyz.len()]),
            triangles: nondegenerate_strip(&xyz, rows, BACKING_COLS),
            xyz,
            uv,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skin_grid_matches_linear_skin_hit() {
        let tris = vec![
            [
                DVec3::new(0., 0., 0.2),
                DVec3::new(1., 0., 0.4),
                DVec3::new(0., 1., 0.6),
            ],
            [
                DVec3::new(0., 0., 0.5),
                DVec3::new(1., 0., 0.5),
                DVec3::new(1., 1., 0.7),
            ],
            [
                DVec3::new(-0.5, -0.5, 0.1),
                DVec3::new(0.5, -0.5, 0.3),
                DVec3::new(0., 0.5, 0.2),
            ],
        ];
        let grid = SkinGrid::new(tris.clone(), [-1., 1.5], [-1., 1.5]);
        for gx in 0..25 {
            for gy in 0..25 {
                let p = DVec2::new(-0.6 + 0.08 * f64::from(gx), -0.6 + 0.08 * f64::from(gy));
                let linear = super::super::frame::skin_hit(&tris, p).map(|(z, _, _)| z);
                assert_eq!(grid.hit(p), linear, "mismatch at {p:?}");
            }
        }
    }

    #[test]
    fn clip_segment_z_bounds_segments_to_orbit_floor() {
        assert_eq!(clip_segment_z([(0., -2.), (1., -1.5)], -1.), None);
        assert_eq!(
            clip_segment_z([(0., -0.5), (1., -0.2)], -1.),
            Some([(0., -0.5), (1., -0.2)])
        );
        let clipped = clip_segment_z([(0., -2.), (2., 0.)], -1.).expect("straddling segment");
        assert!((clipped[0].0 - 1.).abs() < 1e-12 && (clipped[0].1 + 1.).abs() < 1e-12);
        assert!((clipped[1].0 - 2.).abs() < 1e-12 && (clipped[1].1 - 0.).abs() < 1e-12);
    }

    #[test]
    fn clip_tri_box_catches_z_straddling_and_interior_extrema() {
        let fin = [
            DVec3::new(0., 0., -2.0),
            DVec3::new(0.2, 0., -2.0),
            DVec3::new(0.1, 0., 0.5),
        ];
        let clipped = clip_tri_box(fin, [-1., 1.], [-1., 1.], [-1.0, -0.2]);
        assert_ne!(clipped, [] as [DVec3; 0]);
        let z_min = clipped.iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
        let z_max = clipped.iter().map(|p| p.z).fold(f64::NEG_INFINITY, f64::max);
        assert!((z_min - (-1.0)).abs() < 1e-12);
        assert!((z_max - (-0.2)).abs() < 1e-12);

        let outside = [
            DVec3::new(2., 0., -0.5),
            DVec3::new(3., 0., -0.5),
            DVec3::new(2.5, 1., -0.5),
        ];
        assert_eq!(
            clip_tri_box(outside, [-1., 1.], [-1., 1.], [-1.0, 0.0]),
            [] as [DVec3; 0]
        );
    }

    #[test]
    fn push_distinct_shift_filters_near_duplicates_and_keeps_distinct_poses() {
        let eps_sq = 1e-6;
        let mut shifts = vec![vec![DVec3::ZERO; 2]];
        push_distinct_shift(&mut shifts, vec![DVec3::new(5e-4, 0., 0.), DVec3::ZERO], eps_sq);
        assert_eq!(shifts.len(), 1);
        push_distinct_shift(&mut shifts, vec![DVec3::new(2e-3, 0., 0.), DVec3::ZERO], eps_sq);
        assert_eq!(shifts.len(), 2);
        push_distinct_shift(&mut shifts, vec![DVec3::new(2.5e-3, 0., 0.), DVec3::ZERO], eps_sq);
        assert_eq!(shifts.len(), 2);
        push_distinct_shift(
            &mut shifts,
            vec![DVec3::new(2e-3, 0., 0.), DVec3::new(0., 2e-3, 0.)],
            eps_sq,
        );
        assert_eq!(shifts.len(), 3);
    }

    #[test]
    fn morph_catalog_expands_exact_weights_pairs_derived_and_bilateral_sided() {
        let names = [
            "eye.angry.L",
            "eye.angry.R",
            "eye.wide.L",
            "eye.wide.R",
            "brow.angry.L",
            "brow.angry.R",
            "mouth.frown",
            "mouth.oh",
            "mouth.surprised",
            "eye.smile.L",
            "eye.smile.R",
            "mouth.open",
            "mouth.smile",
            "brow.up",
            "eye.blink.L",
            "eye.blink_arc.L",
        ];
        let mut face = Mesh::default();
        for name in names {
            face.morphs.push((
                name.to_owned(),
                kata_model::Morph {
                    positions: Vec::new().into(),
                    normals: None,
                },
            ));
        }
        let catalog = MorphCatalog::new(&face, "L");
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        let modes = [ExpandSide::Bilateral("L", "R"), ExpandSide::Single("L")];
        for recipe in protocol().expressions.compounds.values() {
            let has_partial = recipe.values().any(|&w| w != 0. && w.abs() < 1.);
            for mode in modes {
                catalog.push_compound_variants(recipe, mode, false, &mut seen, &mut out);
                if has_partial {
                    catalog.push_compound_variants(recipe, mode, true, &mut seen, &mut out);
                }
            }
        }
        let as_named = |r: &ShiftRecipe| -> Vec<(&str, i64)> {
            r.iter()
                .map(|&(idx, w)| (face.morphs[idx].0.as_str(), (w * 1000.0).round() as i64))
                .collect()
        };
        let expanded: Vec<Vec<(&str, i64)>> = out.iter().map(as_named).collect();
        // Exact angry with bilateral sided brow.angry.L/R and 0.7 mouth.frown, plus pairwise eye+brow without frown.
        assert!(expanded.contains(&vec![
            ("brow.angry.L", 1000),
            ("brow.angry.R", 1000),
            ("eye.angry.L", 1000),
            ("eye.angry.R", 1000),
            ("mouth.frown", 700),
        ]));
        assert!(expanded.contains(&vec![
            ("brow.angry.L", 1000),
            ("brow.angry.R", 1000),
            ("eye.angry.L", 1000),
            ("eye.angry.R", 1000),
        ]));
        // Derived mouth.open_smile (0.5 open + 0.5 smile) in exact happy (0.5 brow.up) and unit corner (1.0 brow.up).
        assert!(expanded.contains(&vec![
            ("brow.up", 500),
            ("eye.smile.L", 1000),
            ("eye.smile.R", 1000),
            ("mouth.open", 500),
            ("mouth.smile", 500),
        ]));
        assert!(expanded.contains(&vec![
            ("brow.up", 1000),
            ("eye.smile.L", 1000),
            ("eye.smile.R", 1000),
            ("mouth.open", 500),
            ("mouth.smile", 500),
        ]));
        // Exact relaxed (0.5 blink + 1.0 blink_arc + 0.6 mouth.smile + 0.2 brow.up) and unit corner (3.5x total weight).
        assert!(expanded.contains(&vec![
            ("brow.up", 200),
            ("eye.blink.L", 500),
            ("eye.blink_arc.L", 1000),
            ("mouth.smile", 600),
        ]));
        assert!(expanded.contains(&vec![
            ("brow.up", 1000),
            ("eye.blink.L", 500),
            ("eye.blink_arc.L", 1000),
            ("mouth.smile", 1000),
        ]));
        // Surprised resolves direct mouth.surprised without aliasing to mouth.oh.
        assert!(expanded.contains(&vec![
            ("brow.up", 1000),
            ("eye.wide.L", 1000),
            ("eye.wide.R", 1000),
            ("mouth.surprised", 1000),
        ]));
        assert!(!expanded.iter().any(|r| r.iter().any(|&(n, _)| n == "mouth.oh")));
    }

    #[test]
    fn shift_recipes_emits_dyadic_blink_arc_samples_symmetrically_and_order_invariantly() {
        let make_face = |names: &[&str]| {
            let mut face = Mesh::default();
            for &name in names {
                face.morphs.push((
                    name.to_owned(),
                    kata_model::Morph {
                        positions: Vec::new().into(),
                        normals: None,
                    },
                ));
            }
            face
        };
        let named = |face: &Mesh, recipes: &[ShiftRecipe]| -> Vec<Vec<(String, i64)>> {
            recipes
                .iter()
                .map(|r| {
                    r.iter()
                        .map(|&(idx, w)| (face.morphs[idx].0.clone(), (w * 10_000.0).round() as i64))
                        .collect()
                })
                .collect()
        };
        let swap_side = |s: &str| match super::super::lids::parted(s) {
            (stem, Some("L")) => format!("{stem}.R"),
            (stem, Some("R")) => format!("{stem}.L"),
            _ => s.to_owned(),
        };

        let sided = make_face(&["eye.blink.L", "eye.blink.R", "eye.blink_arc.L", "eye.blink_arc.R"]);
        let left = named(&sided, &shift_recipes(&sided, "L"));
        let right = named(&sided, &shift_recipes(&sided, "R"));
        let expected_weights = [
            (1250, 4375),
            (2500, 7500),
            (3750, 9375),
            (5000, 10_000),
            (6250, 9375),
            (7500, 7500),
            (8750, 4375),
        ];
        for (bw, aw) in expected_weights {
            for expected in [
                vec![
                    ("eye.blink.L".to_owned(), bw),
                    ("eye.blink.R".to_owned(), bw),
                    ("eye.blink_arc.L".to_owned(), aw),
                    ("eye.blink_arc.R".to_owned(), aw),
                ],
                vec![("eye.blink.L".to_owned(), bw), ("eye.blink_arc.L".to_owned(), aw)],
                vec![("eye.blink.R".to_owned(), bw), ("eye.blink_arc.R".to_owned(), aw)],
            ] {
                assert!(left.contains(&expected), "missing {expected:?}");
            }
        }
        // Canonical order on L and R must mirror identically when swapping .L <-> .R.
        let mirrored_left: Vec<Vec<(String, i64)>> = left
            .iter()
            .map(|r| r.iter().map(|(n, w)| (swap_side(n), *w)).collect())
            .collect();
        assert_eq!(mirrored_left, right);

        // Shuffled input morph order must produce identical canonical recipes.
        let shuffled = make_face(&["eye.blink_arc.R", "eye.blink.R", "eye.blink_arc.L", "eye.blink.L"]);
        assert_eq!(named(&shuffled, &shift_recipes(&shuffled, "L")), left);
        assert_eq!(named(&shuffled, &shift_recipes(&shuffled, "R")), right);

        // Unsided blink + blink_arc emits each quadratic arc sample once.
        let unsided = make_face(&["eye.blink", "eye.blink_arc"]);
        let unsided_recipes = named(&unsided, &shift_recipes(&unsided, "L"));
        for (bw, aw) in expected_weights {
            let expected = vec![("eye.blink".to_owned(), bw), ("eye.blink_arc".to_owned(), aw)];
            assert_eq!(
                unsided_recipes.iter().filter(|r| **r == expected).count(),
                1,
                "expected single copy of {expected:?}"
            );
        }

        // Without eye.blink_arc, only linear single-state blink recipes are emitted.
        let linear_only = make_face(&["eye.blink.L", "eye.blink.R"]);
        let linear_recipes = named(&linear_only, &shift_recipes(&linear_only, "L"));
        assert_eq!(
            linear_recipes,
            vec![
                vec![("eye.blink.L".to_owned(), 10_000)],
                vec![("eye.blink.R".to_owned(), 10_000)],
            ]
        );
    }
}
