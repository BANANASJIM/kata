//! Pattern-based all-quad patch quadrangulation (Takayama et al., SGP 2014) for 2..=6 sides.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec3, Vec3};
use kata_model::{Mesh, element_id};
use serde::Serialize;

use super::edge_key;

const CORNER_TOLERANCE_M: f64 = 1e-5;
const MAX_SIDES: usize = 6;
const MIN_SIDES: usize = 2;
const MIN_PERIMETER: usize = 4;

#[derive(Debug, Clone, Serialize)]
pub struct PoleSite {
    pub point_id: u64,
    pub valence: usize,
    pub at_m: [f32; 3],
}

#[derive(Debug, Clone, Serialize)]
pub struct QuadPatchReport {
    pub sides: Vec<usize>,
    pub perimeter: usize,
    pub pattern: String,
    pub points: usize,
    pub polygons: usize,
    pub interior_points: usize,
    pub valence_set: Vec<usize>,
    pub pole_sites: Vec<PoleSite>,
    pub quad_ratio: f32,
}

#[derive(Clone)]
struct QuadMesh {
    num_verts: usize,
    quads: Vec<[usize; 4]>,
    sides: Vec<Vec<usize>>,
    pattern: String,
}

struct MacroMesh {
    num_verts: usize,
    quads: Vec<[usize; 4]>,
    sides: Vec<Vec<usize>>,
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[ra] = rb;
        }
    }
}

impl MacroMesh {
    fn edge_widths(&self, seeded_widths: &[([usize; 2], usize)]) -> BTreeMap<(usize, usize), usize> {
        let mut edge_ids: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut register = |a: usize, b: usize| -> usize {
            let key = edge_key(a, b);
            let next = edge_ids.len();
            *edge_ids.entry(key).or_insert(next)
        };
        for &[v0, v1, v2, v3] in &self.quads {
            register(v0, v1);
            register(v1, v2);
            register(v2, v3);
            register(v3, v0);
        }
        let mut dsu = DisjointSet::new(edge_ids.len());
        for &[v0, v1, v2, v3] in &self.quads {
            let e01 = edge_ids[&edge_key(v0, v1)];
            let e12 = edge_ids[&edge_key(v1, v2)];
            let e23 = edge_ids[&edge_key(v2, v3)];
            let e30 = edge_ids[&edge_key(v3, v0)];
            dsu.union(e01, e23);
            dsu.union(e12, e30);
        }
        let mut root_width: BTreeMap<usize, usize> = BTreeMap::new();
        for &([a, b], width) in seeded_widths {
            debug_assert!(width >= 1);
            let root = dsu.find(edge_ids[&edge_key(a, b)]);
            if let Some(&prev) = root_width.get(&root) {
                debug_assert_eq!(prev, width, "conflicting chord widths on macro edge ({a}, {b})");
            } else {
                root_width.insert(root, width);
            }
        }
        edge_ids
            .into_iter()
            .map(|(key, id)| (key, *root_width.get(&dsu.find(id)).unwrap_or(&1)))
            .collect()
    }

    fn subdivide(&self, seeded_widths: &[([usize; 2], usize)], pattern: impl Into<String>) -> QuadMesh {
        let edge_width = self.edge_widths(seeded_widths);

        let mut next_vert = self.num_verts;
        let mut edge_inner: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (&key, &width) in &edge_width {
            if width > 1 {
                let mut inner = Vec::with_capacity(width - 1);
                for _ in 1..width {
                    inner.push(next_vert);
                    next_vert += 1;
                }
                edge_inner.insert(key, inner);
            }
        }

        let chain = |a: usize, b: usize| -> Vec<usize> {
            let key = edge_key(a, b);
            let mut out = Vec::with_capacity(edge_width[&key] + 1);
            out.push(a);
            if let Some(inner) = edge_inner.get(&key) {
                if a < b {
                    out.extend_from_slice(inner);
                } else {
                    out.extend(inner.iter().rev().copied());
                }
            }
            out.push(b);
            out
        };

        let mut quads = Vec::new();
        for &[v0, v1, v2, v3] in &self.quads {
            let bottom = chain(v0, v1);
            let top = chain(v3, v2);
            let left = chain(v0, v3);
            let right = chain(v1, v2);
            let nu = bottom.len() - 1;
            let nv = left.len() - 1;
            debug_assert_eq!(nu, top.len() - 1);
            debug_assert_eq!(nv, right.len() - 1);

            let mut grid = vec![vec![0usize; nu + 1]; nv + 1];
            grid[0].clone_from(&bottom);
            grid[nv].clone_from(&top);
            for j in 1..nv {
                grid[j][0] = left[j];
                grid[j][nu] = right[j];
                for slot in grid[j].iter_mut().take(nu).skip(1) {
                    *slot = next_vert;
                    next_vert += 1;
                }
            }
            for j in 0..nv {
                for i in 0..nu {
                    quads.push([grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]]);
                }
            }
        }

        let sides = self
            .sides
            .iter()
            .map(|side| {
                let mut fine = Vec::new();
                for pair in side.windows(2) {
                    let seg = chain(pair[0], pair[1]);
                    if fine.is_empty() {
                        fine.extend_from_slice(&seg);
                    } else {
                        fine.extend_from_slice(&seg[1..]);
                    }
                }
                fine
            })
            .collect();

        QuadMesh {
            num_verts: next_vert,
            quads,
            sides,
            pattern: pattern.into(),
        }
    }
}

impl QuadMesh {
    fn pad_side(&mut self, side_idx: usize, count: usize) {
        let n = self.sides.len();
        for _ in 0..count {
            let old = self.sides[side_idx].clone();
            let len = old.len() - 1;
            let mut outer = Vec::with_capacity(old.len());
            for _ in 0..=len {
                outer.push(self.num_verts);
                self.num_verts += 1;
            }
            for k in 0..len {
                self.quads.push([outer[k], outer[k + 1], old[k + 1], old[k]]);
            }
            self.sides[side_idx].clone_from(&outer);
            if n == 2 {
                let other = 1 - side_idx;
                let mut extended = Vec::with_capacity(self.sides[other].len() + 2);
                extended.push(outer[len]);
                extended.extend_from_slice(&self.sides[other]);
                extended.push(outer[0]);
                self.sides[other] = extended;
            } else {
                let prev = (side_idx + n - 1) % n;
                let next = (side_idx + 1) % n;
                self.sides[prev].push(outer[0]);
                self.sides[next].insert(0, outer[len]);
            }
        }
    }

    fn rotate_sides_right(&mut self, shift: usize) {
        let n = self.sides.len();
        self.sides.rotate_right(shift % n);
    }

    fn reflect(&mut self) {
        for q in &mut self.quads {
            q.reverse();
        }
        self.sides.reverse();
        for side in &mut self.sides {
            side.reverse();
        }
    }

    fn interior_pole_stats(&self) -> (usize, usize) {
        let mut boundary = BTreeSet::new();
        for side in &self.sides {
            boundary.extend(side.iter().copied());
        }
        let mut degree = vec![0usize; self.num_verts];
        for &q in &self.quads {
            for v in q {
                degree[v] += 1;
            }
        }
        let mut poles = 0;
        let mut max_valence = 4;
        for (v, &d) in degree.iter().enumerate() {
            if !boundary.contains(&v) && d > 0 {
                if d != 4 {
                    poles += 1;
                }
                max_valence = max_valence.max(d);
            }
        }
        (poles, max_valence)
    }
}

fn single_quad_mesh(sides: Vec<Vec<usize>>, pattern: &str) -> QuadMesh {
    QuadMesh {
        num_verts: 4,
        quads: vec![[0, 1, 2, 3]],
        sides,
        pattern: pattern.into(),
    }
}

fn solve_2(lengths: [usize; 2]) -> QuadMesh {
    let rot = usize::from(lengths[1] > lengths[0]);
    let [l0, l1] = if rot == 0 { lengths } else { [lengths[1], lengths[0]] };

    let mut mesh = if l1 == 1 {
        let mut m = single_quad_mesh(vec![vec![0, 1, 2, 3], vec![3, 0]], "2-1");
        m.pad_side(1, (l0 - 3) / 2);
        m
    } else if l1 == 2 {
        let mut m = single_quad_mesh(vec![vec![0, 1, 2], vec![2, 3, 0]], "2-2");
        m.pad_side(1, (l0 - 2) / 2);
        m
    } else {
        let macro_mesh = MacroMesh {
            num_verts: 8,
            quads: vec![[0, 1, 6, 5], [1, 2, 7, 6], [2, 3, 4, 7], [6, 7, 4, 5]],
            sides: vec![vec![0, 1, 2, 3], vec![3, 4, 5, 0]],
        };
        let wz = (l1 / 4).max(1);
        let wx = l1 - 2 * wz;
        let wy = (l0 - wx) / 2;
        macro_mesh.subdivide(&[([1, 2], wx), ([0, 1], wy), ([3, 4], wz)], "2-0")
    };

    if rot != 0 {
        mesh.rotate_sides_right(rot);
    }
    mesh
}

fn solve_3(lengths: [usize; 3]) -> QuadMesh {
    let sum = lengths[0] + lengths[1] + lengths[2];
    let half = sum / 2;
    let max_idx = (0..3)
        .max_by_key(|&i| lengths[i])
        .expect("3-sided patch has three sides");

    if lengths[max_idx] < half {
        let macro_mesh = MacroMesh {
            num_verts: 7,
            quads: vec![[0, 1, 6, 5], [2, 3, 6, 1], [4, 5, 6, 3]],
            sides: vec![vec![0, 1, 2], vec![2, 3, 4], vec![4, 5, 0]],
        };
        let wa = half - lengths[2];
        let wb = half - lengths[0];
        let wc = half - lengths[1];
        return macro_mesh.subdivide(&[([0, 1], wa), ([2, 3], wb), ([4, 5], wc)], "3-0");
    }

    let mut rot_l = [lengths[max_idx], lengths[(max_idx + 1) % 3], lengths[(max_idx + 2) % 3]];
    let reflected = rot_l[1] < rot_l[2];
    if reflected {
        rot_l.swap(1, 2);
    }
    let [l0, l1, l2] = rot_l;

    let mut mesh = if l0 == l1 + l2 {
        if l1 == 1 && l2 == 1 {
            single_quad_mesh(vec![vec![0, 1, 2], vec![2, 3], vec![3, 0]], "3-1")
        } else {
            let macro_mesh = MacroMesh {
                num_verts: 8,
                quads: vec![[0, 1, 6, 5], [1, 2, 7, 6], [2, 3, 4, 7], [5, 6, 7, 4]],
                sides: vec![vec![0, 1, 2, 3], vec![3, 4, 5], vec![5, 0]],
            };
            let mut m = macro_mesh.subdivide(&[], "3-1");
            m.pad_side(1, l2 - 1);
            m.pad_side(2, l1 - 2);
            m
        }
    } else {
        let k = (l0 - l1 - l2) / 2;
        let wb = k.div_ceil(2);
        let wc = (k + 1) - wb;
        let macro_mesh = MacroMesh {
            num_verts: 10,
            quads: vec![
                [5, 0, 6, 4],
                [0, 1, 7, 6],
                [6, 8, 3, 4],
                [1, 2, 9, 7],
                [2, 3, 8, 9],
                [7, 9, 8, 6],
            ],
            sides: vec![vec![0, 1, 2, 3, 4], vec![4, 5], vec![5, 0]],
        };
        let mut m = macro_mesh.subdivide(&[([4, 5], 1), ([0, 1], wb), ([1, 2], wc)], "3-2");
        m.pad_side(1, l2 - 1);
        m.pad_side(2, l1 - 1);
        m
    };

    if reflected {
        // Reflecting reverses [s0, s1, s2] -> [s2, s1, s0], so rotating right by 1 puts s0 back at index 0.
        mesh.reflect();
        mesh.rotate_sides_right(1);
    }
    mesh.rotate_sides_right(max_idx);
    mesh
}

fn solve_4(lengths: [usize; 4]) -> QuadMesh {
    let diff02 = lengths[0].abs_diff(lengths[2]);
    let diff13 = lengths[1].abs_diff(lengths[3]);
    let mut rot = usize::from(diff13 > diff02);
    if lengths[rot] < lengths[(rot + 2) % 4] {
        rot = (rot + 2) % 4;
    }
    let mut c = [
        lengths[rot],
        lengths[(rot + 1) % 4],
        lengths[(rot + 2) % 4],
        lengths[(rot + 3) % 4],
    ];
    let reflected = c[1] < c[3];
    if reflected {
        c.swap(1, 3);
    }
    let [l0, l1, l2, l3] = c;
    let d0 = l0 - l2;
    let d1 = l1 - l3;

    let mut mesh = if d0 == 0 && d1 == 0 {
        let macro_mesh = MacroMesh {
            num_verts: 4,
            quads: vec![[0, 1, 2, 3]],
            sides: vec![vec![0, 1], vec![1, 2], vec![2, 3], vec![3, 0]],
        };
        macro_mesh.subdivide(&[([0, 1], l0), ([1, 2], l1)], "4-0")
    } else if d1 == 0 {
        let macro_mesh = MacroMesh {
            num_verts: 8,
            quads: vec![[0, 1, 6, 5], [1, 2, 7, 6], [2, 3, 4, 7], [5, 6, 7, 4]],
            sides: vec![vec![0, 1, 2, 3], vec![3, 4], vec![4, 5], vec![5, 0]],
        };
        let pad_top = usize::from(l1 >= 2);
        let wz = l1 - pad_top;
        let mut m = macro_mesh.subdivide(&[([1, 2], l2), ([0, 1], d0 / 2), ([3, 4], wz)], "4-1");
        m.pad_side(2, pad_top);
        m
    } else if d0 == d1 {
        let macro_mesh = MacroMesh {
            num_verts: 7,
            quads: vec![[0, 1, 6, 5], [1, 2, 3, 6], [6, 3, 4, 5]],
            sides: vec![vec![0, 1, 2], vec![2, 3, 4], vec![4, 5], vec![5, 0]],
        };
        macro_mesh.subdivide(&[([0, 1], d1), ([1, 2], l2), ([2, 3], l3)], "4-2")
    } else {
        let macro_mesh = MacroMesh {
            num_verts: 11,
            quads: vec![
                [0, 1, 8, 7],
                [1, 2, 9, 8],
                [2, 3, 10, 9],
                [3, 4, 5, 10],
                [8, 9, 10, 5],
                [8, 5, 6, 7],
            ],
            sides: vec![vec![0, 1, 2, 3, 4], vec![4, 5, 6], vec![6, 7], vec![7, 0]],
        };
        macro_mesh.subdivide(
            &[([0, 1], d1), ([2, 3], l2), ([4, 5], l3), ([1, 2], (d0 - d1) / 2)],
            "4-3",
        )
    };

    if reflected {
        // Reflecting [s0, s1, s2, s3] -> [s3, s2, s1, s0]; rotating right by 1 yields [s0, s3, s2, s1].
        mesh.reflect();
        mesh.rotate_sides_right(1);
    }
    mesh.rotate_sides_right(rot);
    mesh
}

fn split_merged_side(mut mesh: QuadMesh, merge_idx: usize, first_len: usize) -> QuadMesh {
    let merged = mesh.sides.remove(merge_idx);
    let first = merged[..=first_len].to_vec();
    let second = merged[first_len..].to_vec();
    mesh.sides.insert(merge_idx, second);
    mesh.sides.insert(merge_idx, first);
    mesh
}

fn solve_5(lengths: [usize; 5]) -> QuadMesh {
    let half = lengths.iter().sum::<usize>() / 2;
    let mut w = [0isize; 5];
    for (i, slot) in w.iter_mut().enumerate() {
        *slot = half.cast_signed() - lengths[(i + 1) % 5].cast_signed() - lengths[(i + 2) % 5].cast_signed();
    }
    if w.iter().all(|&v| v >= 1) {
        let mut quads = Vec::with_capacity(5);
        let mut sides = Vec::with_capacity(5);
        let mut widths = Vec::with_capacity(5);
        for (i, &width) in w.iter().enumerate() {
            let ci = 2 * i;
            let mi = 2 * i + 1;
            let c_next = 2 * ((i + 1) % 5);
            let m_prev = 2 * ((i + 4) % 5) + 1;
            quads.push([ci, mi, 10, m_prev]);
            sides.push(vec![ci, mi, c_next]);
            widths.push(([ci, mi], width.cast_unsigned()));
        }
        let macro_mesh = MacroMesh {
            num_verts: 11,
            quads,
            sides,
        };
        return macro_mesh.subdivide(&widths, "5-0");
    }

    let mut best: Option<((usize, usize, usize, usize), QuadMesh)> = None;
    for merge in 0..5 {
        let mut reduced = [0usize; 4];
        reduced[0] = lengths[merge] + lengths[(merge + 1) % 5];
        reduced[1] = lengths[(merge + 2) % 5];
        reduced[2] = lengths[(merge + 3) % 5];
        reduced[3] = lengths[(merge + 4) % 5];
        let mut sub = solve_4(reduced);
        let (poles, max_val) = sub.interior_pole_stats();
        let imbalance = reduced[0].abs_diff(reduced[2]) + reduced[1].abs_diff(reduced[3]);
        let score = (poles, max_val, imbalance, sub.quads.len());
        if best.as_ref().is_none_or(|(s, _)| score < *s) {
            sub.pattern = format!("5-merge({})", sub.pattern);
            let mut restored = split_merged_side(sub, 0, lengths[merge]);
            restored.rotate_sides_right(merge);
            best = Some((score, restored));
        }
    }
    best.expect("5-sided merge always succeeds").1
}

struct HexCandidate {
    score: (usize, usize),
    rot: usize,
    pad: usize,
    widths: [usize; 6],
}

fn try_solve_6_pattern0(lengths: [usize; 6]) -> Option<QuadMesh> {
    let mut best: Option<HexCandidate> = None;
    for rot in 0..6 {
        let l = [
            lengths[rot],
            lengths[(rot + 1) % 6],
            lengths[(rot + 2) % 6],
            lengths[(rot + 3) % 6],
            lengths[(rot + 4) % 6],
            lengths[(rot + 5) % 6],
        ];
        let s012 = l[0] + l[1] + l[2];
        let s345 = l[3] + l[4] + l[5];
        if s012 < s345 {
            continue;
        }
        let p1 = (s012 - s345) / 2;
        if l[0] < p1 + 2 || l[2] < p1 + 2 || l[1] < 2 || l[3] < 2 || l[4] < 2 || l[5] < 2 {
            continue;
        }
        let l0p = (l[0] - p1).cast_signed();
        let l2p = (l[2] - p1).cast_signed();
        let l1 = l[1].cast_signed();
        let l3 = l[3].cast_signed();
        let l4 = l[4].cast_signed();
        let lo = 1isize.max(l0p - l3 + 1).max(l4 - l2p + 1);
        let hi = (l0p - 1).min(l4 - 1).min(l0p + l1 - l3 - 1);
        if lo > hi {
            continue;
        }
        let t = isize::midpoint(lo, hi).cast_unsigned();
        let wa = t;
        let wb = (l[0] - p1) - t;
        let wd = l[3] - wb;
        let wc = l[1] - wd;
        let wf = l[4] - t;
        let we = (l[2] - p1) - wf;
        let span = (hi - lo).cast_unsigned();
        let score = (p1, usize::MAX - span);
        if best.as_ref().is_none_or(|cand| score < cand.score) {
            best = Some(HexCandidate {
                score,
                rot,
                pad: p1,
                widths: [wa, wb, wc, wd, we, wf],
            });
        }
    }

    let HexCandidate {
        rot,
        pad: p1,
        widths: [wa, wb, wc, wd, we, wf],
        ..
    } = best?;
    let macro_mesh = MacroMesh {
        num_verts: 14,
        quads: vec![
            [0, 1, 12, 11],
            [2, 3, 12, 1],
            [4, 5, 13, 3],
            [6, 7, 13, 5],
            [8, 9, 13, 7],
            [10, 11, 12, 9],
            [12, 3, 13, 9],
        ],
        sides: vec![
            vec![0, 1, 2],
            vec![2, 3, 4],
            vec![4, 5, 6],
            vec![6, 7, 8],
            vec![8, 9, 10],
            vec![10, 11, 0],
        ],
    };
    let mut mesh = macro_mesh.subdivide(
        &[
            ([0, 1], wa),
            ([1, 2], wb),
            ([2, 3], wc),
            ([3, 4], wd),
            ([4, 5], we),
            ([5, 6], wf),
        ],
        if p1 == 0 { "6-0" } else { "6-1" },
    );
    mesh.pad_side(1, p1);
    mesh.rotate_sides_right(rot);
    Some(mesh)
}

fn solve_6(lengths: [usize; 6]) -> QuadMesh {
    if let Some(mesh) = try_solve_6_pattern0(lengths) {
        return mesh;
    }

    let mut best: Option<((usize, usize, usize), QuadMesh)> = None;
    for merge in 0..6 {
        let reduced = [
            lengths[merge] + lengths[(merge + 1) % 6],
            lengths[(merge + 2) % 6],
            lengths[(merge + 3) % 6],
            lengths[(merge + 4) % 6],
            lengths[(merge + 5) % 6],
        ];
        let mut sub = solve_5(reduced);
        let (poles, max_val) = sub.interior_pole_stats();
        let score = (poles, max_val, sub.quads.len());
        if best.as_ref().is_none_or(|(s, _)| score < *s) {
            sub.pattern = format!("6-merge({})", sub.pattern);
            let mut restored = split_merged_side(sub, 0, lengths[merge]);
            restored.rotate_sides_right(merge);
            best = Some((score, restored));
        }
    }
    best.expect("6-sided merge always succeeds").1
}

fn solve_topology(lengths: &[usize]) -> Result<QuadMesh, String> {
    match *lengths {
        [s0, s1] => Ok(solve_2([s0, s1])),
        [s0, s1, s2] => Ok(solve_3([s0, s1, s2])),
        [s0, s1, s2, s3] => Ok(solve_4([s0, s1, s2, s3])),
        [s0, s1, s2, s3, s4] => Ok(solve_5([s0, s1, s2, s3, s4])),
        [s0, s1, s2, s3, s4, s5] => Ok(solve_6([s0, s1, s2, s3, s4, s5])),
        _ => Err(format!(
            "quad_patch requires between {MIN_SIDES} and {MAX_SIDES} sides, got {}",
            lengths.len()
        )),
    }
}

fn validate_sides(sides: &[Vec<[f32; 3]>]) -> Result<(Vec<usize>, Vec<DVec3>), String> {
    let n = sides.len();
    if !(MIN_SIDES..=MAX_SIDES).contains(&n) {
        return Err(format!(
            "quad_patch requires between {MIN_SIDES} and {MAX_SIDES} sides, got {n}"
        ));
    }
    let mut lengths = Vec::with_capacity(n);
    for (i, side) in sides.iter().enumerate() {
        if side.len() < 2 {
            return Err(format!("side {i} needs at least 2 points (1 edge), got {}", side.len()));
        }
        if side.iter().flatten().any(|v| !v.is_finite()) {
            return Err(format!("side {i} contains non-finite coordinates"));
        }
        lengths.push(side.len() - 1);
    }
    for i in 0..n {
        let end = DVec3::from(sides[i][sides[i].len() - 1].map(f64::from));
        let next_start = DVec3::from(sides[(i + 1) % n][0].map(f64::from));
        let gap = end.distance(next_start);
        if gap > CORNER_TOLERANCE_M {
            return Err(format!(
                "side {i} end does not meet side {} start (gap {gap:.6} m > {CORNER_TOLERANCE_M:.0e} m)",
                (i + 1) % n
            ));
        }
    }
    let perimeter: usize = lengths.iter().sum();
    if perimeter < MIN_PERIMETER {
        return Err(format!(
            "quad_patch perimeter must be at least {MIN_PERIMETER} edges, got {perimeter}"
        ));
    }
    if !perimeter.is_multiple_of(2) {
        return Err(format!(
            "quad_patch requires an even perimeter (sum of side edge counts), got {perimeter} from {lengths:?}"
        ));
    }

    let mut boundary_positions = Vec::with_capacity(perimeter);
    for side in sides {
        for &p in &side[..side.len() - 1] {
            boundary_positions.push(DVec3::from(p.map(f64::from)));
        }
    }
    Ok((lengths, boundary_positions))
}

fn solve_harmonic(num_verts: usize, boundary_count: usize, quads: &[[usize; 4]], boundary_pos: &[DVec3]) -> Vec<DVec3> {
    let mut positions = vec![DVec3::ZERO; num_verts];
    positions[..boundary_count].copy_from_slice(boundary_pos);
    let inner_count = num_verts - boundary_count;
    if inner_count == 0 {
        return positions;
    }

    let mut neighbors: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); num_verts];
    let mut seen_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &[a, b, c, d] in quads {
        for [u, v] in [[a, b], [b, c], [c, d], [d, a]] {
            if seen_edges.insert(edge_key(u, v)) {
                *neighbors[u].entry(v).or_insert(0.0) += 1.0;
                *neighbors[v].entry(u).or_insert(0.0) += 1.0;
            }
        }
        // Symmetric quad-diagonal coupling prevents interior collapse onto collinear sides (e.g. pattern 3-2).
        for [u, v] in [[a, c], [b, d]] {
            *neighbors[u].entry(v).or_insert(0.0) += 0.25;
            *neighbors[v].entry(u).or_insert(0.0) += 0.25;
        }
    }

    let mut adj: Vec<Vec<(usize, f64)>> = Vec::with_capacity(inner_count);
    let mut deg: Vec<f64> = Vec::with_capacity(inner_count);
    let mut rhs: Vec<DVec3> = vec![DVec3::ZERO; inner_count];
    for (u, rhs_u) in rhs.iter_mut().enumerate() {
        let v = boundary_count + u;
        let nb = &neighbors[v];
        let mut weight_sum = 0.0;
        let mut inner = Vec::new();
        for (&w, &weight) in nb {
            weight_sum += weight;
            if w < boundary_count {
                *rhs_u += boundary_pos[w] * weight;
            } else {
                inner.push((w - boundary_count, weight));
            }
        }
        deg.push(weight_sum);
        adj.push(inner);
    }

    // Jacobi-preconditioned Conjugate Gradient for the SPD weighted Laplacian system.
    let apply_a = |vals: &[DVec3]| -> Vec<DVec3> {
        (0..inner_count)
            .map(|u| {
                let sum: DVec3 = adj[u].iter().map(|&(w, weight)| vals[w] * weight).sum();
                vals[u] * deg[u] - sum
            })
            .collect()
    };

    let mean: DVec3 = boundary_pos.iter().copied().sum::<DVec3>() / (boundary_count as f64);
    let mut sol = vec![mean; inner_count];
    let ax = apply_a(&sol);
    let mut res: Vec<DVec3> = (0..inner_count).map(|u| rhs[u] - ax[u]).collect();
    let mut pre: Vec<DVec3> = (0..inner_count).map(|u| res[u] / deg[u]).collect();
    let mut dir = pre.clone();
    let mut rz: f64 = res.iter().zip(&pre).map(|(a, b)| a.dot(*b)).sum();
    let rhs_norm_sq: f64 = rhs.iter().map(|v| v.length_squared()).sum();
    let tol_sq = 1e-22 * rhs_norm_sq.max(1.0);
    let max_iters = (4 * inner_count).max(200);

    for _ in 0..max_iters {
        let r_norm_sq: f64 = res.iter().map(|v| v.length_squared()).sum();
        if r_norm_sq <= tol_sq || rz <= 1e-30 {
            break;
        }
        let ap = apply_a(&dir);
        let pap: f64 = dir.iter().zip(&ap).map(|(a, b)| a.dot(*b)).sum();
        if pap <= 1e-30 {
            break;
        }
        let alpha = rz / pap;
        for u in 0..inner_count {
            sol[u] += dir[u] * alpha;
            res[u] -= ap[u] * alpha;
            pre[u] = res[u] / deg[u];
        }
        let rz_next: f64 = res.iter().zip(&pre).map(|(a, b)| a.dot(*b)).sum();
        let beta = rz_next / rz;
        for u in 0..inner_count {
            dir[u] = pre[u] + dir[u] * beta;
        }
        rz = rz_next;
    }

    positions[boundary_count..].copy_from_slice(&sol);
    positions
}

fn reindex_topology(topo: &QuadMesh, perimeter: usize) -> (usize, Vec<[usize; 4]>) {
    let mut remap: Vec<Option<usize>> = vec![None; topo.num_verts];
    let mut next_idx = 0usize;
    for side in &topo.sides {
        for &v in &side[..side.len() - 1] {
            debug_assert!(
                remap[v].is_none(),
                "boundary vertex repeated in pattern {}",
                topo.pattern
            );
            remap[v] = Some(next_idx);
            next_idx += 1;
        }
    }
    debug_assert_eq!(next_idx, perimeter);
    for &q in &topo.quads {
        for v in q {
            if remap[v].is_none() {
                remap[v] = Some(next_idx);
                next_idx += 1;
            }
        }
    }
    let quads = topo
        .quads
        .iter()
        .map(|&q| q.map(|v| remap[v].expect("mapped vertex")))
        .collect();
    (next_idx, quads)
}

/// Point count and quads for sides of these edge counts: the boundary in order, then the inner points.
pub(super) fn pattern(lengths: &[usize]) -> Result<(usize, Vec<[usize; 4]>), String> {
    Ok(reindex_topology(&solve_topology(lengths)?, lengths.iter().sum()))
}

/// The boundary and the inner points that `solve_harmonic` places.
pub(super) fn harmonic_points(num_verts: usize, quads: &[[usize; 4]], boundary: &[Vec3]) -> Vec<Vec3> {
    let ring: Vec<_> = boundary.iter().map(|p| p.as_dvec3()).collect();
    let solved = solve_harmonic(num_verts, ring.len(), quads, &ring);
    solved.into_iter().map(DVec3::as_vec3).collect()
}

/// The share of each boundary point in each inner point, as `solve_harmonic` places them.
pub(super) fn harmonic_shares(num_verts: usize, boundary_count: usize, quads: &[[usize; 4]]) -> Vec<Vec<f32>> {
    let mut shares = vec![vec![0.; boundary_count]; num_verts - boundary_count];
    // One solve carries three unit loads.
    for first in (0..boundary_count).step_by(3) {
        let mut loads = vec![DVec3::ZERO; boundary_count];
        for (axis, load) in loads[first..].iter_mut().take(3).enumerate() {
            load[axis] = 1.;
        }
        let solved = solve_harmonic(num_verts, boundary_count, quads, &loads);
        for (row, found) in shares.iter_mut().zip(&solved[boundary_count..]) {
            for (share, value) in row[first..].iter_mut().zip(found.to_array()) {
                *share = value as f32;
            }
        }
    }
    shares
}

/// Quadrangulate a closed boundary of 2..=6 ordered point chains into an all-quad mesh.
pub fn quad_patch(sides: &[Vec<[f32; 3]>]) -> Result<(Mesh, QuadPatchReport), String> {
    let (lengths, boundary_positions) = validate_sides(sides)?;
    let perimeter = boundary_positions.len();
    let topo = solve_topology(&lengths)?;
    let (num_verts, quads) = reindex_topology(&topo, perimeter);

    let solved = solve_harmonic(num_verts, perimeter, &quads, &boundary_positions);
    let positions: Vec<[f32; 3]> = solved.iter().map(|p| p.as_vec3().to_array()).collect();

    let tag_p = u64::from_le_bytes(*b"qpatch_p");
    let tag_f = u64::from_le_bytes(*b"qpatch_f");
    let mut point_ids = Vec::with_capacity(num_verts);
    for (side_idx, &len) in lengths.iter().enumerate() {
        for step in 0..len {
            point_ids.push(element_id(&[tag_p, 0, side_idx as u64, step as u64]));
        }
    }
    for interior_idx in 0..(num_verts - perimeter) {
        point_ids.push(element_id(&[tag_p, 1, interior_idx as u64]));
    }

    let mut indices = Vec::with_capacity(quads.len() * 2);
    let mut face_ids = Vec::with_capacity(quads.len());
    for &[a, b, c, d] in &quads {
        let [au, bu, cu, du] = [a, b, c, d].map(|i| u32::try_from(i).expect("mesh vertex index fits u32"));
        indices.extend([[au, bu, cu], [au, cu, du]]);
        face_ids.push(element_id(&[
            tag_f,
            point_ids[a],
            point_ids[b],
            point_ids[c],
            point_ids[d],
        ]));
    }

    let mut degree = vec![0usize; num_verts];
    for &q in &quads {
        for v in q {
            degree[v] += 1;
        }
    }
    let mut valence_set = BTreeSet::new();
    let mut pole_sites = Vec::new();
    for v in perimeter..num_verts {
        let d = degree[v];
        valence_set.insert(d);
        if d != 4 {
            pole_sites.push(PoleSite {
                point_id: point_ids[v],
                valence: d,
                at_m: positions[v],
            });
        }
    }

    let mesh = Mesh {
        positions: positions.into(),
        point_ids: Some(point_ids.into()),
        indices: indices.into(),
        polygon_sizes: Some(vec![4; quads.len()].into()),
        face_ids: Some(face_ids.into()),
        ..Mesh::default()
    };
    crate::subd::validate_cage(&mesh)?;

    let report = QuadPatchReport {
        sides: lengths,
        perimeter,
        pattern: topo.pattern,
        points: num_verts,
        polygons: quads.len(),
        interior_points: num_verts - perimeter,
        valence_set: valence_set.into_iter().collect(),
        pole_sites,
        quad_ratio: 1.0,
    };
    Ok((mesh, report))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::f64::consts::TAU;

    use glam::DVec3;

    use super::{QuadPatchReport, quad_patch};

    fn polygon_sides(lengths: &[usize]) -> Vec<Vec<[f32; 3]>> {
        let n = lengths.len();
        let corners: Vec<DVec3> = (0..n)
            .map(|i| {
                let angle = TAU * (i as f64) / (n as f64);
                DVec3::new(angle.cos(), angle.sin(), 0.0)
            })
            .collect();
        (0..n)
            .map(|i| {
                let a = corners[i];
                let b = corners[(i + 1) % n];
                let count = lengths[i];
                (0..=count)
                    .map(|k| {
                        let t = (k as f64) / (count as f64);
                        if n == 2 {
                            // Bow 2-sided lens outward so edges do not overlap.
                            let arc = std::f64::consts::PI * (i as f64 + t);
                            DVec3::new(arc.cos(), arc.sin(), 0.0).as_vec3().to_array()
                        } else {
                            a.lerp(b, t).as_vec3().to_array()
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn verify_patch(lengths: &[usize]) -> QuadPatchReport {
        let sides = polygon_sides(lengths);
        let (mesh, report) = quad_patch(&sides).unwrap_or_else(|e| panic!("failed on {lengths:?}: {e}"));
        let polys = mesh.polygons();
        assert_eq!(polys.len(), report.polygons);
        assert!(polys.iter().all(|p| p.corners.len() == 4));
        assert_eq!(report.quad_ratio, 1.0);
        assert_eq!(report.sides, lengths);

        // Verify manifoldness, consistent winding, and exact boundary loop match.
        let mut directed: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for poly in &polys {
            let c = &poly.corners;
            for k in 0..4 {
                *directed.entry((c[k], c[(k + 1) % 4])).or_default() += 1;
            }
        }
        for (&(u, v), &count) in &directed {
            assert_eq!(count, 1, "duplicate directed edge ({u}, {v}) on {lengths:?}");
            let rev = directed.get(&(v, u)).copied().unwrap_or(0);
            assert!(rev <= 1, "non-manifold edge ({u}, {v}) on {lengths:?}");
        }
        let perim = u32::try_from(report.perimeter).expect("perimeter fits u32");
        for i in 0..perim {
            let j = (i + 1) % perim;
            assert_eq!(
                directed.get(&(i, j)).copied().unwrap_or(0),
                1,
                "missing directed boundary edge ({i}, {j}) on {lengths:?}"
            );
            assert_eq!(
                directed.get(&(j, i)).copied().unwrap_or(0),
                0,
                "boundary edge ({i}, {j}) should not have opposite face on {lengths:?}"
            );
        }
        // Every interior vertex has valence in {3, 4, 5}.
        assert!(
            report.valence_set.iter().all(|&v| (3..=5).contains(&v)),
            "unexpected interior valence {:?} on {lengths:?} (pattern {})",
            report.valence_set,
            report.pattern
        );
        // Interior positions stay inside the planar unit circle convex hull.
        for p in mesh.positions.iter() {
            let r = f64::from(p[0]).hypot(f64::from(p[1]));
            assert!(
                r <= 1.0 + 1e-4,
                "interior point escaped convex hull on {lengths:?}: {p:?}"
            );
        }
        // Every quad on a planar convex polygon must have strictly positive signed area.
        for poly in &polys {
            let [a, b, c, d] = [0, 1, 2, 3].map(|k| mesh.positions[poly.corners[k] as usize]);
            let cross2 = |p: [f32; 3], q: [f32; 3], r: [f32; 3]| -> f64 {
                let ux = f64::from(q[0]) - f64::from(p[0]);
                let uy = f64::from(q[1]) - f64::from(p[1]);
                let vx = f64::from(r[0]) - f64::from(p[0]);
                let vy = f64::from(r[1]) - f64::from(p[1]);
                ux.mul_add(vy, -(uy * vx))
            };
            let area = f64::midpoint(cross2(a, b, c), cross2(a, c, d));
            assert!(
                area > 1e-6,
                "collapsed or inverted quad (area={area:.3e}) on {lengths:?} (pattern {})",
                report.pattern
            );
        }
        report
    }

    #[test]
    fn exhaustive_2_to_6_sided_patterns() {
        // N = 2
        for l0 in 1..=10 {
            for l1 in 1..=10 {
                if (l0 + l1) >= 4 && (l0 + l1) % 2 == 0 {
                    verify_patch(&[l0, l1]);
                }
            }
        }
        // N = 3
        for l0 in 1..=7 {
            for l1 in 1..=7 {
                for l2 in 1..=7 {
                    if (l0 + l1 + l2) % 2 == 0 {
                        verify_patch(&[l0, l1, l2]);
                    }
                }
            }
        }
        // N = 4
        for l0 in 1..=6 {
            for l1 in 1..=6 {
                for l2 in 1..=6 {
                    for l3 in 1..=6 {
                        if (l0 + l1 + l2 + l3) % 2 == 0 {
                            verify_patch(&[l0, l1, l2, l3]);
                        }
                    }
                }
            }
        }
        // N = 5
        for l0 in 1..=4 {
            for l1 in 1..=4 {
                for l2 in 1..=4 {
                    for l3 in 1..=4 {
                        for l4 in 1..=4 {
                            if (l0 + l1 + l2 + l3 + l4) % 2 == 0 {
                                verify_patch(&[l0, l1, l2, l3, l4]);
                            }
                        }
                    }
                }
            }
        }
        // N = 6 (representative + asymmetric + large)
        let six_cases = [
            [1, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 2],
            [3, 3, 3, 3, 3, 3],
            [4, 4, 4, 4, 4, 4],
            [2, 2, 1, 2, 1, 2],
            [4, 2, 2, 2, 2, 2],
            [5, 3, 2, 2, 2, 2],
            [6, 1, 1, 1, 1, 2],
            [8, 2, 3, 2, 3, 2],
            [2, 5, 2, 3, 2, 4],
            [1, 3, 5, 2, 1, 2],
            [4, 3, 5, 2, 4, 2],
        ];
        for case in six_cases {
            verify_patch(&case);
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(quad_patch(&[]).is_err());
        assert!(quad_patch(&[vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]).is_err());
        assert!(quad_patch(&polygon_sides(&[2, 2, 2, 2, 2, 2, 2])).is_err());
        assert!(quad_patch(&polygon_sides(&[1, 1])).is_err());
        assert!(quad_patch(&polygon_sides(&[3, 2, 2])).is_err());
        assert!(quad_patch(&polygon_sides(&[3, 2, 2, 2])).is_err());
        assert!(quad_patch(&polygon_sides(&[2, 2, 2, 2, 1])).is_err());
        assert!(quad_patch(&polygon_sides(&[2, 2, 2, 2, 2, 1])).is_err());
        // Zero-length side (only 1 point)
        let mut bad = polygon_sides(&[2, 2, 2, 2]);
        bad[0].truncate(1);
        assert!(quad_patch(&bad).is_err());
        // Mismatched corner endpoints
        let mut gap = polygon_sides(&[2, 2, 2, 2]);
        gap[1][0][0] += 0.5;
        assert!(quad_patch(&gap).is_err());
    }
}
