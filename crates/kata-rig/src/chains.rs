//! Generic curve-to-chain clustering and multi-chain capsule skinning.
use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use kata_kernel::skeleton::append_chains;
use kata_kernel::world_matrices;
use kata_model::{Skeleton, SkinColumns, SkinRows};

use crate::Error;

const SYMMETRY_EPS: f64 = 1e-6;
const MIN_ARC_LEN: f64 = 1e-6;
const MIN_LEAF_LEN: f64 = 0.01;
const LEAF_FRACTION: f64 = 0.25;
const SMOOTH_RELAX: f64 = 0.5;
const MIN_STATIONS: usize = 16;

#[derive(Debug)]
pub struct ClusterOutput {
    pub skeleton: Skeleton,
    pub chains: BTreeMap<String, Vec<String>>,
    pub cluster_sizes: BTreeMap<String, usize>,
    pub leaf_joints: Vec<String>,
    pub curve_assignments: Vec<String>,
}

#[derive(Debug)]
pub struct BindOutput {
    pub skin: SkinColumns,
    pub bound_points: usize,
    pub chains: usize,
    pub segments: usize,
    pub max_influences: usize,
    pub mean_root_weight: f64,
    pub max_dropped_weight: f64,
}

#[allow(clippy::cast_precision_loss)]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

fn dfs_polylines(
    u: usize,
    out_edges: &[Vec<usize>],
    visited_any: &mut [bool],
    on_stack: &mut [bool],
    path: &mut Vec<usize>,
    polylines: &mut Vec<Vec<usize>>,
) -> Result<(), Error> {
    if on_stack[u] {
        return Err(Error(format!("curves contain a cycle passing through vertex {u}")));
    }
    visited_any[u] = true;
    on_stack[u] = true;
    path.push(u);
    if out_edges[u].is_empty() {
        polylines.push(path.clone());
    } else {
        for &next in &out_edges[u] {
            dfs_polylines(next, out_edges, visited_any, on_stack, path, polylines)?;
        }
    }
    path.pop();
    on_stack[u] = false;
    Ok(())
}

fn extract_polylines(positions: &[[f32; 3]], edges: &[[u32; 2]]) -> Result<Vec<Vec<usize>>, Error> {
    if edges.is_empty() {
        return Err(Error("curves geometry must contain at least one edge".into()));
    }
    let n_pts = positions.len();
    for (i, p) in positions.iter().enumerate() {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(Error(format!("curve point {i} has non-finite coordinates")));
        }
    }
    let mut out_edges: Vec<Vec<usize>> = vec![Vec::new(); n_pts];
    let mut in_degree = vec![0_usize; n_pts];
    for (ei, &[u_raw, v_raw]) in edges.iter().enumerate() {
        let u = usize::try_from(u_raw).map_err(|_| Error("edge vertex index overflow".into()))?;
        let v = usize::try_from(v_raw).map_err(|_| Error("edge vertex index overflow".into()))?;
        if u >= n_pts || v >= n_pts {
            return Err(Error(format!(
                "edge {ei} references vertex out of range ({u}, {v}) for {n_pts} points"
            )));
        }
        if u == v {
            return Err(Error(format!("edge {ei} is a self-loop on vertex {u}")));
        }
        out_edges[u].push(v);
        in_degree[v] += 1;
    }
    for adj in &mut out_edges {
        adj.sort_unstable();
        adj.dedup();
    }

    let roots: Vec<usize> = (0..n_pts)
        .filter(|&u| in_degree[u] == 0 && !out_edges[u].is_empty())
        .collect();
    if roots.is_empty() {
        return Err(Error("curves contain a cycle with no root vertex".into()));
    }

    let mut polylines = Vec::new();
    let mut visited_any = vec![false; n_pts];
    let mut on_stack = vec![false; n_pts];
    let mut path = Vec::new();

    for root in roots {
        dfs_polylines(
            root,
            &out_edges,
            &mut visited_any,
            &mut on_stack,
            &mut path,
            &mut polylines,
        )?;
    }

    for u in 0..n_pts {
        if !out_edges[u].is_empty() && !visited_any[u] {
            return Err(Error(format!(
                "curves contain a disconnected cycle involving vertex {u}"
            )));
        }
    }
    Ok(polylines)
}

fn polyline_arc_length(points: &[DVec3]) -> f64 {
    points.windows(2).map(|w| (w[1] - w[0]).length()).sum()
}

fn resample_polyline(points: &[DVec3], stations: usize) -> Vec<DVec3> {
    debug_assert!(stations >= 2);
    debug_assert_ne!(points, []);
    if points.len() == 1 {
        return vec![points[0]; stations];
    }
    let mut cum = Vec::with_capacity(points.len());
    cum.push(0.0_f64);
    for w in points.windows(2) {
        cum.push(cum.last().copied().unwrap_or(0.0) + (w[1] - w[0]).length());
    }
    let total = *cum.last().unwrap_or(&0.0);
    if total <= 1e-12 {
        return vec![points[0]; stations];
    }
    let mut out = Vec::with_capacity(stations);
    let mut seg = 0_usize;
    let denom = usize_to_f64(stations - 1);
    for i in 0..stations {
        let target = total * (usize_to_f64(i) / denom);
        while seg + 2 < points.len() && cum[seg + 1] < target {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let len = s1 - s0;
        let t = if len > 1e-12 {
            ((target - s0) / len).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push(points[seg].lerp(points[seg + 1], t));
    }
    out
}

fn axis_index(axis: char) -> Result<usize, Error> {
    match axis.to_ascii_lowercase() {
        'x' => Ok(0),
        'y' => Ok(1),
        'z' => Ok(2),
        _ => Err(Error(format!("symmetry_axis must be 'x', 'y', or 'z'; got {axis:?}"))),
    }
}

fn curve_axis_coord(curve: &[DVec3], ax: usize) -> f64 {
    let root = curve[0][ax];
    if root.abs() > SYMMETRY_EPS {
        return root;
    }
    curve.iter().map(|p| p[ax]).sum::<f64>() / usize_to_f64(curve.len())
}

fn allocate_bucket_counts(bucket_sizes: &[usize], target_total: usize) -> Result<Vec<usize>, Error> {
    let n_buckets = bucket_sizes.len();
    if target_total < n_buckets {
        return Err(Error(format!(
            "count ({target_total}) must be at least the number of isolated curve buckets ({n_buckets})"
        )));
    }
    let mut alloc = vec![1_usize; n_buckets];
    let mut remaining = target_total - n_buckets;
    let caps: Vec<usize> = bucket_sizes.iter().map(|&sz| sz.saturating_sub(1)).collect();
    let total_cap: usize = caps.iter().sum();
    if remaining == 0 || total_cap == 0 {
        return Ok(alloc);
    }
    remaining = remaining.min(total_cap);

    let mut fracs: Vec<(usize, f64)> = Vec::with_capacity(n_buckets);
    let mut assigned_extra = 0_usize;
    for (b, &cap) in caps.iter().enumerate() {
        let exact = usize_to_f64(remaining) * usize_to_f64(cap) / usize_to_f64(total_cap);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let whole = (exact.floor() as usize).min(cap);
        alloc[b] += whole;
        assigned_extra += whole;
        fracs.push((b, exact - usize_to_f64(whole)));
    }
    let mut leftover = remaining - assigned_extra;
    fracs.sort_by(|&(ia, fa), &(ib, fb)| fb.total_cmp(&fa).then_with(|| ia.cmp(&ib)));
    for &(b, _) in &fracs {
        if leftover == 0 {
            break;
        }
        if alloc[b] < bucket_sizes[b] {
            alloc[b] += 1;
            leftover -= 1;
        }
    }
    Ok(alloc)
}

fn squared_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

struct WardMerge {
    cost: f64,
    left: usize,
    right: usize,
    node: usize,
}

fn ward_nearest_neighbor(
    u: usize,
    prev: Option<usize>,
    active: &[usize],
    dist: &[f64],
    min_member: &[usize],
    n: usize,
) -> (usize, f64) {
    let row = u * n;
    let mut best_v = usize::MAX;
    let mut best_cost = f64::INFINITY;
    let mut best_min = usize::MAX;
    for &v in active {
        if v == u {
            continue;
        }
        let cost = dist[row + v];
        let mv = min_member[v];
        let better = if cost + 1e-15 < best_cost {
            true
        } else if (cost - best_cost).abs() <= 1e-15 {
            if prev == Some(v) {
                true
            } else if prev == Some(best_v) {
                false
            } else {
                mv < best_min
            }
        } else {
            false
        };
        if better {
            best_cost = cost;
            best_v = v;
            best_min = mv;
        }
    }
    (best_v, best_cost)
}

fn cut_ward_dendrogram(n: usize, k: usize, mut merges: Vec<WardMerge>) -> Vec<Vec<usize>> {
    // Ward's merge cost is monotone; sorting by (cost, node) preserves topological order and cuts cleanly at k.
    merges.sort_by(|x, y| x.cost.total_cmp(&y.cost).then_with(|| x.node.cmp(&y.node)));

    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    members.resize_with(2 * n, Vec::new);
    let mut alive = vec![false; 2 * n];
    for flag in &mut alive[..n] {
        *flag = true;
    }
    for merge in merges.iter().take(n - k) {
        let mut combined = std::mem::take(&mut members[merge.left]);
        let right = std::mem::take(&mut members[merge.right]);
        combined.extend(right);
        combined.sort_unstable();
        alive[merge.left] = false;
        alive[merge.right] = false;
        alive[merge.node] = true;
        members[merge.node] = combined;
    }

    let mut out: Vec<Vec<usize>> = alive
        .into_iter()
        .enumerate()
        .filter(|&(_, is_live)| is_live)
        .map(|(id, _)| std::mem::take(&mut members[id]))
        .collect();
    out.sort_by_key(|cluster| cluster[0]);
    out
}

fn ward_cluster(features: &[Vec<f64>], k: usize) -> Vec<Vec<usize>> {
    let n = features.len();
    if k >= n {
        return (0..n).map(|i| vec![i]).collect();
    }
    if k <= 1 {
        return vec![(0..n).collect()];
    }

    // Flat symmetric Ward merge-cost matrix W(i, j) = (ni * nj / (ni + nj)) * ||mu_i - mu_j||^2.
    let mut dist = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let w = 0.5 * squared_dist(&features[i], &features[j]);
            dist[i * n + j] = w;
            dist[j * n + i] = w;
        }
    }

    // Exact O(N^2) Nearest-Neighbor Chain (Murtagh 1983) with Lance-Williams Ward updates.
    let mut active: Vec<usize> = (0..n).collect();
    let mut size = vec![1_usize; n];
    let mut node_of: Vec<usize> = (0..n).collect();
    let mut min_member: Vec<usize> = (0..n).collect();
    let mut node_cost = vec![0.0_f64; 2 * n];
    let mut merges: Vec<WardMerge> = Vec::with_capacity(n - 1);
    let mut chain: Vec<usize> = Vec::with_capacity(n);

    for step in 0..(n - 1) {
        if chain.is_empty() {
            let seed = *active
                .iter()
                .min_by_key(|&&slot| min_member[slot])
                .expect("active non-empty");
            chain.push(seed);
        }
        let (a, b, raw_cost) = loop {
            let u = *chain.last().expect("chain non-empty");
            let prev = (chain.len() >= 2).then(|| chain[chain.len() - 2]);
            let (best_v, best_cost) = ward_nearest_neighbor(u, prev, &active, &dist, &min_member, n);
            if prev == Some(best_v) {
                chain.pop();
                chain.pop();
                let (lo, hi) = if min_member[u] <= min_member[best_v] {
                    (u, best_v)
                } else {
                    (best_v, u)
                };
                break (lo, hi, best_cost);
            }
            chain.push(best_v);
        };

        let left_node = node_of[a];
        let right_node = node_of[b];
        let merged_node = n + step;
        let cost = raw_cost.max(node_cost[left_node]).max(node_cost[right_node]);
        node_cost[merged_node] = cost;
        merges.push(WardMerge {
            cost,
            left: left_node,
            right: right_node,
            node: merged_node,
        });

        let size_left = usize_to_f64(size[a]);
        let size_right = usize_to_f64(size[b]);
        let size_merged = size_left + size_right;
        let pos_b = active.iter().position(|&slot| slot == b).expect("b active");
        active.swap_remove(pos_b);
        for &c in &active {
            if c == a {
                continue;
            }
            let size_other = usize_to_f64(size[c]);
            let dist_left = dist[a * n + c];
            let dist_right = dist[b * n + c];
            let num = size_other.mul_add(
                -raw_cost,
                (size_right + size_other).mul_add(dist_right, (size_left + size_other) * dist_left),
            );
            let updated = (num / (size_merged + size_other)).max(0.0);
            dist[a * n + c] = updated;
            dist[c * n + a] = updated;
        }
        size[a] += size[b];
        node_of[a] = merged_node;
        min_member[a] = min_member[a].min(min_member[b]);
    }

    cut_ward_dendrogram(n, k, merges)
}

struct CurveBucket {
    group: String,
    side: Option<&'static str>,
    curves: Vec<usize>,
}

struct ClusterCentroid {
    azimuth: f64,
    root: [f64; 3],
    members: Vec<usize>,
    centroid: Vec<DVec3>,
}

fn build_buckets(
    curve_pts: &[Vec<DVec3>],
    groups: Option<&BTreeMap<String, Vec<usize>>>,
    symmetry_axis: Option<char>,
    count: usize,
) -> Result<Vec<CurveBucket>, Error> {
    let n_curves = curve_pts.len();
    let grouped: Vec<(String, Vec<usize>)> = if let Some(map) = groups {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for (name, indices) in map {
            if name.is_empty() {
                return Err(Error("group names must be non-empty".into()));
            }
            for &idx in indices {
                if idx >= n_curves {
                    return Err(Error(format!(
                        "group {name:?} references curve index {idx} out of range for {n_curves} curves"
                    )));
                }
                if !seen.insert(idx) {
                    return Err(Error(format!("curve index {idx} is assigned to more than one group")));
                }
            }
            if !indices.is_empty() {
                let mut sorted = indices.clone();
                sorted.sort_unstable();
                out.push((name.clone(), sorted));
            }
        }
        let remaining: Vec<usize> = (0..n_curves).filter(|idx| !seen.contains(idx)).collect();
        if !remaining.is_empty() {
            let mut fallback = "ungrouped".to_owned();
            let mut suffix = 2_usize;
            while map.contains_key(&fallback) {
                fallback = format!("ungrouped_{suffix}");
                suffix += 1;
            }
            out.push((fallback, remaining));
        }
        if out.is_empty() {
            return Err(Error("groups contain no curves".into()));
        }
        out
    } else {
        vec![(String::new(), (0..n_curves).collect())]
    };

    let Some(axis) = symmetry_axis else {
        return Ok(grouped
            .into_iter()
            .map(|(group, curves)| CurveBucket {
                group,
                side: None,
                curves,
            })
            .collect());
    };
    let ax = axis_index(axis)?;

    let mut split_three = Vec::new();
    let mut split_two = Vec::new();
    for (group, idxs) in &grouped {
        let (mut pos, mut neg, mut mid) = (Vec::new(), Vec::new(), Vec::new());
        let (mut pos_ge, mut neg_lt) = (Vec::new(), Vec::new());
        for &idx in idxs {
            let coord = curve_axis_coord(&curve_pts[idx], ax);
            if coord > SYMMETRY_EPS {
                pos.push(idx);
            } else if coord < -SYMMETRY_EPS {
                neg.push(idx);
            } else {
                mid.push(idx);
            }
            if coord >= 0.0 {
                pos_ge.push(idx);
            } else {
                neg_lt.push(idx);
            }
        }
        for (side, curves) in [("L", pos), ("R", neg), ("C", mid)] {
            if !curves.is_empty() {
                split_three.push(CurveBucket {
                    group: group.clone(),
                    side: Some(side),
                    curves,
                });
            }
        }
        for (side, curves) in [("L", pos_ge), ("R", neg_lt)] {
            if !curves.is_empty() {
                split_two.push(CurveBucket {
                    group: group.clone(),
                    side: Some(side),
                    curves,
                });
            }
        }
    }
    if split_three.len() <= count {
        Ok(split_three)
    } else {
        Ok(split_two)
    }
}

fn chain_label(prefix: &str, group: &str, side: Option<&str>, index: usize) -> String {
    let mut parts = vec![prefix];
    if !group.is_empty() {
        parts.push(group);
    }
    if let Some(side_tag) = side {
        parts.push(side_tag);
    }
    format!("{}_{index:02}", parts.join("_"))
}

fn cluster_bucket_centroids(
    bucket_curves: &[usize],
    k_bucket: usize,
    curve_pts: &[Vec<DVec3>],
    resampled: &[Vec<DVec3>],
    arc_lengths: &[f64],
    ref_xz: [f64; 2],
) -> Vec<ClusterCentroid> {
    let stations = resampled[0].len();
    let inv_sqrt_s = 1.0 / usize_to_f64(stations).sqrt();
    let r_scale: f64 = bucket_curves
        .iter()
        .map(|&ci| {
            let r = curve_pts[ci][0];
            (r.x - ref_xz[0]).hypot(r.z - ref_xz[1])
        })
        .sum::<f64>()
        / usize_to_f64(bucket_curves.len());

    let features: Vec<Vec<f64>> = bucket_curves
        .iter()
        .map(|&ci| {
            let mut feat = Vec::with_capacity(stations * 3 + 2);
            for &pt in &resampled[ci] {
                feat.push(pt.x * inv_sqrt_s);
                feat.push(pt.y * inv_sqrt_s);
                feat.push(pt.z * inv_sqrt_s);
            }
            let r = curve_pts[ci][0];
            let az = (r.x - ref_xz[0]).atan2(r.z - ref_xz[1]);
            feat.push(r_scale * az.cos());
            feat.push(r_scale * az.sin());
            feat
        })
        .collect();

    let mut out: Vec<ClusterCentroid> = ward_cluster(&features, k_bucket)
        .into_iter()
        .map(|members| {
            let global_members: Vec<usize> = members.iter().map(|&m| bucket_curves[m]).collect();
            let mut centroid = vec![DVec3::ZERO; stations];
            let mut weight_sum = 0.0_f64;
            for &ci in &global_members {
                let w = arc_lengths[ci].max(MIN_ARC_LEN);
                weight_sum += w;
                for (acc, &pt) in centroid.iter_mut().zip(resampled[ci].iter()) {
                    *acc += pt * w;
                }
            }
            for acc in &mut centroid {
                *acc /= weight_sum;
            }
            let root = centroid[0];
            ClusterCentroid {
                azimuth: (root.x - ref_xz[0]).atan2(root.z - ref_xz[1]),
                root: [root.x, root.y, root.z],
                members: global_members,
                centroid,
            }
        })
        .collect();

    out.sort_by(|a, b| {
        a.azimuth
            .total_cmp(&b.azimuth)
            .then_with(|| a.root[0].total_cmp(&b.root[0]))
            .then_with(|| a.root[1].total_cmp(&b.root[1]))
            .then_with(|| a.root[2].total_cmp(&b.root[2]))
    });
    out
}

struct ChainJoints {
    spec: Vec<(String, [f32; 3])>,
    names: Vec<String>,
    leaf: String,
}

fn build_chain_joints(cname: &str, centroid: &[DVec3], joints_per_chain: usize) -> ChainJoints {
    let joints_pos = resample_polyline(centroid, joints_per_chain);
    let seg_total = polyline_arc_length(&joints_pos);
    let mean_seg = seg_total / usize_to_f64(joints_per_chain - 1);
    let end_tan = (joints_pos[joints_per_chain - 1] - joints_pos[joints_per_chain - 2])
        .try_normalize()
        .unwrap_or(DVec3::NEG_Y);
    let leaf_len = (LEAF_FRACTION * mean_seg).max(MIN_LEAF_LEN);
    let leaf_pos = joints_pos[joints_per_chain - 1] + end_tan * leaf_len;

    let mut spec = Vec::with_capacity(joints_per_chain + 1);
    let mut jnames = Vec::with_capacity(joints_per_chain + 1);
    for (j, pos) in joints_pos.iter().enumerate() {
        let jname = format!("{cname}_{j:02}");
        #[allow(clippy::cast_possible_truncation)]
        spec.push((jname.clone(), [pos.x as f32, pos.y as f32, pos.z as f32]));
        jnames.push(jname);
    }
    let leaf_name = format!("{cname}_leaf");
    #[allow(clippy::cast_possible_truncation)]
    spec.push((
        leaf_name.clone(),
        [leaf_pos.x as f32, leaf_pos.y as f32, leaf_pos.z as f32],
    ));
    jnames.push(leaf_name.clone());
    ChainJoints {
        spec,
        names: jnames,
        leaf: leaf_name,
    }
}

/// Cluster directed curve polylines into non-overlapping VRM-1.0-compliant joint chains under `parent`.
#[allow(clippy::too_many_arguments)]
pub fn cluster_chains(
    positions: &[[f32; 3]],
    edges: &[[u32; 2]],
    skeleton: &Skeleton,
    parent: &str,
    count: usize,
    joints_per_chain: usize,
    prefix: &str,
    symmetry_axis: Option<char>,
    groups: Option<&BTreeMap<String, Vec<usize>>>,
) -> Result<ClusterOutput, Error> {
    if count == 0 {
        return Err(Error("count must be >= 1".into()));
    }
    if joints_per_chain < 2 {
        return Err(Error("joints_per_chain must be >= 2".into()));
    }
    if prefix.is_empty() {
        return Err(Error("prefix must be non-empty".into()));
    }
    let parent_idx = skeleton
        .index(parent)
        .ok_or_else(|| Error(format!("unknown parent joint {parent:?}")))?;
    let parent_u16 = u16::try_from(parent_idx).map_err(|_| Error("parent joint index exceeds u16".into()))?;

    let polylines = extract_polylines(positions, edges)?;
    let n_curves = polylines.len();
    let curve_pts: Vec<Vec<DVec3>> = polylines
        .iter()
        .map(|line| {
            line.iter()
                .map(|&v| {
                    let p = positions[v];
                    DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
                })
                .collect()
        })
        .collect();
    let arc_lengths: Vec<f64> = curve_pts.iter().map(|pts| polyline_arc_length(pts)).collect();

    let buckets = build_buckets(&curve_pts, groups, symmetry_axis, count)?;
    let bucket_sizes: Vec<usize> = buckets.iter().map(|b| b.curves.len()).collect();
    let alloc = allocate_bucket_counts(&bucket_sizes, count.min(n_curves))?;

    let worlds = world_matrices(skeleton);
    let pw = worlds[parent_idx];
    let ref_xz = [f64::from(pw[0][3]), f64::from(pw[2][3])];
    let stations = (joints_per_chain * 2).max(MIN_STATIONS);
    let resampled: Vec<Vec<DVec3>> = curve_pts.iter().map(|pts| resample_polyline(pts, stations)).collect();

    let mut append_specs = Vec::new();
    let mut chains = BTreeMap::new();
    let mut cluster_sizes = BTreeMap::new();
    let mut leaf_joints = Vec::new();
    let mut curve_assignments = vec![String::new(); n_curves];

    for (bucket, &k_bucket) in buckets.iter().zip(alloc.iter()) {
        let clustered =
            cluster_bucket_centroids(&bucket.curves, k_bucket, &curve_pts, &resampled, &arc_lengths, ref_xz);
        for (local_i, item) in clustered.into_iter().enumerate() {
            let cname = chain_label(prefix, &bucket.group, bucket.side, local_i);
            let built = build_chain_joints(&cname, &item.centroid, joints_per_chain);
            for &ci in &item.members {
                curve_assignments[ci].clone_from(&cname);
            }
            cluster_sizes.insert(cname.clone(), item.members.len());
            chains.insert(cname, built.names);
            leaf_joints.push(built.leaf);
            append_specs.push(built.spec);
        }
    }

    let mut out_skeleton = skeleton.clone();
    append_chains(&mut out_skeleton, Some(parent_u16), &append_specs).map_err(Error)?;
    Ok(ClusterOutput {
        skeleton: out_skeleton,
        chains,
        cluster_sizes,
        leaf_joints,
        curve_assignments,
    })
}

struct ChainSegment {
    joint_col: usize,
    group: i32,
    a: DVec3,
    b: DVec3,
    arc_start: f64,
    seg_len: f64,
}

fn polygon_adjacency(n_pts: usize, corner_points: &[u32], face_sizes: &[u32]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); n_pts];
    let mut cursor = 0_usize;
    for &sz_raw in face_sizes {
        let sz = sz_raw as usize;
        if cursor + sz > corner_points.len() {
            break;
        }
        if sz >= 2 {
            let slice = &corner_points[cursor..cursor + sz];
            for i in 0..sz {
                let u = slice[i] as usize;
                let v = slice[(i + 1) % sz] as usize;
                if u < n_pts && v < n_pts && u != v {
                    adj[u].push(v);
                    adj[v].push(u);
                }
            }
        }
        cursor += sz;
    }
    for neighbors in &mut adj {
        neighbors.sort_unstable();
        neighbors.dedup();
    }
    adj
}

fn smoothstep01(t: f64) -> f64 {
    let c = t.clamp(0.0, 1.0);
    c * c * 2.0_f64.mul_add(-c, 3.0)
}

fn skin_row<T>(rows: &SkinRows<T>, i: usize) -> &[T] {
    &rows.values[i * rows.width..(i + 1) * rows.width]
}

/// Bind mesh vertices across multiple joint chains with capsule-segment Gaussian falloff and root blending.
///
/// When `point_groups` and `chain_groups` are supplied, each vertex only receives influences from chains sharing
/// its group ID and Laplacian weight smoothing never crosses group boundaries.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn bind_chains(
    positions: &[[f32; 3]],
    corner_points: &[u32],
    face_sizes: &[u32],
    skeleton: &Skeleton,
    chains: &[Vec<String>],
    root_joint: &str,
    falloff_m: f64,
    root_blend_m: f64,
    smooth_iters: usize,
    max_influences: usize,
    mask_weights: Option<&[f64]>,
    existing_skin: Option<(&SkinRows<u16>, &SkinRows<f32>)>,
    point_groups: Option<&[i32]>,
    chain_groups: Option<&[i32]>,
) -> Result<BindOutput, Error> {
    if chains.is_empty() {
        return Err(Error("chains must contain at least one joint chain".into()));
    }
    if point_groups.is_some() != chain_groups.is_some() {
        return Err(Error("point_groups and chain_groups must be provided together".into()));
    }
    if let Some(cg) = chain_groups
        && cg.len() != chains.len()
    {
        return Err(Error(format!(
            "chain_groups length ({}) does not match chain count ({})",
            cg.len(),
            chains.len()
        )));
    }
    if !falloff_m.is_finite() || falloff_m <= 0.0 {
        return Err(Error(format!("falloff_m must be finite and > 0; got {falloff_m}")));
    }
    if !root_blend_m.is_finite() || root_blend_m < 0.0 {
        return Err(Error(format!(
            "root_blend_m must be finite and >= 0; got {root_blend_m}"
        )));
    }
    if max_influences == 0 {
        return Err(Error("max_influences must be >= 1".into()));
    }
    let root_idx = skeleton
        .index(root_joint)
        .ok_or_else(|| Error(format!("unknown root_joint {root_joint:?}")))?;
    let root_u16 = u16::try_from(root_idx).map_err(|_| Error("joint index exceeds u16".into()))?;

    let worlds = world_matrices(skeleton);
    let joint_pos = |idx: usize| -> DVec3 {
        let m = worlds[idx];
        DVec3::new(f64::from(m[0][3]), f64::from(m[1][3]), f64::from(m[2][3]))
    };

    let mut active_set = BTreeSet::new();
    active_set.insert(root_u16);
    let mut resolved_chains: Vec<Vec<usize>> = Vec::with_capacity(chains.len());
    for (ci, chain) in chains.iter().enumerate() {
        if chain.len() < 2 {
            return Err(Error(format!(
                "chain {ci} must contain at least 2 joints (including leaf); got {}",
                chain.len()
            )));
        }
        let mut idxs = Vec::with_capacity(chain.len());
        for name in chain {
            let j = skeleton
                .index(name)
                .ok_or_else(|| Error(format!("chain {ci} references unknown joint {name:?}")))?;
            idxs.push(j);
        }
        for &j in &idxs[..idxs.len() - 1] {
            let ju = u16::try_from(j).map_err(|_| Error("joint index exceeds u16".into()))?;
            active_set.insert(ju);
        }
        resolved_chains.push(idxs);
    }

    let n_pts = positions.len();
    if let Some(pg) = point_groups
        && pg.len() != n_pts
    {
        return Err(Error(format!(
            "point_groups length ({}) does not match point count ({n_pts})",
            pg.len()
        )));
    }
    for (i, pos) in positions.iter().enumerate() {
        if !pos.iter().all(|v| v.is_finite()) {
            return Err(Error(format!("point {i} has non-finite coordinates")));
        }
    }
    if let Some(mask) = mask_weights {
        if mask.len() != n_pts {
            return Err(Error(format!(
                "mask length ({}) does not match point count ({n_pts})",
                mask.len()
            )));
        }
        if let Some((i, &mw)) = mask
            .iter()
            .enumerate()
            .find(|&(_, &mw)| !mw.is_finite() || !(0.0..=1.0).contains(&mw))
        {
            return Err(Error(format!("mask[{i}] must be finite and in [0, 1]; got {mw}")));
        }
    }
    if let Some((ej, ew)) = existing_skin {
        if ej.len() != n_pts || ew.len() != n_pts || ej.width != ew.width {
            return Err(Error("existing skin dimensions do not match point count".into()));
        }
        for (&j, &w) in ej.values.iter().zip(ew.values.iter()) {
            if !w.is_finite() || w < 0.0 {
                return Err(Error(format!("existing skin weights must be finite and >= 0; got {w}")));
            }
            if w > 0.0 {
                if usize::from(j) >= skeleton.names.len() {
                    return Err(Error(format!("existing skin joint {j} out of range")));
                }
                active_set.insert(j);
            }
        }
    }

    let active_joints: Vec<u16> = active_set.into_iter().collect();
    let joint_to_col: BTreeMap<u16, usize> = active_joints.iter().enumerate().map(|(c, &j)| (j, c)).collect();
    let n_cols = active_joints.len();
    let root_col = joint_to_col[&root_u16];

    let mut segments = Vec::new();
    for (ci, idxs) in resolved_chains.iter().enumerate() {
        let group = chain_groups.map_or(0, |cg| cg[ci]);
        let mut arc = 0.0_f64;
        for pair in idxs.windows(2) {
            let a = joint_pos(pair[0]);
            let b = joint_pos(pair[1]);
            let seg_len = (b - a).length();
            let ju = u16::try_from(pair[0]).expect("validated u16");
            segments.push(ChainSegment {
                joint_col: joint_to_col[&ju],
                group,
                a,
                b,
                arc_start: arc,
                seg_len,
            });
            arc += seg_len;
        }
    }

    let n_segments = segments.len();
    if n_pts == 0 {
        let skin = kata_model::skin_columns(Vec::new(), 1);
        return Ok(BindOutput {
            skin,
            bound_points: 0,
            chains: chains.len(),
            segments: n_segments,
            max_influences,
            mean_root_weight: 0.0,
            max_dropped_weight: 0.0,
        });
    }

    let inv_falloff_sq = 1.0 / (falloff_m * falloff_m);
    let mut dense = vec![0.0_f64; n_pts * n_cols];
    let mut active_mask = vec![false; n_pts];
    let mut seg_d2 = vec![0.0_f64; n_segments];
    let mut seg_arc = vec![0.0_f64; n_segments];
    let mut seg_match = vec![false; n_segments];
    let mut row_buf = vec![0.0_f64; n_cols];
    let mut bound_points = 0_usize;
    let mut root_weight_sum = 0.0_f64;

    if let Some((ej, ew)) = existing_skin {
        for (v, (js, ws)) in ej.iter().zip(ew.iter()).enumerate() {
            let base = v * n_cols;
            for (&j, &w) in js.iter().zip(ws.iter()) {
                if w > 0.0 {
                    dense[base + joint_to_col[&j]] += f64::from(w);
                }
            }
        }
    } else {
        for v in 0..n_pts {
            dense[v * n_cols + root_col] = 1.0;
        }
    }

    for (v, raw_pos) in positions.iter().enumerate() {
        let mw = mask_weights.map_or(1.0, |m| m[v]);
        if mw <= 0.0 {
            continue;
        }
        active_mask[v] = true;
        bound_points += 1;
        let v_group = point_groups.map(|pg| pg[v]);
        let p = DVec3::new(f64::from(raw_pos[0]), f64::from(raw_pos[1]), f64::from(raw_pos[2]));
        let mut d2_min = f64::INFINITY;
        for (si, seg) in segments.iter().enumerate() {
            let allowed = v_group.is_none_or(|vg| vg >= 0 && seg.group == vg);
            seg_match[si] = allowed;
            if !allowed {
                continue;
            }
            let ab = seg.b - seg.a;
            let ab_len2 = ab.length_squared();
            let t = if ab_len2 > 1e-18 {
                ((p - seg.a).dot(ab) / ab_len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let closest = seg.a + ab * t;
            let d2 = (p - closest).length_squared();
            seg_d2[si] = d2;
            seg_arc[si] = f64::mul_add(t, seg.seg_len, seg.arc_start);
            if d2 < d2_min {
                d2_min = d2;
            }
        }

        row_buf.fill(0.0);
        let mut w_sum = 0.0_f64;
        let mut arc_sum = 0.0_f64;
        if d2_min.is_finite() {
            for (si, seg) in segments.iter().enumerate() {
                if !seg_match[si] {
                    continue;
                }
                let w = (-((seg_d2[si] - d2_min) * inv_falloff_sq)).exp();
                row_buf[seg.joint_col] += w;
                w_sum += w;
                arc_sum = w.mul_add(seg_arc[si], arc_sum);
            }
        }
        if w_sum > 0.0 {
            for val in &mut row_buf {
                *val /= w_sum;
            }
            let s_along = arc_sum / w_sum;
            let w_root = if root_blend_m > 0.0 {
                1.0 - smoothstep01(s_along / root_blend_m)
            } else {
                0.0
            };
            if w_root > 0.0 {
                let scale = 1.0 - w_root;
                for val in &mut row_buf {
                    *val *= scale;
                }
                row_buf[root_col] += w_root;
            }
        } else {
            row_buf[root_col] = 1.0;
        }

        let dst_row = &mut dense[v * n_cols..(v + 1) * n_cols];
        if mw < 1.0 {
            let inv = 1.0 - mw;
            for (dst, &src) in dst_row.iter_mut().zip(row_buf.iter()) {
                *dst = f64::mul_add(src, mw, *dst * inv);
            }
        } else {
            dst_row.copy_from_slice(&row_buf);
        }
    }

    if smooth_iters > 0 && bound_points > 0 && !face_sizes.is_empty() {
        let mut adj = polygon_adjacency(n_pts, corner_points, face_sizes);
        if let Some(pg) = point_groups {
            for (v, neighbors) in adj.iter_mut().enumerate() {
                let vg = pg[v];
                if vg < 0 {
                    neighbors.clear();
                } else {
                    neighbors.retain(|&nb| pg[nb] == vg);
                }
            }
        }
        let mut next = dense.clone();
        for _ in 0..smooth_iters {
            for v in 0..n_pts {
                let v_base = v * n_cols;
                if !active_mask[v] || adj[v].is_empty() {
                    next[v_base..v_base + n_cols].copy_from_slice(&dense[v_base..v_base + n_cols]);
                    continue;
                }
                let mw = mask_weights.map_or(1.0, |m| m[v]);
                let relax = SMOOTH_RELAX * mw;
                let inv_deg = 1.0 / usize_to_f64(adj[v].len());
                for c in 0..n_cols {
                    let nb_mean: f64 = adj[v].iter().map(|&nb| dense[nb * n_cols + c]).sum::<f64>() * inv_deg;
                    next[v_base + c] = relax.mul_add(nb_mean, (1.0 - relax) * dense[v_base + c]);
                }
            }
            std::mem::swap(&mut dense, &mut next);
        }
    }

    let mut rows: Vec<Vec<(u16, f32)>> = Vec::with_capacity(n_pts);
    let mut max_dropped_weight = 0.0_f64;
    let mut max_row_len = 1_usize;

    for v in 0..n_pts {
        if !active_mask[v] {
            if let Some((ej, ew)) = existing_skin {
                let mut kept = Vec::new();
                for (&j, &w) in skin_row(ej, v).iter().zip(skin_row(ew, v).iter()) {
                    if w > 0.0 {
                        kept.push((j, w));
                    }
                }
                max_row_len = max_row_len.max(kept.len());
                rows.push(kept);
            } else {
                rows.push(vec![(root_u16, 1.0_f32)]);
            }
            continue;
        }

        let v_row = &dense[v * n_cols..(v + 1) * n_cols];
        let mut pairs: Vec<(u16, f64)> = v_row
            .iter()
            .enumerate()
            .filter_map(|(c, &w)| (w > 0.0).then_some((active_joints[c], w)))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let total_pos: f64 = pairs.iter().map(|(_, w)| *w).sum();
        pairs.truncate(max_influences);
        let kept_sum: f64 = pairs.iter().map(|(_, w)| *w).sum();
        if total_pos > 0.0 {
            max_dropped_weight = max_dropped_weight.max((total_pos - kept_sum).max(0.0));
        }

        let mut final_row: Vec<(u16, f32)> = if kept_sum > 0.0 {
            pairs
                .into_iter()
                .filter_map(|(j, w)| {
                    #[allow(clippy::cast_possible_truncation)]
                    let wf = (w / kept_sum) as f32;
                    (wf > 0.0).then_some((j, wf))
                })
                .collect()
        } else {
            vec![(root_u16, 1.0_f32)]
        };
        if final_row.is_empty() {
            final_row.push((root_u16, 1.0_f32));
        } else {
            let sum_f32: f32 = final_row.iter().map(|(_, w)| *w).sum();
            if sum_f32 > 0.0 {
                for (_, w) in &mut final_row {
                    *w /= sum_f32;
                }
                let residual = 1.0_f32 - final_row.iter().map(|(_, w)| *w).sum::<f32>();
                final_row[0].1 += residual;
            }
        }
        let final_root_w: f64 = final_row
            .iter()
            .filter_map(|&(j, w)| (j == root_u16).then_some(f64::from(w)))
            .sum();
        root_weight_sum += final_root_w;
        max_row_len = max_row_len.max(final_row.len());
        rows.push(final_row);
    }

    let out_width = if bound_points == n_pts {
        max_row_len.min(max_influences).max(1)
    } else {
        let existing_w = existing_skin.map_or(1, |(ej, _)| ej.width);
        max_row_len.max(existing_w).max(1)
    };
    let skin = kata_model::skin_columns(rows, out_width);
    let mean_root_weight = if bound_points > 0 {
        root_weight_sum / usize_to_f64(bound_points)
    } else {
        0.0
    };

    Ok(BindOutput {
        skin,
        bound_points,
        chains: chains.len(),
        segments: n_segments,
        max_influences,
        mean_root_weight,
        max_dropped_weight,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use glam::Mat4;
    use kata_model::Skeleton;

    use super::{bind_chains, cluster_chains, skin_row};

    fn root_skeleton() -> Skeleton {
        let id = Mat4::IDENTITY.to_cols_array_2d();
        Skeleton {
            names: vec!["root".into(), "anchor".into()].into(),
            parents: vec![-1, 0].into(),
            translations: vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; 2].into(),
            scales: vec![[1.0; 3]; 2].into(),
            inverse_binds: vec![
                id,
                Mat4::from_translation(glam::Vec3::new(0.0, -1.0, 0.0))
                    .transpose()
                    .to_cols_array_2d(),
            ]
            .into(),
            bind_reference: None,
        }
    }

    #[test]
    fn clusters_symmetric_curves_into_disjoint_chains_with_leaf_joints() {
        let mut positions = Vec::new();
        let mut edges = Vec::new();
        // 24 symmetric polylines: 12 on +X, 12 on -X, 4 points each.
        for side in [-1.0_f32, 1.0_f32] {
            for k in 0_u16..12 {
                let angle = 0.1_f32.mul_add(f32::from(k), 0.25);
                let base = u32::try_from(positions.len()).expect("u32");
                for s in 0_u16..4 {
                    let t = f32::from(s) / 3.0;
                    positions.push([
                        side * 0.04_f32.mul_add(angle.sin(), 0.08),
                        0.3_f32.mul_add(-t, 1.0),
                        0.08 * angle.cos(),
                    ]);
                }
                edges.push([base, base + 1]);
                edges.push([base + 1, base + 2]);
                edges.push([base + 2, base + 3]);
            }
        }
        let skel = root_skeleton();
        let out = cluster_chains(&positions, &edges, &skel, "anchor", 4, 5, "strand", Some('x'), None)
            .expect("cluster_chains succeeds");
        assert_eq!(out.chains.len(), 4);
        assert_eq!(out.leaf_joints.len(), 4);
        assert_eq!(out.curve_assignments.len(), 24);
        assert_eq!(out.chains.keys().filter(|k| k.contains("_L_")).count(), 2);
        assert_eq!(out.chains.keys().filter(|k| k.contains("_R_")).count(), 2);
        for (cname, joints) in &out.chains {
            assert_eq!(joints.len(), 6, "{cname} must have 5 active + 1 leaf joint");
            assert!(out.leaf_joints.contains(joints.last().expect("leaf")));
            let first = out.skeleton.index(&joints[0]).expect("first");
            assert_eq!(out.skeleton.parents[first], 1, "root of chain must parent to anchor");
            for pair in joints.windows(2) {
                let p = out.skeleton.index(&pair[0]).expect("p");
                let c = out.skeleton.index(&pair[1]).expect("c");
                assert_eq!(out.skeleton.parents[c], i32::try_from(p).expect("i32"));
            }
        }
    }

    #[test]
    fn bind_chains_produces_smooth_normalized_weights_and_root_transition() {
        let skel = root_skeleton();
        let positions = vec![
            [-0.02, 1.0, 0.0],
            [-0.02, 0.9, 0.0],
            [-0.02, 0.8, 0.0],
            [0.02, 1.0, 0.0],
            [0.02, 0.9, 0.0],
            [0.02, 0.8, 0.0],
        ];
        let edges = vec![[0, 1], [1, 2], [3, 4], [4, 5]];
        let clustered =
            cluster_chains(&positions, &edges, &skel, "anchor", 2, 3, "curtain", Some('x'), None).expect("cluster");
        let chain_lists: Vec<Vec<String>> = clustered.chains.values().cloned().collect();

        // Curtain quad spanning between the two chains from root (y=1.0) to tip (y=0.8).
        let mesh_pts = vec![
            [-0.02, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.02, 1.0, 0.0],
            [-0.02, 0.85, 0.0],
            [0.0, 0.85, 0.0],
            [0.02, 0.85, 0.0],
        ];
        let corners = vec![0, 1, 4, 3, 1, 2, 5, 4];
        let sizes = vec![4, 4];
        let bound = bind_chains(
            &mesh_pts,
            &corners,
            &sizes,
            &clustered.skeleton,
            &chain_lists,
            "anchor",
            0.05,
            0.04,
            2,
            4,
            None,
            None,
            None,
            None,
        )
        .expect("bind_chains");

        let (joints, weights) = &bound.skin;
        assert!(joints.width <= 4);
        let anchor_u16 = u16::try_from(clustered.skeleton.index("anchor").expect("anchor")).expect("u16");
        for v in 0..mesh_pts.len() {
            let w_sum: f32 = skin_row(weights, v).iter().sum();
            assert!((w_sum - 1.0).abs() < 1e-5, "vertex {v} sum = {w_sum}");
            for (&j, &w) in skin_row(joints, v).iter().zip(skin_row(weights, v).iter()) {
                if w == 0.0 {
                    assert_eq!(j, 0);
                }
            }
        }
        // Root vertices (0, 1, 2) must carry strong anchor weight.
        for v in 0..3 {
            let anchor_w: f32 = skin_row(joints, v)
                .iter()
                .zip(skin_row(weights, v).iter())
                .filter_map(|(&j, &w)| (j == anchor_u16).then_some(w))
                .sum();
            assert!(anchor_w > 0.5, "root vertex {v} anchor weight too low: {anchor_w}");
        }
        // Mid-curtain vertex 4 (x=0, y=0.85) must blend across both left and right chains.
        let active_non_anchor: Vec<u16> = skin_row(joints, 4)
            .iter()
            .zip(skin_row(weights, 4).iter())
            .filter_map(|(&j, &w)| (w > 0.05 && j != anchor_u16).then_some(j))
            .collect();
        assert!(
            active_non_anchor.len() >= 2,
            "expected multi-chain blend at mid-curtain vertex 4, got {active_non_anchor:?}"
        );
    }

    #[test]
    fn groups_isolate_distinct_buckets_and_reject_undersized_count() {
        let skel = root_skeleton();
        let positions = vec![[0.0, 1.0, 0.1], [0.0, 0.8, 0.1], [0.01, 1.0, 0.1], [0.01, 0.8, 0.1]];
        let edges = vec![[0, 1], [2, 3]];
        let mut groups = BTreeMap::new();
        groups.insert("front".into(), vec![0]);
        groups.insert("back".into(), vec![1]);
        assert!(cluster_chains(&positions, &edges, &skel, "anchor", 1, 2, "c", None, Some(&groups)).is_err());
        let ok = cluster_chains(&positions, &edges, &skel, "anchor", 2, 2, "c", None, Some(&groups)).expect("ok");
        assert_eq!(ok.chains.len(), 2);
        assert_ne!(ok.curve_assignments[0], ok.curve_assignments[1]);

        // User group named "ungrouped" does not collide with synthetic remaining bucket.
        let mut col_groups = BTreeMap::new();
        col_groups.insert("ungrouped".into(), vec![0]);
        let col_ok =
            cluster_chains(&positions, &edges, &skel, "anchor", 2, 2, "c", None, Some(&col_groups)).expect("no clash");
        assert_eq!(col_ok.chains.len(), 2);
        assert!(col_ok.chains.keys().any(|k| k.contains("ungrouped_2")));
    }

    #[test]
    fn bind_chains_handles_partial_masks_relax_scaling_and_invalid_inputs() {
        let skel = root_skeleton();
        let clustered = cluster_chains(
            &[[0.0, 1.0, 0.0], [0.0, 0.8, 0.0]],
            &[[0, 1]],
            &skel,
            "anchor",
            1,
            3,
            "c",
            None,
            None,
        )
        .expect("cluster");
        let chain_lists: Vec<Vec<String>> = clustered.chains.values().cloned().collect();
        let mesh_pts = vec![[0.0, 0.8, 0.0], [0.05, 0.8, 0.0], [0.0, 0.85, 0.0]];
        let corners = vec![0, 1, 2];
        let sizes = vec![3];

        // Partial mask with no existing skin blends fractional mw against root_joint=1.0 and smooths cleanly.
        let mask = vec![0.25, 0.0, 1.0];
        let bound = bind_chains(
            &mesh_pts,
            &corners,
            &sizes,
            &clustered.skeleton,
            &chain_lists,
            "anchor",
            0.05,
            0.0,
            1,
            4,
            Some(&mask),
            None,
            None,
            None,
        )
        .expect("partial unskinned bind");
        let anchor_u16 = u16::try_from(clustered.skeleton.index("anchor").expect("anchor")).expect("u16");
        let (joints, weights) = &bound.skin;
        let anchor_of = |v: usize| -> f32 {
            skin_row(joints, v)
                .iter()
                .zip(skin_row(weights, v).iter())
                .filter_map(|(&j, &w)| (j == anchor_u16).then_some(w))
                .sum()
        };
        assert!((anchor_of(1) - 1.0).abs() < 1e-6);
        assert!(anchor_of(0) > 0.65);
        let expected_mean = f64::midpoint(f64::from(anchor_of(0)), f64::from(anchor_of(2)));
        assert!((bound.mean_root_weight - expected_mean).abs() < 1e-5);

        // Non-finite positions and negative existing weights are rejected cleanly.
        let bad_pts = vec![[f32::NAN, 0.8, 0.0], [0.05, 0.8, 0.0], [0.0, 0.85, 0.0]];
        assert!(
            bind_chains(
                &bad_pts,
                &corners,
                &sizes,
                &clustered.skeleton,
                &chain_lists,
                "anchor",
                0.05,
                0.0,
                0,
                4,
                None,
                None,
                None,
                None,
            )
            .is_err()
        );
        let bad_joints = kata_model::SkinRows {
            values: vec![0_u16; 3].into(),
            width: 1,
        };
        let bad_weights = kata_model::SkinRows {
            values: vec![-1.0_f32, 1.0, 1.0].into(),
            width: 1,
        };
        assert!(
            bind_chains(
                &mesh_pts,
                &corners,
                &sizes,
                &clustered.skeleton,
                &chain_lists,
                "anchor",
                0.05,
                0.0,
                0,
                4,
                Some(&mask),
                Some((&bad_joints, &bad_weights)),
                None,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn ward_cluster_matches_brute_force_and_scales_cleanly() {
        use super::{squared_dist, usize_to_f64, ward_cluster};

        fn brute_force_ward(features: &[Vec<f64>], k: usize) -> Vec<Vec<usize>> {
            let mut clusters: Vec<(Vec<usize>, Vec<f64>)> =
                features.iter().enumerate().map(|(i, f)| (vec![i], f.clone())).collect();
            while clusters.len() > k {
                let mut best = (0_usize, 1_usize, f64::INFINITY);
                for i in 0..clusters.len() {
                    let ni = usize_to_f64(clusters[i].0.len());
                    for j in (i + 1)..clusters.len() {
                        let nj = usize_to_f64(clusters[j].0.len());
                        let cost = (ni * nj / (ni + nj)) * squared_dist(&clusters[i].1, &clusters[j].1);
                        if cost < best.2 {
                            best = (i, j, cost);
                        }
                    }
                }
                let (rm_m, rm_f) = clusters.remove(best.1);
                let (lm, lf) = &mut clusters[best.0];
                let nl = usize_to_f64(lm.len());
                let nr = usize_to_f64(rm_m.len());
                for (a, &b) in lf.iter_mut().zip(rm_f.iter()) {
                    *a = f64::mul_add(b, nr, *a * nl) / (nl + nr);
                }
                lm.extend(rm_m);
                lm.sort_unstable();
            }
            let mut out: Vec<Vec<usize>> = clusters.into_iter().map(|(m, _)| m).collect();
            out.sort_by_key(|c| c[0]);
            out
        }

        // Deterministic pseudo-random 24 points in 6D: exact partition match against O(N^3) reference.
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_f = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let v = ((seed >> 11) as f64) / ((1_u64 << 53) as f64);
            v
        };
        let features: Vec<Vec<f64>> = (0..24).map(|_| (0..6).map(|_| next_f()).collect()).collect();
        for k in [1, 2, 4, 8, 15, 24] {
            let fast = ward_cluster(&features, k);
            let exact = brute_force_ward(&features, k);
            assert_eq!(fast, exact, "mismatch for k={k}");
        }

        // Degenerate all-identical points must terminate deterministically with valid partition.
        let identical = vec![vec![1.0, 2.0, 3.0]; 32];
        let p1 = ward_cluster(&identical, 5);
        let p2 = ward_cluster(&identical, 5);
        assert_eq!(p1, p2);
        assert_eq!(p1.len(), 5);
        let mut flat: Vec<usize> = p1.into_iter().flatten().collect();
        flat.sort_unstable();
        assert_eq!(flat, (0..32).collect::<Vec<_>>());
    }

    #[test]
    fn bind_chains_group_isolation_prevents_cross_group_bleed() {
        let skel = root_skeleton();
        let positions = vec![
            [-0.002, 1.0, 0.0],
            [-0.002, 0.8, 0.0],
            [0.002, 1.0, 0.0],
            [0.002, 0.8, 0.0],
        ];
        let edges = vec![[0, 1], [2, 3]];
        let clustered =
            cluster_chains(&positions, &edges, &skel, "anchor", 2, 3, "g", Some('x'), None).expect("cluster");
        let chain_lists: Vec<Vec<String>> = clustered.chains.values().cloned().collect();
        let anchor_u16 = u16::try_from(clustered.skeleton.index("anchor").expect("anchor")).expect("u16");
        let c0_joints: std::collections::BTreeSet<u16> = chain_lists[0][..chain_lists[0].len() - 1]
            .iter()
            .map(|n| u16::try_from(clustered.skeleton.index(n).expect("j")).expect("u16"))
            .collect();
        let c1_joints: std::collections::BTreeSet<u16> = chain_lists[1][..chain_lists[1].len() - 1]
            .iter()
            .map(|n| u16::try_from(clustered.skeleton.index(n).expect("j")).expect("u16"))
            .collect();

        // Two adjacent quads sharing an edge so Laplacian smoothing would bleed if not group-filtered.
        let mesh_pts = vec![
            [-0.002, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.002, 1.0, 0.0],
            [-0.002, 0.8, 0.0],
            [0.0, 0.8, 0.0],
            [0.002, 0.8, 0.0],
        ];
        let corners = vec![0, 1, 4, 3, 1, 2, 5, 4];
        let sizes = vec![4, 4];
        let pt_groups = vec![0, 0, 1, 0, 1, 1];
        let ch_groups = vec![0, 1];

        let isolated = bind_chains(
            &mesh_pts,
            &corners,
            &sizes,
            &clustered.skeleton,
            &chain_lists,
            "anchor",
            0.05,
            0.0,
            3,
            4,
            None,
            None,
            Some(&pt_groups),
            Some(&ch_groups),
        )
        .expect("isolated bind");

        let (joints, weights) = &isolated.skin;
        for (v, &g) in pt_groups.iter().enumerate() {
            let forbidden = if g == 0 { &c1_joints } else { &c0_joints };
            let bleed: f32 = skin_row(joints, v)
                .iter()
                .zip(skin_row(weights, v).iter())
                .filter_map(|(&j, &w)| (j != anchor_u16 && forbidden.contains(&j)).then_some(w))
                .sum();
            assert_eq!(bleed, 0.0, "vertex {v} in group {g} bled {bleed} into other group");
        }

        // Negative sentinel (-1) unassigned vertices must never match (-1) unmatched chains or smooth across each other.
        let unassigned_pts = vec![0, 0, -1, 0, -1, -1];
        let unmatched_chains = vec![0, -1];
        let sentinel_bound = bind_chains(
            &mesh_pts,
            &corners,
            &sizes,
            &clustered.skeleton,
            &chain_lists,
            "anchor",
            0.05,
            0.0,
            3,
            4,
            None,
            None,
            Some(&unassigned_pts),
            Some(&unmatched_chains),
        )
        .expect("sentinel bind");
        let (sj, sw) = &sentinel_bound.skin;
        for (v, &g) in unassigned_pts.iter().enumerate() {
            if g < 0 {
                let anchor_w: f32 = skin_row(sj, v)
                    .iter()
                    .zip(skin_row(sw, v).iter())
                    .filter_map(|(&j, &w)| (j == anchor_u16).then_some(w))
                    .sum();
                assert!(
                    (anchor_w - 1.0).abs() < 1e-6,
                    "unassigned vertex {v} must stay 100% on root_joint, got anchor_w={anchor_w}"
                );
            }
        }
    }
}
