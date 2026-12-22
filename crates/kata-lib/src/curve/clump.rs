//! Generic multi-level hierarchical curve clumping with profile ramp, twist, and group-isolated crossover.

use std::collections::BTreeMap;

use glam::{DQuat, DVec3};
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

use super::rmf::{compute_vertex_rmf, transport_graph_normals};
use super::{CurveGraph, SplitMix64, to_f32};

const MIN_VEC_SQ: f64 = 1e-20;

const fn default_true() -> bool {
    true
}

fn default_clump_profile() -> Vec<[f64; 2]> {
    vec![[0.0, 0.0], [0.35, 0.45], [0.85, 0.85], [1.0, 0.98]]
}

/// Parameters for [`curve_clump`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClumpSpec {
    #[serde(default)]
    pub clump_count: Option<usize>,
    #[serde(default = "default_clump_profile")]
    pub clump_profile: Vec<[f64; 2]>,
    #[serde(default)]
    pub twist_deg: f64,
    #[serde(default)]
    pub crossover_rate: f64,
    #[serde(default)]
    pub group_attr: Option<String>,
    #[serde(default = "default_true")]
    pub preserve_length: bool,
    #[serde(default)]
    pub seed: u64,
}

impl Default for ClumpSpec {
    fn default() -> Self {
        Self {
            clump_count: None,
            clump_profile: default_clump_profile(),
            twist_deg: 0.0,
            crossover_rate: 0.0,
            group_attr: None,
            preserve_length: true,
            seed: 0,
        }
    }
}

/// Summary report returned by [`curve_clump`].
#[derive(Clone, Debug, Serialize)]
pub struct ClumpReport {
    pub curves: usize,
    pub clump_guides: usize,
    pub groups: usize,
    pub crossovers: usize,
    pub used_guide_index: bool,
    pub max_displacement_m: f64,
}

struct GuideCurve {
    root_pos: DVec3,
    group: i32,
    u_coords: Vec<f64>,
    points: Vec<DVec3>,
    tangents: Vec<DVec3>,
}

impl GuideCurve {
    fn from_chain(graph: &CurveGraph, chain: &super::Chain, group: i32) -> Self {
        let pts: Vec<DVec3> = chain.vertices.iter().map(|&v| graph.positions[v]).collect();
        let m = pts.len();
        let mut s = Vec::with_capacity(m);
        s.push(0.0_f64);
        for pair in pts.windows(2) {
            s.push(s[s.len() - 1] + pair[0].distance(pair[1]));
        }
        let total = s[m - 1];
        #[allow(clippy::cast_precision_loss)]
        let u_coords: Vec<f64> = if total > 1e-12 {
            s.iter().map(|&v| (v / total).clamp(0.0, 1.0)).collect()
        } else {
            let denom = (m - 1).max(1) as f64;
            (0..m).map(|i| (i as f64) / denom).collect()
        };
        let tangents = super::rmf::polyline_tangents(&pts);
        Self {
            root_pos: pts[0],
            group,
            u_coords,
            points: pts,
            tangents,
        }
    }

    fn eval(&self, u: f64) -> (DVec3, DVec3) {
        let m = self.u_coords.len();
        if m == 1 || u <= 0.0 {
            return (self.points[0], self.tangents[0]);
        }
        if u >= 1.0 {
            return (self.points[m - 1], self.tangents[m - 1]);
        }
        let idx = self.u_coords.partition_point(|&v| v < u).saturating_sub(1).min(m - 2);
        let u0 = self.u_coords[idx];
        let u1 = self.u_coords[idx + 1];
        let alpha = if (u1 - u0) > 1e-12 {
            ((u - u0) / (u1 - u0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p = self.points[idx].lerp(self.points[idx + 1], alpha);
        let t = self.tangents[idx]
            .lerp(self.tangents[idx + 1], alpha)
            .try_normalize()
            .unwrap_or(self.tangents[idx]);
        (p, t)
    }
}

fn validate_profile(profile: &[[f64; 2]]) -> Result<Vec<[f64; 2]>, String> {
    if profile.is_empty() {
        return Err("clump_profile must contain at least one (u, weight) pair".into());
    }
    let mut sorted = profile.to_vec();
    for &[u, w] in &sorted {
        if !u.is_finite() || !(0.0..=1.0).contains(&u) {
            return Err(format!("clump_profile u must be in [0, 1], got {u}"));
        }
        if !w.is_finite() || !(0.0..=1.0).contains(&w) {
            return Err(format!("clump_profile weight must be in [0, 1], got {w}"));
        }
    }
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]));
    Ok(sorted)
}

fn eval_profile(profile: &[[f64; 2]], u: f64) -> f64 {
    let uc = u.clamp(0.0, 1.0);
    if profile.len() == 1 || uc <= profile[0][0] {
        return profile[0][1];
    }
    let last = profile.len() - 1;
    if uc >= profile[last][0] {
        return profile[last][1];
    }
    let idx = profile.partition_point(|p| p[0] < uc).saturating_sub(1).min(last - 1);
    let [u0, w0] = profile[idx];
    let [u1, w1] = profile[idx + 1];
    let alpha = if (u1 - u0) > 1e-12 {
        ((uc - u0) / (u1 - u0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (w1 - w0).mul_add(alpha, w0)
}

fn read_chain_groups(
    graph: &CurveGraph,
    chains: &[super::Chain],
    group_attr: Option<&str>,
) -> Result<Vec<i32>, String> {
    let Some(name) = group_attr else {
        return Ok(vec![0; chains.len()]);
    };
    if let Some(attr) = graph.extra_point_attrs.get(name) {
        if attr.width != 1 {
            return Err(format!("point attribute {name:?} must have width 1"));
        }
        let vals: Vec<i32> = match &attr.values {
            Values::I32(v) => v.to_vec(),
            Values::F32(v) =>
            {
                #[allow(clippy::cast_possible_truncation)]
                v.iter().map(|&x| x.round() as i32).collect()
            }
        };
        return Ok(chains.iter().map(|c| vals[c.vertices[0]]).collect());
    }
    if let Some(attr) = graph.extra_edge_attrs.get(name) {
        if attr.width != 1 {
            return Err(format!("edge attribute {name:?} must have width 1"));
        }
        let vals: Vec<i32> = match &attr.values {
            Values::I32(v) => v.to_vec(),
            Values::F32(v) =>
            {
                #[allow(clippy::cast_possible_truncation)]
                v.iter().map(|&x| x.round() as i32).collect()
            }
        };
        return Ok(chains
            .iter()
            .map(|c| c.edge_indices.first().map_or(0, |&ei| vals[ei]))
            .collect());
    }
    Err(format!("group_attr {name:?} not found on curve geometry"))
}

fn read_existing_guide_indices(graph: &CurveGraph, chains: &[super::Chain]) -> Option<Vec<i32>> {
    let attr = graph.extra_point_attrs.get("guide_index")?;
    if attr.width != 1 {
        return None;
    }
    let Values::I32(vals) = &attr.values else {
        return None;
    };
    Some(chains.iter().map(|c| vals[c.vertices[0]]).collect())
}

/// Deterministic farthest-point sampling within each group partition so every non-empty group gets >= 1 clump center.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn select_sparse_clump_guides(
    graph: &CurveGraph,
    chains: &[super::Chain],
    groups: &[i32],
    clump_count: usize,
    seed: u64,
) -> Vec<GuideCurve> {
    let mut by_group: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (ci, &g) in groups.iter().enumerate() {
        by_group.entry(g).or_default().push(ci);
    }

    let n_groups = by_group.len();
    let total_chains = chains.len();
    let target_total = clump_count.min(total_chains).max(n_groups);

    // Allocate per-group quotas proportional to group size, guaranteeing at least 1 center per non-empty group.
    let mut quotas: BTreeMap<i32, usize> = by_group.keys().map(|&g| (g, 1)).collect();
    let mut allocated = n_groups;
    if target_total > allocated {
        let extra = target_total - allocated;
        let mut remainders: Vec<(i32, f64)> = Vec::with_capacity(n_groups);
        for (&g, members) in &by_group {
            let cap = members.len().saturating_sub(1);
            let share = (extra as f64) * (members.len() as f64) / (total_chains as f64);
            let add = (share.floor() as usize).min(cap);
            *quotas.get_mut(&g).expect("group key") += add;
            allocated += add;
            remainders.push((g, share - share.floor()));
        }
        remainders.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        while allocated < target_total {
            let mut progressed = false;
            for &(g, _) in &remainders {
                if allocated >= target_total {
                    break;
                }
                let q = quotas.get_mut(&g).expect("group key");
                if *q < by_group[&g].len() {
                    *q += 1;
                    allocated += 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    let mut selected_guides = Vec::with_capacity(allocated);
    for (grp, members) in by_group {
        let k = quotas[&grp].min(members.len());
        let mut rng = SplitMix64::new(seed ^ (u64::from(grp.cast_unsigned()).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        #[allow(clippy::cast_possible_truncation)]
        let first_local = (rng.next_u64() as usize) % members.len();
        let mut chosen_local = Vec::with_capacity(k);
        chosen_local.push(first_local);

        let root_pts: Vec<DVec3> = members
            .iter()
            .map(|&ci| graph.positions[chains[ci].vertices[0]])
            .collect();
        let mut min_dist_sq = vec![f64::INFINITY; members.len()];
        let first_p = root_pts[first_local];
        for (idx, &p) in root_pts.iter().enumerate() {
            min_dist_sq[idx] = p.distance_squared(first_p);
        }

        while chosen_local.len() < k {
            let mut best_idx = 0_usize;
            let mut best_d2 = -1.0_f64;
            for (idx, &d2) in min_dist_sq.iter().enumerate() {
                if d2 > best_d2 {
                    best_d2 = d2;
                    best_idx = idx;
                }
            }
            chosen_local.push(best_idx);
            let p_new = root_pts[best_idx];
            for (idx, &p) in root_pts.iter().enumerate() {
                min_dist_sq[idx] = min_dist_sq[idx].min(p.distance_squared(p_new));
            }
        }

        for local in chosen_local {
            let ci = members[local];
            selected_guides.push(GuideCurve::from_chain(graph, &chains[ci], grp));
        }
    }
    selected_guides
}

/// Applies generic multi-level hierarchical clumping to directed edge-curve chains.
#[allow(clippy::too_many_lines)]
pub fn curve_clump(
    curves: &Mesh,
    clump_guides: Option<&Mesh>,
    spec: &ClumpSpec,
) -> Result<(Mesh, ClumpReport), String> {
    let profile = validate_profile(&spec.clump_profile)?;
    if !spec.twist_deg.is_finite() {
        return Err(format!("twist_deg must be finite, got {}", spec.twist_deg));
    }
    if !spec.crossover_rate.is_finite() || !(0.0..=1.0).contains(&spec.crossover_rate) {
        return Err(format!(
            "crossover_rate must be finite and in [0, 1], got {}",
            spec.crossover_rate
        ));
    }

    let mut graph = CurveGraph::from_mesh(curves)?;
    let chains = graph.unbranched_chains()?;
    if chains.is_empty() {
        return Err("curve_clump requires at least one curve chain".into());
    }
    let chain_groups = read_chain_groups(&graph, &chains, spec.group_attr.as_deref())?;

    let guides: Vec<GuideCurve> = if let Some(guide_mesh) = clump_guides {
        let g_graph = CurveGraph::from_mesh(guide_mesh)?;
        let g_chains = g_graph.unbranched_chains()?;
        if g_chains.is_empty() {
            return Err("clump_guides must contain at least one curve chain".into());
        }
        let g_groups = read_chain_groups(&g_graph, &g_chains, spec.group_attr.as_deref())?;
        g_chains
            .iter()
            .enumerate()
            .map(|(gi, ch)| GuideCurve::from_chain(&g_graph, ch, g_groups[gi]))
            .collect()
    } else {
        let Some(count) = spec.clump_count else {
            return Err("provide clump_guides or a positive clump_count".into());
        };
        if count == 0 {
            return Err("clump_count must be at least 1".into());
        }
        select_sparse_clump_guides(&graph, &chains, &chain_groups, count, spec.seed)
    };

    let mut guides_by_group: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (gi, g) in guides.iter().enumerate() {
        guides_by_group.entry(g.group).or_default().push(gi);
    }

    // Honor existing `point["guide_index"]` when explicit `clump_guides` match valid in-group indices
    // and are spatially consistent (so passing a finer multi-stage `clump_guides` set automatically re-binds).
    let existing_gi = clump_guides.and_then(|_| read_existing_guide_indices(&graph, &chains));
    let use_existing_gi = existing_gi.as_ref().is_some_and(|indices| {
        let all_valid = indices.iter().enumerate().all(|(ci, &gi)| {
            usize::try_from(gi).is_ok_and(|u| u < guides.len() && guides[u].group == chain_groups[ci])
        });
        if !all_valid {
            return false;
        }
        let max_gi = indices.iter().copied().max().unwrap_or(0);
        if usize::try_from(max_gi).is_ok_and(|m| guides.len() <= m + 1) {
            return true;
        }
        let mut mismatches = 0_usize;
        for (ci, &gi) in indices.iter().enumerate() {
            #[allow(clippy::cast_sign_loss)]
            let g_idx = gi as usize;
            let root_p = graph.positions[chains[ci].vertices[0]];
            let assigned_d2 = root_p.distance_squared(guides[g_idx].root_pos);
            let min_d2 = guides_by_group
                .get(&chain_groups[ci])
                .into_iter()
                .flatten()
                .map(|&cand| root_p.distance_squared(guides[cand].root_pos))
                .fold(f64::INFINITY, f64::min);
            if assigned_d2 > 2.25f64.mul_add(min_d2, 1e-12) {
                mismatches += 1;
            }
        }
        mismatches * 2 <= indices.len()
    });

    let orig_positions = graph.positions.clone();
    let orig_frames = compute_vertex_rmf(&graph);
    let rest_lengths = graph.edge_lengths();
    let (_, u_norm) = graph.vertex_arc_parameters();
    let twist_rad = spec.twist_deg.to_radians();

    let mut assigned_guides = vec![0_i32; graph.positions.len()];
    let mut curve_u_out = vec![0.0_f32; graph.positions.len()];
    let mut crossovers = 0_usize;

    for (ci, chain) in chains.iter().enumerate() {
        let grp = chain_groups[ci];
        let Some(group_guides) = guides_by_group.get(&grp) else {
            return Err(format!(
                "curve {ci} belongs to group {grp}, which has zero guides in clump_guides"
            ));
        };

        let root_p = graph.positions[chain.vertices[0]];
        let mut ranked: Vec<(usize, f64)> = group_guides
            .iter()
            .map(|&gi| (gi, root_p.distance_squared(guides[gi].root_pos)))
            .collect();
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let primary_gi = if use_existing_gi {
            #[allow(clippy::cast_sign_loss)]
            {
                existing_gi.as_ref().expect("checked")[ci] as usize
            }
        } else {
            ranked[0].0
        };

        // Optional crossover: strictly within the same `group_attr` partition.
        let mut target_gi = primary_gi;
        if spec.crossover_rate > 0.0 && ranked.len() >= 2 {
            let mut rng = SplitMix64::new(spec.seed ^ ((ci as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)));
            if rng.next_unit() < spec.crossover_rate {
                let alt = ranked
                    .iter()
                    .find(|&&(gi, _)| gi != primary_gi)
                    .map_or(primary_gi, |&(gi, _)| gi);
                if alt != primary_gi {
                    target_gi = alt;
                    crossovers += 1;
                }
            }
        }

        let guide = &guides[target_gi];
        for &v in &chain.vertices {
            let u = u_norm[v];
            let w = eval_profile(&profile, u);
            let p_orig = graph.positions[v];
            let (p_guide, t_guide) = guide.eval(u);
            let delta = p_orig - p_guide;
            let delta_rot = if twist_rad.abs() > 1e-12 && delta.length_squared() > MIN_VEC_SQ {
                let axis = t_guide.try_normalize().unwrap_or(DVec3::NEG_Y);
                DQuat::from_axis_angle(axis, twist_rad * u) * delta
            } else {
                delta
            };
            let p_new = p_guide + delta_rot * (1.0 - w);
            graph.positions[v] = p_new;
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            {
                assigned_guides[v] = target_gi as i32;
            }
            curve_u_out[v] = to_f32(u);
        }
    }

    if spec.preserve_length {
        graph.restore_edge_lengths(&rest_lengths);
    }
    let max_disp = graph
        .positions
        .iter()
        .zip(&orig_positions)
        .map(|(&after, &before)| after.distance(before))
        .fold(0.0_f64, f64::max);
    transport_graph_normals(&mut graph, &orig_frames);

    graph.extra_point_attrs.insert(
        "guide_index".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Majority,
            width: 1,
            values: Values::I32(assigned_guides.into()),
            edges: None,
        },
    );
    graph.extra_point_attrs.insert(
        "curve_u".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 1,
            values: Values::F32(curve_u_out.into()),
            edges: None,
        },
    );

    let mesh = graph.to_mesh()?;
    let report = ClumpReport {
        curves: chains.len(),
        clump_guides: guides.len(),
        groups: guides_by_group.len(),
        crossovers,
        used_guide_index: use_existing_gi,
        max_displacement_m: max_disp,
    };
    Ok((mesh, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vertical_chains(xs: &[(f32, i32)]) -> Mesh {
        let mut pos = Vec::new();
        let mut edges = Vec::new();
        let mut edge_ids = Vec::new();
        let mut groups = Vec::new();
        let mut base = 0_usize;
        for &(x, grp) in xs {
            for k in 0..6 {
                #[allow(clippy::cast_precision_loss)]
                let y = 0.1f32.mul_add(-(k as f32), 1.0);
                pos.push([x, y, 0.0]);
                groups.push(grp);
            }
            for k in 0..5 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                edges.extend_from_slice(&[(base + k) as i32, (base + k + 1) as i32]);
                edge_ids.push([(base + k) as u64, (base + k + 1) as u64]);
            }
            base += 6;
        }
        let mut attrs = BTreeMap::new();
        attrs.insert(
            "point".to_owned(),
            Attribute {
                level: Level::Edge,
                carry: Carry::Derive,
                width: 2,
                values: Values::I32(edges.into()),
                edges: Some(edge_ids.into()),
            },
        );
        attrs.insert(
            "curve_group".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(groups.into()),
                edges: None,
            },
        );
        Mesh {
            positions: pos.into(),
            attributes: attrs,
            ..Mesh::default()
        }
    }

    #[test]
    fn clump_pins_root_converges_tip_and_never_crosses_groups() {
        // Two left strands (group 0) and two right strands (group 1) near x=0.
        let curves = vertical_chains(&[(-0.08, 0), (-0.02, 0), (0.02, 1), (0.08, 1)]);
        let guides = vertical_chains(&[(-0.05, 0), (0.05, 1)]);
        let spec = ClumpSpec {
            crossover_rate: 1.0, // Even at 100%, must never cross group 0 <-> group 1.
            group_attr: Some("curve_group".to_owned()),
            preserve_length: true,
            seed: 12,
            ..ClumpSpec::default()
        };
        let (out, rep) = curve_clump(&curves, Some(&guides), &spec).expect("clump");
        assert_eq!(rep.crossovers, 0);
        assert_eq!(rep.groups, 2);

        // Root of strand 0 stays bit-for-bit pinned at x = -0.08.
        assert!((out.positions[0][0] - (-0.08)).abs() < 1e-6);
        // Tip of strand 0 converges toward left guide x = -0.05 (never crosses x = 0).
        assert!((out.positions[5][0] - (-0.05)).abs() < 0.01);
        // Tip of strand 2 converges toward right guide x = +0.05.
        assert!((out.positions[17][0] - 0.05).abs() < 0.01);
    }

    #[test]
    fn clump_auto_subset_and_twist_work_deterministically() {
        let curves = vertical_chains(&[(-0.1, 0), (-0.06, 0), (-0.02, 0), (0.02, 0), (0.06, 0), (0.1, 0)]);
        let spec = ClumpSpec {
            clump_count: Some(2),
            twist_deg: 90.0,
            preserve_length: true,
            seed: 5,
            ..ClumpSpec::default()
        };
        let (a, rep_a) = curve_clump(&curves, None, &spec).expect("auto clump a");
        let (b, _) = curve_clump(&curves, None, &spec).expect("auto clump b");
        assert_eq!(rep_a.clump_guides, 2);
        assert_eq!(a.positions.as_ref(), b.positions.as_ref());
        // Twist rotates X-offsets into Z along the chain.
        let max_z = a.positions.iter().map(|p| p[2].abs()).fold(0.0_f32, f32::max);
        assert!(max_z > 0.005, "twist should produce Z displacement, got max_z={max_z}");
    }
}
