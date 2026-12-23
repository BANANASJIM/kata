//! Parting/group-isolated kNN guide-curve interpolation in local surface tangent frames.

use std::collections::BTreeMap;

use glam::{DQuat, DVec3, Vec3};
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

use crate::signed_surface::SignedSurface;

use super::rmf::{compute_polyline_rmf, transport_normal_across_tangent};
use super::{CurveGraph, EdgeCarryBuilder, PointCarryBuilder, SplitMix64, to_f32};

const MIN_VEC_SQ: f64 = 1e-20;
const IDW_EPS: f64 = 1e-9;

const fn default_k() -> usize {
    3
}

/// Parameters for [`curve_interpolate_guides`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InterpolateGuidesSpec {
    #[serde(default)]
    pub group_attr: Option<String>,
    #[serde(default = "default_k")]
    pub k: usize,
    #[serde(default)]
    pub length_jitter: f64,
    #[serde(default)]
    pub seed: u64,
}

impl Default for InterpolateGuidesSpec {
    fn default() -> Self {
        Self {
            group_attr: None,
            k: default_k(),
            length_jitter: 0.0,
            seed: 0,
        }
    }
}

/// Summary report returned by [`curve_interpolate_guides`].
#[derive(Clone, Debug, Serialize)]
pub struct InterpolateGuidesReport {
    pub input_guides: usize,
    pub output_curves: usize,
    pub output_points: usize,
    pub output_edges: usize,
    pub groups: usize,
    pub k_effective: usize,
    pub roots_group_attr: Option<String>,
}

struct GuideData {
    root_pos: DVec3,
    surface_normal: DVec3,
    /// Relative offsets `P(u) - P(0)` and normalized arc coordinates `u in [0, 1]`.
    u_coords: Vec<f64>,
    offsets: Vec<DVec3>,
    widths: Vec<f32>,
    thicknesses: Vec<f32>,
    twists: Vec<f32>,
    normals: Vec<DVec3>,
    stations: usize,
}

impl GuideData {
    fn locate_u(&self, u: f64) -> (usize, usize, f64) {
        let m = self.u_coords.len();
        if m <= 1 || u <= 0.0 {
            return (0, 0, 0.0);
        }
        if u >= 1.0 {
            let last = m - 1;
            return (last - 1, last, 1.0);
        }
        let idx = self.u_coords.partition_point(|&v| v < u).saturating_sub(1).min(m - 2);
        let u0 = self.u_coords[idx];
        let u1 = self.u_coords[idx + 1];
        let alpha = if (u1 - u0) > 1e-12 {
            ((u - u0) / (u1 - u0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (idx, idx + 1, alpha)
    }

    fn eval_at(&self, u: f64) -> (DVec3, f32, f32, f32, DVec3) {
        let m = self.u_coords.len();
        if m == 1 || u <= 0.0 {
            return (
                self.offsets[0],
                self.widths[0],
                self.thicknesses[0],
                self.twists[0],
                self.normals[0],
            );
        }
        if u >= 1.0 {
            let last = m - 1;
            return (
                self.offsets[last],
                self.widths[last],
                self.thicknesses[last],
                self.twists[last],
                self.normals[last],
            );
        }
        let idx = self.u_coords.partition_point(|&v| v < u).saturating_sub(1).min(m - 2);
        let u0 = self.u_coords[idx];
        let u1 = self.u_coords[idx + 1];
        let alpha = if (u1 - u0) > 1e-12 {
            ((u - u0) / (u1 - u0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a32 = to_f32(alpha);
        let off = self.offsets[idx].lerp(self.offsets[idx + 1], alpha);
        let w = (self.widths[idx + 1] - self.widths[idx]).mul_add(a32, self.widths[idx]);
        let t = (self.thicknesses[idx + 1] - self.thicknesses[idx]).mul_add(a32, self.thicknesses[idx]);
        let tw = (self.twists[idx + 1] - self.twists[idx]).mul_add(a32, self.twists[idx]);
        let nrm = self.normals[idx]
            .lerp(self.normals[idx + 1], alpha)
            .try_normalize()
            .unwrap_or(self.normals[idx]);
        (off, w, t, tw, nrm)
    }
}

fn read_guide_groups(
    graph: &CurveGraph,
    chains: &[super::Chain],
    group_attr: Option<&str>,
) -> Result<Vec<i32>, String> {
    let Some(name) = group_attr else {
        return Ok(vec![0; chains.len()]);
    };
    if let Some(attr) = graph.extra_point_attrs.get(name) {
        if attr.width != 1 {
            return Err(format!("guides point attribute {name:?} must have width 1"));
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
            return Err(format!("guides edge attribute {name:?} must have width 1"));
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
    Err(format!("group_attr {name:?} not found on guides"))
}

fn read_root_groups(roots: &Mesh, group_attr: Option<&str>) -> Result<(Vec<i32>, Option<String>), String> {
    let n = roots.positions.len();
    let Some(name) = group_attr else {
        return Ok((vec![0; n], None));
    };
    let (resolved_name, attr) = if let Some(a) = roots.attributes.get(name) {
        (name.to_owned(), a)
    } else if let Some(a) = roots.attributes.get("region") {
        ("region".to_owned(), a)
    } else {
        return Err(format!(
            "group_attr {name:?} (or 'region') not found on roots point cloud"
        ));
    };
    if attr.level != Level::Point || attr.width != 1 {
        return Err(format!(
            "roots attribute {resolved_name:?} must be point-level with width 1"
        ));
    }
    let vals: Vec<i32> = match &attr.values {
        Values::I32(v) => v.to_vec(),
        Values::F32(v) =>
        {
            #[allow(clippy::cast_possible_truncation)]
            v.iter().map(|&x| x.round() as i32).collect()
        }
    };
    if vals.len() != n {
        return Err(format!(
            "roots attribute {resolved_name:?} has {} rows; expected {n}",
            vals.len()
        ));
    }
    Ok((vals, Some(resolved_name)))
}

fn read_root_normals(roots: &Mesh, signed: &SignedSurface) -> Vec<DVec3> {
    if let Some(attr) = roots.attributes.get("normal")
        && attr.level == Level::Point
        && attr.width == 3
        && let Some(vals) = attr.as_floats()
        && vals.len() == roots.positions.len() * 3
    {
        return vals
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .map(|(i, c)| {
                DVec3::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2]))
                    .try_normalize()
                    .unwrap_or_else(|| signed.project_target(roots.positions[i], 0.0).1)
            })
            .collect();
    }
    roots
        .positions
        .iter()
        .map(|&p| signed.project_target(p, 0.0).1)
        .collect()
}

fn read_root_uvs(roots: &Mesh) -> Option<Vec<[f32; 2]>> {
    let attr = roots.attributes.get("curve_root_uv")?;
    if attr.level != Level::Point || attr.width != 2 {
        return None;
    }
    let vals = attr.as_floats()?;
    if vals.len() != roots.positions.len() * 2 {
        return None;
    }
    Some(vals.as_chunks::<2>().0.to_vec())
}

fn surface_normal_rotation(from_n: DVec3, to_n: DVec3) -> DQuat {
    let a = from_n.try_normalize().unwrap_or(DVec3::Y);
    let b = to_n.try_normalize().unwrap_or(DVec3::Y);
    DQuat::from_rotation_arc(a, b)
}

/// Interpolates guide curves onto `roots` using group-isolated kNN in local surface tangent frames.
///
/// Never bridges across different `group_attr` partitions. Writes `point["guide_index"]` (`int32`),
/// `point["guide_weight"]` (`float32`), `point["curve_u"]` (`float32`), and carries `group_attr` / `curve_root_uv`.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn curve_interpolate_guides(
    guides: &Mesh,
    roots: &Mesh,
    surface: &Mesh,
    spec: &InterpolateGuidesSpec,
) -> Result<(Mesh, InterpolateGuidesReport), String> {
    if spec.k == 0 {
        return Err("k must be at least 1".into());
    }
    if !spec.length_jitter.is_finite() || !(0.0..1.0).contains(&spec.length_jitter) {
        return Err(format!(
            "length_jitter must be finite and in [0, 1), got {}",
            spec.length_jitter
        ));
    }
    if roots.positions.is_empty() {
        return Err("roots must contain at least one point".into());
    }
    if roots.positions.iter().flatten().any(|v| !v.is_finite()) {
        return Err("roots positions must be finite".into());
    }

    let graph = CurveGraph::from_mesh(guides)?;
    let chains = graph.unbranched_chains()?;
    if chains.is_empty() {
        return Err("guides must contain at least one curve chain".into());
    }
    let signed = SignedSurface::from_region(surface, None)?.surface;
    let guide_groups = read_guide_groups(&graph, &chains, spec.group_attr.as_deref())?;
    let (root_groups, roots_group_attr) = read_root_groups(roots, spec.group_attr.as_deref())?;
    let root_normals = read_root_normals(roots, &signed);
    let root_uvs = read_root_uvs(roots);

    let mut guide_list = Vec::with_capacity(chains.len());
    let mut guides_by_group: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (gi, chain) in chains.iter().enumerate() {
        let pts: Vec<DVec3> = chain.vertices.iter().map(|&v| graph.positions[v]).collect();
        let root_pos = pts[0];
        let (_, surf_n) = signed.project_target(root_pos.as_vec3().to_array(), 0.0);
        let mut s = Vec::with_capacity(pts.len());
        s.push(0.0_f64);
        for pair in pts.windows(2) {
            s.push(s[s.len() - 1] + pair[0].distance(pair[1]));
        }
        let total = s[s.len() - 1];
        let u_coords: Vec<f64> = if total > 1e-12 {
            s.iter().map(|&v| (v / total).clamp(0.0, 1.0)).collect()
        } else {
            let denom = (pts.len() - 1).max(1) as f64;
            (0..pts.len()).map(|i| (i as f64) / denom).collect()
        };
        let offsets: Vec<DVec3> = pts.iter().map(|&p| p - root_pos).collect();
        let widths: Vec<f32> = chain.vertices.iter().map(|&v| graph.widths[v]).collect();
        let thicknesses: Vec<f32> = chain.vertices.iter().map(|&v| graph.thicknesses[v]).collect();
        let twists: Vec<f32> = chain.vertices.iter().map(|&v| graph.twists[v]).collect();
        let init_n = (graph.has_normals && graph.normals[chain.vertices[0]].length_squared() > MIN_VEC_SQ)
            .then_some(graph.normals[chain.vertices[0]]);
        let frames = compute_polyline_rmf(&pts, init_n);
        let normals: Vec<DVec3> = chain
            .vertices
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                if graph.has_normals && graph.normals[v].length_squared() > MIN_VEC_SQ {
                    graph.normals[v]
                } else {
                    frames[k].normal
                }
            })
            .collect();

        let grp = guide_groups[gi];
        guides_by_group.entry(grp).or_default().push(gi);
        guide_list.push(GuideData {
            root_pos,
            surface_normal: surf_n,
            u_coords,
            offsets,
            widths,
            thicknesses,
            twists,
            normals,
            stations: pts.len(),
        });
    }

    let mut out_positions: Vec<DVec3> = Vec::new();
    let mut out_widths: Vec<f32> = Vec::new();
    let mut out_thicknesses: Vec<f32> = Vec::new();
    let mut out_twists: Vec<f32> = Vec::new();
    let mut out_normals: Vec<DVec3> = Vec::new();
    let mut out_edges: Vec<[usize; 2]> = Vec::new();
    let mut out_regions: BTreeMap<String, Vec<bool>> =
        graph.edge_regions.keys().map(|k| (k.clone(), Vec::new())).collect();
    let mut point_carry = PointCarryBuilder::from_graph(&graph);
    let mut edge_carry = EdgeCarryBuilder::from_graph(&graph);
    let mut out_curve_u: Vec<f32> = Vec::new();
    let mut out_guide_index: Vec<i32> = Vec::new();
    let mut out_guide_weight: Vec<f32> = Vec::new();
    let mut out_group: Vec<i32> = Vec::new();
    let mut out_root_uv: Vec<f32> = Vec::new();

    let mut max_k_used = 0_usize;

    for (ri, &raw_root) in roots.positions.iter().enumerate() {
        let root_pos = Vec3::from(raw_root).as_dvec3();
        let root_n = root_normals[ri];
        let grp = root_groups[ri];
        let Some(group_guides) = guides_by_group.get(&grp) else {
            return Err(format!(
                "root {ri} belongs to group {grp}, which has zero guides in guides"
            ));
        };

        let mut scored: Vec<(usize, f64)> = group_guides
            .iter()
            .map(|&gi| (gi, root_pos.distance(guide_list[gi].root_pos)))
            .collect();
        scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let k_eff = spec.k.min(scored.len());
        max_k_used = max_k_used.max(k_eff);
        scored.truncate(k_eff);

        let weights: Vec<f64> = if scored[0].1 <= IDW_EPS {
            let mut w = vec![0.0_f64; k_eff];
            w[0] = 1.0;
            w
        } else {
            let raw_w: Vec<f64> = scored.iter().map(|&(_, d)| 1.0 / d.mul_add(d, IDW_EPS)).collect();
            let sum: f64 = raw_w.iter().sum();
            raw_w.into_iter().map(|w| w / sum).collect()
        };

        let primary_gi = scored[0].0;
        let primary_w = to_f32(weights[0]);
        let stations = guide_list[primary_gi].stations.max(2);

        let mut rng = SplitMix64::new(spec.seed ^ ((ri as u64).wrapping_mul(0x517C_C1B7_2722_0A95)));
        let len_scale = if spec.length_jitter > 0.0 {
            let jitter = rng.range(-spec.length_jitter, spec.length_jitter);
            (1.0 + jitter).clamp(0.1, 2.0)
        } else {
            1.0
        };

        let rotations: Vec<DQuat> = scored
            .iter()
            .map(|&(gi, _)| surface_normal_rotation(guide_list[gi].surface_normal, root_n))
            .collect();

        let base = out_positions.len();
        let mut chain_pts = Vec::with_capacity(stations);
        let mut chain_nrms = Vec::with_capacity(stations);
        let primary_chain = &chains[primary_gi];
        let primary_guide = &guide_list[primary_gi];

        for s_idx in 0..stations {
            let u = (s_idx as f64) / ((stations - 1) as f64);
            let mut offset_acc = DVec3::ZERO;
            let mut width_acc = 0.0_f64;
            let mut thick_acc = 0.0_f64;
            let mut twist_acc = 0.0_f64;
            let mut n_acc = DVec3::ZERO;

            for (slot, &(gi, _)) in scored.iter().enumerate() {
                let wt = weights[slot];
                if wt <= 0.0 {
                    continue;
                }
                let (off, gw, gt, gtw, gn) = guide_list[gi].eval_at(u);
                let q = rotations[slot];
                offset_acc += (q * off) * wt;
                width_acc = f64::from(gw).mul_add(wt, width_acc);
                thick_acc = f64::from(gt).mul_add(wt, thick_acc);
                twist_acc = f64::from(gtw).mul_add(wt, twist_acc);
                n_acc += (q * gn) * wt;
            }

            chain_pts.push(root_pos + offset_acc * len_scale);
            out_widths.push(to_f32(width_acc.max(0.0)));
            out_thicknesses.push(to_f32(thick_acc.max(0.0)));
            out_twists.push(to_f32(twist_acc));
            chain_nrms.push(n_acc);
            let (i0, i1, alpha) = primary_guide.locate_u(u);
            point_carry.push_linear(&graph, primary_chain.vertices[i0], primary_chain.vertices[i1], alpha);
            out_curve_u.push(to_f32(u));
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            out_guide_index.push(primary_gi as i32);
            out_guide_weight.push(primary_w);
            if spec.group_attr.is_some() {
                out_group.push(grp);
            }
            if let Some(uvs) = &root_uvs {
                out_root_uv.extend_from_slice(&uvs[ri]);
            }
        }

        // Enforce clean RMF-consistent normals orthogonal to the interpolated curve tangents.
        let rmf_init = chain_nrms[0].try_normalize().or(Some(root_n));
        let rmf_frames = compute_polyline_rmf(&chain_pts, rmf_init);
        for k in 0..stations {
            let t = rmf_frames[k].tangent;
            let n_proj = (chain_nrms[k] - t * chain_nrms[k].dot(t))
                .try_normalize()
                .unwrap_or_else(|| {
                    if k == 0 {
                        rmf_frames[0].normal
                    } else {
                        transport_normal_across_tangent(rmf_frames[k - 1].tangent, rmf_frames[k - 1].normal, t)
                    }
                });
            out_normals.push(n_proj);
        }

        out_positions.extend(chain_pts);
        for k in 0..(stations - 1) {
            out_edges.push([base + k, base + k + 1]);
            let u_mid = (k as f64 + 0.5) / ((stations - 1) as f64);
            let (e_idx, _, _) = primary_guide.locate_u(u_mid);
            let src_eid = primary_chain.edge_indices[e_idx.min(primary_chain.edge_indices.len() - 1)];
            edge_carry.push_copy(&graph, src_eid);
            for (name, mask) in &graph.edge_regions {
                if let Some(dst) = out_regions.get_mut(name) {
                    dst.push(mask[src_eid]);
                }
            }
        }
    }

    let n_pts = out_positions.len();
    let n_edges = out_edges.len();
    let mut out_graph = CurveGraph::from_parts(
        out_positions,
        out_widths,
        out_thicknesses,
        out_twists,
        out_normals,
        true,
        out_edges,
        out_regions,
    )?;
    let (extra_point_attrs, morphs, joints, weights) = point_carry.finish();
    out_graph.extra_point_attrs = extra_point_attrs;
    out_graph.extra_edge_attrs = edge_carry.finish();
    out_graph.morphs = morphs;
    out_graph.joints = joints;
    out_graph.weights = weights;
    out_graph.copy_metadata_from(&graph);

    out_graph.extra_point_attrs.insert(
        "curve_u".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 1,
            values: Values::F32(out_curve_u.into()),
            edges: None,
        },
    );
    out_graph.extra_point_attrs.insert(
        "guide_index".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Majority,
            width: 1,
            values: Values::I32(out_guide_index.into()),
            edges: None,
        },
    );
    out_graph.extra_point_attrs.insert(
        "guide_weight".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 1,
            values: Values::F32(out_guide_weight.into()),
            edges: None,
        },
    );
    if let Some(group_name) = &spec.group_attr {
        out_graph.extra_point_attrs.insert(
            group_name.clone(),
            Attribute {
                level: Level::Point,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(out_group.into()),
                edges: None,
            },
        );
    }
    if root_uvs.is_some() {
        out_graph.extra_point_attrs.insert(
            "curve_root_uv".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 2,
                values: Values::F32(out_root_uv.into()),
                edges: None,
            },
        );
    }

    let mesh = out_graph.to_mesh()?;
    let report = InterpolateGuidesReport {
        input_guides: guide_list.len(),
        output_curves: roots.positions.len(),
        output_points: n_pts,
        output_edges: n_edges,
        groups: guides_by_group.len(),
        k_effective: max_k_used,
        roots_group_attr,
    };
    Ok((mesh, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_sheet() -> Mesh {
        let positions = vec![[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]];
        let indices = vec![[0, 2, 1], [0, 3, 2]];
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    fn make_guides(chains: &[(&[[f32; 3]], i32)]) -> Mesh {
        let mut pos = Vec::new();
        let mut edges = Vec::new();
        let mut edge_ids = Vec::new();
        let mut groups = Vec::new();
        let mut base = 0_usize;
        for &(pts, grp) in chains {
            for &p in pts {
                pos.push(p);
                groups.push(grp);
            }
            for k in 0..(pts.len() - 1) {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                edges.extend_from_slice(&[(base + k) as i32, (base + k + 1) as i32]);
                edge_ids.push([(base + k) as u64, (base + k + 1) as u64]);
            }
            base += pts.len();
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
    fn interpolate_guides_strictly_isolates_groups_and_writes_guide_index() {
        let surface = flat_sheet();
        // Left guide goes -X, right guide goes +X, placed very close to the parting line x=0.
        let left_pts = [[-0.02, 0.0, 0.0], [-0.12, 0.0, 0.0], [-0.22, 0.0, 0.0]];
        let right_pts = [[0.02, 0.0, 0.0], [0.12, 0.0, 0.0], [0.22, 0.0, 0.0]];
        let guides = make_guides(&[(&left_pts, 0), (&right_pts, 1)]);

        // Root 0 is at x = -0.01 (group 0); root 1 is at x = +0.01 (group 1).
        let mut r_attrs = BTreeMap::new();
        r_attrs.insert(
            "region".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(vec![0, 1].into()),
                edges: None,
            },
        );
        let roots = Mesh {
            positions: vec![[-0.01, 0.0, 0.0], [0.01, 0.0, 0.0]].into(),
            attributes: r_attrs,
            ..Mesh::default()
        };

        let spec = InterpolateGuidesSpec {
            group_attr: Some("curve_group".to_owned()),
            k: 3,
            length_jitter: 0.0,
            seed: 0,
        };
        let (out, rep) = curve_interpolate_guides(&guides, &roots, &surface, &spec).expect("interpolate");
        assert_eq!(rep.output_curves, 2);
        assert_eq!(rep.groups, 2);
        assert_eq!(rep.roots_group_attr.as_deref(), Some("region"));

        let Values::I32(g_idx) = &out.attributes["guide_index"].values else {
            panic!("guide_index must be i32");
        };
        let g_wt = out.attributes["guide_weight"].as_floats().expect("guide_weight");
        assert_eq!(g_idx[0], 0);
        assert_eq!(g_idx[3], 1);
        assert!((g_wt[0] - 1.0).abs() < 1e-6);
        assert!((g_wt[3] - 1.0).abs() < 1e-6);

        // Left interpolated strand tip must go strictly -X (never blended with +X right guide).
        assert!(out.positions[2][0] < -0.18, "left tip = {:?}", out.positions[2]);
        // Right interpolated strand tip must go strictly +X.
        assert!(out.positions[5][0] > 0.18, "right tip = {:?}", out.positions[5]);
    }
}
