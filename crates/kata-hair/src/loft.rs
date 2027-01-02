//! Paired-rail hair sheet loft sharing the exact directed-tree curve IR, cross-sections, tips, and dual UV core.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_lib::curve::rmf::{compute_polyline_rmf, polyline_tangents};
use kata_lib::curve::{Chain, CurveGraph, to_f32};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use crate::builder::{
    CardBuilder, DiscreteIntSource, collect_discrete_int_columns, majority_i32, read_curve_root_uv, split_cap_v_ranges,
    subset_discrete_ints,
};
use crate::section::{SectionProfile, TipMode, hair_config};
use crate::spec::{
    default_root_thickness_floor, default_section, default_tip, default_true, default_uv_density, default_uv_layout,
    default_uv_pad, default_uv_slots, parse_uv_density, parse_uv_layout,
};
use crate::taper::root_flat_factor;
use crate::uv::slots::{compute_uv_slots, resolve_shared_slot_keys};

const MIN_LEN: f64 = 1e-9;

/// Index in root order, or an edge region naming one complete chain.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Rail {
    Index(usize),
    Name(String),
}

fn named_chain(chains: &[Chain], mask: &[bool]) -> Option<usize> {
    let size = mask.iter().filter(|&&held| held).count();
    chains
        .iter()
        .position(|chain| chain.edge_indices.len() == size && chain.edge_indices.iter().all(|&e| mask[e]))
}

impl Rail {
    fn resolve(&self, graph: &CurveGraph, chains: &[Chain]) -> Result<usize, String> {
        match self {
            Self::Index(i) if *i < chains.len() => Ok(*i),
            Self::Index(i) => Err(format!(
                "rail {i} out of range for {} chains, use a zero-based index or a guide name",
                chains.len()
            )),
            Self::Name(name) => {
                let mask = graph.edge_regions.get(&format!("region/{name}")).ok_or_else(|| {
                    let mut available: Vec<_> = graph
                        .edge_regions
                        .iter()
                        .filter(|(_, mask)| named_chain(chains, mask).is_some())
                        .filter_map(|(key, _)| key.strip_prefix("region/"))
                        .collect();
                    // A head of hair has hundreds of rails: name those that start alike.
                    let alike = |other: &str| name.bytes().zip(other.bytes()).take_while(|(a, b)| a == b).count();
                    available.sort_by_key(|other| (std::cmp::Reverse(alike(other)), *other));
                    format!(
                        "no rail named {name:?}, use a guide name without the region/ prefix. Closest of {} rails: {:?}",
                        available.len(),
                        &available[..available.len().min(6)]
                    )
                })?;
                named_chain(chains, mask).ok_or_else(|| format!("region {name:?} must name exactly one complete rail"))
            }
        }
    }
}

struct Crest<'a> {
    chain: &'a Chain,
    stations: Vec<usize>,
}

/// Parameters for [`sheet`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SheetSpec {
    #[serde(default)]
    pub pairs: Option<Vec<Vec<Rail>>>,
    #[serde(default = "default_section")]
    pub section: String,
    #[serde(default)]
    pub custom_section: Option<Vec<[f64; 2]>>,
    #[serde(default = "default_true")]
    pub custom_closed: bool,
    #[serde(default)]
    pub custom_creases: Option<Vec<usize>>,
    #[serde(default = "default_tip")]
    pub tip: String,
    #[serde(default)]
    pub thickness_m: Option<f64>,
    #[serde(default)]
    pub root_flatness: f64,
    #[serde(default = "default_root_thickness_floor")]
    pub root_thickness_floor: f64,
    #[serde(default)]
    pub samples: Option<usize>,
    #[serde(default = "default_uv_pad")]
    pub uv_pad: f64,
    #[serde(default = "default_uv_layout")]
    pub uv_layout: String,
    #[serde(default = "default_uv_density")]
    pub uv_density: String,
    #[serde(default = "default_uv_slots")]
    pub uv_slots: usize,
    #[serde(default)]
    pub uv_slot_attr: Option<String>,
}

/// Report returned by [`sheet`].
#[derive(Clone, Debug, Serialize)]
pub struct SheetReport {
    pub pairs: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_crest_deviation_m: Option<f64>,
    pub section: String,
    pub tip: String,
    pub uv_layout: String,
    pub uv_density: String,
    pub polygons: usize,
    pub outer_faces: usize,
    pub inner_faces: usize,
    pub min_uv_width_px_at_1k: f64,
    pub min_uv1_width_px_at_1k: f64,
}

#[allow(clippy::cast_precision_loss, clippy::type_complexity)]
fn sample_rail(
    graph: &CurveGraph,
    root_uvs: Option<&[[f32; 2]]>,
    verts: &[usize],
    samples: usize,
    stations: Option<&[usize]>,
) -> (Vec<DVec3>, Vec<f64>, Vec<DVec3>, Vec<Vec<[f32; 3]>>, Vec<[f32; 2]>) {
    let vertex = |i: usize| verts[stations.map_or(i, |rows| rows[i])];
    let len = stations.map_or(verts.len(), <[usize]>::len);
    let orig: Vec<DVec3> = (0..len).map(|i| graph.positions[vertex(i)]).collect();
    let mut s = Vec::with_capacity(orig.len());
    s.push(0.0_f64);
    for pair in orig.windows(2) {
        let step = if stations.is_some() {
            1.0
        } else {
            pair[0].distance(pair[1])
        };
        s.push(s[s.len() - 1] + step);
    }
    let total = s[s.len() - 1];
    let mut pts = Vec::with_capacity(samples);
    let mut thick_vals = Vec::with_capacity(samples);
    let mut nrms = Vec::with_capacity(samples);
    let mut morph_vals = Vec::with_capacity(samples);
    let mut uv_vals = Vec::with_capacity(if root_uvs.is_some() { samples } else { 0 });
    let mut cur = 0_usize;
    let denom = (samples - 1).max(1) as f64;
    for k in 0..samples {
        let u = k as f64 / denom;
        let arc = u * total;
        while cur + 1 < s.len() - 1 && s[cur + 1] < arc {
            cur += 1;
        }
        let ds = s[cur + 1] - s[cur];
        let alpha = if ds > MIN_LEN {
            ((arc - s[cur]) / ds).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let va = vertex(cur);
        let vb = vertex(cur + 1);
        pts.push(orig[cur].lerp(orig[cur + 1], alpha));
        let th = f64::mul_add(
            f64::from(graph.thicknesses[vb] - graph.thicknesses[va]),
            alpha,
            f64::from(graph.thicknesses[va]),
        );
        thick_vals.push(th);
        let n = graph.normals[va]
            .lerp(graph.normals[vb], alpha)
            .try_normalize()
            .unwrap_or(graph.normals[va]);
        nrms.push(n);
        let a_f = to_f32(alpha);
        if let Some(uvs) = root_uvs {
            let ua = uvs[va];
            let ub = uvs[vb];
            uv_vals.push([(ub[0] - ua[0]).mul_add(a_f, ua[0]), (ub[1] - ua[1]).mul_add(a_f, ua[1])]);
        }
        let m_row: Vec<[f32; 3]> = graph
            .morphs
            .iter()
            .map(|(_, m)| {
                let pa = m.positions[va];
                let pb = m.positions[vb];
                [
                    (pb[0] - pa[0]).mul_add(a_f, pa[0]),
                    (pb[1] - pa[1]).mul_add(a_f, pa[1]),
                    (pb[2] - pa[2]).mul_add(a_f, pa[2]),
                ]
            })
            .collect();
        morph_vals.push(m_row);
    }
    (pts, thick_vals, nrms, morph_vals, uv_vals)
}

fn rail_indices(rails: &[Rail], graph: &CurveGraph, chains: &[Chain]) -> Result<Vec<usize>, String> {
    if !matches!(rails.len(), 2 | 3) {
        return Err(format!(
            "got {} rails, give (left, right) or (left, right, crest)",
            rails.len()
        ));
    }
    let mut ids = Vec::new();
    for rail in rails {
        let id = rail.resolve(graph, chains)?;
        if ids.contains(&id) {
            return Err(format!("rail {id} occurs twice, use distinct edges and crest"));
        }
        ids.push(id);
    }
    Ok(ids)
}

fn crest_error(pair: usize, station: usize, spec: &SheetSpec, reason: &str) -> String {
    let mut error = format!("pair {pair}, station {station}: {reason}");
    if let Some(rails) = &spec.pairs
        && rails[pair].iter().any(|r| matches!(r, Rail::Index(_)))
    {
        error.push_str(". Check rail order: hair_guides sorts names alphabetically. Pass (left_name, right_name, crest_name) directly");
    }
    error
}

/// Lofts paired left/right directed edge curves into anime hair sheets sharing the `hair_cards` section, tip, and UV core.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss, clippy::similar_names)]
pub fn sheet(rails: &Mesh, spec: &SheetSpec) -> Result<(Mesh, SheetReport), String> {
    let groove_cfg = &hair_config().grooves;
    let section = SectionProfile::resolve(
        &spec.section,
        spec.custom_section.as_deref(),
        spec.custom_closed,
        spec.custom_creases.as_deref(),
        0,
        groove_cfg.default_depth,
        groove_cfg.default_open_u,
    )?
    .resting_on_rims();
    let tip_mode = TipMode::parse(&spec.tip)?;
    let uv_layout = parse_uv_layout(&spec.uv_layout)?;
    let uv_density = parse_uv_density(&spec.uv_density)?;
    if let Some(th) = spec.thickness_m
        && (!th.is_finite() || th < 0.0)
    {
        return Err("thickness_m must be finite and nonnegative".into());
    }
    if !spec.root_flatness.is_finite() || !(0.0..=1.0).contains(&spec.root_flatness) {
        return Err("root_flatness must be finite and in [0, 1]".into());
    }
    if !spec.root_thickness_floor.is_finite() || !(0.0..=1.0).contains(&spec.root_thickness_floor) {
        return Err("root_thickness_floor must be finite and in [0, 1]".into());
    }
    if let Some(s) = spec.samples
        && s < 2
    {
        return Err("samples must be at least 2".into());
    }
    if !spec.uv_pad.is_finite() || !(0.0..0.45).contains(&spec.uv_pad) {
        return Err("uv_pad must be in [0, 0.45)".into());
    }
    if spec.uv_slots == 0 {
        return Err("uv_slots must be at least 1".into());
    }
    if let Some(attr) = &spec.uv_slot_attr
        && attr.is_empty()
    {
        return Err("uv_slot_attr must be non-empty".into());
    }

    let graph = CurveGraph::from_mesh(rails)?;
    let chains = graph
        .unbranched_chains()
        .map_err(|e| format!("hair_sheet requires unbranched rail chains: {e}"))?;

    let mut crests = BTreeMap::new();
    let pairs: Vec<[usize; 2]> = if let Some(explicit) = &spec.pairs {
        if explicit.is_empty() {
            return Err("pairs must not be empty".into());
        }
        let mut edges = Vec::new();
        for (index, rails) in explicit.iter().enumerate() {
            let ids = rail_indices(rails, &graph, &chains).map_err(|reason| format!("pair {index}: {reason}"))?;
            let (l, r) = (ids[0], ids[1]);
            if let Some(&c) = ids.get(2) {
                let sizes = [l, r, c].map(|k| chains[k].vertices.len());
                if sizes[0] != sizes[2] || sizes[1] != sizes[2] {
                    return Err(format!(
                        "pair {index}: left, right and crest have {sizes:?} points, draw the same point count in root-to-tip order"
                    ));
                }
                if let Some(value) = spec.thickness_m {
                    return Err(format!(
                        "pair {index}: thickness_m={value} conflicts with a crest, omit thickness_m to use the drawn height"
                    ));
                }
                if spec.custom_section.is_some() || !matches!(spec.section.as_str(), "crescent" | "diamond" | "blade") {
                    let section = if spec.custom_section.is_some() {
                        "custom"
                    } else {
                        &spec.section
                    };
                    return Err(format!(
                        "pair {index}: section {section:?} cannot follow a single crest, choose crescent, diamond or blade"
                    ));
                }
                // A shared repeated row has no sweep direction. Remove it once for all
                // three rails before sampling, preserving rows where just one edge pauses.
                let mut stations: Vec<usize> = (0..sizes[0]).collect();
                stations.dedup_by_key(|&mut i| [l, r, c].map(|k| graph.positions[chains[k].vertices[i]]));
                if stations.len() < 2 {
                    return Err(format!(
                        "pair {index}: draw at least two distinct stations from root to tip"
                    ));
                }
                crests.insert(
                    index,
                    Crest {
                        chain: &chains[c],
                        stations,
                    },
                );
            }
            edges.push([l, r]);
        }
        edges
    } else {
        if chains.len() < 2 || !chains.len().is_multiple_of(2) || chains.len().is_multiple_of(3) {
            return Err(format!(
                "got {} chains without pairs, specify pairs=[(left, right), ...] or pairs=[(left, right, crest), ...] by name or index",
                chains.len()
            ));
        }
        (0..chains.len() / 2).map(|k| [2 * k, 2 * k + 1]).collect()
    };

    let region_names: Vec<String> = graph
        .edge_regions
        .keys()
        .filter(|k| k.as_str() != "region/outer" && k.as_str() != "region/inner")
        .cloned()
        .collect();
    let region_idx: BTreeMap<String, usize> = region_names.iter().enumerate().map(|(i, k)| (k.clone(), i)).collect();
    let morph_names: Vec<String> = graph.morphs.iter().map(|(name, _)| name.clone()).collect();
    let discrete_ints = collect_discrete_int_columns(&graph);
    let face_int_names: Vec<String> = discrete_ints.iter().map(|(name, _)| name.clone()).collect();
    let root_uvs = read_curve_root_uv(&graph);
    let mut builder = CardBuilder::new(region_names, morph_names, face_int_names);
    if root_uvs.is_some() {
        builder.enable_root_uv();
    }
    builder.copy_metadata_from(&graph);
    let buckets = section.strip_smooth_buckets();
    let n_pairs = pairs.len();

    let sampling = |pi: usize| {
        let [l, r] = pairs[pi];
        let rows = crests.get(&pi).map(|crest| crest.stations.as_slice());
        let count = spec.samples.unwrap_or_else(|| {
            rows.map_or_else(
                || chains[l].vertices.len().max(chains[r].vertices.len()),
                <[usize]>::len,
            )
        });
        (count, rows)
    };
    let mut pair_weights = Vec::with_capacity(n_pairs);
    let mut pair_areas = Vec::with_capacity(n_pairs);
    let mut pair_aspects = Vec::with_capacity(n_pairs);
    for (pi, &[li, ri]) in pairs.iter().enumerate() {
        let left_chain = &chains[li];
        let right_chain = &chains[ri];
        let (count, stations) = sampling(pi);
        let (l_pts, _, _, _, _) = sample_rail(&graph, None, &left_chain.vertices, count, stations);
        let (r_pts, _, _, _, _) = sample_rail(&graph, None, &right_chain.vertices, count, stations);
        let centers: Vec<DVec3> = l_pts.iter().zip(&r_pts).map(|(a, b)| (*a + *b) * 0.5).collect();
        let widths: Vec<f64> = l_pts
            .iter()
            .zip(&r_pts)
            .map(|(a, b)| a.distance(*b).max(1e-4))
            .collect();
        let mut total_arc = 0.0_f64;
        let mut area_sum = 0.0_f64;
        for k in 0..(count - 1) {
            let ds = centers[k].distance(centers[k + 1]);
            total_arc += ds;
            area_sum = ds.mul_add(f64::midpoint(widths[k], widths[k + 1]), area_sum);
        }
        let total_arc = total_arc.max(MIN_LEN);
        let mean_w: f64 = (widths.iter().sum::<f64>() / (count as f64)).max(1e-4);
        pair_weights.push(widths[0]);
        pair_areas.push(area_sum.max(total_arc * mean_w * 0.1).max(1e-8));
        pair_aspects.push((total_arc / mean_w).max(0.5));
    }
    let shared_keys = if uv_layout == crate::spec::UvLayout::SharedSlots {
        let attr_vals: Option<Vec<i32>> = if let Some(attr_name) = spec.uv_slot_attr.as_deref() {
            let Some((_, src)) = discrete_ints.iter().find(|(name, _)| name == attr_name) else {
                return Err(format!(
                    "uv_slot_attr {attr_name:?} not found as an integer point/edge column on rails"
                ));
            };
            Some(
                pairs
                    .iter()
                    .map(|&[li, ri]| {
                        let left_chain = &chains[li];
                        let right_chain = &chains[ri];
                        match src {
                            DiscreteIntSource::Point(vals) => majority_i32(
                                left_chain
                                    .vertices
                                    .iter()
                                    .chain(right_chain.vertices.iter())
                                    .map(|&v| vals[v]),
                            ),
                            DiscreteIntSource::Edge(vals) => majority_i32(
                                left_chain
                                    .edge_indices
                                    .iter()
                                    .chain(right_chain.edge_indices.iter())
                                    .map(|&ei| vals[ei]),
                            ),
                        }
                    })
                    .collect(),
            )
        } else {
            None
        };
        let region_names: Vec<Option<String>> = pairs
            .iter()
            .map(|&[li, ri]| {
                let left_chain = &chains[li];
                let right_chain = &chains[ri];
                graph
                    .edge_regions
                    .iter()
                    .filter(|(name, held)| {
                        name.as_str() != "region/outer"
                            && name.as_str() != "region/inner"
                            && (left_chain.edge_indices.iter().any(|&ei| held[ei])
                                || right_chain.edge_indices.iter().any(|&ei| held[ei]))
                    })
                    .min_by_key(|(_, held)| held.iter().filter(|&&h| h).count())
                    .map(|(name, _)| name.clone())
            })
            .collect();
        Some(resolve_shared_slot_keys(n_pairs, attr_vals.as_deref(), &region_names))
    } else {
        None
    };
    let uv_slots = compute_uv_slots(
        &pair_weights,
        &pair_areas,
        &pair_aspects,
        uv_layout,
        uv_density,
        spec.uv_pad,
        spec.uv_slots,
        shared_keys.as_deref(),
    );
    let mut max_crest_deviation_m = None;
    let mut min_uv_width_u = f64::INFINITY;
    let mut min_uv1_width_u = f64::INFINITY;

    for (pi, (&[li, ri], slot)) in pairs.iter().zip(&uv_slots).enumerate() {
        let left_chain = &chains[li];
        let right_chain = &chains[ri];
        let (count, stations) = sampling(pi);
        let (mut l_pts, mut l_th, mut l_nrm, mut l_morphs, mut l_uvs) =
            sample_rail(&graph, root_uvs.as_deref(), &left_chain.vertices, count, stations);
        let (mut r_pts, mut r_th, mut r_nrm, mut r_morphs, mut r_uvs) =
            sample_rail(&graph, root_uvs.as_deref(), &right_chain.vertices, count, stations);

        let centers: Vec<DVec3> = l_pts.iter().zip(&r_pts).map(|(a, b)| (*a + *b) * 0.5).collect();
        let crest = crests
            .get(&pi)
            .map(|crest| sample_rail(&graph, None, &crest.chain.vertices, count, stations).0);
        let tangents = polyline_tangents(&centers);
        let init_n = (l_nrm[0] + r_nrm[0]).try_normalize();
        let rmf = compute_polyline_rmf(&centers, init_n);

        // Ensure left -> right rail ordering produces an outward right-handed frame `(t, s, r = t x s)`
        // aligned with the per-point rail `curve_normal` across all stations (falling back to RMF).
        let mut align_dot_sum = 0.0_f64;
        for i in 0..count {
            let span = r_pts[i] - l_pts[i];
            let s_i = span.try_normalize().unwrap_or(rmf[i].binormal);
            let r_i = tangents[i].cross(s_i).try_normalize().unwrap_or(rmf[i].normal);
            let target_n = if let Some(points) = &crest {
                points[i] - centers[i]
            } else if graph.has_normals {
                let avg = l_nrm[i] + r_nrm[i];
                let proj = avg - tangents[i] * avg.dot(tangents[i]);
                proj.try_normalize().unwrap_or(rmf[i].normal)
            } else {
                rmf[i].normal
            };
            align_dot_sum += r_i.dot(target_n);
        }
        if align_dot_sum < 0.0 {
            std::mem::swap(&mut l_pts, &mut r_pts);
            std::mem::swap(&mut l_th, &mut r_th);
            std::mem::swap(&mut l_nrm, &mut r_nrm);
            std::mem::swap(&mut l_morphs, &mut r_morphs);
            std::mem::swap(&mut l_uvs, &mut r_uvs);
        }

        let mut pair_verts = Vec::with_capacity(left_chain.vertices.len() + right_chain.vertices.len());
        pair_verts.extend_from_slice(&left_chain.vertices);
        pair_verts.extend_from_slice(&right_chain.vertices);
        let mut pair_edges = Vec::with_capacity(left_chain.edge_indices.len() + right_chain.edge_indices.len());
        pair_edges.extend_from_slice(&left_chain.edge_indices);
        pair_edges.extend_from_slice(&right_chain.edge_indices);
        builder.set_active_int_attrs(subset_discrete_ints(&discrete_ints, &pair_verts, &pair_edges));

        let mut s_arc = vec![0.0_f64; count];
        for i in 1..count {
            s_arc[i] = s_arc[i - 1] + centers[i - 1].distance(centers[i]);
        }
        let total_arc = s_arc[count - 1].max(MIN_LEN);

        let u0_range = slot.u0_range;
        let v0_range = slot.v0_range;
        let uv1_outer_u = slot.uv1_outer_u;
        let uv1_inner_u = slot.uv1_inner_u;
        let uv1_v_range = slot.uv1_v_range;
        min_uv_width_u = min_uv_width_u.min((u0_range[1] - u0_range[0]).max(0.0));
        min_uv1_width_u = min_uv1_width_u.min(
            (uv1_outer_u[1] - uv1_outer_u[0])
                .min(uv1_inner_u[1] - uv1_inner_u[0])
                .max(0.0),
        );
        let strand_index = i32::try_from(pi).unwrap_or(i32::MAX);

        let mut active_regions = Vec::new();
        for (name, mask) in &graph.edge_regions {
            let hit = left_chain.edge_indices.iter().any(|&ei| mask[ei])
                || right_chain.edge_indices.iter().any(|&ei| mask[ei]);
            let hit = hit
                || crests
                    .get(&pi)
                    .is_some_and(|crest| crest.chain.edge_indices.iter().any(|&ei| mask[ei]));
            if hit && let Some(&idx) = region_idx.get(name) {
                active_regions.push(idx);
            }
        }

        let max_bucket = buckets.iter().copied().max().unwrap_or(0) as usize;
        let group_ids: Vec<u32> = (0..=max_bucket).map(|_| builder.alloc_group()).collect();
        let strip_groups: Vec<u32> = buckets.iter().map(|&b| group_ids[b as usize]).collect();

        let mut station_s = Vec::with_capacity(count);
        let mut previous_collapsed = true;
        let mut station_r = Vec::with_capacity(count);
        let mut station_hw = Vec::with_capacity(count);
        let mut station_hth = Vec::with_capacity(count);
        let mut offsets = vec![0.0; count];
        let peak = section.vertices.iter().map(|v| v.y).fold(0.0, f64::max);
        for i in 0..count {
            let span = r_pts[i] - l_pts[i];
            let width = span.length();
            let t = tangents[i];
            let fallback_n = if graph.has_normals {
                let avg = l_nrm[i] + r_nrm[i];
                let proj = avg - t * avg.dot(t);
                proj.try_normalize().unwrap_or(rmf[i].normal)
            } else {
                rmf[i].normal
            };
            let fallback_s = fallback_n.cross(t).try_normalize().unwrap_or(rmf[i].binormal);
            // Keep the actual left-to-right chord direction so staggered rails land on exact authored endpoints.
            let end = i == 0 || i + 1 == count;
            // At a shared endpoint the float32 difference of the rims can point anywhere.
            let tolerance = if end {
                hair_config().endpoint_tolerance_m
            } else {
                MIN_LEN
            };
            let collapsed = width <= tolerance;
            let chord = if crest.is_some() && end && collapsed {
                let j = if i == 0 { 1 } else { i - 1 };
                r_pts[j] - l_pts[j]
            } else {
                span
            };
            let s_vec = chord.try_normalize().unwrap_or(fallback_s);
            let r_vec = t.cross(s_vec).try_normalize().unwrap_or(fallback_n);
            let hw = (width * 0.5).max(1e-4);
            let u_i = (s_arc[i] / total_arc).clamp(0.0, 1.0);
            let thickness = if let Some(points) = &crest {
                let delta = points[i] - centers[i];
                let height = delta.dot(r_vec);
                let offset = delta.dot(s_vec);
                let error = |reason: String| crest_error(pi, i, spec, &reason);
                if !end && collapsed {
                    return Err(error(format!(
                        "edges meet inside the lock (width {width:.3e} m), separate the rims or end the lock here"
                    )));
                }
                if height < -tolerance {
                    return Err(error(format!(
                        "crest behind the section (height {height:.3e} m), move it to the outer side"
                    )));
                }
                if !end && height <= tolerance {
                    return Err(error(format!(
                        "flat crest (height {height:.3e} m), lift it above the edge chord"
                    )));
                }
                let outside = if end {
                    offset.abs() > width.mul_add(0.5, tolerance)
                } else {
                    offset.abs() >= width * 0.5
                };
                if outside {
                    return Err(error(format!(
                        "crest outside the rims (offset {offset:.3e} m, width {width:.3e} m), move it between the edges"
                    )));
                }
                if !previous_collapsed && !collapsed {
                    // Compare both chords about the same segment. Station tangents include
                    // turns on either side, which can look like a flip on a sparse helix.
                    let segment = centers[i] - centers[i - 1];
                    let before = segment.cross(r_pts[i - 1] - l_pts[i - 1]);
                    let after = segment.cross(span);
                    let cosine = before.normalize_or_zero().dot(after.normalize_or_zero());
                    if cosine <= 0.0 {
                        let turn = pxfm::f_acos(cosine.clamp(-1.0, 1.0)).to_degrees();
                        return Err(error(format!(
                            "section twists {turn:.1} degrees since station {}, check for swapped edges or add intermediate stations",
                            i - 1
                        )));
                    }
                }
                previous_collapsed = collapsed;
                offsets[i] = if collapsed { 0.0 } else { offset };
                2.0 * height.max(0.0) / peak
            } else {
                spec.thickness_m.unwrap_or_else(|| f64::midpoint(l_th[i], r_th[i]))
            };
            let raw_th = thickness * root_flat_factor(u_i, spec.root_flatness);
            let root_floor = hw * spec.root_thickness_floor * (1.0 - u_i);
            let hth = if section.closed {
                (raw_th * 0.5).max(root_floor).max(1e-4)
            } else {
                raw_th * 0.5
            };
            if let Some(points) = &crest {
                let apex = match (i + 1 == count, tip_mode) {
                    (true, TipMode::WeldedPoint) => centers[i],
                    (true, TipMode::QuadChisel) => {
                        centers[i] + r_vec * (peak * CardBuilder::chisel_half_thickness(hth))
                    }
                    _ => centers[i] + s_vec * offsets[i] + r_vec * (peak * hth),
                };
                let error = apex.distance(points[i]);
                max_crest_deviation_m = Some(f64::max(max_crest_deviation_m.unwrap_or_default(), error));
            }
            station_s.push(s_vec);
            station_r.push(r_vec);
            station_hw.push(hw);
            station_hth.push(hth);
        }

        let body_end = if tip_mode == TipMode::WeldedPoint || tip_mode == TipMode::QuadChisel {
            count - 1
        } else {
            count
        };
        let mut rings = Vec::with_capacity(body_end);
        for i in 0..body_end {
            let uv_pair = if root_uvs.is_some() {
                Some((l_uvs[i], r_uvs[i]))
            } else {
                None
            };
            rings.push(builder.emit_ring_blended(
                &section,
                centers[i],
                station_s[i],
                station_r[i],
                station_hw[i],
                station_hth[i],
                s_arc[i] / total_arc,
                offsets[i],
                &l_morphs[i],
                &r_morphs[i],
                uv_pair,
            ));
        }

        let (uv1_inner_v_range, uv1_root_cap_v, uv1_tip_cap_v) = split_cap_v_ranges(
            uv1_v_range,
            section.closed,
            section.closed && tip_mode != TipMode::WeldedPoint,
        );

        if section.closed {
            builder.cap_closed_ring(
                &section,
                &rings[0],
                u0_range,
                v0_range,
                uv1_inner_u,
                uv1_root_cap_v,
                station_s[0],
                tangents[0],
                true,
                &active_regions,
                strand_index,
            );
        }

        for i in 0..(rings.len() - 1) {
            builder.bridge_rings(
                &section,
                &rings[i],
                &rings[i + 1],
                s_arc[i] / total_arc,
                s_arc[i + 1] / total_arc,
                u0_range,
                v0_range,
                uv1_outer_u,
                uv1_inner_u,
                (uv1_v_range, uv1_inner_v_range),
                ([station_s[i], station_s[i + 1]], [tangents[i], tangents[i + 1]]),
                &strip_groups,
                &active_regions,
                strand_index,
            );
        }

        let last = count - 1;
        if tip_mode == TipMode::BluntCap {
            if section.closed {
                builder.cap_closed_ring(
                    &section,
                    &rings[last],
                    u0_range,
                    v0_range,
                    uv1_inner_u,
                    uv1_tip_cap_v,
                    station_s[last],
                    tangents[last],
                    false,
                    &active_regions,
                    strand_index,
                );
            }
        } else {
            let prev_idx = rings.len() - 1;
            let tip_morphs: Vec<[f32; 3]> = l_morphs[last]
                .iter()
                .zip(&r_morphs[last])
                .map(|(a, b)| {
                    [
                        f32::midpoint(a[0], b[0]),
                        f32::midpoint(a[1], b[1]),
                        f32::midpoint(a[2], b[2]),
                    ]
                })
                .collect();
            if root_uvs.is_some() {
                builder.set_active_root_uv([
                    f32::midpoint(l_uvs[last][0], r_uvs[last][0]),
                    f32::midpoint(l_uvs[last][1], r_uvs[last][1]),
                ]);
            }
            builder.finish_tip(
                &section,
                tip_mode,
                &rings[prev_idx],
                s_arc[prev_idx] / total_arc,
                centers[last],
                (tangents[last], station_r[last], station_s[last]),
                (station_hw[last], station_hth[last]),
                &tip_morphs,
                u0_range,
                v0_range,
                uv1_outer_u,
                uv1_inner_u,
                (uv1_v_range, uv1_inner_v_range),
                uv1_tip_cap_v,
                &strip_groups,
                &active_regions,
                strand_index,
            );
        }
    }

    let outer_faces = builder.outer_face_count();
    let inner_faces = builder.inner_face_count();
    let mesh = builder.build()?;
    let polygons = mesh.polygon_count();
    let report = SheetReport {
        pairs: n_pairs,
        max_crest_deviation_m,
        section: section.name,
        tip: spec.tip.clone(),
        uv_layout: spec.uv_layout.clone(),
        uv_density: spec.uv_density.clone(),
        polygons,
        outer_faces,
        inner_faces,
        min_uv_width_px_at_1k: if min_uv_width_u.is_finite() {
            min_uv_width_u * 1024.0
        } else {
            0.0
        },
        min_uv1_width_px_at_1k: if min_uv1_width_u.is_finite() {
            min_uv1_width_u * 1024.0
        } else {
            0.0
        },
    };
    Ok((mesh, report))
}
