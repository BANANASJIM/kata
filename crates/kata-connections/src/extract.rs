//! Two-tier strand centerline extraction with open-sheet fallback shells.
//!
//! Decomposes an input surface mesh into welded connected components (preserving UV seams),
//! then classifies and extracts each component via:
//! - Tier 1: monotonic UV coordinate slicing along the longitudinal axis;
//! - Tier 2: anchor-surface geodesic `heat_distance` (on manifold components) or
//!   `tufted_fiedler` (automatic fallback on non-manifold components or when no anchor
//!   surface is given) with level-set persistence pruning;
//! - Open-sheet fallback: wide open sheet components are emitted untouched into
//!   a fallback proxy shell mesh for downstream `surface_grid_curves(mode="stripes")`.

use std::collections::{BTreeMap, HashMap, VecDeque};

use glam::{DQuat, DVec3, Vec3};
use kata_lib::mesh::{position_remap, vertex_normals};
use kata_lib::project::Projector;
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

use crate::surface_curves::{heat_distance_vertices, marching_isolines_vertices, tufted_fiedler_vertices};

const DEFAULT_SAMPLES: usize = 12;
const DEFAULT_MIN_LENGTH_M: f64 = 0.005;
const DEFAULT_MAX_ASPECT_RATIO: f64 = 0.65;
const DEFAULT_UV_MONOTONE_THRESHOLD: f64 = 0.85;
const DEFAULT_PERSISTENCE_RATIO: f64 = 0.15;
const DEFAULT_FALLBACK_THICKNESS_M: f64 = 0.005;
const DEFAULT_MIN_COMPONENT_TRIANGLES: usize = 2;
const UV_SEAM_TOL_RATIO: f64 = 0.05;
const CLOSED_LOOP_EPS: f64 = 1e-4;
const MIN_WIDTH_M: f64 = 1e-5;
const LEVEL_CAP_EPS: f64 = 0.02;

const fn default_samples() -> usize {
    DEFAULT_SAMPLES
}
const fn default_min_length() -> f64 {
    DEFAULT_MIN_LENGTH_M
}
const fn default_max_aspect() -> f64 {
    DEFAULT_MAX_ASPECT_RATIO
}
const fn default_uv_threshold() -> f64 {
    DEFAULT_UV_MONOTONE_THRESHOLD
}
const fn default_persistence() -> f64 {
    DEFAULT_PERSISTENCE_RATIO
}
const fn default_fallback_thickness() -> f64 {
    DEFAULT_FALLBACK_THICKNESS_M
}
const fn default_min_tris() -> usize {
    DEFAULT_MIN_COMPONENT_TRIANGLES
}

#[allow(clippy::cast_precision_loss)]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

#[allow(clippy::cast_possible_truncation)]
const fn to_f32(value: f64) -> f32 {
    value as f32
}

/// Parameters controlling [`extract_strands`].
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtractStrandsSpec {
    #[serde(default = "default_samples")]
    pub samples: usize,
    #[serde(default = "default_min_length")]
    pub min_length_m: f64,
    #[serde(default = "default_max_aspect")]
    pub max_aspect_ratio: f64,
    #[serde(default = "default_uv_threshold")]
    pub uv_monotone_threshold: f64,
    #[serde(default = "default_persistence")]
    pub persistence_ratio: f64,
    #[serde(default = "default_fallback_thickness")]
    pub fallback_thickness_m: f64,
    #[serde(default = "default_min_tris")]
    pub min_component_triangles: usize,
}

impl Default for ExtractStrandsSpec {
    fn default() -> Self {
        Self {
            samples: DEFAULT_SAMPLES,
            min_length_m: DEFAULT_MIN_LENGTH_M,
            max_aspect_ratio: DEFAULT_MAX_ASPECT_RATIO,
            uv_monotone_threshold: DEFAULT_UV_MONOTONE_THRESHOLD,
            persistence_ratio: DEFAULT_PERSISTENCE_RATIO,
            fallback_thickness_m: DEFAULT_FALLBACK_THICKNESS_M,
            min_component_triangles: DEFAULT_MIN_COMPONENT_TRIANGLES,
        }
    }
}

/// Per-component extraction classification entry.
#[derive(Clone, Debug, Serialize)]
pub struct ComponentReport {
    pub component: usize,
    pub mode: String,
    pub triangles: usize,
    pub aspect_ratio: f64,
    pub length_m: f64,
    pub mean_width_m: f64,
    pub reason: String,
}

/// Structured extraction receipt returned by [`extract_strands`].
#[derive(Clone, Debug, Serialize)]
pub struct StrandExtractReport {
    pub total_components: usize,
    pub tier1_uv_count: usize,
    pub tier2_geodesic_count: usize,
    pub tier2_heat_count: usize,
    pub tier2_fiedler_count: usize,
    pub fallback_shell_count: usize,
    pub skipped_count: usize,
    pub curves: usize,
    pub points: usize,
    pub edges: usize,
    pub pruned_branches: usize,
    pub fork_count: usize,
    pub component_modes: Vec<ComponentReport>,
    pub warnings: Vec<String>,
}

/// Extracted directed edge-curve IR, optional open-sheet fallback shell, and structured receipt.
#[derive(Debug)]
pub struct StrandExtractOutput {
    pub curves: Mesh,
    pub fallback_shell: Mesh,
    pub report: StrandExtractReport,
}

struct WeldedComponent {
    id: usize,
    raw_tris: Vec<usize>,
    local_pos: Vec<[f64; 3]>,
    local_nrm: Vec<DVec3>,
    local_tris: Vec<[u32; 3]>,
    raw_to_local: HashMap<usize, usize>,
}

struct SliceInfo {
    level: f64,
    points: Vec<DVec3>,
    centroid: DVec3,
    is_closed: bool,
    arc_len: f64,
    width_m: f64,
    thickness_m: f64,
    normal_hint: Option<DVec3>,
}

struct TreeCurveData {
    points: Vec<DVec3>,
    edges: Vec<[usize; 2]>,
    widths: Vec<f32>,
    thicknesses: Vec<f32>,
    twists: Vec<f32>,
    normals: Vec<DVec3>,
    pruned_branches: usize,
    fork_count: usize,
    length_m: f64,
    mean_width_m: f64,
    aspect_ratio: f64,
}

fn validate_spec(spec: &ExtractStrandsSpec) -> Result<(), String> {
    if spec.samples < 2 {
        return Err(format!("samples must be >= 2; got {}", spec.samples));
    }
    if !spec.min_length_m.is_finite() || spec.min_length_m <= 0.0 {
        return Err(format!(
            "min_length_m must be finite and > 0; got {}",
            spec.min_length_m
        ));
    }
    if !spec.max_aspect_ratio.is_finite() || spec.max_aspect_ratio <= 0.0 {
        return Err(format!(
            "max_aspect_ratio must be finite and > 0; got {}",
            spec.max_aspect_ratio
        ));
    }
    if !spec.uv_monotone_threshold.is_finite() || !(0.0..=1.0).contains(&spec.uv_monotone_threshold) {
        return Err(format!(
            "uv_monotone_threshold must be in [0, 1]; got {}",
            spec.uv_monotone_threshold
        ));
    }
    if !spec.persistence_ratio.is_finite() || !(0.0..=1.0).contains(&spec.persistence_ratio) {
        return Err(format!(
            "persistence_ratio must be in [0, 1]; got {}",
            spec.persistence_ratio
        ));
    }
    if !spec.fallback_thickness_m.is_finite() || spec.fallback_thickness_m <= 0.0 {
        return Err(format!(
            "fallback_thickness_m must be finite and > 0; got {}",
            spec.fallback_thickness_m
        ));
    }
    Ok(())
}

fn validate_mesh(mesh: &Mesh, label: &str) -> Result<(), String> {
    if mesh.positions.is_empty() || mesh.indices.is_empty() {
        return Err(format!("{label} must contain vertices and triangles"));
    }
    for (i, p) in mesh.positions.iter().enumerate() {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(format!("{label} vertex {i} has non-finite coordinates"));
        }
    }
    Ok(())
}

fn decompose_components(mesh: &Mesh) -> Vec<WeldedComponent> {
    let remap = position_remap(&mesh.positions);
    let mut first_to_canon: HashMap<u32, usize> = HashMap::new();
    let mut canon_id_of_raw = vec![0_usize; mesh.positions.len()];
    let mut canon_pos: Vec<[f64; 3]> = Vec::new();
    for (i, &r) in remap.iter().enumerate() {
        let cid = *first_to_canon.entry(r).or_insert_with(|| {
            let next = canon_pos.len();
            let p = mesh.positions[r as usize];
            canon_pos.push([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
            next
        });
        canon_id_of_raw[i] = cid;
    }

    let n_canon = canon_pos.len();
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); n_canon];
    let mut tri_canon: Vec<[usize; 3]> = Vec::with_capacity(mesh.indices.len());
    for (ti, &[a, b, c]) in mesh.indices.iter().enumerate() {
        let ca = canon_id_of_raw[a as usize];
        let cb = canon_id_of_raw[b as usize];
        let cc = canon_id_of_raw[c as usize];
        tri_canon.push([ca, cb, cc]);
        if ca != cb && cb != cc && cc != ca {
            vert_tris[ca].push(ti);
            vert_tris[cb].push(ti);
            vert_tris[cc].push(ti);
        }
    }

    let mut visited = vec![false; mesh.indices.len()];
    let mut components = Vec::new();
    for seed in 0..mesh.indices.len() {
        if visited[seed] {
            continue;
        }
        let [ca, cb, cc] = tri_canon[seed];
        if ca == cb || cb == cc || cc == ca {
            visited[seed] = true;
            continue;
        }
        let mut queue = VecDeque::new();
        queue.push_back(seed);
        visited[seed] = true;
        let mut raw_tris = Vec::new();
        while let Some(t) = queue.pop_front() {
            raw_tris.push(t);
            for v in tri_canon[t] {
                for &nb in &vert_tris[v] {
                    if !visited[nb] {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                }
            }
        }
        raw_tris.sort_unstable();
        components.push(build_welded_component(
            components.len(),
            raw_tris,
            mesh,
            &canon_id_of_raw,
            &canon_pos,
        ));
    }
    components
}

fn build_welded_component(
    id: usize,
    raw_tris: Vec<usize>,
    mesh: &Mesh,
    canon_id_of_raw: &[usize],
    canon_pos: &[[f64; 3]],
) -> WeldedComponent {
    let mut canon_to_local: HashMap<usize, usize> = HashMap::new();
    let mut raw_to_local: HashMap<usize, usize> = HashMap::new();
    let mut local_pos: Vec<[f64; 3]> = Vec::new();
    let mut local_tris: Vec<[u32; 3]> = Vec::with_capacity(raw_tris.len());

    for &ti in &raw_tris {
        let raw_tri = mesh.indices[ti];
        let mut ltri = [0_u32; 3];
        for k in 0..3 {
            let rv = raw_tri[k] as usize;
            let cv = canon_id_of_raw[rv];
            let lv = *canon_to_local.entry(cv).or_insert_with(|| {
                let next = local_pos.len();
                local_pos.push(canon_pos[cv]);
                next
            });
            raw_to_local.insert(rv, lv);
            ltri[k] = u32::try_from(lv).expect("component vertex index fits u32");
        }
        if ltri[0] != ltri[1] && ltri[1] != ltri[2] && ltri[2] != ltri[0] {
            local_tris.push(ltri);
        }
    }

    let pos_f32: Vec<[f32; 3]> = local_pos
        .iter()
        .map(|p| [to_f32(p[0]), to_f32(p[1]), to_f32(p[2])])
        .collect();
    let raw_nrms = vertex_normals(&pos_f32, &local_tris);
    let local_nrm: Vec<DVec3> = raw_nrms
        .iter()
        .map(|&n| Vec3::from(n).as_dvec3().try_normalize().unwrap_or(DVec3::Y))
        .collect();

    WeldedComponent {
        id,
        raw_tris,
        local_pos,
        local_nrm,
        local_tris,
        raw_to_local,
    }
}

fn nearest_local_normal(comp: &WeldedComponent, pt: DVec3) -> DVec3 {
    let mut best_d2 = f64::INFINITY;
    let mut best_i = 0_usize;
    for (i, &p) in comp.local_pos.iter().enumerate() {
        let d2 = DVec3::from(p).distance_squared(pt);
        if d2 < best_d2 {
            best_d2 = d2;
            best_i = i;
        }
    }
    comp.local_nrm[best_i]
}

fn cross_section_extents(points: &[DVec3], centroid: DVec3, tangent_hint: Option<DVec3>) -> (f64, f64) {
    if points.len() < 2 {
        return (0.0, 0.0);
    }
    let rel: Vec<DVec3> = points
        .iter()
        .map(|&p| {
            let d = p - centroid;
            tangent_hint.map_or(d, |t| d - t * d.dot(t))
        })
        .collect();

    let mut farthest = DVec3::ZERO;
    let mut max_d2 = 0.0_f64;
    for &r in &rel {
        let d2 = r.length_squared();
        if d2 > max_d2 {
            max_d2 = d2;
            farthest = r;
        }
    }
    let Some(u_axis) = farthest.try_normalize() else {
        return (0.0, 0.0);
    };
    let v_axis = tangent_hint.map_or_else(
        || {
            let mut best_perp = DVec3::ZERO;
            let mut best_len2 = 0.0_f64;
            for &r in &rel {
                let perp = r - u_axis * r.dot(u_axis);
                let l2 = perp.length_squared();
                if l2 > best_len2 {
                    best_len2 = l2;
                    best_perp = perp;
                }
            }
            best_perp.try_normalize()
        },
        |t| t.cross(u_axis).try_normalize(),
    );

    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &r in &rel {
        let u = r.dot(u_axis);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        if let Some(va) = v_axis {
            let v = r.dot(va);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
    }
    let span_u = (u_max - u_min).max(0.0);
    let span_v = if v_axis.is_some() {
        (v_max - v_min).max(0.0)
    } else {
        0.0
    };
    if span_u >= span_v {
        (span_u, span_v)
    } else {
        (span_v, span_u)
    }
}

fn summarize_slice(
    comp: &WeldedComponent,
    level: f64,
    pts_raw: &[[f64; 3]],
    fallback_thickness_m: f64,
) -> Option<SliceInfo> {
    if pts_raw.len() < 2 {
        return None;
    }
    let points: Vec<DVec3> = pts_raw.iter().copied().map(DVec3::from).collect();
    let is_closed = points.len() >= 4 && points[0].distance(*points.last().expect("non-empty")) <= CLOSED_LOOP_EPS;
    let unique_pts = if is_closed {
        &points[..points.len() - 1]
    } else {
        &points[..]
    };
    let arc_len: f64 = points.windows(2).map(|w| w[0].distance(w[1])).sum();

    let centroid = if arc_len > 1e-12 {
        let mut acc = DVec3::ZERO;
        for w in points.windows(2) {
            let seg = w[0].distance(w[1]);
            acc += (w[0] + w[1]) * (0.5 * seg);
        }
        acc / arc_len
    } else {
        unique_pts.iter().copied().sum::<DVec3>() / usize_to_f64(unique_pts.len())
    };

    let (span_major, span_minor) = cross_section_extents(unique_pts, centroid, None);
    let width_m = if is_closed {
        span_major.max(MIN_WIDTH_M)
    } else {
        arc_len.max(span_major).max(MIN_WIDTH_M)
    };
    let thickness_m = if is_closed {
        span_minor.max(fallback_thickness_m * 0.25).max(MIN_WIDTH_M)
    } else {
        span_minor.max(fallback_thickness_m)
    };

    let mut nrm_sum = DVec3::ZERO;
    for &p in unique_pts {
        nrm_sum += nearest_local_normal(comp, p);
    }
    let avg_len = nrm_sum.length() / usize_to_f64(unique_pts.len().max(1));
    let normal_hint = (avg_len > 0.25).then(|| nrm_sum.normalize());

    Some(SliceInfo {
        level,
        points,
        centroid,
        is_closed,
        arc_len,
        width_m,
        thickness_m,
        normal_hint,
    })
}

fn endpoint_slices(comp: &WeldedComponent, field: &[f64], at_max: bool, fallback_thickness_m: f64) -> Vec<SliceInfo> {
    let target = if at_max { 1.0 } else { 0.0 };
    let mut cap_verts: Vec<usize> = field
        .iter()
        .enumerate()
        .filter(|&(_, &val)| (val - target).abs() <= LEVEL_CAP_EPS)
        .map(|(i, _)| i)
        .collect();
    if cap_verts.is_empty() {
        let Some((best_idx, _)) = field
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (**a - target).abs().total_cmp(&(**b - target).abs()))
        else {
            return Vec::new();
        };
        cap_verts.push(best_idx);
    }

    let n_local = comp.local_pos.len();
    let mut in_cap = vec![false; n_local];
    for &v in &cap_verts {
        in_cap[v] = true;
    }
    let mut cap_adj: HashMap<usize, Vec<usize>> = HashMap::with_capacity(cap_verts.len());
    for &[a, b, c] in &comp.local_tris {
        let tri = [a as usize, b as usize, c as usize];
        for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            if in_cap[u] && in_cap[v] {
                cap_adj.entry(u).or_default().push(v);
                cap_adj.entry(v).or_default().push(u);
            }
        }
    }

    let mut visited = vec![false; n_local];
    let mut slices = Vec::new();
    for &seed in &cap_verts {
        if visited[seed] {
            continue;
        }
        let mut queue = VecDeque::new();
        queue.push_back(seed);
        visited[seed] = true;
        let mut group = Vec::new();
        while let Some(u) = queue.pop_front() {
            group.push(u);
            if let Some(nbs) = cap_adj.get(&u) {
                for &nb in nbs {
                    if !visited[nb] {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                }
            }
        }
        let pts: Vec<DVec3> = group.iter().map(|&v| DVec3::from(comp.local_pos[v])).collect();
        let nrm_sum: DVec3 = group.iter().map(|&v| comp.local_nrm[v]).sum();
        let centroid = pts.iter().copied().sum::<DVec3>() / usize_to_f64(pts.len());
        let (span_major, span_minor) = cross_section_extents(&pts, centroid, None);
        let avg_len = nrm_sum.length() / usize_to_f64(pts.len());
        let normal_hint = (avg_len > 0.25).then(|| nrm_sum.normalize());
        slices.push(SliceInfo {
            level: target,
            points: pts,
            centroid,
            is_closed: false,
            arc_len: span_major,
            width_m: span_major.max(MIN_WIDTH_M),
            thickness_m: span_minor.max(fallback_thickness_m),
            normal_hint,
        });
    }
    slices
}

fn slice_component_levels(
    comp: &WeldedComponent,
    field: &[f64],
    n_levels: usize,
    fallback_thickness_m: f64,
) -> Result<Vec<Vec<SliceInfo>>, String> {
    let mut levels = Vec::with_capacity(n_levels);
    for k in 0..n_levels {
        if k == 0 {
            levels.push(endpoint_slices(comp, field, false, fallback_thickness_m));
            continue;
        }
        if k + 1 == n_levels {
            levels.push(endpoint_slices(comp, field, true, fallback_thickness_m));
            continue;
        }
        let iso = usize_to_f64(k) / usize_to_f64(n_levels - 1);
        let raw_lines = marching_isolines_vertices(&comp.local_pos, &comp.local_tris, field, &[iso])?;
        let mut slices = Vec::with_capacity(raw_lines.len());
        for line in &raw_lines {
            if let Some(info) = summarize_slice(comp, iso, line, fallback_thickness_m) {
                slices.push(info);
            }
        }
        levels.push(slices);
    }
    Ok(levels)
}

fn uv_gradient_alignment(comp: &WeldedComponent, mesh: &Mesh, field: &[f64], centroids: &[(f64, DVec3)]) -> f64 {
    let mut total_area = 0.0_f64;
    let mut aligned_area = 0.0_f64;
    for &ti in &comp.raw_tris {
        let raw_tri = mesh.indices[ti];
        let lvs = raw_tri.map(|rv| comp.raw_to_local[&(rv as usize)]);
        let [pa, pb, pc] = lvs.map(|lv| DVec3::from(comp.local_pos[lv]));
        let n = (pb - pa).cross(pc - pa);
        let two_area = n.length();
        if two_area <= 1e-18 {
            continue;
        }
        let area = 0.5 * two_area;
        total_area += area;
        let unit_n = n / two_area;
        let [va, vb, vc] = lvs.map(|lv| field[lv]);
        let grad = (unit_n.cross(pc - pb) * va + unit_n.cross(pa - pc) * vb + unit_n.cross(pb - pa) * vc) / two_area;
        let Some(grad_dir) = grad.try_normalize() else {
            continue;
        };
        let mean_s = (va + vb + vc) / 3.0;
        let hi_pos = centroids.partition_point(|&(lvl, _)| lvl <= mean_s);
        let seg_idx = hi_pos.saturating_sub(1).min(centroids.len() - 2);
        let Some(seg_dir) = (centroids[seg_idx + 1].1 - centroids[seg_idx].1).try_normalize() else {
            continue;
        };
        if grad_dir.dot(seg_dir) > 0.2 {
            aligned_area += area;
        }
    }
    if total_area <= 1e-18 {
        0.0
    } else {
        aligned_area / total_area
    }
}

fn check_uv_axis(
    comp: &WeldedComponent,
    mesh: &Mesh,
    uvs: &[[f32; 2]],
    axis: usize,
    spec: &ExtractStrandsSpec,
) -> Option<(Vec<f64>, f64)> {
    let n_local = comp.local_pos.len();
    let mut min_per_v = vec![f64::INFINITY; n_local];
    let mut max_per_v = vec![f64::NEG_INFINITY; n_local];
    let mut sum_per_v = vec![0.0_f64; n_local];
    let mut cnt_per_v = vec![0_usize; n_local];

    let mut global_min = f64::INFINITY;
    let mut global_max = f64::NEG_INFINITY;

    for (&rv, &lv) in &comp.raw_to_local {
        let uv = uvs[rv];
        if !uv[0].is_finite() || !uv[1].is_finite() {
            return None;
        }
        let val = f64::from(uv[axis]);
        global_min = global_min.min(val);
        global_max = global_max.max(val);
        min_per_v[lv] = min_per_v[lv].min(val);
        max_per_v[lv] = max_per_v[lv].max(val);
        sum_per_v[lv] += val;
        cnt_per_v[lv] += 1;
    }

    let span = global_max - global_min;
    if !span.is_finite() || span <= 1e-4 {
        return None;
    }

    let mut field = vec![0.0_f64; n_local];
    for lv in 0..n_local {
        if cnt_per_v[lv] == 0 || (max_per_v[lv] - min_per_v[lv]) > UV_SEAM_TOL_RATIO * span {
            return None;
        }
        let mean_val = sum_per_v[lv] / usize_to_f64(cnt_per_v[lv]);
        field[lv] = ((mean_val - global_min) / span).clamp(0.0, 1.0);
    }

    let probe_levels = spec.samples.clamp(6, 16);
    let levels = slice_component_levels(comp, &field, probe_levels, spec.fallback_thickness_m).ok()?;
    let centroids: Vec<(f64, DVec3)> = levels
        .iter()
        .filter_map(|slices| {
            slices
                .iter()
                .max_by(|a, b| a.arc_len.total_cmp(&b.arc_len))
                .map(|s| (s.level, s.centroid))
        })
        .collect();
    if centroids.len() < 3 {
        return None;
    }
    let arc_len: f64 = centroids.windows(2).map(|w| w[0].1.distance(w[1].1)).sum();
    if arc_len < spec.min_length_m {
        return None;
    }
    if uv_gradient_alignment(comp, mesh, &field, &centroids) < spec.uv_monotone_threshold {
        return None;
    }

    let mut reverse_steps = 0_usize;
    let mut valid_pairs = 0_usize;
    for w in centroids.windows(3) {
        if let (Some(d0), Some(d1)) = ((w[1].1 - w[0].1).try_normalize(), (w[2].1 - w[1].1).try_normalize()) {
            valid_pairs += 1;
            if d0.dot(d1) < -0.5 {
                reverse_steps += 1;
            }
        }
    }
    if valid_pairs > 0 && reverse_steps * 4 > valid_pairs {
        return None;
    }

    Some((field, arc_len))
}

fn field_endpoint_centroids(comp: &WeldedComponent, field: &[f64]) -> Option<(DVec3, DVec3)> {
    let mut low_sum = DVec3::ZERO;
    let mut low_cnt = 0_usize;
    let mut high_sum = DVec3::ZERO;
    let mut high_cnt = 0_usize;
    for (i, &val) in field.iter().enumerate() {
        let p = DVec3::from(comp.local_pos[i]);
        if val <= 0.15 {
            low_sum += p;
            low_cnt += 1;
        } else if val >= 0.85 {
            high_sum += p;
            high_cnt += 1;
        }
    }
    if low_cnt == 0 || high_cnt == 0 {
        return None;
    }
    Some((low_sum / usize_to_f64(low_cnt), high_sum / usize_to_f64(high_cnt)))
}

fn try_tier1_uv_field(
    comp: &WeldedComponent,
    mesh: &Mesh,
    spec: &ExtractStrandsSpec,
    anchor: Option<&Projector>,
) -> Option<Vec<f64>> {
    let uvs = mesh.uvs.as_deref()?;
    let cand_v = check_uv_axis(comp, mesh, uvs, 1, spec);
    let cand_u = check_uv_axis(comp, mesh, uvs, 0, spec);
    match (cand_v, cand_u) {
        (Some((fv, lv)), Some((fu, lu))) => {
            if let (Some((low_v, high_v)), Some((low_u, high_u))) =
                (field_endpoint_centroids(comp, &fv), field_endpoint_centroids(comp, &fu))
            {
                let sig_thresh = 0.12 * lv.max(lu).max(1e-3);
                if let Some(proj) = anchor {
                    let sep_v = (f64::from(proj.closest(high_v.as_vec3().to_array()).distance)
                        - f64::from(proj.closest(low_v.as_vec3().to_array()).distance))
                    .abs();
                    let sep_u = (f64::from(proj.closest(high_u.as_vec3().to_array()).distance)
                        - f64::from(proj.closest(low_u.as_vec3().to_array()).distance))
                    .abs();
                    if (sep_v - sep_u).abs() > 1e-3 && sep_v.max(sep_u) > sig_thresh {
                        return Some(if sep_v >= sep_u { fv } else { fu });
                    }
                } else {
                    let dy_v = (high_v.y - low_v.y).abs();
                    let dy_u = (high_u.y - low_u.y).abs();
                    if (dy_v - dy_u).abs() > 1e-3 && dy_v.max(dy_u) > sig_thresh {
                        return Some(if dy_v >= dy_u { fv } else { fu });
                    }
                }
            }
            Some(if lv >= lu { fv } else { fu })
        }
        (Some((fv, _)), None) => Some(fv),
        (None, Some((fu, _))) => Some(fu),
        (None, None) => None,
    }
}

fn orient_field(comp: &WeldedComponent, field: &mut [f64], anchor: Option<&Projector>) {
    let Some((low_c, high_c)) = field_endpoint_centroids(comp, field) else {
        return;
    };

    let should_flip = anchor.map_or(high_c.y > low_c.y, |proj| {
        let d_low = proj.closest(low_c.as_vec3().to_array()).distance;
        let d_high = proj.closest(high_c.as_vec3().to_array()).distance;
        d_high < d_low
    });

    if should_flip {
        for v in field.iter_mut() {
            *v = 1.0 - *v;
        }
    }
}

fn normalize_field(values: &[f64]) -> Option<Vec<f64>> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if !v.is_finite() {
            return None;
        }
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let span = hi - lo;
    if span <= 1e-12 {
        return None;
    }
    Some(values.iter().map(|&v| ((v - lo) / span).clamp(0.0, 1.0)).collect())
}

fn compute_tier2_field(comp: &WeldedComponent, anchor: Option<&Projector>) -> Result<(Vec<f64>, &'static str), String> {
    if let Some(proj) = anchor {
        let mut dists = Vec::with_capacity(comp.local_pos.len());
        let mut min_d = f64::INFINITY;
        let (mut bb_lo, mut bb_hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
        for &p in &comp.local_pos {
            let v = DVec3::from(p);
            bb_lo = bb_lo.min(v);
            bb_hi = bb_hi.max(v);
            let d = f64::from(proj.closest(v.as_vec3().to_array()).distance);
            min_d = min_d.min(d);
            dists.push(d);
        }
        let diag = bb_lo.distance(bb_hi).max(1e-4);
        let band = (0.05 * diag).max(0.003);
        let seeds: Vec<u32> = dists
            .iter()
            .enumerate()
            .filter(|&(_, &d)| d <= min_d + band)
            .map(|(i, _)| u32::try_from(i).expect("idx fits u32"))
            .collect();
        if !seeds.is_empty()
            && let Ok(heat) = heat_distance_vertices(&comp.local_pos, &comp.local_tris, &seeds)
            && let Some(norm) = normalize_field(&heat)
        {
            return Ok((norm, "tier2_geodesic_heat"));
        }
    }

    let mut fiedler = tufted_fiedler_vertices(&comp.local_pos, &comp.local_tris)?;
    orient_field(comp, &mut fiedler, anchor);
    Ok((fiedler, "tier2_tufted_fiedler"))
}

struct SheetAssessment {
    is_wide_open_sheet: bool,
    aspect_ratio: f64,
    length_m: f64,
    mean_width_m: f64,
    reason: String,
}

fn assess_open_sheet(levels: &[Vec<SliceInfo>], spec: &ExtractStrandsSpec) -> SheetAssessment {
    let mut main_centroids = Vec::new();
    let mut interior_widths = Vec::new();
    let mut open_slice_count = 0_usize;
    let mut closed_slice_count = 0_usize;
    let mut tip_multi_lobe_levels = 0_usize;

    let n = levels.len();
    for (k, slices) in levels.iter().enumerate() {
        if slices.is_empty() {
            continue;
        }
        let best = slices
            .iter()
            .max_by(|a, b| a.width_m.total_cmp(&b.width_m))
            .expect("non-empty");
        main_centroids.push(best.centroid);

        let is_interior = k > 0 && k + 1 < n;
        if is_interior {
            let mut level_width = 0.0_f64;
            for s in slices {
                level_width += s.width_m;
                if s.is_closed {
                    closed_slice_count += 1;
                } else {
                    open_slice_count += 1;
                }
            }
            interior_widths.push(level_width);
            if k * 2 >= n && slices.len() >= 3 && slices.iter().all(|s| !s.is_closed) {
                tip_multi_lobe_levels += 1;
            }
        }
    }

    let length_m: f64 = main_centroids.windows(2).map(|w| w[0].distance(w[1])).sum();
    if interior_widths.is_empty() || length_m <= 1e-9 {
        return SheetAssessment {
            is_wide_open_sheet: false,
            aspect_ratio: 0.0,
            length_m,
            mean_width_m: 0.0,
            reason: String::new(),
        };
    }

    interior_widths.sort_by(f64::total_cmp);
    let median_width = interior_widths[interior_widths.len() / 2];
    let max_width = *interior_widths.last().expect("non-empty");
    let mean_width_m = interior_widths.iter().sum::<f64>() / usize_to_f64(interior_widths.len());
    let aspect_ratio = median_width / length_m;
    let max_aspect = max_width / length_m;
    let predominantly_open = open_slice_count > closed_slice_count;

    if predominantly_open && aspect_ratio > spec.max_aspect_ratio {
        return SheetAssessment {
            is_wide_open_sheet: true,
            aspect_ratio,
            length_m,
            mean_width_m,
            reason: format!(
                "wide open sheet (median width/length = {aspect_ratio:.2} > {:.2}); emitted as fallback_shell",
                spec.max_aspect_ratio
            ),
        };
    }
    if predominantly_open && max_aspect > 1.25 * spec.max_aspect_ratio {
        return SheetAssessment {
            is_wide_open_sheet: true,
            aspect_ratio: max_aspect,
            length_m,
            mean_width_m,
            reason: format!(
                "flared open sheet (max width/length = {max_aspect:.2} > {:.2}); emitted as fallback_shell",
                1.25 * spec.max_aspect_ratio
            ),
        };
    }
    if predominantly_open && tip_multi_lobe_levels >= 2 && max_aspect > 0.5 * spec.max_aspect_ratio {
        return SheetAssessment {
            is_wide_open_sheet: true,
            aspect_ratio: max_aspect,
            length_m,
            mean_width_m,
            reason: format!(
                "serrated multi-lobe open sheet ({tip_multi_lobe_levels} split levels, aspect = {max_aspect:.2}); emitted as fallback_shell"
            ),
        };
    }

    SheetAssessment {
        is_wide_open_sheet: false,
        aspect_ratio,
        length_m,
        mean_width_m,
        reason: String::new(),
    }
}

struct ReebNode {
    scalar: f64,
    pos: DVec3,
    width_m: f32,
    thickness_m: f32,
    normal_hint: Option<DVec3>,
    children: Vec<usize>,
}

fn slice_proximity(a: &SliceInfo, b: &SliceInfo) -> f64 {
    let mut best = a.centroid.distance(b.centroid);
    for pa in a.points.iter().step_by((a.points.len() / 8).max(1)) {
        for pb in b.points.iter().step_by((b.points.len() / 8).max(1)) {
            best = best.min(pa.distance(*pb));
        }
    }
    best
}

fn build_reeb_tree(levels: &[Vec<SliceInfo>], persistence_ratio: f64) -> Option<(Vec<ReebNode>, usize, usize)> {
    let mut nodes: Vec<ReebNode> = Vec::new();
    let mut level_nodes: Vec<Vec<usize>> = Vec::with_capacity(levels.len());

    for slices in levels {
        let mut ids = Vec::with_capacity(slices.len());
        for s in slices {
            let id = nodes.len();
            nodes.push(ReebNode {
                scalar: s.level,
                pos: s.centroid,
                width_m: to_f32(s.width_m),
                thickness_m: to_f32(s.thickness_m),
                normal_hint: s.normal_hint,
                children: Vec::new(),
            });
            ids.push(id);
        }
        level_nodes.push(ids);
    }

    // Link each node at level k+1 to its closest parent at the nearest populated earlier level.
    let mut has_parent = vec![false; nodes.len()];
    let mut prev_level_opt: Option<usize> = None;
    for k in 0..levels.len() {
        if level_nodes[k].is_empty() {
            continue;
        }
        if let Some(pk) = prev_level_opt {
            for (ci, &child_id) in level_nodes[k].iter().enumerate() {
                let child_slice = &levels[k][ci];
                let mut best_parent = level_nodes[pk][0];
                let mut best_dist = f64::INFINITY;
                for (pi, &parent_id) in level_nodes[pk].iter().enumerate() {
                    let d = slice_proximity(&levels[pk][pi], child_slice);
                    if d < best_dist {
                        best_dist = d;
                        best_parent = parent_id;
                    }
                }
                nodes[best_parent].children.push(child_id);
                has_parent[child_id] = true;
            }
        }
        prev_level_opt = Some(k);
    }

    // Compute downstream scalar reach for every node (bottom-up by reverse level order).
    let mut max_reach = vec![0.0_f64; nodes.len()];
    for i in (0..nodes.len()).rev() {
        let mut reach = nodes[i].scalar;
        for &ch in &nodes[i].children {
            reach = reach.max(max_reach[ch]);
        }
        max_reach[i] = reach;
    }

    // Pick the primary root with maximum downstream reach when level 0 splits into >1 cap component.
    let roots: Vec<usize> = (0..nodes.len()).filter(|&i| !has_parent[i]).collect();
    let root = *roots
        .iter()
        .max_by(|&&a, &&b| max_reach[a].total_cmp(&max_reach[b]).then_with(|| b.cmp(&a)))?;
    let mut pruned_branches = 0_usize;
    for &other_root in &roots {
        if other_root == root {
            continue;
        }
        if (max_reach[other_root] - nodes[other_root].scalar) < persistence_ratio {
            pruned_branches += 1;
        } else {
            let children = std::mem::take(&mut nodes[other_root].children);
            nodes[root].children.extend(children);
        }
    }

    // Prune short noise branches whose scalar persistence < persistence_ratio, always keeping the longest child.
    for node in &mut nodes {
        if node.children.len() <= 1 {
            continue;
        }
        let parent_s = node.scalar;
        let best_child = *node
            .children
            .iter()
            .max_by(|&&a, &&b| max_reach[a].total_cmp(&max_reach[b]))
            .expect("has children");
        let before = node.children.len();
        node.children
            .retain(|&ch| ch == best_child || (max_reach[ch] - parent_s) >= persistence_ratio);
        pruned_branches += before - node.children.len();
    }

    Some((nodes, root, pruned_branches))
}

fn transport_normal(normal: DVec3, from_dir: DVec3, to_dir: DVec3) -> DVec3 {
    let n = normal.try_normalize().unwrap_or(DVec3::Z);
    let Some(a) = from_dir.try_normalize() else {
        return n;
    };
    let Some(b) = to_dir.try_normalize() else {
        return n;
    };
    let rot = DQuat::from_rotation_arc(a, b);
    let moved = rot * n;
    let ortho = moved - b * moved.dot(b);
    ortho.try_normalize().or_else(|| moved.try_normalize()).unwrap_or(n)
}

fn fallback_ortho_normal(tangent: DVec3) -> DVec3 {
    let ref_axis = if tangent.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    (ref_axis - tangent * ref_axis.dot(tangent))
        .try_normalize()
        .unwrap_or(DVec3::X)
}

fn estimate_initial_normal(
    pos: DVec3,
    tangent: DVec3,
    normal_hint: Option<DVec3>,
    anchor: Option<&Projector>,
) -> DVec3 {
    if let Some(h) = normal_hint {
        let mut n = h;
        if let Some(proj) = anchor {
            let closest = proj.closest(pos.as_vec3().to_array());
            let outward = pos - Vec3::from(closest.point).as_dvec3();
            if outward.length_squared() > 1e-10 && n.dot(outward) < 0.0 {
                n = -n;
            }
        }
        if let Some(ortho) = (n - tangent * n.dot(tangent)).try_normalize() {
            return ortho;
        }
    }
    if let Some(proj) = anchor {
        let closest = proj.closest(pos.as_vec3().to_array());
        let outward = pos - Vec3::from(closest.point).as_dvec3();
        if let Some(ortho) = (outward - tangent * outward.dot(tangent)).try_normalize() {
            return ortho;
        }
    }
    fallback_ortho_normal(tangent)
}

fn compute_tree_normals(
    out_points: &[DVec3],
    out_hints: &[Option<DVec3>],
    adj_out: &[Vec<usize>],
    parent_of: &[Option<usize>],
    root_out: usize,
    anchor: Option<&Projector>,
) -> Vec<DVec3> {
    let n_pts = out_points.len();
    let mut tangents = vec![DVec3::NEG_Y; n_pts];
    for i in 0..n_pts {
        let mut t = DVec3::ZERO;
        if let Some(p) = parent_of[i]
            && let Some(d) = (out_points[i] - out_points[p]).try_normalize()
        {
            t += d;
        }
        if !adj_out[i].is_empty() {
            let mut child_sum = DVec3::ZERO;
            for &c in &adj_out[i] {
                if let Some(d) = (out_points[c] - out_points[i]).try_normalize() {
                    child_sum += d;
                }
            }
            if let Some(cd) = child_sum.try_normalize() {
                t += cd;
            }
        }
        tangents[i] = t.try_normalize().unwrap_or(DVec3::NEG_Y);
    }

    let mut normals = vec![DVec3::Z; n_pts];
    normals[root_out] = estimate_initial_normal(out_points[root_out], tangents[root_out], out_hints[root_out], anchor);

    let mut bfs = VecDeque::new();
    bfs.push_back(root_out);
    while let Some(u) = bfs.pop_front() {
        for &v in &adj_out[u] {
            let transported = transport_normal(normals[u], tangents[u], tangents[v]);
            let chosen = out_hints[v].map_or(transported, |hint| {
                let mut h = hint;
                if h.dot(transported) < 0.0 {
                    h = -h;
                }
                let blended = (transported + h).try_normalize().unwrap_or(transported);
                (blended - tangents[v] * blended.dot(tangents[v]))
                    .try_normalize()
                    .unwrap_or(transported)
            });
            normals[v] = chosen;
            bfs.push_back(v);
        }
    }
    normals
}

struct CollectedTree {
    points: Vec<DVec3>,
    widths: Vec<f32>,
    thicknesses: Vec<f32>,
    hints: Vec<Option<DVec3>>,
    edges: Vec<[usize; 2]>,
    root_out: usize,
}

fn collect_reeb_tree_graph(nodes: &[ReebNode], root: usize) -> Option<CollectedTree> {
    let mut node_to_out: HashMap<usize, usize> = HashMap::new();
    let mut points = Vec::new();
    let mut widths = Vec::new();
    let mut thicknesses = Vec::new();
    let mut hints: Vec<Option<DVec3>> = Vec::new();
    let mut edges: Vec<[usize; 2]> = Vec::new();
    let mut stack = vec![root];

    while let Some(u) = stack.pop() {
        let out_u = *node_to_out.entry(u).or_insert_with(|| {
            let idx = points.len();
            points.push(nodes[u].pos);
            widths.push(nodes[u].width_m);
            thicknesses.push(nodes[u].thickness_m);
            hints.push(nodes[u].normal_hint);
            idx
        });
        for &c in nodes[u].children.iter().rev() {
            let targets: &[usize] = if nodes[c].pos.distance(nodes[u].pos) <= 1e-9 && !nodes[c].children.is_empty() {
                &nodes[c].children
            } else {
                std::slice::from_ref(&c)
            };
            for &tgt in targets.iter().rev() {
                let out_t = *node_to_out.entry(tgt).or_insert_with(|| {
                    let idx = points.len();
                    points.push(nodes[tgt].pos);
                    widths.push(nodes[tgt].width_m);
                    thicknesses.push(nodes[tgt].thickness_m);
                    hints.push(nodes[tgt].normal_hint);
                    idx
                });
                if out_u != out_t {
                    edges.push([out_u, out_t]);
                    stack.push(tgt);
                }
            }
        }
    }

    if edges.is_empty() || points.len() < 2 {
        return None;
    }
    let root_out = node_to_out[&root];
    Some(CollectedTree {
        points,
        widths,
        thicknesses,
        hints,
        edges,
        root_out,
    })
}

fn extract_tree_curve(
    levels: &[Vec<SliceInfo>],
    spec: &ExtractStrandsSpec,
    anchor: Option<&Projector>,
    assessment: &SheetAssessment,
) -> Option<TreeCurveData> {
    let (nodes, root, pruned_branches) = build_reeb_tree(levels, spec.persistence_ratio)?;
    let CollectedTree {
        points: out_points,
        widths: out_widths,
        thicknesses: out_thicknesses,
        hints: out_hints,
        edges: out_edges,
        root_out,
    } = collect_reeb_tree_graph(&nodes, root)?;

    let n_pts = out_points.len();
    let mut adj_out: Vec<Vec<usize>> = vec![Vec::new(); n_pts];
    let mut parent_of: Vec<Option<usize>> = vec![None; n_pts];
    for &[u, v] in &out_edges {
        adj_out[u].push(v);
        parent_of[v] = Some(u);
    }

    let normals = compute_tree_normals(&out_points, &out_hints, &adj_out, &parent_of, root_out, anchor);
    let fork_count = adj_out.iter().filter(|children| children.len() >= 2).count();
    let total_edge_len: f64 = out_edges
        .iter()
        .map(|&[u, v]| out_points[u].distance(out_points[v]))
        .sum();
    if total_edge_len < spec.min_length_m {
        return None;
    }

    if fork_count == 0 {
        let mut order = Vec::with_capacity(n_pts);
        let mut cur = root_out;
        order.push(cur);
        while let Some(&nxt) = adj_out[cur].first() {
            order.push(nxt);
            cur = nxt;
        }
        let resampled = resample_simple_chain(
            &order,
            &out_points,
            &out_widths,
            &out_thicknesses,
            &normals,
            spec.samples,
        );
        let mean_w = resampled.widths.iter().map(|&w| f64::from(w)).sum::<f64>() / usize_to_f64(resampled.widths.len());
        return Some(TreeCurveData {
            points: resampled.points,
            edges: resampled.edges,
            widths: resampled.widths,
            thicknesses: resampled.thicknesses,
            twists: resampled.twists,
            normals: resampled.normals,
            pruned_branches,
            fork_count: 0,
            length_m: total_edge_len,
            mean_width_m: mean_w,
            aspect_ratio: assessment.aspect_ratio,
        });
    }

    let mean_w = out_widths.iter().map(|&w| f64::from(w)).sum::<f64>() / usize_to_f64(out_widths.len());
    Some(TreeCurveData {
        points: out_points,
        edges: out_edges,
        widths: out_widths,
        thicknesses: out_thicknesses,
        twists: vec![0.0_f32; n_pts],
        normals,
        pruned_branches,
        fork_count,
        length_m: total_edge_len,
        mean_width_m: mean_w,
        aspect_ratio: assessment.aspect_ratio,
    })
}

struct SimpleChainResampled {
    points: Vec<DVec3>,
    edges: Vec<[usize; 2]>,
    widths: Vec<f32>,
    thicknesses: Vec<f32>,
    twists: Vec<f32>,
    normals: Vec<DVec3>,
}

fn resample_simple_chain(
    order: &[usize],
    pts_in: &[DVec3],
    widths_in: &[f32],
    thick_in: &[f32],
    normals_in: &[DVec3],
    samples: usize,
) -> SimpleChainResampled {
    let mut arc = Vec::with_capacity(order.len());
    arc.push(0.0_f64);
    for w in order.windows(2) {
        arc.push(*arc.last().expect("non-empty") + pts_in[w[0]].distance(pts_in[w[1]]));
    }
    let total = *arc.last().expect("non-empty");
    let mut points = Vec::with_capacity(samples);
    let mut widths = Vec::with_capacity(samples);
    let mut thicknesses = Vec::with_capacity(samples);
    let mut normals = Vec::with_capacity(samples);

    let mut seg = 0_usize;
    for i in 0..samples {
        let s = total * usize_to_f64(i) / usize_to_f64(samples - 1);
        while seg + 2 < arc.len() && arc[seg + 1] < s {
            seg += 1;
        }
        let a = order[seg];
        let b = order[seg + 1];
        let seg_len = (arc[seg + 1] - arc[seg]).max(1e-15);
        let t = ((s - arc[seg]) / seg_len).clamp(0.0, 1.0);
        let tf = to_f32(t);
        points.push(pts_in[a].lerp(pts_in[b], t));
        widths.push(widths_in[a].mul_add(1.0 - tf, widths_in[b] * tf));
        thicknesses.push(thick_in[a].mul_add(1.0 - tf, thick_in[b] * tf));
        normals.push(
            normals_in[a]
                .lerp(normals_in[b], t)
                .try_normalize()
                .unwrap_or(normals_in[a]),
        );
    }
    let edges: Vec<[usize; 2]> = (0..(samples - 1)).map(|i| [i, i + 1]).collect();
    SimpleChainResampled {
        points,
        edges,
        widths,
        thicknesses,
        twists: vec![0.0_f32; samples],
        normals,
    }
}

fn build_combined_curve_mesh(trees: &[TreeCurveData]) -> Result<Mesh, String> {
    let total_pts: usize = trees.iter().map(|t| t.points.len()).sum();
    let total_edges: usize = trees.iter().map(|t| t.edges.len()).sum();

    let mut positions = Vec::with_capacity(total_pts);
    let mut widths = Vec::with_capacity(total_pts);
    let mut thicknesses = Vec::with_capacity(total_pts);
    let mut twists = Vec::with_capacity(total_pts);
    let mut normals = Vec::with_capacity(total_pts * 3);
    let mut edge_values = Vec::with_capacity(total_edges * 2);
    let mut edge_ids = Vec::with_capacity(total_edges);

    let mut base = 0_usize;
    for tree in trees {
        for i in 0..tree.points.len() {
            positions.push(tree.points[i].as_vec3().to_array());
            widths.push(tree.widths[i]);
            thicknesses.push(tree.thicknesses[i]);
            twists.push(tree.twists[i]);
            let n = tree.normals[i].try_normalize().unwrap_or(DVec3::Z).as_vec3();
            normals.extend_from_slice(&n.to_array());
        }
        for &[u, v] in &tree.edges {
            let a = base + u;
            let b = base + v;
            edge_values.push(i32::try_from(a).map_err(|e| e.to_string())?);
            edge_values.push(i32::try_from(b).map_err(|e| e.to_string())?);
            edge_ids.push([a as u64, b as u64]);
        }
        base += tree.points.len();
    }

    let point_ids: Vec<u64> = (0..positions.len() as u64).collect();
    let mut attributes = BTreeMap::new();
    attributes.insert(
        "point".to_owned(),
        Attribute {
            level: Level::Edge,
            carry: Carry::Derive,
            width: 2,
            values: Values::I32(edge_values.into()),
            edges: Some(edge_ids.into()),
        },
    );
    attributes.insert(
        "curve_width".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 1,
            values: Values::F32(widths.into()),
            edges: None,
        },
    );
    attributes.insert(
        "curve_thickness".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 1,
            values: Values::F32(thicknesses.into()),
            edges: None,
        },
    );
    attributes.insert(
        "curve_twist".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 1,
            values: Values::F32(twists.into()),
            edges: None,
        },
    );
    attributes.insert(
        "curve_normal".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 3,
            values: Values::F32(normals.into()),
            edges: None,
        },
    );

    let mesh = Mesh {
        positions: positions.into(),
        indices: Vec::new().into(),
        polygon_sizes: Some(Vec::new().into()),
        point_ids: Some(point_ids.into()),
        face_ids: Some(Vec::new().into()),
        attributes,
        ..Mesh::default()
    };
    mesh.validate()?;
    Ok(mesh)
}

fn build_fallback_shell(fallback_components: &[&WeldedComponent]) -> Result<Mesh, String> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();
    let mut comp_ranges: Vec<(usize, usize, usize)> = Vec::new();

    for comp in fallback_components {
        let v_base = u32::try_from(positions.len()).map_err(|e| e.to_string())?;
        let f_start = indices.len();
        for &p in &comp.local_pos {
            positions.push([to_f32(p[0]), to_f32(p[1]), to_f32(p[2])]);
        }
        for &[a, b, c] in &comp.local_tris {
            indices.push([a + v_base, b + v_base, c + v_base]);
        }
        comp_ranges.push((comp.id, f_start, indices.len()));
    }

    let n_faces = indices.len();
    let n_pts = positions.len();
    let normals = if n_faces > 0 {
        Some(vertex_normals(&positions, &indices))
    } else {
        None
    };

    let mut attributes = BTreeMap::new();
    if n_faces > 0 {
        for (cid, start, end) in comp_ranges {
            let mut mask = vec![0_i32; n_faces];
            for flag in &mut mask[start..end] {
                *flag = 1;
            }
            attributes.insert(
                format!("region/component_{cid}"),
                Attribute {
                    level: Level::Face,
                    carry: Carry::Majority,
                    width: 1,
                    values: Values::I32(mask.into()),
                    edges: None,
                },
            );
        }
    }

    let mesh = Mesh {
        positions: positions.into(),
        indices: indices.into(),
        polygon_sizes: Some(vec![3_u32; n_faces].into()),
        point_ids: Some((0..n_pts as u64).collect::<Vec<_>>().into()),
        face_ids: Some((0..n_faces as u64).collect::<Vec<_>>().into()),
        normals,
        attributes,
        ..Mesh::default()
    };
    mesh.validate()?;
    Ok(mesh)
}

/// Extract directed strand centerlines and open-sheet fallback shells from a triangle mesh.
#[allow(clippy::too_many_lines)]
pub fn extract_strands(
    mesh: &Mesh,
    anchor_surface: Option<&Mesh>,
    spec: &ExtractStrandsSpec,
) -> Result<StrandExtractOutput, String> {
    validate_spec(spec)?;
    validate_mesh(mesh, "input mesh")?;
    let anchor_proj = match anchor_surface {
        Some(surf) => {
            validate_mesh(surf, "anchor surface")?;
            Some(Projector::new(surf, None)?)
        }
        None => None,
    };

    let components = decompose_components(mesh);
    if components.is_empty() {
        return Err("input mesh contains no non-degenerate triangle components".into());
    }

    let mut trees: Vec<TreeCurveData> = Vec::new();
    let mut fallback_refs: Vec<&WeldedComponent> = Vec::new();
    let mut component_modes: Vec<ComponentReport> = Vec::with_capacity(components.len());
    let mut warnings: Vec<String> = Vec::new();

    let mut tier1_uv_count = 0_usize;
    let mut tier2_heat_count = 0_usize;
    let mut tier2_fiedler_count = 0_usize;
    let mut fallback_shell_count = 0_usize;
    let mut skipped_count = 0_usize;
    let mut pruned_branches = 0_usize;
    let mut fork_count = 0_usize;

    for comp in &components {
        if comp.local_tris.len() < spec.min_component_triangles || comp.local_pos.len() < 3 {
            skipped_count += 1;
            let reason = format!(
                "too few triangles ({} < {})",
                comp.local_tris.len(),
                spec.min_component_triangles
            );
            warnings.push(format!("component {}: skipped ({reason})", comp.id));
            component_modes.push(ComponentReport {
                component: comp.id,
                mode: "skipped".into(),
                triangles: comp.local_tris.len(),
                aspect_ratio: 0.0,
                length_m: 0.0,
                mean_width_m: 0.0,
                reason,
            });
            continue;
        }

        let (field, mode_tag) = if let Some(mut uv_field) = try_tier1_uv_field(comp, mesh, spec, anchor_proj.as_ref()) {
            orient_field(comp, &mut uv_field, anchor_proj.as_ref());
            (uv_field, "tier1_uv")
        } else {
            match compute_tier2_field(comp, anchor_proj.as_ref()) {
                Ok(res) => res,
                Err(err) => {
                    fallback_shell_count += 1;
                    fallback_refs.push(comp);
                    let reason = format!("scalar field solver failed ({err}); emitted as fallback_shell");
                    warnings.push(format!("component {}: {reason}", comp.id));
                    component_modes.push(ComponentReport {
                        component: comp.id,
                        mode: "fallback_shell".into(),
                        triangles: comp.local_tris.len(),
                        aspect_ratio: 0.0,
                        length_m: 0.0,
                        mean_width_m: 0.0,
                        reason,
                    });
                    continue;
                }
            }
        };

        let slice_count = spec.samples.max(8);
        let levels = match slice_component_levels(comp, &field, slice_count, spec.fallback_thickness_m) {
            Ok(lv) => lv,
            Err(err) => {
                fallback_shell_count += 1;
                fallback_refs.push(comp);
                let reason = format!("level slicing failed ({err}); emitted as fallback_shell");
                warnings.push(format!("component {}: {reason}", comp.id));
                component_modes.push(ComponentReport {
                    component: comp.id,
                    mode: "fallback_shell".into(),
                    triangles: comp.local_tris.len(),
                    aspect_ratio: 0.0,
                    length_m: 0.0,
                    mean_width_m: 0.0,
                    reason,
                });
                continue;
            }
        };

        let assessment = assess_open_sheet(&levels, spec);
        if assessment.is_wide_open_sheet {
            fallback_shell_count += 1;
            fallback_refs.push(comp);
            warnings.push(format!("component {}: {}", comp.id, assessment.reason));
            component_modes.push(ComponentReport {
                component: comp.id,
                mode: "fallback_shell".into(),
                triangles: comp.local_tris.len(),
                aspect_ratio: assessment.aspect_ratio,
                length_m: assessment.length_m,
                mean_width_m: assessment.mean_width_m,
                reason: assessment.reason,
            });
            continue;
        }

        if let Some(tree) = extract_tree_curve(&levels, spec, anchor_proj.as_ref(), &assessment) {
            match mode_tag {
                "tier1_uv" => tier1_uv_count += 1,
                "tier2_geodesic_heat" => tier2_heat_count += 1,
                _ => tier2_fiedler_count += 1,
            }
            pruned_branches += tree.pruned_branches;
            fork_count += tree.fork_count;
            component_modes.push(ComponentReport {
                component: comp.id,
                mode: mode_tag.into(),
                triangles: comp.local_tris.len(),
                aspect_ratio: tree.aspect_ratio,
                length_m: tree.length_m,
                mean_width_m: tree.mean_width_m,
                reason: format!("extracted via {mode_tag}"),
            });
            trees.push(tree);
        } else {
            skipped_count += 1;
            let reason = format!(
                "degenerate or shorter than min_length_m ({:.4} < {:.4})",
                assessment.length_m, spec.min_length_m
            );
            warnings.push(format!("component {}: skipped ({reason})", comp.id));
            component_modes.push(ComponentReport {
                component: comp.id,
                mode: "skipped".into(),
                triangles: comp.local_tris.len(),
                aspect_ratio: assessment.aspect_ratio,
                length_m: assessment.length_m,
                mean_width_m: assessment.mean_width_m,
                reason,
            });
        }
    }

    let curves_mesh = build_combined_curve_mesh(&trees)?;
    let fallback_mesh = build_fallback_shell(&fallback_refs)?;
    let total_edges: usize = trees.iter().map(|t| t.edges.len()).sum();

    let report = StrandExtractReport {
        total_components: components.len(),
        tier1_uv_count,
        tier2_geodesic_count: tier2_heat_count + tier2_fiedler_count,
        tier2_heat_count,
        tier2_fiedler_count,
        fallback_shell_count,
        skipped_count,
        curves: trees.len(),
        points: curves_mesh.positions.len(),
        edges: total_edges,
        pruned_branches,
        fork_count,
        component_modes,
        warnings,
    };

    Ok(StrandExtractOutput {
        curves: curves_mesh,
        fallback_shell: fallback_mesh,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn ribbon_mesh(width: f64, length: f64, nu: usize, nv: usize, with_uv: bool, x_off: f64) -> Mesh {
        let mut positions = Vec::new();
        let mut uvs = Vec::new();
        for j in 0..=nv {
            let v = usize_to_f64(j) / usize_to_f64(nv);
            let y = length * (1.0 - v);
            for i in 0..=nu {
                let u = usize_to_f64(i) / usize_to_f64(nu);
                let x = (u - 0.5).mul_add(width, x_off);
                positions.push([to_f32(x), to_f32(y), 0.0]);
                uvs.push([to_f32(u), to_f32(v)]);
            }
        }
        let mut indices = Vec::new();
        for j in 0..nv {
            for i in 0..nu {
                #[allow(clippy::cast_possible_truncation)]
                let a = (j * (nu + 1) + i) as u32;
                let b = a + 1;
                #[allow(clippy::cast_possible_truncation)]
                let c = ((j + 1) * (nu + 1) + i + 1) as u32;
                let d = c - 1;
                indices.push([a, b, c]);
                indices.push([a, c, d]);
            }
        }
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            uvs: with_uv.then(|| uvs.into()),
            ..Mesh::default()
        }
    }

    fn tube_mesh(rx: f64, rz: f64, length: f64, sectors: usize, rings: usize, non_manifold_fin: bool) -> Mesh {
        let mut positions = Vec::new();
        for r in 0..=rings {
            let v = usize_to_f64(r) / usize_to_f64(rings);
            let y = length * (1.0 - v);
            for s in 0..sectors {
                let phi = 2.0 * PI * usize_to_f64(s) / usize_to_f64(sectors);
                positions.push([to_f32(rx * phi.cos()), to_f32(y), to_f32(rz * phi.sin())]);
            }
        }
        let mut indices = Vec::new();
        for r in 0..rings {
            let row0 = r * sectors;
            let row1 = (r + 1) * sectors;
            for s in 0..sectors {
                let next = (s + 1) % sectors;
                #[allow(clippy::cast_possible_truncation)]
                let (a, b, c, d) = (
                    (row0 + s) as u32,
                    (row0 + next) as u32,
                    (row1 + next) as u32,
                    (row1 + s) as u32,
                );
                indices.push([a, b, c]);
                indices.push([a, c, d]);
            }
        }
        if non_manifold_fin {
            let tip = u32::try_from(positions.len()).expect("idx");
            positions.push([to_f32(rx * 1.5), to_f32(length * 0.5), 0.0]);
            #[allow(clippy::cast_possible_truncation)]
            let a = ((rings / 2) * sectors) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let b = ((rings / 2 + 1) * sectors) as u32;
            indices.push([a, b, tip]);
        }
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    #[test]
    fn tier1_uv_ribbon_extracts_accurate_width_and_orientation() {
        let mesh = ribbon_mesh(0.03, 0.25, 2, 10, true, 0.0);
        let spec = ExtractStrandsSpec {
            samples: 10,
            ..ExtractStrandsSpec::default()
        };
        let out = extract_strands(&mesh, None, &spec).expect("tier1 extract");
        assert_eq!(out.report.tier1_uv_count, 1);
        assert_eq!(out.report.fallback_shell_count, 0);
        assert_eq!(out.report.curves, 1);
        assert_eq!(out.curves.positions.len(), 10);
        assert!(out.curves.positions[0][1] > out.curves.positions[9][1]);
        let widths = out.curves.attributes["curve_width"].as_floats().expect("widths");
        let mid_w = f64::from(widths[5]);
        assert!((mid_w - 0.03).abs() < 0.004, "expected ~0.03, got {mid_w}");
    }

    #[test]
    fn tier2_manifold_and_non_manifold_tubes_extract_cleanly() {
        let anchor = ribbon_mesh(0.2, 0.2, 2, 2, false, 0.0);
        let manifold_tube = tube_mesh(0.02, 0.01, 0.24, 12, 10, false);
        let out_manifold =
            extract_strands(&manifold_tube, Some(&anchor), &ExtractStrandsSpec::default()).expect("tier2 manifold");
        assert_eq!(out_manifold.report.tier2_heat_count, 1);
        assert_eq!(out_manifold.report.curves, 1);

        let nm_tube = tube_mesh(0.02, 0.01, 0.24, 12, 10, true);
        let out_nonmanifold =
            extract_strands(&nm_tube, Some(&anchor), &ExtractStrandsSpec::default()).expect("tier2 non-manifold");
        assert_eq!(out_nonmanifold.report.tier2_fiedler_count, 1);
        assert_eq!(out_nonmanifold.report.curves, 1);
    }

    #[test]
    fn wide_open_sheet_triggers_fallback_shell() {
        let wide_sheet = ribbon_mesh(0.30, 0.20, 6, 8, true, 0.0);
        let out = extract_strands(&wide_sheet, None, &ExtractStrandsSpec::default()).expect("fallback");
        assert_eq!(out.report.fallback_shell_count, 1);
        assert_eq!(out.report.curves, 0);
        assert!(!out.fallback_shell.indices.is_empty());
        assert_ne!(out.report.warnings.len(), 0);
    }
}
