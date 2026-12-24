//! Volume-preserving local implicit fairing and uniform 1-ring relaxation on welded meshes.

mod cotangent;
#[cfg(test)]
mod tests;
mod uniform;

use glam::{DVec3, Vec3};
use serde::Serialize;

const ACTIVE_WEIGHT_EPS: f64 = 1e-6;
const MIN_CLOSED_VOLUME: f64 = 1e-12;

/// Smoothing operator used by [`fair_mesh`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FairMode {
    /// Local implicit cotangent fairing parameterized by `radius_m`.
    #[default]
    Cotangent,
    /// Explicit simultaneous Jacobi uniform 1-ring relaxation parameterized by `relax`.
    Uniform,
}

/// Parameters controlling [`fair_mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FairParams {
    /// Smoothing operator (`Cotangent` implicit or `Uniform` explicit 1-ring relaxation).
    pub mode: FairMode,
    /// Smoothing length scale in meters for `Cotangent` mode (`>= 0.0`). Zero is a no-op.
    pub radius_m: f64,
    /// Per-iteration relaxation factor in `[0.0, 1.0]` for `Uniform` mode. Zero is a no-op.
    pub relax: f64,
    /// Volume preservation factor in `[0.0, 1.0]` (`0.0` = smoothing only, `1.0` = full unshrink).
    pub preserve_volume: f64,
    /// Number of outer fairing iterations (`0` is a no-op).
    pub iterations: usize,
    /// When `true`, open mesh boundary vertices are pinned regardless of weight.
    pub fix_boundary: bool,
}

/// Diagnostics reported by [`fair_mesh`].
///
/// In [`FairMode::Uniform`], `solver_iters` records the explicit relaxation iteration count and
/// `solver_residual` is `0.0` (no linear solve is performed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct FairStats {
    pub moved: usize,
    pub active: usize,
    pub max_m: f64,
    pub rms_m: f64,
    pub volume_delta_m3: f64,
    pub volume_delta_rel: Option<f64>,
    pub solver_iters: usize,
    pub solver_residual: f64,
}

/// Per-vertex XYZ displacements and solver/volume diagnostics from [`fair_mesh`].
#[derive(Clone, Debug, PartialEq)]
pub struct FairResult {
    pub deltas: Vec<[f32; 3]>,
    pub stats: FairStats,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct WeightedTri {
    pub verts: [usize; 3],
    pub scale: f64,
}

fn validate_inputs(
    positions: &[[f32; 3]],
    faces: &[[u32; 3]],
    polygon_sizes: Option<&[u32]>,
    twins: &[u32],
    weights: &[f32],
    params: FairParams,
) -> Result<(), String> {
    if twins.len() != positions.len() {
        return Err(format!(
            "twins has {} entries; positions has {} vertices",
            twins.len(),
            positions.len()
        ));
    }
    if weights.len() != positions.len() {
        return Err(format!(
            "weights has {} entries; positions has {} vertices",
            weights.len(),
            positions.len()
        ));
    }
    if let Some(&bad) = twins.iter().find(|&&t| (t as usize) >= positions.len()) {
        return Err(format!(
            "twins references vertex {bad}; valid vertices are 0..{}",
            positions.len()
        ));
    }
    if let Some(&bad) = faces.iter().flatten().find(|&&v| (v as usize) >= positions.len()) {
        return Err(format!(
            "faces reference vertex {bad}; valid vertices are 0..{}",
            positions.len()
        ));
    }
    if let Some(sizes) = polygon_sizes {
        let mut covered = 0_usize;
        for (poly, &size) in sizes.iter().enumerate() {
            if size < 3 {
                return Err(format!(
                    "polygon_sizes[{poly}] is {size}; a polygon has at least 3 corners"
                ));
            }
            covered = covered
                .checked_add(size as usize - 2)
                .ok_or_else(|| "polygon_sizes overflows triangle count".to_owned())?;
        }
        if covered != faces.len() {
            return Err(format!(
                "polygon_sizes covers {covered} triangles; faces has {}",
                faces.len()
            ));
        }
        let mut start = 0_usize;
        for (polygon, &size) in sizes.iter().enumerate() {
            let fan = &faces[start..start + size as usize - 2];
            if let Some((offset, pair)) = fan
                .windows(2)
                .enumerate()
                .find(|(_, pair)| pair[1][0] != fan[0][0] || pair[1][1] != pair[0][2])
            {
                let triangle = start + offset + 1;
                return Err(format!(
                    "polygon {polygon} fans from corner {}: triangle {triangle} must start [{}, {}]; got {:?}",
                    fan[0][0], fan[0][0], pair[0][2], pair[1]
                ));
            }
            start += fan.len();
        }
    }
    if positions.iter().flatten().any(|coord| !coord.is_finite()) {
        return Err("positions must be finite".into());
    }
    if !params.radius_m.is_finite() || params.radius_m < 0.0 {
        return Err("radius_m must be finite and non-negative".into());
    }
    if !params.relax.is_finite() || !(0.0..=1.0).contains(&params.relax) {
        return Err("relax must be finite and in [0, 1]".into());
    }
    if !params.preserve_volume.is_finite() || !(0.0..=1.0).contains(&params.preserve_volume) {
        return Err("preserve_volume must be finite and in [0, 1]".into());
    }
    if weights.iter().any(|w| !w.is_finite() || !(0.0..=1.0).contains(w)) {
        return Err("weights must be finite and in [0, 1]".into());
    }
    Ok(())
}

fn push_welded_polygon(raw: impl IntoIterator<Item = u32>, twins: &[u32], out: &mut Vec<Vec<usize>>) {
    let mut corners: Vec<usize> = Vec::new();
    for v in raw {
        let canon = twins[v as usize] as usize;
        if corners.last().copied() != Some(canon) {
            corners.push(canon);
        }
    }
    if corners.len() > 1 && corners.first() == corners.last() {
        corners.pop();
    }
    if corners.len() >= 3 {
        out.push(corners);
    }
}

pub(super) fn extract_polygons(faces: &[[u32; 3]], polygon_sizes: Option<&[u32]>, twins: &[u32]) -> Vec<Vec<usize>> {
    let Some(sizes) = polygon_sizes else {
        let mut polys = Vec::with_capacity(faces.len());
        for &face in faces {
            push_welded_polygon(face, twins, &mut polys);
        }
        return polys;
    };
    let mut polys = Vec::with_capacity(sizes.len());
    let mut start = 0_usize;
    for &size in sizes {
        let tri_count = (size as usize).saturating_sub(2);
        let fan = &faces[start..start + tri_count];
        start += tri_count;
        let corners = fan
            .first()
            .into_iter()
            .flat_map(|first| first.iter().copied())
            .chain(fan.iter().skip(1).map(|tri| tri[2]));
        push_welded_polygon(corners, twins, &mut polys);
    }
    polys
}

/// Emits a permutation- and reflection-invariant weighted triangulation of one polygon.
///
/// Triangles emit once with weight `1.0`, quads average both diagonal splits (`0.5` each),
/// and `k >= 5` polygons average all `k` cyclic corner fans (`1.0 / k` each).
pub(super) fn push_polygon_weighted_tris(poly: &[usize], out: &mut Vec<WeightedTri>) {
    let n_corners = poly.len();
    if n_corners == 3 {
        let [a, b, c] = [poly[0], poly[1], poly[2]];
        if a != b && b != c && c != a {
            out.push(WeightedTri {
                verts: [a, b, c],
                scale: 1.0,
            });
        }
    } else if n_corners == 4 {
        let [a, b, c, d] = [poly[0], poly[1], poly[2], poly[3]];
        for verts in [[a, b, c], [a, c, d], [b, c, d], [b, d, a]] {
            if verts[0] != verts[1] && verts[1] != verts[2] && verts[2] != verts[0] {
                out.push(WeightedTri { verts, scale: 0.5 });
            }
        }
    } else if n_corners >= 5 {
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (n_corners as f64);
        for start in 0..n_corners {
            let a = poly[start];
            for step in 1..(n_corners - 1) {
                let b = poly[(start + step) % n_corners];
                let c = poly[(start + step + 1) % n_corners];
                if a != b && b != c && c != a {
                    out.push(WeightedTri {
                        verts: [a, b, c],
                        scale,
                    });
                }
            }
        }
    }
}

fn canonical_weights(twins: &[u32], weights: &[f32]) -> Vec<f64> {
    let mut canon_weight = vec![f64::INFINITY; twins.len()];
    for (&twin, &w) in twins.iter().zip(weights) {
        let canon = twin as usize;
        let wf = f64::from(w);
        if wf < canon_weight[canon] {
            canon_weight[canon] = wf;
        }
    }
    for w in &mut canon_weight {
        if !w.is_finite() {
            *w = 0.0;
        }
    }
    canon_weight
}

fn patch_signed_volume(positions: &[DVec3], local_tris: &[WeightedTri], origin: DVec3) -> f64 {
    let mut vol = 0.0_f64;
    for &WeightedTri {
        verts: [la, lb, lc],
        scale,
    } in local_tris
    {
        let pa = positions[la] - origin;
        let pb = positions[lb] - origin;
        let pc = positions[lc] - origin;
        vol += scale * pa.dot(pb.cross(pc)) / 6.0;
    }
    vol
}

fn whole_mesh_closed_volume(positions: &[[f32; 3]], polys: &[Vec<usize>]) -> Option<f64> {
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut seen = vec![false; positions.len()];
    let mut centroid = DVec3::ZERO;
    let mut vertex_count = 0_u32;
    let mut valid_tri_equiv = 0_usize;
    for poly in polys {
        let k = poly.len();
        if k < 3 {
            continue;
        }
        valid_tri_equiv += k - 2;
        for i in 0..k {
            let a = poly[i];
            let b = poly[(i + 1) % k];
            if !seen[a] {
                seen[a] = true;
                centroid += Vec3::from(positions[a]).as_dvec3();
                vertex_count = vertex_count.saturating_add(1);
            }
            if a != b {
                edges.push((a.min(b), a.max(b)));
            }
        }
    }
    if valid_tri_equiv < 4 || vertex_count == 0 {
        return None;
    }
    edges.sort_unstable();
    let mut idx = 0;
    while idx < edges.len() {
        let edge = edges[idx];
        let mut end = idx + 1;
        while end < edges.len() && edges[end] == edge {
            end += 1;
        }
        if end - idx != 2 {
            return None;
        }
        idx = end;
    }
    centroid /= f64::from(vertex_count);
    let mut vol = 0.0_f64;
    let mut poly_tris = Vec::new();
    for poly in polys {
        poly_tris.clear();
        push_polygon_weighted_tris(poly, &mut poly_tris);
        for &WeightedTri {
            verts: [a, b, c],
            scale,
        } in &poly_tris
        {
            let pa = Vec3::from(positions[a]).as_dvec3() - centroid;
            let pb = Vec3::from(positions[b]).as_dvec3() - centroid;
            let pc = Vec3::from(positions[c]).as_dvec3() - centroid;
            vol += scale * pa.dot(pb.cross(pc)) / 6.0;
        }
    }
    (vol.is_finite() && vol.abs() > MIN_CLOSED_VOLUME).then_some(vol)
}

fn volume_deltas(
    positions: &[[f32; 3]],
    polys: &[Vec<usize>],
    orig_pos: &[DVec3],
    cur_pos: &[DVec3],
    local_tris: &[WeightedTri],
) -> (f64, Option<f64>) {
    if local_tris.is_empty() {
        return (0.0, None);
    }
    let mut seen = vec![false; orig_pos.len()];
    let mut centroid = DVec3::ZERO;
    let mut count = 0_u32;
    for tri in local_tris {
        for v in tri.verts {
            if !seen[v] {
                seen[v] = true;
                centroid += orig_pos[v];
                count = count.saturating_add(1);
            }
        }
    }
    if count == 0 {
        return (0.0, None);
    }
    centroid /= f64::from(count);
    let vol_before = patch_signed_volume(orig_pos, local_tris, centroid);
    let vol_after = patch_signed_volume(cur_pos, local_tris, centroid);
    let delta_m3 = vol_after - vol_before;
    let delta_rel = whole_mesh_closed_volume(positions, polys).map(|vol0| delta_m3 / vol0);
    (delta_m3, delta_rel)
}

fn finalize_result(
    twins: &[u32],
    orig_pos: &[DVec3],
    cur_pos: &[DVec3],
    active_delta: impl Fn(usize) -> Option<usize>,
    volume: (f64, Option<f64>),
    solver: (usize, f64),
) -> FairResult {
    let mut deltas = vec![[0.0_f32; 3]; twins.len()];
    let mut active = 0_usize;
    let mut moved = 0_usize;
    let mut moved_u32 = 0_u32;
    let mut max_m = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for (i, &twin) in twins.iter().enumerate() {
        if let Some(slot) = active_delta(twin as usize) {
            active += 1;
            let delta = cur_pos[slot] - orig_pos[slot];
            let delta_f32 = delta.as_vec3().to_array();
            if delta_f32.iter().any(|&v| v.abs() > 0.0) {
                deltas[i] = delta_f32;
                moved += 1;
                moved_u32 = moved_u32.saturating_add(1);
                let dist_sq = delta.length_squared();
                sum_sq += dist_sq;
                max_m = max_m.max(dist_sq.sqrt());
            }
        }
    }
    let rms_m = if moved_u32 > 0 {
        (sum_sq / f64::from(moved_u32)).sqrt()
    } else {
        0.0
    };
    FairResult {
        deltas,
        stats: FairStats {
            moved,
            active,
            max_m,
            rms_m,
            volume_delta_m3: volume.0,
            volume_delta_rel: volume.1,
            solver_iters: solver.0,
            solver_residual: solver.1,
        },
    }
}

/// Computes volume-preserving local implicit fairing or uniform 1-ring relaxation deltas.
///
/// `twins` maps each vertex index to its canonical welded representative index (e.g., from position remap).
/// When `polygon_sizes` is `Some`, each polygon of `k` corners is reconstructed from its `k - 2` fan
/// triangles in `faces` so both cotangent fairing (via symmetric diagonal/cyclic-fan averaging) and
/// uniform 1-ring relaxation (via true polygon boundary edges) are independent of fan diagonal choice.
pub fn fair_mesh(
    positions: &[[f32; 3]],
    faces: &[[u32; 3]],
    twins: &[u32],
    weights: &[f32],
    params: FairParams,
    polygon_sizes: Option<&[u32]>,
) -> Result<FairResult, String> {
    validate_inputs(positions, faces, polygon_sizes, twins, weights, params)?;
    let noop = match params.mode {
        FairMode::Cotangent => params.radius_m == 0.0,
        FairMode::Uniform => params.relax == 0.0,
    };
    if noop || params.iterations == 0 || positions.is_empty() || faces.is_empty() {
        return Ok(FairResult {
            deltas: vec![[0.0; 3]; positions.len()],
            stats: FairStats::default(),
        });
    }

    let canon_weight = canonical_weights(twins, weights);
    let polys = extract_polygons(faces, polygon_sizes, twins);
    if params.mode == FairMode::Uniform {
        return Ok(uniform::fair_uniform(positions, &polys, twins, &canon_weight, params));
    }
    Ok(cotangent::fair_cotangent(
        positions,
        &polys,
        twins,
        &canon_weight,
        params,
    ))
}
