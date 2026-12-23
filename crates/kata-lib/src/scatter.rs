//! Deterministic weighted Poisson-disk / blue-noise point scattering on triangle surfaces.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

use glam::{DVec3, Vec3};
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

use crate::mesh::{position_remap, vertex_normals};

const MIN_TRI_AREA: f64 = 1e-18;
const ELIMINATION_OVERSAMPLE: usize = 5;
const MIN_ELIMINATION_CANDIDATES: usize = 256;
const MAX_ELIMINATION_CANDIDATES: usize = 250_000;
const YUKSEL_ALPHA: i32 = 8;
const DART_ATTEMPTS_PER_POINT: usize = 48;
const MIN_DART_ATTEMPTS: usize = 4_096;
const MAX_DART_ATTEMPTS: usize = 2_000_000;

/// Parameters for [`scatter_points`].
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ScatterSpec {
    #[serde(default)]
    pub count: Option<usize>,
    #[serde(default)]
    pub min_spacing_m: Option<f64>,
    #[serde(default)]
    pub density_attr: Option<String>,
    #[serde(default)]
    pub region_attr: Option<String>,
    #[serde(default)]
    pub seed: u64,
}

/// Summary report returned by [`scatter_points`].
#[derive(Clone, Debug, Serialize)]
pub struct ScatterReport {
    pub points: usize,
    pub surface_area_m2: f64,
    pub effective_area_m2: f64,
    pub min_spacing_achieved_m: f64,
    pub has_root_uv: bool,
    pub regions: usize,
}

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
}

#[allow(clippy::cast_possible_truncation)]
const fn to_f32(v: f64) -> f32 {
    v as f32
}

fn tri_to_polygon_map(mesh: &Mesh) -> Result<Vec<usize>, String> {
    let n_tris = mesh.indices.len();
    let Some(sizes) = mesh.polygon_sizes.as_deref() else {
        return Ok((0..n_tris).collect());
    };
    let mut map = Vec::with_capacity(n_tris);
    for (poly_idx, &sz) in sizes.iter().enumerate() {
        if sz < 3 {
            return Err(format!("polygon {poly_idx} has size {sz} < 3"));
        }
        for _ in 0..(sz as usize - 2) {
            map.push(poly_idx);
        }
    }
    if map.len() != n_tris {
        return Ok((0..n_tris).collect());
    }
    Ok(map)
}

/// The face or point column by its name. Any other column with the name is returned for its level error.
fn surface_column<'a>(mesh: &'a Mesh, name: &str) -> Option<&'a Attribute> {
    [Level::Face, Level::Point]
        .into_iter()
        .find_map(|level| mesh.column(level, name))
        .or_else(|| mesh.attributes.get(name))
}

enum DensitySource {
    Uniform,
    Point(Vec<f64>),
    Triangle(Vec<f64>),
}

impl DensitySource {
    fn from_mesh(mesh: &Mesh, name: Option<&str>, tri_poly: &[usize]) -> Result<Self, String> {
        let Some(attr_name) = name else {
            return Ok(Self::Uniform);
        };
        let Some(attr) = surface_column(mesh, attr_name) else {
            return Err(format!("density_attr {attr_name:?} not found on surface"));
        };
        if attr.width != 1 {
            return Err(format!(
                "density_attr {attr_name:?} must have width 1, got {}",
                attr.width
            ));
        }
        let raw: Vec<f64> = match &attr.values {
            Values::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Values::I32(v) => v.iter().map(|&x| f64::from(x)).collect(),
        };
        if raw.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(format!("density_attr {attr_name:?} must be finite and nonnegative"));
        }
        match attr.level {
            Level::Point => {
                if raw.len() != mesh.positions.len() {
                    return Err(format!(
                        "point density_attr {attr_name:?} has {} rows; expected {}",
                        raw.len(),
                        mesh.positions.len()
                    ));
                }
                Ok(Self::Point(raw))
            }
            Level::Face => {
                let n_tris = mesh.indices.len();
                if raw.len() == n_tris {
                    Ok(Self::Triangle(raw))
                } else {
                    let mut per_tri = Vec::with_capacity(n_tris);
                    for &poly in tri_poly {
                        let Some(&val) = raw.get(poly) else {
                            return Err(format!(
                                "face density_attr {attr_name:?} has {} rows; polygon {poly} out of range",
                                raw.len()
                            ));
                        };
                        per_tri.push(val);
                    }
                    Ok(Self::Triangle(per_tri))
                }
            }
            other => Err(format!(
                "density_attr {attr_name:?} must be point- or face-level, got {other:?}"
            )),
        }
    }

    fn tri_mean(&self, tri_idx: usize, tri: [u32; 3]) -> f64 {
        match self {
            Self::Uniform => 1.0,
            Self::Point(vals) => (vals[tri[0] as usize] + vals[tri[1] as usize] + vals[tri[2] as usize]) / 3.0,
            Self::Triangle(vals) => vals[tri_idx],
        }
    }

    fn tri_max(&self, tri_idx: usize, tri: [u32; 3]) -> f64 {
        match self {
            Self::Uniform => 1.0,
            Self::Point(vals) => vals[tri[0] as usize]
                .max(vals[tri[1] as usize])
                .max(vals[tri[2] as usize]),
            Self::Triangle(vals) => vals[tri_idx],
        }
    }

    fn sample(&self, tri_idx: usize, tri: [u32; 3], bary: [f64; 3]) -> f64 {
        match self {
            Self::Uniform => 1.0,
            Self::Point(vals) => bary[0].mul_add(
                vals[tri[0] as usize],
                bary[1].mul_add(vals[tri[1] as usize], bary[2] * vals[tri[2] as usize]),
            ),
            Self::Triangle(vals) => vals[tri_idx],
        }
    }
}

enum RegionSource {
    ConstantZero,
    Point(Vec<i32>),
    Triangle(Vec<i32>),
}

impl RegionSource {
    fn from_mesh(mesh: &Mesh, name: Option<&str>, tri_poly: &[usize]) -> Result<Self, String> {
        let Some(attr_name) = name else {
            return Ok(Self::ConstantZero);
        };
        let lookup = surface_column(mesh, attr_name).or_else(|| surface_column(mesh, &format!("region/{attr_name}")));
        let Some(attr) = lookup else {
            return Err(format!("region_attr {attr_name:?} not found on surface"));
        };
        if attr.width != 1 {
            return Err(format!(
                "region_attr {attr_name:?} must have width 1, got {}",
                attr.width
            ));
        }
        let raw: Vec<i32> = match &attr.values {
            Values::I32(v) => v.to_vec(),
            Values::F32(v) =>
            {
                #[allow(clippy::cast_possible_truncation)]
                v.iter().map(|&x| x.round() as i32).collect()
            }
        };
        match attr.level {
            Level::Point => {
                if raw.len() != mesh.positions.len() {
                    return Err(format!(
                        "point region_attr {attr_name:?} has {} rows; expected {}",
                        raw.len(),
                        mesh.positions.len()
                    ));
                }
                Ok(Self::Point(raw))
            }
            Level::Face => {
                let n_tris = mesh.indices.len();
                if raw.len() == n_tris {
                    Ok(Self::Triangle(raw))
                } else {
                    let mut per_tri = Vec::with_capacity(n_tris);
                    for &poly in tri_poly {
                        let Some(&val) = raw.get(poly) else {
                            return Err(format!(
                                "face region_attr {attr_name:?} has {} rows; polygon {poly} out of range",
                                raw.len()
                            ));
                        };
                        per_tri.push(val);
                    }
                    Ok(Self::Triangle(per_tri))
                }
            }
            other => Err(format!(
                "region_attr {attr_name:?} must be point- or face-level, got {other:?}"
            )),
        }
    }

    fn sample(&self, tri_idx: usize, tri: [u32; 3], bary: [f64; 3]) -> i32 {
        match self {
            Self::ConstantZero => 0,
            Self::Point(vals) => {
                let best = if bary[0] >= bary[1] && bary[0] >= bary[2] {
                    0
                } else if bary[1] >= bary[2] {
                    1
                } else {
                    2
                };
                vals[tri[best] as usize]
            }
            Self::Triangle(vals) => vals[tri_idx],
        }
    }
}

#[derive(Clone)]
struct SurfaceSample {
    pos: DVec3,
    normal: DVec3,
    uv: Option<[f32; 2]>,
    face_id: i32,
    bary: [f32; 3],
    region: i32,
    density: f64,
}

fn welded_smooth_normals(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> Vec<DVec3> {
    let raw = vertex_normals(positions, indices);
    let remap = position_remap(positions);
    let mut accum = vec![DVec3::ZERO; positions.len()];
    for (i, &n) in raw.iter().enumerate() {
        accum[remap[i] as usize] += Vec3::from(n).as_dvec3();
    }
    remap
        .iter()
        .map(|&r| accum[r as usize].try_normalize().unwrap_or(DVec3::Y))
        .collect()
}

struct Sampler<'a> {
    mesh: &'a Mesh,
    smooth_normals: Vec<DVec3>,
    density: DensitySource,
    region: RegionSource,
    tri_cdf: Vec<f64>,
    tri_indices: Vec<usize>,
    total_area: f64,
    effective_area: f64,
    mean_density: f64,
}

impl<'a> Sampler<'a> {
    fn new(mesh: &'a Mesh, spec: &ScatterSpec) -> Result<Self, String> {
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            return Err("scatter_points requires a surface mesh with vertices and triangles".into());
        }
        if mesh.positions.iter().flatten().any(|v| !v.is_finite()) {
            return Err("surface positions must be finite".into());
        }
        let tri_poly = tri_to_polygon_map(mesh)?;
        let density = DensitySource::from_mesh(mesh, spec.density_attr.as_deref(), &tri_poly)?;
        let region = RegionSource::from_mesh(mesh, spec.region_attr.as_deref(), &tri_poly)?;
        let smooth_normals = welded_smooth_normals(&mesh.positions, &mesh.indices);

        let mut total_area = 0.0_f64;
        let mut effective_area = 0.0_f64;
        let mut weighted_area = 0.0_f64;
        let mut cdf_total = 0.0_f64;
        let mut tri_cdf = Vec::new();
        let mut tri_indices = Vec::new();

        for (ti, &tri) in mesh.indices.iter().enumerate() {
            let p0 = Vec3::from(mesh.positions[tri[0] as usize]).as_dvec3();
            let p1 = Vec3::from(mesh.positions[tri[1] as usize]).as_dvec3();
            let p2 = Vec3::from(mesh.positions[tri[2] as usize]).as_dvec3();
            let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
            if area <= MIN_TRI_AREA {
                continue;
            }
            total_area += area;
            let w_max = density.tri_max(ti, tri);
            if w_max > 0.0 {
                let w_mean = density.tri_mean(ti, tri);
                effective_area += area;
                weighted_area = area.mul_add(w_mean, weighted_area);
                // Weight CDF by `area * tri_max` so rejection sampling with acceptance `d / tri_max`
                // integrates to the exact unbiased `area * tri_mean` density over every triangle.
                cdf_total = area.mul_add(w_max, cdf_total);
                tri_cdf.push(cdf_total);
                tri_indices.push(ti);
            }
        }
        if tri_cdf.is_empty() || cdf_total <= 0.0 {
            return Err("surface has zero positive-density area to scatter points on".into());
        }
        for c in &mut tri_cdf {
            *c /= cdf_total;
        }
        if let Some(last) = tri_cdf.last_mut() {
            *last = 1.0;
        }
        let mean_density = weighted_area / effective_area.max(MIN_TRI_AREA);
        Ok(Self {
            mesh,
            smooth_normals,
            density,
            region,
            tri_cdf,
            tri_indices,
            total_area,
            effective_area,
            mean_density,
        })
    }

    fn draw_sample(&self, rng: &mut SplitMix64) -> Option<SurfaceSample> {
        let u_tri = rng.next_unit();
        let slot = self
            .tri_cdf
            .partition_point(|&c| c < u_tri)
            .min(self.tri_indices.len() - 1);
        let ti = self.tri_indices[slot];
        let tri = self.mesh.indices[ti];

        let r1 = rng.next_unit().sqrt();
        let r2 = rng.next_unit();
        let b0 = 1.0 - r1;
        let b1 = r1 * (1.0 - r2);
        let b2 = r1 * r2;
        let bary = [b0, b1, b2];

        let d_val = self.density.sample(ti, tri, bary);
        let d_max = self.density.tri_max(ti, tri);
        if d_max <= 0.0 || d_val <= 0.0 {
            return None;
        }
        if d_val < d_max && rng.next_unit() * d_max > d_val {
            return None;
        }

        let p0 = Vec3::from(self.mesh.positions[tri[0] as usize]).as_dvec3();
        let p1 = Vec3::from(self.mesh.positions[tri[1] as usize]).as_dvec3();
        let p2 = Vec3::from(self.mesh.positions[tri[2] as usize]).as_dvec3();
        let pos = p0 * b0 + p1 * b1 + p2 * b2;

        let n_interp = self.smooth_normals[tri[0] as usize] * b0
            + self.smooth_normals[tri[1] as usize] * b1
            + self.smooth_normals[tri[2] as usize] * b2;
        let geo_n = (p1 - p0).cross(p2 - p0).try_normalize().unwrap_or(DVec3::Y);
        let normal = match n_interp.try_normalize() {
            Some(n) if n.dot(geo_n) > 0.0 => n,
            _ => geo_n,
        };

        let uv = self.mesh.uvs.as_deref().map(|uvs| {
            let u0 = uvs[tri[0] as usize];
            let u1 = uvs[tri[1] as usize];
            let u2 = uvs[tri[2] as usize];
            [
                to_f32(b0.mul_add(f64::from(u0[0]), b1.mul_add(f64::from(u1[0]), b2 * f64::from(u2[0])))),
                to_f32(b0.mul_add(f64::from(u0[1]), b1.mul_add(f64::from(u1[1]), b2 * f64::from(u2[1])))),
            ]
        });

        let region = self.region.sample(ti, tri, bary);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let face_id = ti as i32;

        Some(SurfaceSample {
            pos,
            normal,
            uv,
            face_id,
            bary: [to_f32(b0), to_f32(b1), to_f32(b2)],
            region,
            density: d_val,
        })
    }
}

struct SpatialGrid {
    inv_cell: f64,
    cells: HashMap<[i64; 3], Vec<usize>>,
}

impl SpatialGrid {
    fn new(cell_size: f64) -> Self {
        Self {
            inv_cell: 1.0 / cell_size.max(1e-9),
            cells: HashMap::new(),
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn cell_of(&self, p: DVec3) -> [i64; 3] {
        [
            (p.x * self.inv_cell).floor() as i64,
            (p.y * self.inv_cell).floor() as i64,
            (p.z * self.inv_cell).floor() as i64,
        ]
    }

    fn insert(&mut self, idx: usize, p: DVec3) {
        self.cells.entry(self.cell_of(p)).or_default().push(idx);
    }

    fn for_each_neighbor(&self, p: DVec3, mut f: impl FnMut(usize)) {
        let [cx, cy, cz] = self.cell_of(p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = self.cells.get(&[cx + dx, cy + dy, cz + dz]) {
                        for &idx in bucket {
                            f(idx);
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct HeapEntry {
    weight: f64,
    idx: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx && self.weight.to_bits() == other.weight.to_bits()
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.weight
            .total_cmp(&other.weight)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Yuksel (2015) weighted sample elimination for exact-count adaptive blue-noise point sets.
#[allow(clippy::cast_precision_loss)]
fn sample_elimination(sampler: &Sampler<'_>, target_count: usize, rng: &mut SplitMix64) -> Vec<SurfaceSample> {
    if target_count == 0 {
        return Vec::new();
    }
    let oversample_n = target_count
        .saturating_mul(ELIMINATION_OVERSAMPLE)
        .clamp(MIN_ELIMINATION_CANDIDATES, MAX_ELIMINATION_CANDIDATES)
        .max(target_count);

    let mut candidates = Vec::with_capacity(oversample_n);
    let max_draws = oversample_n.saturating_mul(8).max(1024);
    for _ in 0..max_draws {
        if candidates.len() >= oversample_n {
            break;
        }
        if let Some(s) = sampler.draw_sample(rng) {
            candidates.push(s);
        }
    }
    if candidates.len() <= target_count {
        return candidates;
    }

    let r_max_base = (2.0 * sampler.effective_area / (3.0_f64.sqrt() * (target_count as f64))).sqrt();
    let base_radius = (2.0 * r_max_base).max(1e-6);
    let radii: Vec<f64> = candidates
        .iter()
        .map(|s| {
            let ratio = (sampler.mean_density / s.density.max(1e-12)).clamp(0.1, 10.0);
            (base_radius * ratio.sqrt()).clamp(base_radius * 0.25, base_radius * 2.5)
        })
        .collect();
    let max_r = radii.iter().copied().fold(base_radius, f64::max);

    let mut grid = SpatialGrid::new(max_r);
    for (i, c) in candidates.iter().enumerate() {
        grid.insert(i, c.pos);
    }

    let pair_weight = |i: usize, j: usize| -> f64 {
        let r = f64::midpoint(radii[i], radii[j]);
        let d = candidates[i].pos.distance(candidates[j].pos);
        if d >= r { 0.0 } else { (1.0 - d / r).powi(YUKSEL_ALPHA) }
    };

    let n = candidates.len();
    let mut weights = vec![0.0_f64; n];
    for i in 0..n {
        let mut w = 0.0_f64;
        grid.for_each_neighbor(candidates[i].pos, |j| {
            if j != i {
                w += pair_weight(i, j);
            }
        });
        weights[i] = w;
    }

    let mut alive = vec![true; n];
    let mut heap = BinaryHeap::with_capacity(n);
    for (idx, &weight) in weights.iter().enumerate() {
        heap.push(HeapEntry { weight, idx });
    }

    let mut remaining = n;
    while remaining > target_count {
        let Some(top) = heap.pop() else {
            break;
        };
        if !alive[top.idx] {
            continue;
        }
        if (top.weight - weights[top.idx]).abs() > 1e-12 {
            continue;
        }
        alive[top.idx] = false;
        remaining -= 1;
        let p = candidates[top.idx].pos;
        grid.for_each_neighbor(p, |j| {
            if alive[j] {
                let dw = pair_weight(top.idx, j);
                if dw > 0.0 {
                    weights[j] = (weights[j] - dw).max(0.0);
                    heap.push(HeapEntry {
                        weight: weights[j],
                        idx: j,
                    });
                }
            }
        });
    }

    candidates
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| alive[i].then_some(c))
        .collect()
}

/// Deterministic spatial-hash Poisson-disk dart throwing with exact `min_spacing_m` enforcement.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn poisson_dart_throwing(
    sampler: &Sampler<'_>,
    min_spacing_m: f64,
    max_count: Option<usize>,
    rng: &mut SplitMix64,
) -> Vec<SurfaceSample> {
    let min_sq = min_spacing_m * min_spacing_m;
    let est_max = ((2.0 * sampler.effective_area) / (3.0_f64.sqrt() * min_sq.max(1e-12))).ceil() as usize;
    let cap = max_count.unwrap_or_else(|| est_max.clamp(1, 200_000));
    let total_budget = est_max
        .max(cap)
        .saturating_mul(DART_ATTEMPTS_PER_POINT)
        .clamp(MIN_DART_ATTEMPTS, MAX_DART_ATTEMPTS);

    let mut grid = SpatialGrid::new(min_spacing_m);
    let mut accepted: Vec<SurfaceSample> = Vec::with_capacity(cap.min(65_536));
    let mut misses_since_accept = 0_usize;
    let max_misses = (cap.max(64) * 32).min(200_000);

    for _ in 0..total_budget {
        if let Some(limit) = max_count
            && accepted.len() >= limit
        {
            break;
        }
        if misses_since_accept >= max_misses && !accepted.is_empty() {
            break;
        }
        let Some(cand) = sampler.draw_sample(rng) else {
            misses_since_accept += 1;
            continue;
        };
        let mut too_close = false;
        grid.for_each_neighbor(cand.pos, |j| {
            if !too_close && accepted[j].pos.distance_squared(cand.pos) < min_sq {
                too_close = true;
            }
        });
        if too_close {
            misses_since_accept += 1;
            continue;
        }
        let idx = accepted.len();
        grid.insert(idx, cand.pos);
        accepted.push(cand);
        misses_since_accept = 0;
    }
    accepted
}

fn measure_min_spacing(samples: &[SurfaceSample], hint_spacing: f64) -> f64 {
    if samples.len() < 2 {
        return 0.0;
    }
    let cell = hint_spacing.max(1e-4);
    let mut grid = SpatialGrid::new(cell);
    for (i, s) in samples.iter().enumerate() {
        grid.insert(i, s.pos);
    }
    let mut best_sq = f64::INFINITY;
    for (i, s) in samples.iter().enumerate() {
        grid.for_each_neighbor(s.pos, |j| {
            if j > i {
                let d2 = s.pos.distance_squared(samples[j].pos);
                if d2 < best_sq {
                    best_sq = d2;
                }
            }
        });
    }
    if best_sq.is_finite() {
        best_sq.sqrt()
    } else {
        // Fallback when points are farther apart than `hint_spacing`.
        let mut d2_min = f64::INFINITY;
        for i in 0..samples.len().min(512) {
            for j in (i + 1)..samples.len().min(512) {
                d2_min = d2_min.min(samples[i].pos.distance_squared(samples[j].pos));
            }
        }
        if d2_min.is_finite() { d2_min.sqrt() } else { 0.0 }
    }
}

/// Scatters deterministic blue-noise / Poisson-disk points over a manifold triangle mesh.
///
/// Returns a faceless point-cloud `Mesh` carrying `position`, `normal`, `face_id`, `barycentric`, `region`,
/// and (when `surface.uvs` is present) `curve_root_uv`.
#[allow(clippy::too_many_lines)]
pub fn scatter_points(surface: &Mesh, spec: &ScatterSpec) -> Result<(Mesh, ScatterReport), String> {
    if spec.count.is_none() && spec.min_spacing_m.is_none() {
        return Err("scatter_points requires at least one of count or min_spacing_m".into());
    }
    if let Some(c) = spec.count
        && c == 0
    {
        return Err("count must be at least 1".into());
    }
    if let Some(sp) = spec.min_spacing_m
        && (!sp.is_finite() || sp <= 0.0)
    {
        return Err(format!("min_spacing_m must be finite and positive, got {sp}"));
    }

    let sampler = Sampler::new(surface, spec)?;
    let mut rng = SplitMix64::new(spec.seed);

    let chosen = match (spec.count, spec.min_spacing_m) {
        (Some(count), None) => sample_elimination(&sampler, count, &mut rng),
        (count_opt, Some(min_sp)) => poisson_dart_throwing(&sampler, min_sp, count_opt, &mut rng),
        (None, None) => unreachable!("validated above"),
    };

    if chosen.is_empty() {
        return Err("scatter_points produced zero points; relax min_spacing_m or density_attr".into());
    }

    let n = chosen.len();
    let has_root_uv = surface.uvs.is_some();
    let mut positions = Vec::with_capacity(n);
    let mut normals = Vec::with_capacity(n * 3);
    let mut root_uvs = Vec::with_capacity(if has_root_uv { n * 2 } else { 0 });
    let mut face_ids = Vec::with_capacity(n);
    let mut barys = Vec::with_capacity(n * 3);
    let mut regions = Vec::with_capacity(n);
    let mut unique_regions = std::collections::BTreeSet::new();

    for s in &chosen {
        positions.push(s.pos.as_vec3().to_array());
        normals.extend_from_slice(&s.normal.as_vec3().to_array());
        if let Some(uv) = s.uv {
            root_uvs.extend_from_slice(&uv);
        }
        face_ids.push(s.face_id);
        barys.extend_from_slice(&s.bary);
        regions.push(s.region);
        unique_regions.insert(s.region);
    }

    #[allow(clippy::cast_precision_loss)]
    let spacing_hint = spec
        .min_spacing_m
        .unwrap_or_else(|| (2.0 * sampler.effective_area / (3.0_f64.sqrt() * (n as f64))).sqrt() * 2.0);
    let min_spacing_achieved_m = measure_min_spacing(&chosen, spacing_hint);

    let mut attributes = BTreeMap::new();
    attributes.insert(
        "normal".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 3,
            values: Values::F32(normals.into()),
            edges: None,
        },
    );
    if has_root_uv {
        attributes.insert(
            "curve_root_uv".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 2,
                values: Values::F32(root_uvs.into()),
                edges: None,
            },
        );
    }
    attributes.insert(
        "face_id".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Majority,
            width: 1,
            values: Values::I32(face_ids.into()),
            edges: None,
        },
    );
    attributes.insert(
        "barycentric".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 3,
            values: Values::F32(barys.into()),
            edges: None,
        },
    );
    attributes.insert(
        "region".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Majority,
            width: 1,
            values: Values::I32(regions.into()),
            edges: None,
        },
    );

    let point_ids: Vec<u64> = (0..n as u64).collect();
    let out = Mesh {
        positions: positions.into(),
        indices: Vec::new().into(),
        polygon_sizes: Some(Vec::new().into()),
        point_ids: Some(point_ids.into()),
        face_ids: Some(Vec::new().into()),
        attributes,
        ..Mesh::default()
    };
    out.validate()?;

    let report = ScatterReport {
        points: n,
        surface_area_m2: sampler.total_area,
        effective_area_m2: sampler.effective_area,
        min_spacing_achieved_m,
        has_root_uv,
        regions: unique_regions.len(),
    };
    Ok((out, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_sheet(nx: usize, ny: usize) -> Mesh {
        let mut positions = Vec::new();
        let mut uvs = Vec::new();
        let mut density = Vec::new();
        let mut region = Vec::new();
        for j in 0..=ny {
            #[allow(clippy::cast_precision_loss)]
            let v = (j as f32) / (ny as f32);
            for i in 0..=nx {
                #[allow(clippy::cast_precision_loss)]
                let u = (i as f32) / (nx as f32);
                positions.push([u, v, 0.0]);
                uvs.push([u, v]);
                density.push(if u >= 0.5 { 1.0_f32 } else { 0.0_f32 });
                region.push(if u >= 0.5 { 2_i32 } else { 1_i32 });
            }
        }
        let mut indices = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                #[allow(clippy::cast_possible_truncation)]
                let a = (j * (nx + 1) + i) as u32;
                let b = a + 1;
                #[allow(clippy::cast_possible_truncation)]
                let c = ((j + 1) * (nx + 1) + i + 1) as u32;
                let d = c - 1;
                indices.push([a, b, c]);
                indices.push([a, c, d]);
            }
        }
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "density".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 1,
                values: Values::F32(density.into()),
                edges: None,
            },
        );
        attributes.insert(
            "parting".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(region.into()),
                edges: None,
            },
        );
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            uvs: Some(uvs.into()),
            attributes,
            ..Mesh::default()
        }
    }

    #[test]
    fn scatter_count_is_deterministic_blue_noise_and_interpolates_uv() {
        let sheet = unit_sheet(4, 4);
        let spec = ScatterSpec {
            count: Some(64),
            min_spacing_m: None,
            density_attr: None,
            region_attr: Some("parting".to_owned()),
            seed: 42,
        };
        let (a, rep_a) = scatter_points(&sheet, &spec).expect("scatter a");
        let (b, _) = scatter_points(&sheet, &spec).expect("scatter b");
        assert_eq!(rep_a.points, 64);
        assert_eq!(a.positions.as_ref(), b.positions.as_ref());
        assert!(rep_a.has_root_uv);
        assert_eq!(rep_a.regions, 2);
        // Blue-noise minimum spacing on a unit square for 64 points should be well above random (~0.015).
        assert!(
            rep_a.min_spacing_achieved_m > 0.06,
            "min_spacing = {}",
            rep_a.min_spacing_achieved_m
        );
        let uvs = a.attributes["curve_root_uv"].as_floats().expect("curve_root_uv floats");
        for (i, pos) in a.positions.iter().enumerate() {
            assert!((uvs[2 * i] - pos[0]).abs() < 1e-4);
            assert!((uvs[2 * i + 1] - pos[1]).abs() < 1e-4);
        }
    }

    #[test]
    fn scatter_min_spacing_and_density_attr_are_strictly_respected() {
        let sheet = unit_sheet(8, 8);
        let spec = ScatterSpec {
            count: None,
            min_spacing_m: Some(0.1),
            density_attr: Some("density".to_owned()),
            region_attr: Some("parting".to_owned()),
            seed: 7,
        };
        let (pts, rep) = scatter_points(&sheet, &spec).expect("scatter spacing");
        assert!(rep.points >= 20);
        assert!(
            rep.min_spacing_achieved_m >= 0.1 - 1e-6,
            "spacing violated: {}",
            rep.min_spacing_achieved_m
        );
        // Every point must fall in the positive-density right half (x >= 0.375 due to linear vertex blend).
        for p in pts.positions.iter() {
            assert!(p[0] >= 0.37, "point sampled in zero-density region: {p:?}");
        }
    }
}
