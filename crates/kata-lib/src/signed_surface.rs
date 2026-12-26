//! Smooth-normal surface projection and signed clearance queries for closed or open triangle meshes.

mod polygons;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use glam::{DVec3, Vec3};
use kata_model::{Column, Mesh};

use crate::bvh::Aabb;
use crate::mesh::{position_remap, vertex_normals};
use crate::project::{Projection, Projector, selection};

const OPEN_RIM_TANGENT_TOL: f64 = 1e-4;
const BARY_EDGE_EPS: f32 = 1e-5;
const OBSTACLE_CACHE_CAPACITY: usize = 2048;
const SAME_SIDE_FLIP_DOT: f64 = 0.1;
const SAME_SIDE_ALIGN_DOT: f32 = 0.5;

struct CachedObstacle {
    positions: Column<[f32; 3]>,
    indices: Column<[u32; 3]>,
    surface: Arc<SignedSurface>,
    bounds: Aabb,
    last_used: u64,
}

struct ObstacleCache {
    buckets: HashMap<u64, Vec<CachedObstacle>>,
    entries: usize,
    tick: u64,
    capacity: usize,
}

impl Default for ObstacleCache {
    fn default() -> Self {
        Self::with_capacity(OBSTACLE_CACHE_CAPACITY)
    }
}

impl ObstacleCache {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            buckets: HashMap::new(),
            entries: 0,
            tick: 0,
            capacity,
        }
    }

    const fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn get(
        &mut self,
        hash: u64,
        positions: &Column<[f32; 3]>,
        indices: &Column<[u32; 3]>,
    ) -> Option<(Arc<SignedSurface>, Aabb)> {
        let tick = self.next_tick();
        let bucket = self.buckets.get_mut(&hash)?;
        for entry in bucket.iter_mut() {
            if exact_mesh_match(&entry.positions, &entry.indices, positions, indices) {
                entry.last_used = tick;
                return Some((Arc::clone(&entry.surface), entry.bounds));
            }
        }
        None
    }

    fn insert_or_get(
        &mut self,
        hash: u64,
        positions: Column<[f32; 3]>,
        indices: Column<[u32; 3]>,
        surface: Arc<SignedSurface>,
        bounds: Aabb,
    ) -> (Arc<SignedSurface>, Aabb) {
        let tick = self.next_tick();
        if let Some(bucket) = self.buckets.get_mut(&hash) {
            for entry in bucket.iter_mut() {
                if exact_mesh_match(&entry.positions, &entry.indices, &positions, &indices) {
                    entry.last_used = tick;
                    return (Arc::clone(&entry.surface), entry.bounds);
                }
            }
        }
        if self.entries >= self.capacity {
            self.evict_lru();
        }
        let result = (Arc::clone(&surface), bounds);
        self.buckets.entry(hash).or_default().push(CachedObstacle {
            positions,
            indices,
            surface,
            bounds,
            last_used: tick,
        });
        self.entries += 1;
        result
    }

    fn evict_lru(&mut self) {
        let mut oldest: Option<(u64, usize, u64)> = None;
        for (&hash, bucket) in &self.buckets {
            for (idx, entry) in bucket.iter().enumerate() {
                if oldest.is_none_or(|(_, _, tick)| entry.last_used < tick) {
                    oldest = Some((hash, idx, entry.last_used));
                }
            }
        }
        if let Some((hash, idx, _)) = oldest {
            let remove_bucket = if let Some(bucket) = self.buckets.get_mut(&hash) {
                bucket.swap_remove(idx);
                self.entries -= 1;
                bucket.is_empty()
            } else {
                false
            };
            if remove_bucket {
                self.buckets.remove(&hash);
            }
        }
    }
}

fn obstacle_cache() -> &'static Mutex<ObstacleCache> {
    static CACHE: OnceLock<Mutex<ObstacleCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ObstacleCache::default()))
}

fn obstacle_content_hash(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> u64 {
    let mut hasher = DefaultHasher::new();
    positions.len().hash(&mut hasher);
    indices.len().hash(&mut hasher);
    bytemuck::cast_slice::<[f32; 3], u8>(positions).hash(&mut hasher);
    bytemuck::cast_slice::<[u32; 3], u8>(indices).hash(&mut hasher);
    hasher.finish()
}

fn exact_mesh_match(
    cached_pos: &Column<[f32; 3]>,
    cached_idx: &Column<[u32; 3]>,
    positions: &Column<[f32; 3]>,
    indices: &Column<[u32; 3]>,
) -> bool {
    let pos_eq = Arc::ptr_eq(cached_pos, positions)
        || (cached_pos.len() == positions.len()
            && bytemuck::cast_slice::<[f32; 3], u8>(cached_pos) == bytemuck::cast_slice::<[f32; 3], u8>(positions));
    if !pos_eq {
        return false;
    }
    Arc::ptr_eq(cached_idx, indices)
        || (cached_idx.len() == indices.len()
            && bytemuck::cast_slice::<[u32; 3], u8>(cached_idx) == bytemuck::cast_slice::<[u32; 3], u8>(indices))
}

fn solid_angle(v0: DVec3, v1: DVec3, v2: DVec3) -> f64 {
    let r0 = v0.length();
    let r1 = v1.length();
    let r2 = v2.length();
    let num = v0.dot(v1.cross(v2));
    let den = (r0 * r1).mul_add(r2, v0.dot(v1).mul_add(r2, v1.dot(v2).mul_add(r0, v2.dot(v0) * r1)));
    2.0 * num.atan2(den)
}

fn component_winding_number(p: DVec3, positions: &[[f32; 3]], indices: &[[u32; 3]], faces: &[usize]) -> f64 {
    let total: f64 = faces
        .iter()
        .map(|&fi| {
            let [a, b, c] = indices[fi];
            solid_angle(
                Vec3::from(positions[a as usize]).as_dvec3() - p,
                Vec3::from(positions[b as usize]).as_dvec3() - p,
                Vec3::from(positions[c as usize]).as_dvec3() - p,
            )
        })
        .sum();
    total / (4.0 * std::f64::consts::PI)
}

fn closed_signed_volume_subset(positions: &[[f32; 3]], indices: &[[u32; 3]], faces: &[usize], origin: DVec3) -> f64 {
    faces.iter().fold(0.0_f64, |acc, &fi| {
        let [a, b, c] = indices[fi];
        let pa = Vec3::from(positions[a as usize]).as_dvec3() - origin;
        let pb = Vec3::from(positions[b as usize]).as_dvec3() - origin;
        let pc = Vec3::from(positions[c as usize]).as_dvec3() - origin;
        acc + pa.dot(pb.cross(pc)) / 6.0
    })
}

/// Orients each welded closed connected component independently, flipping outer shells outward
/// (positive volume) and odd-depth nested cavity shells inward (negative volume). Returns their face mask.
fn orient_closed_components(positions: &[[f32; 3]], indices: &mut [[u32; 3]], remap: &[u32]) -> Vec<bool> {
    let n_faces = indices.len();
    let mut closed_faces = vec![false; n_faces];
    let mut edge_faces: HashMap<[u32; 2], Vec<usize>> = HashMap::with_capacity(n_faces * 2);
    for (fi, tri) in indices.iter().enumerate() {
        let [v0, v1, v2] = tri.map(|idx| remap[idx as usize]);
        for [e0, e1] in [[v0, v1], [v1, v2], [v2, v0]] {
            if e0 != e1 {
                edge_faces.entry([e0.min(e1), e0.max(e1)]).or_default().push(fi);
            }
        }
    }

    let mut visited = vec![false; n_faces];
    let mut closed_comps: Vec<(Vec<usize>, Aabb, DVec3, f64)> = Vec::new();
    let mut queue = std::collections::VecDeque::new();

    for start in 0..n_faces {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut comp = Vec::new();
        let mut comp_edge_counts: HashMap<[u32; 2], u32> = HashMap::new();

        while let Some(fi) = queue.pop_front() {
            comp.push(fi);
            let [v0, v1, v2] = indices[fi].map(|idx| remap[idx as usize]);
            for [e0, e1] in [[v0, v1], [v1, v2], [v2, v0]] {
                if e0 == e1 {
                    continue;
                }
                let key = [e0.min(e1), e0.max(e1)];
                *comp_edge_counts.entry(key).or_insert(0) += 1;
                if let Some(adj) = edge_faces.get(&key) {
                    for &nbr in adj {
                        if !visited[nbr] {
                            visited[nbr] = true;
                            queue.push_back(nbr);
                        }
                    }
                }
            }
        }

        let is_closed = !comp_edge_counts.is_empty() && comp_edge_counts.values().all(|&c| c == 2);
        if !is_closed {
            continue;
        }
        for &face in &comp {
            closed_faces[face] = true;
        }
        let aabb = Aabb::from_points(
            comp.iter()
                .flat_map(|&fi| indices[fi])
                .map(|idx| Vec3::from(positions[idx as usize]).as_dvec3()),
        );
        let center = (aabb.min + aabb.max) * 0.5;
        let vol = closed_signed_volume_subset(positions, indices, &comp, center);
        let sample = Vec3::from(positions[indices[comp[0]][0] as usize]).as_dvec3();
        closed_comps.push((comp, aabb, sample, vol));
    }

    for i in 0..closed_comps.len() {
        let sample_i = closed_comps[i].2;
        let mut nesting_depth = 0_usize;
        for (j, (faces_j, aabb_j, _, _)) in closed_comps.iter().enumerate() {
            if i == j {
                continue;
            }
            if sample_i.x >= aabb_j.min.x
                && sample_i.x <= aabb_j.max.x
                && sample_i.y >= aabb_j.min.y
                && sample_i.y <= aabb_j.max.y
                && sample_i.z >= aabb_j.min.z
                && sample_i.z <= aabb_j.max.z
                && component_winding_number(sample_i, positions, indices, faces_j).abs() > 0.5
            {
                nesting_depth += 1;
            }
        }
        let vol = closed_comps[i].3;
        let want_positive = nesting_depth.is_multiple_of(2);
        if (want_positive && vol < 0.0) || (!want_positive && vol > 0.0) {
            for &fi in &closed_comps[i].0 {
                indices[fi].swap(1, 2);
            }
        }
    }
    closed_faces
}

fn welded_smooth_normals(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> (Vec<u32>, Vec<DVec3>) {
    let raw = vertex_normals(positions, indices);
    let remap = position_remap(positions);
    let mut accum = vec![DVec3::ZERO; positions.len()];
    for (i, &n) in raw.iter().enumerate() {
        accum[remap[i] as usize] += Vec3::from(n).as_dvec3();
    }
    let smooth_normals = remap
        .iter()
        .map(|&r| accum[r as usize].try_normalize().unwrap_or(DVec3::ZERO))
        .collect();
    (remap, smooth_normals)
}

fn open_boundary(tris: &[[u32; 3]], remap: &[u32], open_region: bool) -> (BTreeSet<[u32; 2]>, BTreeSet<u32>) {
    if !open_region {
        return (BTreeSet::new(), BTreeSet::new());
    }
    let mut edge_counts: BTreeMap<[u32; 2], u32> = BTreeMap::new();
    for face in tris {
        let [v0, v1, v2] = face.map(|idx| remap[idx as usize]);
        for [e0, e1] in [[v0, v1], [v1, v2], [v2, v0]] {
            if e0 != e1 {
                *edge_counts.entry([e0.min(e1), e0.max(e1)]).or_insert(0) += 1;
            }
        }
    }
    let edges: BTreeSet<[u32; 2]> = edge_counts
        .into_iter()
        .filter_map(|(key, count)| (count == 1).then_some(key))
        .collect();
    let verts: BTreeSet<u32> = edges.iter().flat_map(|&[e0, e1]| [e0, e1]).collect();
    (edges, verts)
}

/// BVH-backed triangle surface with welded smooth normals and open-rim signed clearance queries.
pub struct SignedSurface {
    projector: Projector,
    hit_indices: Column<[u32; 3]>,
    remap: Vec<u32>,
    smooth_normals: Vec<DVec3>,
    boundary_edges: BTreeSet<[u32; 2]>,
    boundary_verts: BTreeSet<u32>,
    open_region: bool,
    /// Only obstacle construction orients individual shells. Region queries keep the authored winding.
    closed_obstacle_faces: Option<Vec<bool>>,
}

/// Selected subset of a mesh prepared as a [`SignedSurface`].
pub struct RegionSurface {
    pub surface: SignedSurface,
    pub selected_tris: Vec<[u32; 3]>,
    pub selected_face_map: Option<Vec<u32>>,
}

impl SignedSurface {
    /// Builds an uncached obstacle surface and its tight AABB from `mesh`, flipping inward-wound closed meshes.
    fn build_obstacle(mesh: &Mesh) -> Result<Option<(Self, Aabb)>, String> {
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            return Ok(None);
        }
        if mesh.positions.iter().flatten().any(|coord| !coord.is_finite()) {
            return Err("obstacle positions must be finite".into());
        }
        let mut indices = mesh.indices.to_vec();
        if let Some(&bad) = indices.iter().flatten().find(|&&v| v as usize >= mesh.positions.len()) {
            return Err(format!(
                "obstacle triangle references out-of-range vertex {bad} (vertex count {})",
                mesh.positions.len()
            ));
        }

        // A collapsed face can both attract the nearest-point query and make a closed edge nonmanifold.
        indices.retain(|&tri| polygons::has_area(&mesh.positions, tri));
        if indices.is_empty() {
            return Ok(None);
        }
        let bounds = Aabb::from_points(
            indices
                .iter()
                .flatten()
                .map(|&idx| Vec3::from(mesh.positions[idx as usize]).as_dvec3()),
        );
        let initial_remap = position_remap(&mesh.positions);
        let closed_faces = orient_closed_components(&mesh.positions, &mut indices, &initial_remap);
        let projector = Projector::from_triangles(&mesh.positions, indices.clone(), None)?;

        let (remap, smooth_normals) = welded_smooth_normals(&mesh.positions, &indices);
        let open_region = !projector.is_closed();
        let (boundary_edges, boundary_verts) = open_boundary(&indices, &remap, open_region);

        Ok(Some((
            Self {
                projector,
                hit_indices: indices.into(),
                remap,
                smooth_normals,
                boundary_edges,
                boundary_verts,
                open_region,
                closed_obstacle_faces: Some(closed_faces),
            },
            bounds,
        )))
    }

    /// Orient closed components for inside/outside queries and keep the authored side of open sheets.
    pub fn from_obstacle(mesh: &Mesh) -> Result<Arc<Self>, String> {
        // Cache by the triangles actually queried. A polygon and its stored fan can cover different regions.
        let triangles = polygons::triangulated(mesh)?;
        Self::from_obstacle_cached(&triangles, 0.0)?
            .map(|(surface, _)| surface)
            .ok_or_else(|| "surface must contain at least one triangle with nonzero area".to_owned())
    }

    /// Returns a cached obstacle surface and its padded query AABB, building outside the cache lock on miss.
    pub(crate) fn from_obstacle_cached(mesh: &Mesh, aabb_pad: f64) -> Result<Option<(Arc<Self>, Aabb)>, String> {
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            return Ok(None);
        }
        let hash = obstacle_content_hash(&mesh.positions, &mesh.indices);
        {
            let mut cache = obstacle_cache()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((surface, bounds)) = cache.get(hash, &mesh.positions, &mesh.indices) {
                return Ok(Some((surface, bounds.padded(aabb_pad))));
            }
        }
        let Some((surface, bounds)) = Self::build_obstacle(mesh)? else {
            return Ok(None);
        };
        let (cached_surface, cached_bounds) = {
            let mut cache = obstacle_cache()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.insert_or_get(
                hash,
                Arc::clone(&mesh.positions),
                Arc::clone(&mesh.indices),
                Arc::new(surface),
                bounds,
            )
        };
        Ok(Some((cached_surface, cached_bounds.padded(aabb_pad))))
    }

    /// Returns `true` when the obstacle surface is watertight/closed.
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        !self.open_region
    }

    /// Builds a signed surface over `mesh` (or its named `region`), preserving full-mesh smooth normals.
    pub fn from_region(mesh: &Mesh, region: Option<&str>) -> Result<RegionSurface, String> {
        let (selected_tris, face_map) = selection(mesh, region)?;
        let projector = Projector::from_triangles(&mesh.positions, selected_tris.clone(), face_map.clone())?;
        let (remap, smooth_normals) = welded_smooth_normals(&mesh.positions, &mesh.indices);
        let open_region = !projector.is_closed();
        let (boundary_edges, boundary_verts) = open_boundary(&selected_tris, &remap, open_region);
        let surface = Self {
            projector,
            hit_indices: mesh.indices.clone(),
            remap,
            smooth_normals,
            boundary_edges,
            boundary_verts,
            open_region,
            closed_obstacle_faces: None,
        };
        Ok(RegionSurface {
            surface,
            selected_tris,
            selected_face_map: face_map.map(|c| c.to_vec()),
        })
    }

    #[must_use]
    pub const fn projector(&self) -> &Projector {
        &self.projector
    }

    fn hit_on_open_rim(&self, hit: &Projection) -> bool {
        let tri = self.hit_indices[hit.anchor.face as usize];
        let canon = tri.map(|idx| self.remap[idx as usize]);
        let active: [bool; 3] = hit.anchor.barycentric.map(|w| w > BARY_EDGE_EPS);
        match active {
            [true, true, true] => false,
            [true, true, false] => self
                .boundary_edges
                .contains(&[canon[0].min(canon[1]), canon[0].max(canon[1])]),
            [false, true, true] => self
                .boundary_edges
                .contains(&[canon[1].min(canon[2]), canon[1].max(canon[2])]),
            [true, false, true] => self
                .boundary_edges
                .contains(&[canon[2].min(canon[0]), canon[2].max(canon[0])]),
            [true, false, false] => self.boundary_verts.contains(&canon[0]),
            [false, true, false] => self.boundary_verts.contains(&canon[1]),
            [false, false, true] => self.boundary_verts.contains(&canon[2]),
            [false, false, false] => canon.iter().any(|v| self.boundary_verts.contains(v)),
        }
    }

    /// Interpolates the welded smooth normal at `hit`, falling back to `face_normal` when opposing or degenerate.
    #[must_use]
    pub fn smooth_normal_at(&self, hit: &Projection, face_normal: Option<Vec3>) -> DVec3 {
        let tri = self.hit_indices[hit.anchor.face as usize];
        let bary = hit.anchor.barycentric;
        let interp = self.smooth_normals[tri[0] as usize] * f64::from(bary[0])
            + self.smooth_normals[tri[1] as usize] * f64::from(bary[1])
            + self.smooth_normals[tri[2] as usize] * f64::from(bary[2]);
        let geo = face_normal.map(Vec3::as_dvec3);
        match (interp.try_normalize(), geo) {
            (Some(n), Some(g)) if n.dot(g) > 0.0 => n,
            (_, Some(g)) => g,
            (Some(n), None) => n,
            (None, None) => DVec3::Y,
        }
    }

    /// Projects `pos` onto the surface and offsets along its smooth normal by `offset_m`.
    #[must_use]
    pub fn project_target(&self, pos: [f32; 3], offset_m: f64) -> (DVec3, DVec3) {
        let (hit, face_n) = self.projector.oriented(pos);
        let n_smooth = self.smooth_normal_at(&hit, face_n);
        let target = Vec3::from(hit.point).as_dvec3() + n_smooth * offset_m;
        (target, n_smooth)
    }

    /// Returns `(signed_distance, foot, smooth_normal)` or `None` when the point lies laterally past an open rim.
    #[must_use]
    pub fn signed_clearance(&self, point: DVec3) -> Option<(f64, DVec3, DVec3)> {
        self.component_clearance(point)
            .map(|(sd, foot, normal, _)| (sd, foot, normal))
    }

    /// Also tells whether the hit has a fixed outside, even when another obstacle component is open.
    pub(crate) fn component_clearance(&self, point: DVec3) -> Option<(f64, DVec3, DVec3, bool)> {
        let (hit, face_n) = self.projector.oriented(point.as_vec3().to_array());
        let foot = Vec3::from(hit.point).as_dvec3();
        let n_smooth = self.smooth_normal_at(&hit, face_n);
        if let Some(sd) = hit.signed_distance {
            return Some((f64::from(sd), foot, n_smooth, true));
        }
        let diff = point - foot;
        let normal_comp = diff.dot(n_smooth);
        if self
            .closed_obstacle_faces
            .as_ref()
            .is_some_and(|mask| mask[hit.anchor.face as usize])
        {
            return Some((f64::from(hit.distance).copysign(normal_comp), foot, n_smooth, true));
        }
        if self.hit_on_open_rim(&hit) {
            let tang_smooth = (diff - n_smooth * normal_comp).length();
            let tang_geo = face_n.map_or(tang_smooth, |gn| {
                let g = gn.as_dvec3();
                (diff - g * diff.dot(g)).length()
            });
            if tang_smooth.min(tang_geo) > OPEN_RIM_TANGENT_TOL {
                return None;
            }
        }
        Some((normal_comp, foot, n_smooth, false))
    }

    /// Like [`Self::signed_clearance`], but ignores points deeper than `max_open_depth` behind an open sheet.
    #[must_use]
    pub fn signed_clearance_bounded(&self, point: DVec3, max_open_depth: f64) -> Option<(f64, DVec3, DVec3)> {
        let (signed, foot, n_smooth) = self.signed_clearance(point)?;
        if self.open_region && signed < -max_open_depth {
            return None;
        }
        Some((signed, foot, n_smooth))
    }

    /// Like [`Self::signed_clearance_bounded`], but when `point` penetrates a closed surface and its nearest
    /// outward normal opposes `ref_dir`, re-projects onto the nearest face aligned with `ref_dir`.
    #[must_use]
    pub fn signed_clearance_aligned(
        &self,
        point: DVec3,
        ref_dir: DVec3,
        max_open_depth: f64,
    ) -> Option<(f64, DVec3, DVec3)> {
        let (signed, foot, n_smooth) = self.signed_clearance_bounded(point, max_open_depth)?;
        if signed < 0.0 && !self.open_region && n_smooth.dot(ref_dir) < -SAME_SIDE_FLIP_DOT {
            let p32 = point.as_vec3().to_array();
            let dir32 = ref_dir.as_vec3();
            if let Some((exit_hit, face_n, dist)) = self.projector.cast_exit_ray(p32, dir32) {
                let exit_n = self.smooth_normal_at(&exit_hit, face_n);
                if exit_n.dot(ref_dir) > 0.0 {
                    return Some((-f64::from(dist), Vec3::from(exit_hit.point).as_dvec3(), exit_n));
                }
            }
            if let Some((aligned_hit, face_n)) =
                self.projector
                    .closest_aligned(p32, dir32, SAME_SIDE_ALIGN_DOT, f32::INFINITY)
            {
                let aligned_foot = Vec3::from(aligned_hit.point).as_dvec3();
                let aligned_n = self.smooth_normal_at(&aligned_hit, face_n);
                return Some((-f64::from(aligned_hit.distance), aligned_foot, aligned_n));
            }
        }
        Some((signed, foot, n_smooth))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    fn unit_box(offset_x: f32) -> Mesh {
        let positions = vec![
            [offset_x - 0.1, -0.1, -0.1],
            [offset_x + 0.1, -0.1, -0.1],
            [offset_x + 0.1, 0.1, -0.1],
            [offset_x - 0.1, 0.1, -0.1],
            [offset_x - 0.1, -0.1, 0.1],
            [offset_x + 0.1, -0.1, 0.1],
            [offset_x + 0.1, 0.1, 0.1],
            [offset_x - 0.1, 0.1, 0.1],
        ];
        let indices = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    #[test]
    fn degenerate_obstacle_faces_cannot_claim_a_hit_or_change_shell_topology() {
        let mut mesh = unit_box(0.0);
        let mut positions = mesh.positions.to_vec();
        positions.extend([[0.0, 0.0, 0.12]; 3]);
        positions.push([0.0, -0.1, -0.1]);
        mesh.positions = positions.into();
        let valid = mesh.indices.clone();
        let query = DVec3::new(0.0, 0.0, 0.12);
        for triangle in [[8, 9, 10], [0, 11, 1], [0, 0, 1]] {
            mesh.indices = vec![triangle].into();
            assert!(SignedSurface::from_obstacle(&mesh).is_err());
            let mut indices = valid.to_vec();
            indices.insert(0, triangle);
            mesh.indices = indices.into();
            let surface = SignedSurface::from_obstacle(&mesh).expect("box");
            assert!(surface.is_closed());
            assert_eq!(surface.hit_indices, valid);
            let (sd, foot, _, closed) = surface.component_clearance(query).expect("top");
            assert!(closed);
            assert!((sd - 0.02).abs() < 1e-7);
            assert!((foot.z - 0.1).abs() < 1e-7);
        }
    }

    #[test]
    fn a_disconnected_sheet_leaves_the_box_closed_at_its_own_hits() {
        let mut mesh = unit_box(0.0);
        let mut positions = mesh.positions.to_vec();
        positions.extend([[0.3, 0., 0.], [0.5, 0., 0.], [0.3, 0.2, 0.]]);
        let mut indices = mesh.indices.to_vec();
        indices.insert(0, [8, 9, 10]);
        mesh.positions = positions.into();
        mesh.indices = indices.into();
        let surface = SignedSurface::from_obstacle(&mesh).expect("box and sheet");
        for z in [0.09, 0.11] {
            let (distance, _, normal, closed) = surface.component_clearance(DVec3::new(0., 0., z)).expect("box");
            assert!(closed);
            assert!(normal.z > 0.0);
            assert!((distance - (z - 0.1)).abs() < 1e-7);
        }
        let (_, _, _, closed) = surface
            .component_clearance(DVec3::new(0.35, 0.05, 0.01))
            .expect("sheet");
        assert!(!closed);
        assert!(surface.component_clearance(DVec3::new(0.35, -0.05, 0.01)).is_none());
    }

    #[test]
    fn obstacle_cache_hits_exact_content_and_misses_on_single_bit_change() {
        let box_a = unit_box(10.0);
        let box_copy = unit_box(10.0);
        let (surf_a, _) = SignedSurface::from_obstacle_cached(&box_a, 1e-4)
            .expect("build a")
            .expect("non-empty a");
        let (surf_copy, _) = SignedSurface::from_obstacle_cached(&box_copy, 1e-4)
            .expect("build copy")
            .expect("non-empty copy");
        assert!(Arc::ptr_eq(&surf_a, &surf_copy));

        let mut nudged = unit_box(10.0);
        let mut pos = nudged.positions.to_vec();
        pos[0][0] = f32::from_bits(pos[0][0].to_bits() + 1);
        nudged.positions = pos.into();
        let (surf_nudged, _) = SignedSurface::from_obstacle_cached(&nudged, 1e-4)
            .expect("build nudged")
            .expect("non-empty nudged");
        assert!(!Arc::ptr_eq(&surf_a, &surf_nudged));

        let mut flipped = unit_box(10.0);
        let mut idx = flipped.indices.to_vec();
        idx[0].swap(1, 2);
        flipped.indices = idx.into();
        let (surf_flipped, _) = SignedSurface::from_obstacle_cached(&flipped, 1e-4)
            .expect("build flipped")
            .expect("non-empty flipped");
        assert!(!Arc::ptr_eq(&surf_a, &surf_flipped));
    }

    #[test]
    fn obstacle_cache_bounds_capacity_and_is_thread_safe() {
        let meshes: Vec<Mesh> = (0..300_u32)
            .map(|i| unit_box(1000.0 + f32::from(u16::try_from(i).expect("idx"))))
            .collect();
        let results: Vec<Arc<SignedSurface>> = meshes
            .par_iter()
            .map(|m| {
                SignedSurface::from_obstacle_cached(m, 1e-4)
                    .expect("build")
                    .expect("non-empty")
                    .0
            })
            .collect();
        assert_eq!(results.len(), 300);
        let entries = obstacle_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries;
        assert!(entries >= 300, "entries = {entries}");
        assert!(entries <= OBSTACLE_CACHE_CAPACITY, "entries = {entries}");
    }

    #[test]
    fn obstacle_cache_evicts_least_recently_used_entry_deterministically() {
        let mut cache = ObstacleCache::with_capacity(3);
        let build = |offset_x: f32| {
            let mesh = unit_box(offset_x);
            let hash = obstacle_content_hash(&mesh.positions, &mesh.indices);
            let (surface, bounds) = SignedSurface::build_obstacle(&mesh).expect("build").expect("non-empty");
            (mesh, hash, Arc::new(surface), bounds)
        };

        let (m0, h0, s0, b0) = build(0.0);
        let (m1, h1, s1, b1) = build(1.0);
        let (m2, h2, s2, b2) = build(2.0);
        let (m3, h3, s3, b3) = build(3.0);
        let (m4, h4, s4, b4) = build(4.0);

        cache.insert_or_get(
            h0,
            Arc::clone(&m0.positions),
            Arc::clone(&m0.indices),
            Arc::clone(&s0),
            b0,
        );
        cache.insert_or_get(
            h1,
            Arc::clone(&m1.positions),
            Arc::clone(&m1.indices),
            Arc::clone(&s1),
            b1,
        );
        cache.insert_or_get(
            h2,
            Arc::clone(&m2.positions),
            Arc::clone(&m2.indices),
            Arc::clone(&s2),
            b2,
        );
        assert_eq!(cache.entries, 3);

        // Touch m0 so m1 becomes the least recently used entry.
        let hit0 = cache.get(h0, &m0.positions, &m0.indices).expect("m0 cached");
        assert!(Arc::ptr_eq(&hit0.0, &s0));

        // Inserting m3 must evict m1 while keeping m0, m2, and m3.
        cache.insert_or_get(
            h3,
            Arc::clone(&m3.positions),
            Arc::clone(&m3.indices),
            Arc::clone(&s3),
            b3,
        );
        assert_eq!(cache.entries, 3);
        assert!(cache.get(h1, &m1.positions, &m1.indices).is_none());
        let hit2 = cache.get(h2, &m2.positions, &m2.indices).expect("m2 cached");
        assert!(Arc::ptr_eq(&hit2.0, &s2));
        let hit0_again = cache.get(h0, &m0.positions, &m0.indices).expect("m0 still cached");
        assert!(Arc::ptr_eq(&hit0_again.0, &s0));
        let hit3 = cache.get(h3, &m3.positions, &m3.indices).expect("m3 cached");
        assert!(Arc::ptr_eq(&hit3.0, &s3));

        // Now m2 is oldest among {m2, m0, m3}; inserting m4 must evict m2.
        cache.insert_or_get(
            h4,
            Arc::clone(&m4.positions),
            Arc::clone(&m4.indices),
            Arc::clone(&s4),
            b4,
        );
        assert_eq!(cache.entries, 3);
        assert!(cache.get(h2, &m2.positions, &m2.indices).is_none());
        assert!(cache.get(h0, &m0.positions, &m0.indices).is_some());
        assert!(cache.get(h3, &m3.positions, &m3.indices).is_some());
        assert!(cache.get(h4, &m4.positions, &m4.indices).is_some());
    }

    #[test]
    fn orient_closed_components_fixes_disjoint_inward_shell_and_preserves_nested_cavity_parity() {
        // Two disjoint boxes: big outward box [-2, -1]x[-1, 1]x[-1, 1] (vol +4) + small inward box [2, 2.2]^3 (vol -0.008).
        let big = unit_box(-1.0);
        let mut small = unit_box(2.0);
        // Scale big by 3x around (-1, 0, 0) so total volume is dominated by big, and invert small.
        let big_pos: Vec<[f32; 3]> = big
            .positions
            .iter()
            .map(|&[x, y, z]| [(x + 1.0).mul_add(3.0, -1.0), y * 3.0, z * 3.0])
            .collect();
        let small_idx: Vec<[u32; 3]> = small.indices.iter().map(|&[a, b, c]| [a, c, b]).collect();
        small.indices = small_idx.into();

        let mut combined_pos = big_pos;
        let offset = u32::try_from(combined_pos.len()).expect("u32");
        combined_pos.extend_from_slice(&small.positions);
        let mut combined_idx = big.indices.to_vec();
        combined_idx.extend(
            small
                .indices
                .iter()
                .map(|&[a, b, c]| [a + offset, b + offset, c + offset]),
        );
        let disjoint = Mesh {
            positions: combined_pos.into(),
            indices: combined_idx.into(),
            ..Mesh::default()
        };
        let (surf, _) = SignedSurface::build_obstacle(&disjoint)
            .expect("build disjoint")
            .expect("non-empty");
        // Center of the small box (2.0, 0, 0) must be strictly INSIDE (negative signed distance),
        // and a point just outside it (2.15, 0, 0) must be OUTSIDE (positive signed distance).
        let (sd_in, _, _) = surf.signed_clearance(DVec3::new(2.0, 0.0, 0.0)).expect("inside small");
        let (sd_out, _, _) = surf
            .signed_clearance(DVec3::new(2.15, 0.0, 0.0))
            .expect("outside small");
        assert!(sd_in < -0.05, "small box interior should be negative, got {sd_in}");
        assert!(sd_out > 0.04, "outside small box should be positive, got {sd_out}");

        // Nested cavity: outer box [-0.3, 0.3]^3 + inner cavity [-0.1, 0.1]^3 (both initially outward).
        let outer = unit_box(0.0);
        let outer_pos: Vec<[f32; 3]> = outer
            .positions
            .iter()
            .map(|&[x, y, z]| [x * 3.0, y * 3.0, z * 3.0])
            .collect();
        let inner = unit_box(0.0);
        let mut nested_pos = outer_pos;
        let off2 = u32::try_from(nested_pos.len()).expect("u32");
        nested_pos.extend_from_slice(&inner.positions);
        let mut nested_idx = outer.indices.to_vec();
        nested_idx.extend(inner.indices.iter().map(|&[a, b, c]| [a + off2, b + off2, c + off2]));
        let hollow = Mesh {
            positions: nested_pos.into(),
            indices: nested_idx.into(),
            ..Mesh::default()
        };
        let (hollow_surf, _) = SignedSurface::build_obstacle(&hollow)
            .expect("build hollow")
            .expect("non-empty");
        // Point inside the solid wall (0.2, 0, 0) is inside (< 0); point in inner air cavity (0, 0, 0) is outside (> 0).
        let (sd_wall, _, _) = hollow_surf.signed_clearance(DVec3::new(0.2, 0.0, 0.0)).expect("wall");
        let (sd_cavity, _, _) = hollow_surf.signed_clearance(DVec3::new(0.0, 0.0, 0.0)).expect("cavity");
        assert!(sd_wall < -0.05, "wall should be inside (< 0), got {sd_wall}");
        assert!(
            sd_cavity > 0.05,
            "inner cavity air should be outside (> 0), got {sd_cavity}"
        );
    }
}
