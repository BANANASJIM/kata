use glam::DVec3;
use parry3d::bounding_volume::Aabb;
use parry3d::math::Vector;
use parry3d::partitioning::{Bvh, BvhBuildStrategy, BvhNode};
use parry3d_f64::query::PointQuery as _;
use parry3d_f64::shape::TriMesh;
use rayon::prelude::*;
use robust::Coord3D;
use serde::Serialize;

use crate::intersect::{Sides, sides};
use crate::mesh::vertex_normals;

/// Where a ray meets one triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub ray: u32,
    pub triangle_row: u32,
    pub barycentric: [f32; 3],
    pub point: [f32; 3],
    pub distance: f32,
    /// Unit normal of the face by its winding.
    pub normal: [f32; 3],
}

/// Triangles of a mesh (or of one region) ready for ray queries.
///
/// parry3d finds candidate faces; each candidate is then tested with exact orientation predicates, so a ray through a
/// shared edge or vertex meets every face there.
pub struct Rays<'a> {
    positions: &'a [[f32; 3]],
    triangles: Vec<[u32; 3]>,
    triangle_rows: Option<Vec<u32>>,
    bvh: Bvh,
}

impl<'a> Rays<'a> {
    pub fn from_triangles(
        positions: &'a [[f32; 3]],
        triangles: Vec<[u32; 3]>,
        triangle_rows: Option<Vec<u32>>,
    ) -> Result<Self, String> {
        if let Some(index) = triangles.iter().flatten().find(|&&i| i as usize >= positions.len()) {
            return Err(format!("no vertex {index}; valid vertices are 0..{}", positions.len()));
        }
        let bounds = triangles.iter().map(|triangle| {
            let [a, b, c] = triangle.map(|i| Vector::from(positions[i as usize]));
            Aabb::new(a.min(b).min(c), a.max(b).max(c))
        });
        let bvh = Bvh::from_iter(BvhBuildStrategy::default(), bounds.enumerate());
        Ok(Self {
            positions,
            triangles,
            triangle_rows,
            bvh,
        })
    }

    /// Hits at nonnegative distances along each ray, rays in input order and each ray's hits nearest first; equal
    /// distances keep face order. Faces count from both sides; faces in the ray's line and faces without area are
    /// never hit. With `all` false only the nearest hit of each ray is kept.
    pub fn cast(&self, origins: &[[f32; 3]], directions: &[[f32; 3]], all: bool) -> Result<Vec<Hit>, String> {
        if origins.len() != directions.len() {
            return Err(format!(
                "give one direction per origin; got {} origins and {} directions",
                origins.len(),
                directions.len()
            ));
        }
        if let Some(i) = origins.iter().position(|o| !o.iter().all(|v| v.is_finite())) {
            return Err(format!("origin {i} is not finite"));
        }
        let directions = directions
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                DVec3::from(d.map(f64::from))
                    .try_normalize()
                    .ok_or_else(|| format!("direction {i} needs a finite nonzero length"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let rays = u32::try_from(origins.len()).map_err(|_| "too many rays".to_owned())?;
        Ok((0..rays)
            .into_par_iter()
            .flat_map_iter(|ray| {
                let i = ray as usize;
                let mut hits = self.along(ray, DVec3::from(origins[i].map(f64::from)), directions[i]);
                hits.sort_by(|a, b| a.hit.distance.total_cmp(&b.hit.distance).then(a.order.cmp(&b.order)));
                hits.truncate(if all { hits.len() } else { 1 });
                hits.into_iter().map(|hit| hit.hit)
            })
            .collect())
    }

    /// Early-exit occlusion test: returns `true` iff any triangle intersects the ray segment
    /// `origin + t * direction` for `t in [t_min, t_max]`.
    #[must_use]
    pub fn any_hit_within(&self, origin: DVec3, direction: DVec3, t_min: f64, t_max: f64) -> bool {
        if self.triangles.is_empty() || !t_max.is_finite() || t_max < t_min {
            return false;
        }
        let target = origin + direction;
        let step = target - origin;
        let length = step.length();
        if length <= 0.0 || !length.is_finite() {
            return false;
        }
        let t_min_norm = t_min / length;
        let t_max_norm = t_max / length;
        self.bvh
            .leaves(|node| meets_box_segment(node, origin, step, t_min_norm, t_max_norm))
            .any(|order| self.hit_within(order, origin, target, t_min_norm, t_max_norm))
    }

    fn hit_within(&self, order: u32, origin: DVec3, target: DVec3, t_min: f64, t_max: f64) -> bool {
        let corners = self.triangles[order as usize].map(|i| self.positions[i as usize]);
        let [a, b, c] = corners.map(|p| Coord3D {
            x: f64::from(p[0]),
            y: f64::from(p[1]),
            z: f64::from(p[2]),
        });
        let Sides {
            edges: weights,
            ends: [start, end],
        } = sides(coord(origin), coord(target), [a, b, c]);
        let inside = weights.iter().all(|&w| w >= 0.) || weights.iter().all(|&w| w <= 0.);
        let sum: f64 = weights.iter().sum();
        if !inside || sum == 0. {
            return false;
        }
        let along = if start == 0. { 0. } else { start / (start - end) };
        along.is_finite() && along >= t_min && along <= t_max
    }

    fn along(&self, ray: u32, origin: DVec3, direction: DVec3) -> Vec<Ordered> {
        // Both the box test and the face test use the line through these two points, so they agree.
        let target = origin + direction;
        let step = target - origin;
        self.bvh
            .leaves(|node| meets_box(node, origin, step))
            .filter_map(|order| self.meet(order, origin, target, step.length()))
            .map(|(order, mut hit)| {
                hit.ray = ray;
                Ordered { order, hit }
            })
            .collect()
    }

    #[allow(clippy::cast_possible_truncation)]
    fn meet(&self, order: u32, origin: DVec3, target: DVec3, length: f64) -> Option<(u32, Hit)> {
        let corners = self.triangles[order as usize].map(|i| self.positions[i as usize]);
        let [a, b, c] = corners.map(|p| Coord3D {
            x: f64::from(p[0]),
            y: f64::from(p[1]),
            z: f64::from(p[2]),
        });
        // The signs are exact, so neighbouring faces agree on a shared edge.
        let Sides {
            edges: weights,
            ends: [start, end],
        } = sides(coord(origin), coord(target), [a, b, c]);
        let inside = weights.iter().all(|&w| w >= 0.) || weights.iter().all(|&w| w <= 0.);
        let sum: f64 = weights.iter().sum();
        if !inside || sum == 0. {
            return None;
        }
        let along = if start == 0. { 0. } else { start / (start - end) };
        if along < 0. || !along.is_finite() {
            return None;
        }
        let weights = weights.map(|w| w / sum);
        let [pa, pb, pc] = corners.map(|p| DVec3::from(p.map(f64::from)));
        let point = pa * weights[0] + pb * weights[1] + pc * weights[2];
        let normal = (pb - pa).cross(pc - pa).normalize();
        Some((
            order,
            Hit {
                ray: 0,
                triangle_row: self.triangle_rows.as_ref().map_or(order, |rows| rows[order as usize]),
                barycentric: weights.map(|w| w as f32),
                point: point.as_vec3().to_array(),
                distance: (along * length) as f32,
                normal: normal.as_vec3().to_array(),
            },
        ))
    }
}

struct Ordered {
    order: u32,
    hit: Hit,
}

const fn coord(p: DVec3) -> Coord3D<f64> {
    Coord3D { x: p.x, y: p.y, z: p.z }
}

/// Whether the half line from `origin` along `step` meets the node's box. Boxes are widened slightly so rounding in
/// this test never drops a face the exact face test would hit.
fn meets_box(node: &BvhNode, origin: DVec3, step: DVec3) -> bool {
    meets_box_segment(node, origin, step, 0.0, f64::INFINITY)
}

fn meets_box_segment(node: &BvhNode, origin: DVec3, step: DVec3, t_min: f64, t_max: f64) -> bool {
    let (mins, maxs) = (node.mins(), node.maxs());
    let (mins, maxs) = (
        DVec3::new(mins.x.into(), mins.y.into(), mins.z.into()),
        DVec3::new(maxs.x.into(), maxs.y.into(), maxs.z.into()),
    );
    let pad = 1e-9 * (1. + mins.abs().max(maxs.abs()).max_element());
    let (mins, maxs) = (mins - pad, maxs + pad);
    let (mut near, mut far) = (t_min.max(0.0), t_max);
    for axis in 0..3 {
        let (o, s) = (origin[axis], step[axis]);
        if s == 0. {
            if o < mins[axis] || o > maxs[axis] {
                return false;
            }
            continue;
        }
        let (u, v) = ((mins[axis] - o) / s, (maxs[axis] - o) / s);
        near = near.max(u.min(v));
        far = far.min(u.max(v));
    }
    near <= far
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[allow(clippy::cast_precision_loss)]
fn unit_f64(bits: u64) -> f64 {
    ((bits >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

/// Duff et al. (2017) branchless orthonormal basis for a unit normal `n`.
fn orthonormal_basis(n: DVec3) -> (DVec3, DVec3) {
    let sign = 1.0_f64.copysign(n.z);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let t = DVec3::new((sign * n.x * n.x).mul_add(a, 1.0), sign * b, -sign * n.x);
    let bi = DVec3::new(b, (n.y * n.y).mul_add(a, sign), -n.y);
    (t, bi)
}

const GOLDEN_CONJ: f64 = 0.618_033_988_749_894_9;

/// Deterministic cosine-weighted hemisphere ambient occlusion baked per vertex in `[0, 1]`.
///
/// Casts `rays` stratified hemisphere rays per vertex up to `max_distance_m` against `positions`/`triangles`
/// merged with any optional external `occluder_positions`/`occluder_triangles`. Returns `1.0` when completely
/// unoccluded and `0.0` when completely occluded.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn bake_ao(
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    occluder_positions: &[[f32; 3]],
    occluder_triangles: &[[u32; 3]],
    rays: usize,
    max_distance_m: f64,
    seed: u64,
) -> Result<Vec<f32>, String> {
    if rays == 0 {
        return Err("rays must be >= 1".to_owned());
    }
    if !max_distance_m.is_finite() || max_distance_m <= 0.0 {
        return Err(format!("max_distance_m must be finite and > 0; got {max_distance_m}"));
    }
    if positions.is_empty() {
        return Ok(Vec::new());
    }

    let normals = vertex_normals(positions, triangles);

    let mut all_positions = Vec::with_capacity(positions.len() + occluder_positions.len());
    all_positions.extend_from_slice(positions);
    let occ_offset = u32::try_from(positions.len()).map_err(|_| "too many vertices".to_owned())?;
    all_positions.extend_from_slice(occluder_positions);

    let mut all_triangles = Vec::with_capacity(triangles.len() + occluder_triangles.len());
    all_triangles.extend_from_slice(triangles);
    for &[a, b, c] in occluder_triangles {
        all_triangles.push([a + occ_offset, b + occ_offset, c + occ_offset]);
    }
    let bvh = Rays::from_triangles(&all_positions, all_triangles, None)?;

    let inv_rays = 1.0 / (rays as f64);

    let ao: Vec<f32> = (0..positions.len())
        .into_par_iter()
        .map(|v| {
            let n = DVec3::from(normals[v].map(f64::from));
            let Some(n) = n.try_normalize() else {
                return 1.0_f32;
            };
            let p = DVec3::from(positions[v].map(f64::from));
            // Geometry-scale normal offset keeps concave/cavity origins strictly inside the mesh while
            // staying independent of max_distance_m (only clamping for sub-micron max_distance_m).
            let bias = (1e-6 * p.abs().max_element().max(1.0)).min(max_distance_m * 1e-2);
            let origin = p + n * bias;
            let (tangent, bitangent) = orthonormal_basis(n);

            let h1 = splitmix64(seed ^ (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let h2 = splitmix64(h1);
            let jitter_u = unit_f64(h1);
            let jitter_phi = unit_f64(h2);

            let mut unoccluded = 0_usize;
            for r in 0..rays {
                let u1 = (((r as f64) + jitter_u) * inv_rays).clamp(0.0, 1.0 - 1e-12);
                let u2 = ((r as f64).mul_add(GOLDEN_CONJ, jitter_phi)).fract();
                let sin_theta = u1.sqrt();
                let cos_theta = (1.0 - u1).sqrt();
                let phi = std::f64::consts::TAU * u2;
                let dir = tangent * (sin_theta * phi.cos()) + bitangent * (sin_theta * phi.sin()) + n * cos_theta;
                if !bvh.any_hit_within(origin, dir, 0.0, max_distance_m) {
                    unoccluded += 1;
                }
            }
            ((unoccluded as f64) * inv_rays).clamp(0.0, 1.0) as f32
        })
        .collect();
    Ok(ao)
}

/// Parallel columns of missed rays in base sampling order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Uncovered {
    pub vertex: Vec<u32>,
    pub position: Vec<[f32; 3]>,
    pub direction: Vec<[f32; 3]>,
}

/// Summary of read-only outward raycast coverage from a base surface onto covering geometry.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CoverageReport {
    pub total_count: usize,
    pub covered_count: usize,
    pub uncovered_count: usize,
    pub uncovered_ratio: f64,
    #[serde(skip)]
    pub uncovered: Uncovered,
    pub max_gap_pos: Option<[f32; 3]>,
    pub max_gap_distance_m: Option<f64>,
}

#[allow(clippy::cast_precision_loss)]
fn deepest_uncovered_gap(
    base_positions: &[[f32; 3]],
    uncovered: &[usize],
    cover_positions: &[[f32; 3]],
    cover_triangles: &[[u32; 3]],
) -> Result<(Option<[f32; 3]>, Option<f64>), String> {
    if uncovered.is_empty() {
        return Ok((None, Some(0.0)));
    }
    if cover_triangles.is_empty() {
        let centroid = uncovered.iter().fold(DVec3::ZERO, |acc, &v| {
            acc + DVec3::from(base_positions[v].map(f64::from))
        }) / (uncovered.len() as f64);
        let best_v = uncovered
            .iter()
            .copied()
            .min_by(|&a, &b| {
                let da = DVec3::from(base_positions[a].map(f64::from)).distance_squared(centroid);
                let db = DVec3::from(base_positions[b].map(f64::from)).distance_squared(centroid);
                da.total_cmp(&db).then(a.cmp(&b))
            })
            .expect("non-empty uncovered");
        return Ok((Some(base_positions[best_v]), None));
    }
    let verts_f64: Vec<DVec3> = cover_positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
    let trimesh = TriMesh::new(verts_f64, cover_triangles.to_vec())
        .map_err(|err| format!("failed to build cover TriMesh: {err}"))?;
    let dists: Vec<(usize, f64)> = uncovered
        .par_iter()
        .map(|&v| {
            let p = DVec3::from(base_positions[v].map(f64::from));
            (v, trimesh.distance_to_local_point(p, true))
        })
        .collect();
    let (best_v, best_d) = dists
        .into_iter()
        .max_by(|(va, da), (vb, db)| da.total_cmp(db).then(vb.cmp(va)))
        .expect("non-empty uncovered");
    Ok((Some(base_positions[best_v]), Some(best_d)))
}

/// Measure outward raycast coverage from base vertices onto covering triangles.
///
/// Casts outward rays from `base` vertices (optionally restricted to `sample_vertices`) up to
/// `max_distance_m` against `cover_positions`/`cover_triangles`, reporting uncovered ratio,
/// count, and the deepest uncovered gap position.
#[allow(clippy::cast_precision_loss)]
pub fn coverage_raycast(
    base_positions: &[[f32; 3]],
    base_triangles: &[[u32; 3]],
    sample_vertices: Option<&[u32]>,
    cover_positions: &[[f32; 3]],
    cover_triangles: &[[u32; 3]],
    max_distance_m: f64,
) -> Result<CoverageReport, String> {
    if !max_distance_m.is_finite() || max_distance_m < 0.0 {
        return Err(format!("max_distance_m must be finite and >= 0; got {max_distance_m}"));
    }
    let samples: Vec<usize> = match sample_vertices {
        Some(indices) => {
            for &idx in indices {
                if idx as usize >= base_positions.len() {
                    return Err(format!(
                        "sample vertex {idx} out of range for {} base vertices",
                        base_positions.len()
                    ));
                }
            }
            indices.iter().map(|&i| i as usize).collect()
        }
        None => (0..base_positions.len()).collect(),
    };
    let total_count = samples.len();
    if total_count == 0 {
        return Ok(CoverageReport {
            total_count: 0,
            covered_count: 0,
            uncovered_count: 0,
            uncovered_ratio: 0.0,
            uncovered: Uncovered::default(),
            max_gap_pos: None,
            max_gap_distance_m: None,
        });
    }

    let normals = vertex_normals(base_positions, base_triangles);
    let cover_rays = Rays::from_triangles(cover_positions, cover_triangles.to_vec(), None)?;
    let covered_flags: Vec<bool> = samples
        .par_iter()
        .map(|&v| {
            if cover_triangles.is_empty() {
                return false;
            }
            let Some(dir) = DVec3::from(normals[v].map(f64::from)).try_normalize() else {
                return false;
            };
            let origin = DVec3::from(base_positions[v].map(f64::from));
            cover_rays.any_hit_within(origin, dir, 0.0, max_distance_m)
        })
        .collect();

    let uncovered: Vec<usize> = samples
        .iter()
        .zip(covered_flags.iter())
        .filter_map(|(&v, &covered)| (!covered).then_some(v))
        .collect();
    let uncovered_count = uncovered.len();
    let covered_count = total_count - uncovered_count;
    let uncovered_ratio = (uncovered_count as f64) / (total_count as f64);
    let (max_gap_pos, max_gap_distance_m) =
        deepest_uncovered_gap(base_positions, &uncovered, cover_positions, cover_triangles)?;

    Ok(CoverageReport {
        total_count,
        covered_count,
        uncovered_count,
        uncovered_ratio,
        uncovered: Uncovered {
            vertex: uncovered
                .iter()
                .map(|&v| u32::try_from(v).expect("mesh vertex index fits u32"))
                .collect(),
            position: uncovered.iter().map(|&v| base_positions[v]).collect(),
            direction: uncovered.iter().map(|&v| normals[v]).collect(),
        },
        max_gap_pos,
        max_gap_distance_m,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_quad(z: f32, x0: f32, x1: f32, y0: f32, y1: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let pts = vec![[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        (pts, tris)
    }

    #[test]
    fn bake_ao_flat_plane_unoccluded_and_occluded_by_lid() {
        let (pts, tris) = flat_quad(0.0, 0.0, 1.0, 0.0, 1.0);
        let open_a = bake_ao(&pts, &tris, &[], &[], 32, 0.5, 42).expect("open AO");
        let open_b = bake_ao(&pts, &tris, &[], &[], 32, 0.5, 42).expect("deterministic AO");
        assert_eq!(open_a, open_b);
        assert!(open_a.iter().all(|&v| (v - 1.0).abs() < 1e-6), "open_a={open_a:?}");

        // Place a huge occluder plane directly above at z = 0.05 (well within max_distance_m = 0.5).
        let (lid_pts, lid_tris) = flat_quad(0.05, -10.0, 10.0, -10.0, 10.0);
        let closed = bake_ao(&pts, &tris, &lid_pts, &lid_tris, 32, 0.5, 42).expect("occluded AO");
        assert!(
            closed.iter().all(|&v| v < 0.1),
            "expected near-zero AO under lid, got {closed:?}"
        );

        // Beyond max_distance_m, the lid does not occlude.
        let far = bake_ao(&pts, &tris, &lid_pts, &lid_tris, 32, 0.02, 42).expect("far AO");
        assert!(far.iter().all(|&v| (v - 1.0).abs() < 1e-6), "far={far:?}");
    }

    #[test]
    fn bake_ao_thin_occluder_stays_occluded_independent_of_max_distance() {
        let (pts, tris) = flat_quad(0.0, 0.0, 1.0, 0.0, 1.0);
        let (lid_pts, lid_tris) = flat_quad(2e-5, -10.0, 10.0, -10.0, 10.0);
        let ao_short = bake_ao(&pts, &tris, &lid_pts, &lid_tris, 32, 0.1, 42).expect("0.1m AO");
        let ao_long = bake_ao(&pts, &tris, &lid_pts, &lid_tris, 32, 0.25, 42).expect("0.25m AO");
        assert!(
            ao_short.iter().all(|&v| v < 0.05),
            "expected near-zero AO at max_distance_m=0.1, got {ao_short:?}"
        );
        assert!(
            ao_long.iter().all(|&v| v < 0.05),
            "expected near-zero AO at max_distance_m=0.25, got {ao_long:?}"
        );
        assert_eq!(ao_short, ao_long);
    }

    #[test]
    fn bake_ao_occludes_concave_crease_and_sealed_inward_box() {
        // 90-degree L-shaped concave crease along x=0, z=0, y in [-2, 2]:
        // vertex 1 = (0, 0, 0) is an interior crease vertex; vertex 4 = (1.5, 0, 0) is mid-floor.
        let pts = vec![
            [0.0, -2.0, 0.0], // 0: crease -Y end
            [0.0, 0.0, 0.0],  // 1: interior crease vertex
            [0.0, 2.0, 0.0],  // 2: crease +Y end
            [1.5, -2.0, 0.0], // 3: floor -Y
            [1.5, 0.0, 0.0],  // 4: mid-floor interior
            [1.5, 2.0, 0.0],  // 5: floor +Y
            [3.0, -2.0, 0.0], // 6: floor outer -Y
            [3.0, 0.0, 0.0],  // 7: floor outer mid
            [3.0, 2.0, 0.0],  // 8: floor outer +Y
            [0.0, -2.0, 2.0], // 9: wall top -Y
            [0.0, 0.0, 2.0],  // 10: wall top mid
            [0.0, 2.0, 2.0],  // 11: wall top +Y
        ];
        let tris = vec![
            [0, 3, 4],
            [0, 4, 1],
            [1, 4, 5],
            [1, 5, 2],
            [3, 6, 7],
            [3, 7, 4],
            [4, 7, 8],
            [4, 8, 5],
            [0, 1, 10],
            [0, 10, 9],
            [1, 2, 11],
            [1, 11, 10],
        ];
        let ao = bake_ao(&pts, &tris, &[], &[], 128, 3.0, 7).expect("crease AO");
        let ao_crease = ao[1];
        let ao_floor = ao[4];
        assert!(
            ao_crease < 0.78 && ao_crease < ao_floor - 0.1,
            "interior 90-deg concave crease (~0.71) must be darker than mid-floor: crease={ao_crease}, floor={ao_floor}"
        );

        // Sealed inward-facing unit cube [0, 1]^3: every corner must have AO == 0.0.
        let cube_pts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        // Winding oriented inward so all vertex normals point into the interior.
        let cube_tris = vec![
            [0, 1, 2],
            [0, 2, 3], // z=0 (+Z)
            [4, 6, 5],
            [4, 7, 6], // z=1 (-Z)
            [0, 4, 5],
            [0, 5, 1], // y=0 (+Y)
            [3, 2, 6],
            [3, 6, 7], // y=1 (-Y)
            [0, 3, 7],
            [0, 7, 4], // x=0 (+X)
            [1, 5, 6],
            [1, 6, 2], // x=1 (-X)
        ];
        let cavity = bake_ao(&cube_pts, &cube_tris, &[], &[], 64, 3.0, 7).expect("cavity AO");
        assert!(
            cavity.iter().all(|&v| v == 0.0),
            "sealed inward-facing cavity must have AO == 0.0 everywhere, got {cavity:?}"
        );
    }

    #[test]
    fn coverage_raycast_reports_exact_ratio_and_deepest_gap() {
        // 3x1 grid of vertices along X = [0.0, 0.5, 1.0], Y in [0, 1], normal +Z.
        let base_pts = vec![
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        let base_tris = vec![[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]];

        // Cover only x in [-0.1, 0.25] at z = 0.02 -> vertices 0 and 3 covered, 1,2,4,5 uncovered.
        let (cover_pts, cover_tris) = flat_quad(0.02, -0.1, 0.25, -0.1, 1.1);
        let rep = coverage_raycast(&base_pts, &base_tris, None, &cover_pts, &cover_tris, 0.05).expect("coverage");
        assert_eq!(rep.total_count, 6);
        assert_eq!(rep.covered_count, 2);
        assert_eq!(rep.uncovered_count, 4);
        assert!((rep.uncovered_ratio - 4.0 / 6.0).abs() < 1e-12);
        let gap_pos = rep.max_gap_pos.expect("gap pos");
        assert!(
            (gap_pos[0] - 1.0).abs() < 1e-6,
            "deepest gap must be at x=1.0, got {gap_pos:?}"
        );
        assert!(rep.max_gap_distance_m.expect("gap dist") > 0.7);

        // Full cover -> uncovered_count == 0, max_gap_pos == None.
        let (full_pts, full_tris) = flat_quad(0.02, -0.1, 1.1, -0.1, 1.1);
        let full_rep = coverage_raycast(&base_pts, &base_tris, None, &full_pts, &full_tris, 0.05).expect("full");
        assert_eq!(full_rep.uncovered_count, 0);
        assert_eq!(full_rep.uncovered_ratio, 0.0);
        assert_eq!(full_rep.max_gap_pos, None);
    }
}
