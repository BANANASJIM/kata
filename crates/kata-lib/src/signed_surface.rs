//! Smooth-normal surface projection and signed clearance queries for closed or open triangle meshes.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec3, Vec3};
use kata_model::{Column, Mesh};

use crate::bvh::Aabb;
use crate::mesh::{position_remap, vertex_normals};
use crate::project::{Projection, Projector, selection};

const OPEN_RIM_TANGENT_TOL: f64 = 1e-4;
const BARY_EDGE_EPS: f32 = 1e-5;

fn closed_signed_volume(positions: &[[f32; 3]], indices: &[[u32; 3]], origin: DVec3) -> f64 {
    indices.iter().fold(0.0_f64, |acc, &[a, b, c]| {
        let pa = Vec3::from(positions[a as usize]).as_dvec3() - origin;
        let pb = Vec3::from(positions[b as usize]).as_dvec3() - origin;
        let pc = Vec3::from(positions[c as usize]).as_dvec3() - origin;
        acc + pa.dot(pb.cross(pc)) / 6.0
    })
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
}

/// Selected subset of a mesh prepared as a [`SignedSurface`].
pub struct RegionSurface {
    pub surface: SignedSurface,
    pub selected_tris: Vec<[u32; 3]>,
    pub selected_face_map: Option<Vec<u32>>,
}

impl SignedSurface {
    /// Builds an obstacle surface from `mesh`, flipping inward-wound closed meshes and returning its padded query AABB.
    pub(crate) fn from_obstacle(mesh: &Mesh, aabb_pad: f64) -> Result<Option<(Self, Aabb)>, String> {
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

        let bounds = Aabb::from_points(
            indices
                .iter()
                .flatten()
                .map(|&idx| Vec3::from(mesh.positions[idx as usize]).as_dvec3()),
        );
        let center = (bounds.min + bounds.max) * 0.5;
        let mut projector = Projector::from_triangles(&mesh.positions, indices.clone(), None)?;
        if projector.is_closed() && closed_signed_volume(&mesh.positions, &indices, center) < 0.0 {
            for tri in &mut indices {
                tri.swap(1, 2);
            }
            projector = Projector::from_triangles(&mesh.positions, indices.clone(), None)?;
        }

        let (remap, smooth_normals) = welded_smooth_normals(&mesh.positions, &indices);
        let open_region = !projector.is_closed();
        let (boundary_edges, boundary_verts) = open_boundary(&indices, &remap, open_region);
        let query_aabb = bounds.padded(aabb_pad);

        Ok(Some((
            Self {
                projector,
                hit_indices: indices.into(),
                remap,
                smooth_normals,
                boundary_edges,
                boundary_verts,
                open_region,
            },
            query_aabb,
        )))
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
        let (hit, face_n) = self.projector.oriented(point.as_vec3().to_array());
        let foot = Vec3::from(hit.point).as_dvec3();
        let n_smooth = self.smooth_normal_at(&hit, face_n);
        if let Some(sd) = hit.signed_distance {
            return Some((f64::from(sd), foot, n_smooth));
        }
        let diff = point - foot;
        let normal_comp = diff.dot(n_smooth);
        if self.open_region && self.hit_on_open_rim(&hit) {
            let tang_smooth = (diff - n_smooth * normal_comp).length();
            let tang_geo = face_n.map_or(tang_smooth, |gn| {
                let g = gn.as_dvec3();
                (diff - g * diff.dot(g)).length()
            });
            if tang_smooth.min(tang_geo) > OPEN_RIM_TANGENT_TOL {
                return None;
            }
        }
        Some((normal_comp, foot, n_smooth))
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
}
