use glam::{DVec3, Vec3};
use kata_lib::mesh::{position_remap, vertex_normals};
use kata_lib::project::{Projection, Projector, selection};
use kata_model::Mesh;
use std::collections::{BTreeMap, BTreeSet};

const OPEN_RIM_TANGENT_TOL: f64 = 1e-4;
const BARY_EDGE_EPS: f32 = 1e-5;

pub(super) struct SupportSurface<'a> {
    pub(super) mesh: &'a Mesh,
    pub(super) projector: Projector,
    remap: Vec<u32>,
    smooth_normals: Vec<DVec3>,
    pub(super) selected_tris: Vec<[u32; 3]>,
    pub(super) selected_face_map: Option<Vec<u32>>,
    boundary_edges: BTreeSet<[u32; 2]>,
    boundary_verts: BTreeSet<u32>,
    open_region: bool,
}

impl<'a> SupportSurface<'a> {
    pub(super) fn new(support: &'a Mesh, support_region: Option<&str>) -> Result<Self, String> {
        let (selected_tris, face_map) = selection(support, support_region)?;
        let projector = Projector::from_triangles(&support.positions, selected_tris.clone(), face_map.clone())?;
        let raw = vertex_normals(&support.positions, &support.indices);
        let remap = position_remap(&support.positions);
        let mut accum = vec![DVec3::ZERO; support.positions.len()];
        for (i, &n) in raw.iter().enumerate() {
            accum[remap[i] as usize] += Vec3::from(n).as_dvec3();
        }
        let smooth_normals = remap
            .iter()
            .map(|&r| accum[r as usize].try_normalize().unwrap_or(DVec3::ZERO))
            .collect();
        let mut edge_counts: BTreeMap<[u32; 2], u32> = BTreeMap::new();
        for face in &selected_tris {
            let [v0, v1, v2] = face.map(|idx| remap[idx as usize]);
            for [e0, e1] in [[v0, v1], [v1, v2], [v2, v0]] {
                if e0 != e1 {
                    *edge_counts.entry([e0.min(e1), e0.max(e1)]).or_insert(0) += 1;
                }
            }
        }
        let boundary_edges: BTreeSet<[u32; 2]> = edge_counts
            .into_iter()
            .filter_map(|(key, count)| (count == 1).then_some(key))
            .collect();
        let boundary_verts: BTreeSet<u32> = boundary_edges.iter().flat_map(|&[e0, e1]| [e0, e1]).collect();
        let open_region = !projector.is_closed();
        Ok(Self {
            mesh: support,
            projector,
            remap,
            smooth_normals,
            selected_tris,
            selected_face_map: face_map.map(|c| c.to_vec()),
            boundary_edges,
            boundary_verts,
            open_region,
        })
    }

    fn hit_on_open_rim(&self, hit: &Projection) -> bool {
        let tri = self.mesh.indices[hit.anchor.face as usize];
        let canon = tri.map(|idx| self.remap[idx as usize]);
        let bary = hit.anchor.barycentric;
        let active: [bool; 3] = bary.map(|w| w > BARY_EDGE_EPS);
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

    pub(super) fn smooth_normal_at(&self, hit: &Projection, face_normal: Option<Vec3>) -> DVec3 {
        let tri = self.mesh.indices[hit.anchor.face as usize];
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

    pub(super) fn project_target(&self, pos: [f32; 3], offset_m: f64) -> (DVec3, DVec3) {
        let (hit, face_n) = self.projector.oriented(pos);
        let n_smooth = self.smooth_normal_at(&hit, face_n);
        let target = Vec3::from(hit.point).as_dvec3() + n_smooth * offset_m;
        (target, n_smooth)
    }

    /// Returns `(signed_distance, foot, smooth_normal)` or `None` when the point lies laterally past an open rim.
    pub(super) fn signed_clearance(&self, point: DVec3) -> Option<(f64, DVec3, DVec3)> {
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
}
