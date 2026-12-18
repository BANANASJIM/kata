//! Where a sliding point lands on its support. The landing is tracked from the captured triangle
//! by stepping only to neighbouring triangles that come closer, so a point cannot cross to the
//! far side of a fold. A nearer surface elsewhere is reported as a rival, never taken.
use crate::anchors::Sample;
use glam::{DQuat, Vec3};
use kata_lib::project::{Projector, triangle_weights};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Where a sliding point sat relative to its support when it was bound: the foot and normal of
/// its landing then, and its offset from that foot.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Reference {
    pub foot: [f32; 3],
    pub normal: [f32; 3],
}

/// The landing on a support: the foot, the face normal there, the face, and a nearer face on
/// another part of the surface with its distance, if there is one.
pub struct Landing {
    pub foot: Vec3,
    pub normal: Vec3,
    pub face: u32,
    pub rival: Option<(u32, f32)>,
}

struct Surface<'a> {
    mesh: &'a Mesh,
    faces: HashMap<(u64, u64), Vec<u32>>,
    keys: Vec<u64>,
    projector: Option<Projector>,
}

impl<'a> Surface<'a> {
    fn new(mesh: &'a Mesh) -> Self {
        let keys = mesh.point_keys().to_vec();
        let mut faces = HashMap::<_, Vec<u32>>::new();
        for (f, face) in mesh.indices.iter().enumerate() {
            let ids = face.map(|v| keys[v as usize]);
            for (a, b) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
                faces
                    .entry((a.min(b), a.max(b)))
                    .or_default()
                    .push(u32::try_from(f).expect("face count fits u32"));
            }
        }
        Self {
            projector: Projector::new(mesh, None).ok(),
            mesh,
            faces,
            keys,
        }
    }

    fn corners(&self, face: u32) -> [Vec3; 3] {
        self.mesh.indices[face as usize].map(|v| Vec3::from(self.mesh.positions[v as usize]))
    }

    fn closest(&self, face: u32, point: Vec3) -> (Vec3, f32) {
        let corners = self.corners(face);
        let w = triangle_weights(corners, point);
        let foot = corners[0] * w[0] + corners[1] * w[1] + corners[2] * w[2];
        (foot, foot.distance(point))
    }

    fn land(&self, start: u32, point: Vec3) -> Landing {
        let (mut foot, mut best) = self.closest(start, point);
        let mut face = start;
        loop {
            let ids = self.mesh.indices[face as usize].map(|v| self.keys[v as usize]);
            let next = [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])]
                .iter()
                .flat_map(|&(a, b)| &self.faces[&(a.min(b), a.max(b))])
                .filter(|&&g| g != face)
                .map(|&g| (g, self.closest(g, point)))
                .filter(|(_, (_, d))| *d < best)
                .min_by(|a, b| a.1.1.total_cmp(&b.1.1).then(a.0.cmp(&b.0)));
            let Some((g, (at, distance))) = next else { break };
            (face, foot, best) = (g, at, distance);
        }
        let [a, b, c] = self.corners(face);
        let rival = self.projector.as_ref().and_then(|p| {
            let hit = p.closest(point.to_array());
            let tolerance = 1e-6 * best.max(1e-3);
            (hit.distance + tolerance < best).then_some((hit.anchor.face, hit.distance))
        });
        Landing {
            foot,
            normal: (b - a).cross(c - a).normalize_or_zero(),
            face,
            rival,
        }
    }
}

/// Surfaces of the supports a follow reads, built once each.
#[derive(Default)]
pub struct Surfaces<'a>(HashMap<*const Mesh, Surface<'a>>);

impl<'a> Surfaces<'a> {
    pub fn land(&mut self, support: &'a Mesh, start: u32, point: Vec3) -> Landing {
        self.0
            .entry(std::ptr::from_ref(support))
            .or_insert_with(|| Surface::new(support))
            .land(start, point)
    }

    /// Where a sliding point should sit when it starts from `point`: on the landing, at the
    /// offset it had from its reference landing, turned with the surface normal.
    pub fn target(&mut self, support: &'a Mesh, sample: &Sample, captured: Vec3, point: Vec3) -> (Vec3, Landing) {
        let (foot, normal) = reference(sample);
        let landing = self.land(support, sample.anchor.face, point);
        let turn = DQuat::from_rotation_arc(normal.as_dvec3(), landing.normal.as_dvec3());
        let offset = (captured - foot).as_dvec3();
        ((landing.foot.as_dvec3() + turn * offset).as_vec3(), landing)
    }
}

/// The landing the point was bound against, or the captured triangle when none was recorded.
fn reference(sample: &Sample) -> (Vec3, Vec3) {
    if let Some(r) = sample.landed {
        return (r.foot.into(), r.normal.into());
    }
    let [a, b, c] = sample.rest.map(Vec3::from);
    let foot = a * sample.anchor.barycentric[0] + b * sample.anchor.barycentric[1] + c * sample.anchor.barycentric[2];
    (foot, (b - a).cross(c - a).normalize_or_zero())
}

/// The landing of `point` on `support` from the captured triangle, recorded when a connection
/// starts sliding, so binding or switching to slide does not move the point.
pub fn record(support: &Mesh, sample: &mut Sample, point: Vec3) {
    let landing = Surface::new(support).land(sample.anchor.face, point);
    sample.landed = Some(Reference {
        foot: landing.foot.to_array(),
        normal: landing.normal.to_array(),
    });
}
