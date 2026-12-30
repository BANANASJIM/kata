use glam::Vec3;
use kata_lib::project::closest_on_face;
use kata_model::{Anchor, Mesh};

// A strip cut can change the fan diagonal. A landmark can then fall on
// either half of any child polygon, regardless of its region parent.
pub(super) fn polygon_children(mesh: &Mesh, children: &mut [Vec<u32>]) {
    for face in mesh.polygons() {
        let group = &mut children[face.triangles];
        if group.len() > 1 {
            let all = group.concat();
            group.fill(all);
        }
    }
}

/// The new triangles as they lie on the old surface, before anything moved them.
pub(super) struct Unmoved<'a> {
    pub positions: &'a [[f32; 3]],
    pub indices: &'a [[u32; 3]],
}

impl Unmoved<'_> {
    fn corners(&self, face: u32) -> [Vec3; 3] {
        self.indices[face as usize].map(|row| Vec3::from(self.positions[row as usize]))
    }
}

pub(super) fn landmark(old: &Mesh, new: &Unmoved<'_>, children: &[Vec<u32>], anchor: Anchor) -> Option<Anchor> {
    let was = old.indices[anchor.face as usize].map(|row| Vec3::from(old.positions[row as usize]));
    let bits = |corner: Vec3| corner.to_array().map(f32::to_bits);
    let kept = children[anchor.face as usize].iter().find_map(|&child| {
        let barycentric = new.corners(child).map(|corner| {
            was.iter()
                .position(|&old| bits(old) == bits(corner))
                .map(|slot| anchor.barycentric[slot])
        });
        let [Some(a), Some(b), Some(c)] = barycentric else {
            return None;
        };
        Some(Anchor {
            face: child,
            barycentric: [a, b, c],
        })
    });
    if kept.is_some() {
        return kept;
    }
    let at = was
        .iter()
        .zip(anchor.barycentric)
        .map(|(&corner, weight)| corner * weight)
        .sum::<Vec3>();
    let all: Vec<u32> = (0..u32::try_from(new.indices.len()).expect("triangle counts fit u32")).collect();
    let candidates = Some(&children[anchor.face as usize])
        .filter(|faces| !faces.is_empty())
        .unwrap_or(&all);
    candidates
        .iter()
        .map(|&face| {
            let (point, weights) = closest_on_face(new.corners(face).map(Vec3::as_dvec3), at.as_dvec3());
            #[allow(clippy::cast_possible_truncation)]
            let barycentric = weights.map(|w| w as f32);
            (point.distance_squared(at.as_dvec3()), Anchor { face, barycentric })
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, anchor)| anchor)
}
