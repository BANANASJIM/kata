use glam::Vec3;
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
            let barycentric = closest(new.corners(face), at);
            let point = new
                .corners(face)
                .iter()
                .zip(barycentric)
                .map(|(&corner, weight)| corner * weight)
                .sum::<Vec3>();
            (point.distance_squared(at), Anchor { face, barycentric })
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, anchor)| anchor)
}

/// Barycentric weights of the point of triangle `[a, b, c]` closest to `p` (Ericson, Real-Time Collision Detection 5.1.5).
#[allow(clippy::many_single_char_names)]
fn closest([a, b, c]: [Vec3; 3], p: Vec3) -> [f32; 3] {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1.mul_add(d4, -(d3 * d2));
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [1.0 - v, v, 0.0];
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5.mul_add(d2, -(d1 * d6));
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [1.0 - w, 0.0, w];
    }
    let va = d3.mul_add(d6, -(d5 * d4));
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0.0, 1.0 - w, w];
    }
    let total = va + vb + vc;
    if total == 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let (v, w) = (vb / total, vc / total);
    [1.0 - v - w, v, w]
}
