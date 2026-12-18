//! A shape edit moves a soft part's rest shape with its positions, and the size a solve starts from.
use super::material::REST;
use glam::{DMat3, DVec3, Vec3};
use kata_kernel::field::polar_rotation;
use kata_lib::mesh::position_remap;
use kata_model::{Attribute, Level, Mesh};
use serde::Serialize;
use std::collections::BTreeMap;

/// The stored rest coordinates, flattened, when they match the part's points.
#[must_use]
pub fn rest_rows(mesh: &Mesh) -> Option<&[f32]> {
    mesh.attributes
        .get(REST)
        .filter(|a| a.level == Level::Point && a.width == 3)
        .and_then(Attribute::as_floats)
        .filter(|v| v.len() == 3 * mesh.positions.len())
}

/// Move the rest shape by the edit from `before` to `after`, once.
///
/// A part at rest takes the new surface. On a posed part each displacement turns back through its
/// point's pose rotation. A rest shape the edit already set is left alone.
pub fn reshape_rest(before: &Mesh, after: &mut Mesh) {
    let (Some(old), Some(new)) = (rest_rows(before), rest_rows(after)) else {
        return;
    };
    if new != old || before.positions.len() != after.positions.len() || before.positions == after.positions {
        return;
    }
    let values = if before.positions.as_flattened() == old {
        after.positions.as_flattened().to_vec()
    } else {
        let rest: Vec<_> = old
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| Vec3::from(*p).as_dvec3())
            .collect();
        let turns = rotations(before, &rest);
        rest.iter()
            .zip(&turns)
            .zip(before.positions.iter().zip(after.positions.iter()))
            .flat_map(|((&r, turn), (&a, &b))| {
                let d = Vec3::from(b).as_dvec3() - Vec3::from(a).as_dvec3();
                (r + turn.transpose() * d).as_vec3().to_array()
            })
            .collect()
    };
    after.attributes.insert(REST.into(), Attribute::floats(3, values));
}

// Rotation of each point's ring of edges from the rest shape to the pose.
fn rotations(mesh: &Mesh, rest: &[DVec3]) -> Vec<DMat3> {
    let posed: Vec<_> = mesh.positions.iter().map(|p| Vec3::from(*p).as_dvec3()).collect();
    let mut sums = vec![DMat3::ZERO; posed.len()];
    for face in mesh.indices.iter() {
        for k in 0..3 {
            let [from, to] = [face[k], face[(k + 1) % 3]].map(|v| v as usize);
            let (edge, moved) = (rest[to] - rest[from], posed[to] - posed[from]);
            let pair = DMat3::from_cols(moved * edge.x, moved * edge.y, moved * edge.z);
            sums[from] += pair;
            sums[to] += pair;
        }
    }
    sums.into_iter()
        .map(|m| {
            if m == DMat3::ZERO {
                DMat3::IDENTITY
            } else {
                polar_rotation(m)
            }
        })
        .collect()
}

/// Size of the shape a solve starts from: the rest shape of a soft part, else its positions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Measures {
    /// Enclosed volume when every welded edge has exactly two faces.
    pub volume_m3: Option<f64>,
    /// Bounding box size along the model axes.
    pub extent_m: [f64; 3],
}

#[must_use]
pub fn measure(mesh: &Mesh) -> Measures {
    let points: Vec<DVec3> = rest_rows(mesh).map_or_else(
        || mesh.positions.iter().map(|p| Vec3::from(*p).as_dvec3()).collect(),
        |v| v.as_chunks::<3>().0.iter().map(|p| Vec3::from(*p).as_dvec3()).collect(),
    );
    let used = mesh.indices.as_flattened();
    let (low, high) = used
        .iter()
        .map(|&v| points[v as usize])
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p), hi.max(p))
        });
    let extent_m = if used.is_empty() {
        [0.; 3]
    } else {
        (high - low).to_array()
    };
    Measures {
        volume_m3: closed(mesh).then(|| crate::structure::volume(&points, &mesh.indices)),
        extent_m,
    }
}

fn closed(mesh: &Mesh) -> bool {
    let twins = position_remap(&mesh.positions);
    let mut edges = BTreeMap::<[u32; 2], usize>::new();
    for face in mesh.indices.iter() {
        let f = face.map(|v| twins[v as usize]);
        for k in 0..3 {
            let (a, b) = (f[k], f[(k + 1) % 3]);
            *edges.entry([a.min(b), a.max(b)]).or_default() += 1;
        }
    }
    !edges.is_empty() && edges.values().all(|&n| n == 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tetra() -> Mesh {
        let corners = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let mut mesh = Mesh {
            positions: corners.into(),
            indices: [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]].into(),
            ..Mesh::default()
        };
        mesh.attributes
            .insert(REST.into(), Attribute::floats(3, corners.as_flattened().to_vec()));
        mesh
    }

    fn moved(mesh: &Mesh, f: impl Fn(Vec3) -> Vec3) -> Mesh {
        Mesh {
            positions: mesh.positions.iter().map(|&p| f(p.into()).to_array()).collect(),
            ..mesh.clone()
        }
    }

    #[test]
    fn rest_takes_the_new_surface_and_measures_volume() {
        let before = tetra();
        assert!((measure(&before).volume_m3.expect("closed") - 1. / 6.).abs() < 1e-9);
        let mut after = moved(&before, |p| p * 2.);
        reshape_rest(&before, &mut after);
        assert_eq!(rest_rows(&after), Some(after.positions.as_flattened()));
        assert!((measure(&after).volume_m3.expect("closed") - 8. / 6.).abs() < 1e-6);
        let again = after.clone();
        reshape_rest(&before, &mut after);
        assert_eq!(rest_rows(&after), rest_rows(&again));
    }

    #[test]
    fn posed_displacement_turns_back_into_the_rest_frame() {
        let quarter = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let posed = moved(&tetra(), |p| quarter * p);
        let mut edited = moved(&posed, |p| p + Vec3::Y * 0.1);
        reshape_rest(&posed, &mut edited);
        for (r, c) in rest_rows(&edited)
            .expect("rest")
            .as_chunks::<3>()
            .0
            .iter()
            .zip(tetra().positions.iter())
        {
            assert!((Vec3::from(*r) - Vec3::from(*c)).abs_diff_eq(Vec3::X * 0.1, 1e-6));
        }
    }

    #[test]
    fn open_surface_has_no_volume() {
        let mut mesh = tetra();
        mesh.indices = [[0, 2, 1], [0, 1, 3]].into();
        assert_eq!(measure(&mesh).volume_m3, None);
    }
}
