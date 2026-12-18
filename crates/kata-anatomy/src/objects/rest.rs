//! A shape edit moves a soft part's rest shape with its positions, and the size a solve starts from.
use super::material::REST;
use glam::{DMat3, DVec3, Vec3};
use kata_kernel::field::polar_rotation;
use kata_lib::mesh::position_remap;
use kata_model::{Attribute, Level, Mesh};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

/// The stored rest coordinates, flattened, when they match the part's points.
#[must_use]
pub fn rest_rows(mesh: &Mesh) -> Option<&[f32]> {
    mesh.attributes
        .get(REST)
        .filter(|a| a.level == Level::Point && a.width == 3)
        .and_then(Attribute::as_floats)
        .filter(|v| v.len() == 3 * mesh.positions.len())
}

/// Move the rest shape by the edit from `before` to `after`, once. Returns whether it turned back from a pose.
///
/// A part at rest takes the new surface. On a posed part each displacement turns back through its
/// point's pose rotation. A rest shape the edit already set is left alone.
pub fn reshape_rest(before: &Mesh, after: &mut Mesh) -> bool {
    let (Some(old), Some(new)) = (rest_rows(before), rest_rows(after)) else {
        return false;
    };
    if new != old || before.positions.len() != after.positions.len() || before.positions == after.positions {
        return false;
    }
    let turned = before.positions.as_flattened() != old;
    let values = if turned {
        let rest = points(old);
        let turns = rotations(before, &rest);
        rest.iter()
            .zip(&turns)
            .zip(before.positions.iter().zip(after.positions.iter()))
            .flat_map(|((&r, turn), (&a, &b))| {
                let d = Vec3::from(b).as_dvec3() - Vec3::from(a).as_dvec3();
                (r + turn.transpose() * d).as_vec3().to_array()
            })
            .collect()
    } else {
        after.positions.as_flattened().to_vec()
    };
    after.attributes.insert(REST.into(), Attribute::floats(3, values));
    turned
}

/// Copy the rest rows of `source` onto `mesh`, as (row in mesh, row in source) pairs.
pub fn hold_rest(mesh: &mut Mesh, source: &Mesh, pairs: &[(usize, usize)]) {
    let (Some(kept), Some(rows)) = (rest_rows(source), rest_rows(mesh)) else {
        return;
    };
    let mut values = rows.to_vec();
    for &(to, from) in pairs {
        values[3 * to..3 * to + 3].copy_from_slice(&kept[3 * from..3 * from + 3]);
    }
    mesh.attributes.insert(REST.into(), Attribute::floats(3, values));
}

fn points(rows: &[f32]) -> Vec<DVec3> {
    rows.as_chunks::<3>()
        .0
        .iter()
        .map(|p| Vec3::from(*p).as_dvec3())
        .collect()
}

// Rotation of each material point's ring of edges from the rest shape to the pose. Rows split at a
// seam share one rotation, so the two sides of the seam move alike.
fn rotations(mesh: &Mesh, rest: &[DVec3]) -> Vec<DMat3> {
    let posed: Vec<_> = mesh.positions.iter().map(|p| Vec3::from(*p).as_dvec3()).collect();
    let twins = seam_copies(mesh, rest);
    let mut sums = vec![DMat3::ZERO; posed.len()];
    for face in mesh.indices.iter() {
        for k in 0..3 {
            let [from, to] = [face[k], face[(k + 1) % 3]].map(|v| v as usize);
            let (edge, moved) = (rest[to] - rest[from], posed[to] - posed[from]);
            let pair = DMat3::from_cols(moved * edge.x, moved * edge.y, moved * edge.z);
            sums[twins[from] as usize] += pair;
            sums[twins[to] as usize] += pair;
        }
    }
    twins
        .iter()
        .map(|&t| {
            let m = sums[t as usize];
            if m == DMat3::ZERO {
                DMat3::IDENTITY
            } else {
                polar_rotation(m)
            }
        })
        .collect()
}

// One representative row per material point. Seam copies agree in both coordinate sets and in any
// stable ID, and lie on an edge that is also split there. Points that only touch at a corner stay apart.
fn seam_copies(mesh: &Mesh, rest: &[DVec3]) -> Vec<u32> {
    let rows = u32::try_from(rest.len()).expect("rows fit u32");
    let mut first = HashMap::new();
    let welded: Vec<u32> = (0..rows)
        .map(|row| {
            let r = row as usize;
            let id = mesh.point_ids.as_ref().map(|ids| ids[r]);
            let key = (
                mesh.positions[r].map(f32::to_bits),
                rest[r].to_array().map(f64::to_bits),
                id,
            );
            *first.entry(key).or_insert(row)
        })
        .collect();
    let mut edges = HashMap::<[u32; 2], [u32; 2]>::new();
    let mut copies: Vec<u32> = (0..rows).collect();
    for face in mesh.indices.iter() {
        for k in 0..3 {
            let (mut a, mut b) = (face[k], face[(k + 1) % 3]);
            if welded[a as usize] > welded[b as usize] {
                (a, b) = (b, a);
            }
            let seen = *edges.entry([welded[a as usize], welded[b as usize]]).or_insert([a, b]);
            for (x, y) in [(seen[0], a), (seen[1], b)] {
                let (x, y) = (root(&mut copies, x), root(&mut copies, y));
                copies[x as usize] = y;
            }
        }
    }
    (0..rows).map(|row| root(&mut copies, row)).collect()
}

/// Size of the shape a solve starts from: the rest shape of a soft part, else its positions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Measures {
    /// Sum of the volumes of the closed shells, each welded and facing outward.
    pub volume_m3: Option<f64>,
    /// Why the volume could not be measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unmeasured: Option<&'static str>,
    /// Bounding box size along the model axes.
    pub extent_m: [f64; 3],
}

#[must_use]
pub fn measure(mesh: &Mesh) -> Measures {
    let rows: Vec<[f32; 3]> =
        rest_rows(mesh).map_or_else(|| mesh.positions.to_vec(), |v| v.as_chunks::<3>().0.to_vec());
    let points: Vec<DVec3> = rows.iter().map(|p| Vec3::from(*p).as_dvec3()).collect();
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
    let (volume_m3, unmeasured) = match volume(&rows, &points, &mesh.indices) {
        Ok(v) => (Some(v), None),
        Err(why) => (None, Some(why)),
    };
    Measures {
        volume_m3,
        unmeasured,
        extent_m,
    }
}

// Weld the measured coordinates, require every directed edge to meet its reverse exactly once, and
// add the shells, each of which has to face outward.
fn volume(rows: &[[f32; 3]], points: &[DVec3], faces: &[[u32; 3]]) -> Result<f64, &'static str> {
    if faces.is_empty() {
        return Err("no faces");
    }
    let twins = position_remap(rows);
    let welded: Vec<[u32; 3]> = faces.iter().map(|f| f.map(|v| twins[v as usize])).collect();
    let mut edges = BTreeMap::<[u32; 2], (usize, usize)>::new();
    for f in &welded {
        if f[0] == f[1] || f[1] == f[2] || f[2] == f[0] {
            return Err("a triangle collapses where welded points meet");
        }
        for k in 0..3 {
            edges.entry([f[k], f[(k + 1) % 3]]).or_default().0 += 1;
        }
    }
    for f in &welded {
        for k in 0..3 {
            edges.entry([f[(k + 1) % 3], f[k]]).or_default().1 += 1;
        }
    }
    if edges.values().any(|&(ahead, back)| ahead != 1 || back != 1) {
        return Err("not a closed surface with consistently oriented triangles: every edge needs one face each way");
    }
    // Shells are faces joined across edges. Shells that only touch at a point stay apart.
    let mut shell: Vec<u32> = (0..u32::try_from(welded.len()).expect("faces fit u32")).collect();
    let mut owner = BTreeMap::<[u32; 2], u32>::new();
    for (face, f) in (0_u32..).zip(&welded) {
        for k in 0..3 {
            let (a, b) = (f[k], f[(k + 1) % 3]);
            if let Some(&other) = owner.get(&[b, a]) {
                let (x, y) = (root(&mut shell, face), root(&mut shell, other));
                shell[x as usize] = y;
            } else {
                owner.insert([a, b], face);
            }
        }
    }
    let corners = f64::from(u32::try_from(3 * welded.len()).expect("faces fit u32"));
    let center = welded.iter().flatten().map(|&v| points[v as usize]).sum::<DVec3>() / corners;
    let mut shells = BTreeMap::<u32, f64>::new();
    for (index, face) in (0_u32..).zip(faces) {
        let [a, b, c] = face.map(|i| points[i as usize] - center);
        *shells.entry(root(&mut shell, index)).or_default() += a.dot(b.cross(c)) / 6.;
    }
    if shells.values().any(|&v| v <= 0.) {
        return Err("a shell faces inward or encloses nothing: flip its triangles");
    }
    Ok(shells.values().sum())
}

const fn root(shell: &mut [u32], v: u32) -> u32 {
    let mut r = v;
    while shell[r as usize] != r {
        r = shell[r as usize];
    }
    shell[v as usize] = r;
    r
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
        assert!(!reshape_rest(&before, &mut after));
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
        assert!(reshape_rest(&posed, &mut edited));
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
    fn open_flipped_or_inward_surfaces_have_no_volume() {
        let mut open = tetra();
        open.indices = [[0, 2, 1], [0, 1, 3]].into();
        let mut flipped = tetra();
        flipped.indices = [[0, 1, 2], [0, 1, 3], [0, 3, 2], [1, 2, 3]].into();
        let mut inward = tetra();
        inward.indices = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]].into();
        for mesh in [open, flipped, inward] {
            let m = measure(&mesh);
            assert_eq!(m.volume_m3, None);
            assert!(m.unmeasured.is_some());
        }
    }

    #[test]
    fn volume_welds_the_measured_rest_shape_and_ignores_translation() {
        let mut split = tetra();
        let mut positions = split.positions.to_vec();
        positions.push(positions[3]);
        split.positions = positions.into();
        split.indices = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 4]].into();
        let mut rest = rest_rows(&tetra()).expect("rest").to_vec();
        rest.extend_from_slice(&[0., 0., 1.]);
        split.attributes.insert(REST.into(), Attribute::floats(3, rest.clone()));
        let far = moved(&split, |p| p + Vec3::Y * 2.);
        assert!((measure(&far).volume_m3.expect("closed") - 1. / 6.).abs() < 1e-9);
        rest[12] = 0.01;
        split.attributes.insert(REST.into(), Attribute::floats(3, rest));
        assert_eq!(measure(&split).volume_m3, None);
    }

    #[test]
    fn rows_split_at_a_seam_turn_alike() {
        let mut split = tetra();
        let mut positions = split.positions.to_vec();
        positions.push(positions[3]);
        split.positions = positions.into();
        split.indices = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 4]].into();
        let mut rest = rest_rows(&tetra()).expect("rest").to_vec();
        rest.extend_from_slice(&[0., 0., 1.]);
        split.attributes.insert(REST.into(), Attribute::floats(3, rest));
        let posed = moved(&split, |p| Vec3::new(0.3f32.mul_add(p.z, p.x), p.y, p.z));
        let mut edited = moved(&posed, |p| p + Vec3::X * 0.02);
        assert!(reshape_rest(&posed, &mut edited));
        let rows = rest_rows(&edited).expect("rest");
        assert_eq!(rows[9..12], rows[12..15]);
    }

    fn pair(gap: f32, inner_outward: bool) -> Mesh {
        let big = tetra();
        let small: Vec<[f32; 3]> = big
            .positions
            .iter()
            .map(|p| (Vec3::from(*p) * -0.5 - Vec3::X * gap).to_array())
            .collect();
        let mut positions = big.positions.to_vec();
        positions.extend(small);
        let mut indices = big.indices.to_vec();
        indices.extend(big.indices.iter().map(|f| {
            let g = f.map(|v| v + 4);
            // The point reflection turns the copied faces inward unless their order flips.
            if inner_outward { [g[0], g[2], g[1]] } else { g }
        }));
        let rows = positions.as_flattened().to_vec();
        let mut mesh = Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        };
        mesh.attributes.insert(REST.into(), Attribute::floats(3, rows));
        mesh
    }

    #[test]
    fn shells_touching_at_a_point_are_measured_apart() {
        for gap in [1e-3, 0.] {
            assert_eq!(measure(&pair(gap, false)).volume_m3, None);
            let both = measure(&pair(gap, true)).volume_m3.expect("two outward shells");
            assert!((both - 1.125 / 6.).abs() < 1e-6);
        }
    }

    #[test]
    fn distinct_points_that_touch_in_the_pose_turn_apart() {
        let quarter = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let rest = pair(1., true);
        let posed = moved(&rest, |p| if p.x < -0.5 { quarter * (p + Vec3::X) } else { p });
        let mut edited = moved(&posed, |p| p + Vec3::Y * 0.1);
        assert!(reshape_rest(&posed, &mut edited));
        let rows = rest_rows(&edited).expect("rest").as_chunks::<3>().0.to_vec();
        for (row, (now, was)) in rows
            .iter()
            .zip(rest_rows(&rest).expect("rest").as_chunks::<3>().0)
            .enumerate()
        {
            let shift = Vec3::from(*now) - Vec3::from(*was);
            let expected = if row < 4 { Vec3::Y * 0.1 } else { Vec3::X * 0.1 };
            assert!(shift.abs_diff_eq(expected, 1e-5), "row {row}: {shift}");
        }
    }

    #[test]
    fn corners_that_touch_in_both_shapes_turn_apart() {
        let turn = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_3);
        let rest = pair(0., true);
        let posed = moved(&rest, |p| if p.min_element() < 0. { turn * p } else { p });
        let mut edited = moved(&posed, |p| p + Vec3::Y * 0.1);
        assert!(reshape_rest(&posed, &mut edited));
        let now = rest_rows(&edited).expect("rest").as_chunks::<3>().0.to_vec();
        let was = rest_rows(&rest).expect("rest").as_chunks::<3>().0.to_vec();
        let shift = |row: usize| Vec3::from(now[row]) - Vec3::from(was[row]);
        assert!(shift(0).abs_diff_eq(Vec3::Y * 0.1, 1e-5), "{}", shift(0));
        assert!(
            shift(4).abs_diff_eq(turn.inverse() * Vec3::Y * 0.1, 1e-5),
            "{}",
            shift(4)
        );
    }
}
