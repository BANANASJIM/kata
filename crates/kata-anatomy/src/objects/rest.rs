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

/// A rest shape that moved by displacements turned back from a pose.
#[derive(Debug, Default)]
pub struct Turned {
    /// Rows that coincide with others in both coordinate sets where only point IDs could tell whether
    /// they are one material point. They turned on their own.
    pub unsure: Vec<u32>,
}

/// Move the rest shape by the edit from `before` to `after`, once. Says when it turned back from a pose.
///
/// A part at rest takes the new surface. On a posed part each displacement turns back through its
/// point's pose rotation. A rest shape the edit already set is left alone.
pub fn reshape_rest(before: &Mesh, after: &mut Mesh) -> Option<Turned> {
    let (Some(old), Some(new)) = (rest_rows(before), rest_rows(after)) else {
        return None;
    };
    if new != old || before.positions.len() != after.positions.len() || before.positions == after.positions {
        return None;
    }
    let mut turned = None;
    let values = if before.positions.as_flattened() == old {
        after.positions.as_flattened().to_vec()
    } else {
        let rest = points(old);
        let (turns, unsure) = rotations(before, &rest);
        turned = Some(Turned { unsure });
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

// Rotation of each material point's ring of edges from the rest shape to the pose. Rows that are copies
// of one material point, as at a seam, turn alike; separate pieces that touch keep their own turns.
fn rotations(mesh: &Mesh, rest: &[DVec3]) -> (Vec<DMat3>, Vec<u32>) {
    let posed: Vec<_> = mesh.positions.iter().map(|p| Vec3::from(*p).as_dvec3()).collect();
    let (twins, unsure) = material_points(mesh, rest);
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
    let turns = twins
        .iter()
        .map(|&t| {
            let m = sums[t as usize];
            if m == DMat3::ZERO {
                DMat3::IDENTITY
            } else {
                polar_rotation(m)
            }
        })
        .collect();
    (turns, unsure)
}

// One representative row per material point, and the rows left unsure. Stable point IDs name the points
// when the part has them. Without them, positions only nominate: rows welded at one position in both
// coordinate sets are one point only within a single fan of faces joined across edges that exactly two
// faces share. Pieces touching at a point, along an edge or over a face sit in different fans and stay
// apart, but a seam on such a contact looks the same, so those rows are reported.
fn material_points(mesh: &Mesh, rest: &[DVec3]) -> (Vec<u32>, Vec<u32>) {
    let rows = u32::try_from(rest.len()).expect("rows fit u32");
    if let Some(ids) = &mesh.point_ids {
        let mut first = HashMap::new();
        let points = (0..rows)
            .zip(ids.iter())
            .map(|(row, &id)| *first.entry(id).or_insert(row))
            .collect();
        return (points, Vec::new());
    }
    let mut first = HashMap::new();
    let welded: Vec<u32> = (0..rows)
        .map(|row| {
            let r = row as usize;
            let key = (
                // Adding zero turns -0 into 0, so equal coordinates weld whatever their sign bit.
                mesh.positions[r].map(|c| (c + 0.).to_bits()),
                rest[r].to_array().map(|c| (c + 0.).to_bits()),
            );
            *first.entry(key).or_insert(row)
        })
        .collect();
    let mut faces = HashMap::<[u32; 2], usize>::new();
    let mut corners = HashMap::<[u32; 2], Vec<u32>>::new();
    for face in mesh.indices.iter() {
        for k in 0..3 {
            let (a, b) = (welded[face[k] as usize], welded[face[(k + 1) % 3] as usize]);
            *faces.entry([a.min(b), a.max(b)]).or_default() += 1;
            for (at, row, other) in [(a, face[k], b), (b, face[(k + 1) % 3], a)] {
                corners.entry([at, other]).or_default().push(row);
            }
        }
    }
    let mut points: Vec<u32> = (0..rows).collect();
    for ([at, other], rows) in &corners {
        if faces[&[(*at).min(*other), (*at).max(*other)]] == 2 {
            for pair in rows.windows(2) {
                let (x, y) = (root(&mut points, pair[0]), root(&mut points, pair[1]));
                points[x as usize] = y;
            }
        }
    }
    let points: Vec<u32> = (0..rows).map(|row| root(&mut points, row)).collect();
    let mut point_of = HashMap::<u32, u32>::new();
    let mut split = std::collections::BTreeSet::new();
    for (&weld, &point) in welded.iter().zip(&points) {
        if *point_of.entry(weld).or_insert(point) != point {
            split.insert(weld);
        }
    }
    let unsure = (0..rows).filter(|&r| split.contains(&welded[r as usize])).collect();
    (points, unsure)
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
        assert!(reshape_rest(&before, &mut after).is_none());
        assert_eq!(rest_rows(&after), Some(after.positions.as_flattened()));
        assert!((measure(&after).volume_m3.expect("closed") - 8. / 6.).abs() < 1e-6);
        let again = after.clone();
        assert!(reshape_rest(&before, &mut after).is_none());
        assert_eq!(rest_rows(&after), rest_rows(&again));
    }

    #[test]
    fn posed_displacement_turns_back_into_the_rest_frame() {
        let quarter = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let posed = moved(&tetra(), |p| quarter * p);
        let mut edited = moved(&posed, |p| p + Vec3::Y * 0.1);
        assert!(reshape_rest(&posed, &mut edited).is_some());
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
        for ids in [true, false] {
            let mut split = tetra();
            let mut positions = split.positions.to_vec();
            positions.push(positions[3]);
            split.positions = positions.into();
            split.indices = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 4]].into();
            let mut rest = rest_rows(&tetra()).expect("rest").to_vec();
            rest.extend_from_slice(&[0., 0., 1.]);
            split.attributes.insert(REST.into(), Attribute::floats(3, rest));
            split.point_ids = ids.then(|| [1, 2, 3, 4, 4].into());
            let posed = moved(&split, |p| Vec3::new(0.3f32.mul_add(p.z, p.x), p.y, p.z));
            let mut edited = moved(&posed, |p| p + Vec3::X * 0.02);
            assert!(reshape_rest(&posed, &mut edited).is_some());
            let rows = rest_rows(&edited).expect("rest");
            assert_eq!(rows[9..12], rows[12..15], "ids={ids}");
        }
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

    // Two pieces of one part touching at a point, an edge or a face in both shapes, the second moved
    // in the pose by a turn or shear that keeps the contact in place.
    fn touching(contact: &str, ids: bool) -> Mesh {
        type Map = fn(Vec3) -> Vec3;
        let (place, pose): (Map, Map) = match contact {
            "point" => (|p| p * -0.5, |p| glam::Quat::from_rotation_z(1.) * p),
            "edge" => (
                |p| glam::Quat::from_rotation_x(std::f32::consts::PI) * p,
                |p| glam::Quat::from_rotation_x(1.) * p,
            ),
            _ => (
                |p| p * Vec3::new(1., 1., -1.),
                |p| Vec3::new(0.5f32.mul_add(p.z, p.x), p.y, p.z),
            ),
        };
        let one = tetra();
        let other: Vec<[f32; 3]> = one.positions.iter().map(|&p| place(p.into()).to_array()).collect();
        let mut positions = one.positions.to_vec();
        positions.extend(&other);
        let indices: Vec<[u32; 3]> = one
            .indices
            .iter()
            .copied()
            .chain(one.indices.iter().map(|f| f.map(|v| v + 4)))
            .collect();
        let mut rest = Mesh {
            positions: positions.into(),
            indices: indices.into(),
            point_ids: ids.then(|| [0, 1, 2, 3, 10, 11, 12, 13].into()),
            ..Mesh::default()
        };
        let rows = rest.positions.as_flattened().to_vec();
        rest.attributes.insert(REST.into(), Attribute::floats(3, rows));
        Mesh {
            positions: rest
                .positions
                .iter()
                .enumerate()
                .map(|(row, &p)| if row < 4 { p } else { pose(p.into()).to_array() })
                .collect(),
            ..rest
        }
    }

    // Rows 0..4 and 4..8 as their own parts.
    fn piece(mesh: &Mesh, second: bool) -> Mesh {
        let rows = if second { 4..8 } else { 0..4 };
        let mut part = Mesh {
            positions: mesh.positions[rows.clone()].to_vec().into(),
            indices: tetra().indices,
            ..Mesh::default()
        };
        let rest = &rest_rows(mesh).expect("rest")[3 * rows.start..3 * rows.end];
        part.attributes.insert(REST.into(), Attribute::floats(3, rest.to_vec()));
        part
    }

    #[test]
    fn touching_pieces_turn_as_if_apart() {
        for contact in ["point", "edge", "face"] {
            for ids in [false, true] {
                let posed = touching(contact, ids);
                let edit = |m: &Mesh| moved(m, |p| p + Vec3::Y * 0.1);
                let mut whole = edit(&posed);
                let turned = reshape_rest(&posed, &mut whole).expect("turned");
                assert_eq!(turned.unsure.is_empty(), ids, "{contact} ids={ids}");
                for second in [false, true] {
                    let alone = piece(&posed, second);
                    let mut apart = edit(&alone);
                    let _ = reshape_rest(&alone, &mut apart);
                    let got = piece(&whole, second);
                    for (a, b) in rest_rows(&got)
                        .expect("rest")
                        .iter()
                        .zip(rest_rows(&apart).expect("rest"))
                    {
                        assert!((a - b).abs() < 1e-6, "{contact} ids={ids} second={second}: {a} vs {b}");
                    }
                }
            }
        }
    }
}
