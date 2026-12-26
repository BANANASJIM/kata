use std::collections::{BTreeMap, BTreeSet};

use kata_kernel::resample::{Placement, Stencil, resample};
use kata_model::{Anchor, Attribute, Carry, Level, Mesh, Morph, Values};

const TOLERANCE: f32 = 1e-6;

fn seamed() -> Mesh {
    Mesh {
        positions: [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
        .into(),
        indices: [[0, 1, 2], [4, 5, 3]].into(),
        uvs: Some([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 1.0], [1.0, 0.5]].into()),
        ..Mesh::default()
    }
}

#[test]
fn keep_id_follows_placed_ids_even_when_a_new_point_copies_an_old_row() {
    let high = u64::MAX - 1;
    let mesh = Mesh {
        positions: [[0.; 3], [1., 0., 0.], [0., 1., 0.]].into(),
        point_ids: Some([high, 10, 20].into()),
        attributes: BTreeMap::from([(
            "corner_sharpness".into(),
            Attribute {
                carry: Carry::KeepId,
                ..Attribute::floats(1, [2.5, 1., 3.])
            },
        )]),
        ..Mesh::default()
    };
    let stencil = Stencil {
        placement: Some(Placement {
            point_ids: [20, high, 30].into(),
            positions: mesh.positions.clone(),
        }),
        rows: vec![vec![(0, 1.)], vec![(0, 0.25), (1, 0.75)], vec![(2, 1.)]],
        ..Stencil::default()
    };
    let out = resample(&mesh, &stencil).expect("resample");
    assert_eq!(out.dropped, Vec::<String>::new());
    let sharpness = &out.mesh.attributes["corner_sharpness"];
    assert_eq!(sharpness.carry, Carry::KeepId);
    assert_eq!(sharpness.as_floats(), Some(&[3., 2.5, 0.][..]));
}

#[test]
fn keep_id_checks_entire_split_rows_before_selecting_a_copy() {
    let mut mesh = seamed();
    mesh.point_ids = Some([10, u64::MAX, 12, 13, 12, u64::MAX].into());
    let stencil = Stencil::select(&mesh, &[0, 1, 2, 3], [[0, 1, 2], [2, 1, 3]].into());
    mesh.attributes.insert(
        "pair".into(),
        Attribute {
            level: Level::Point,
            carry: Carry::KeepId,
            width: 2,
            values: Values::I32([0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 1, 3].into()),
            edges: None,
        },
    );
    let error = mesh.validate().expect_err("conflicting split copies");
    assert!(error.contains("pair"));
    assert!(error.contains(&u64::MAX.to_string()));
    assert_eq!(resample(&mesh, &stencil).expect_err("missing agreement"), error);
}

#[test]
fn selecting_rows_keeps_every_column_bit_for_bit_and_every_id() {
    let mut mesh = seamed();
    mesh.positions = [
        [0.0; 3],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [9.0; 3],
        [1.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
    ]
    .into();
    mesh.indices = [[0, 1, 2], [2, 1, 4], [1, 5, 4]].into();
    mesh.regions = BTreeMap::from([("r".into(), [2, 0].into())]);
    mesh.landmarks = BTreeMap::from([(
        "l".into(),
        Anchor {
            face: 1,
            barycentric: [0.2, 0.3, 0.5],
        },
    )]);
    mesh.attributes = BTreeMap::from([
        ("_a".into(), Attribute::floats(1, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])),
        (
            "id".into(),
            Attribute {
                level: Level::Face,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32([7, 8, 9].into()),
                edges: None,
            },
        ),
    ]);
    let kept = [0, 1, 2, 4, 5];
    let indices = [[0, 1, 2], [2, 1, 3], [1, 4, 3]].into();
    let out = resample(&mesh, &Stencil::select(&mesh, &kept, indices)).expect("selection");
    assert_eq!(out.dropped, Vec::<String>::new());
    let out = out.mesh;
    let old = mesh.point_keys();
    assert_eq!(*out.point_keys(), kept.map(|row| old[row as usize]));
    assert_eq!(out.face_ids, None);
    assert_eq!(out.regions, mesh.regions);
    assert_eq!(out.landmarks, mesh.landmarks);
    assert_eq!(out.attributes["id"], mesh.attributes["id"]);
    assert_eq!(out.attributes["_a"].as_floats(), Some(&[0.0, 1.0, 2.0, 4.0, 5.0][..]));
    assert_eq!(out.uvs.as_deref().map(<[_]>::len), Some(5));
}

/// A cube cage, one UV square per face, so every corner is a seam with three copies.
struct Cube {
    mesh: Mesh,
    /// The four rows of each face, counterclockwise from outside.
    faces: Vec<[u32; 4]>,
}

fn cube() -> Cube {
    let corner = |i: usize| [i & 1, (i >> 1) & 1, (i >> 2) & 1].map(|bit| if bit == 1 { 1.0 } else { -1.0 });
    let quads: [[usize; 4]; 6] = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let mut positions = Vec::new();
    let (mut uvs, mut point_ids, mut joints, mut weights, mut faces, mut indices) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (face, quad) in quads.iter().enumerate() {
        let start = u32::try_from(positions.len()).expect("small");
        for (k, &point) in quad.iter().enumerate() {
            positions.push(corner(point));
            let offset = f32::from(u8::try_from(face).expect("six faces")) * 2.0;
            uvs.push([offset + [0.0, 1.0, 1.0, 0.0][k], [0.0, 0.0, 1.0, 1.0][k]]);
            point_ids.push(100 + point as u64);
            joints.push([u16::try_from(point % 3).expect("small"), 7, 0, 0]);
            weights.push([0.75, 0.25, 0.0, 0.0]);
        }
        let rows = [start, start + 1, start + 2, start + 3];
        indices.extend([[rows[0], rows[1], rows[2]], [rows[0], rows[2], rows[3]]]);
        faces.push(rows);
    }
    let normals: Vec<[f32; 3]> = positions
        .iter()
        .map(|p: &[f32; 3]| p.map(|x| x / 3.0_f32.sqrt()))
        .collect();
    let lift = positions
        .iter()
        .map(|p| [p[1] * 0.1, p[0] * p[2] * 0.2, 0.05])
        .collect::<Vec<_>>();
    let mesh = Mesh {
        positions: positions.into(),
        indices: indices.into(),
        polygon_sizes: Some([4; 6].into()),
        point_ids: Some(point_ids.into()),
        normals: Some(normals.into()),
        uvs: Some(uvs.into()),
        joints: Some(joints.into()),
        weights: Some(weights.into()),
        morphs: vec![(
            "lift".into(),
            Morph {
                positions: lift.into(),
                normals: None,
            },
        )],
        regions: BTreeMap::from([("top".into(), [2, 3].into())]),
        landmarks: BTreeMap::from([(
            "mid".into(),
            Anchor {
                face: 0,
                barycentric: [0.2, 0.4, 0.4],
            },
        )]),
        attributes: cube_attributes(),
        ..Mesh::default()
    };
    mesh.validate().expect("valid cube");
    Cube { mesh, faces }
}

fn cube_attributes() -> BTreeMap<String, Attribute> {
    BTreeMap::from([
        (
            "material".into(),
            Attribute {
                level: Level::Face,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32([10, 11, 12, 13, 14, 15].into()),
                edges: None,
            },
        ),
        (
            "crease".into(),
            Attribute {
                level: Level::Edge,
                carry: Carry::EdgeSplit,
                width: 1,
                values: Values::F32([2.5].into()),
                edges: Some([[100, 102]].into()),
            },
        ),
        (
            "curvature".into(),
            Attribute {
                carry: Carry::Recompute,
                ..Attribute::floats(1, [0.5; 24])
            },
        ),
        (
            "style".into(),
            Attribute {
                level: Level::Part,
                carry: Carry::Derive,
                width: 1,
                values: Values::F32([3.0].into()),
                edges: None,
            },
        ),
    ])
}

type Weights = BTreeMap<u64, f32>;

/// One level of Catmull-Clark on a closed all-quad cage: point stencils over points, corner stencils within a face.
fn catmull_clark(cube: &Cube, step: u64) -> Stencil {
    let mesh = &cube.mesh;
    let ids = mesh.point_keys();
    let row_of: BTreeMap<u64, u32> = (0..).zip(ids.iter()).map(|(row, &id)| (id, row)).collect();
    let quad = |face: usize| cube.faces[face].map(|row| ids[row as usize]);
    let face_point = |face: usize| -> Weights { quad(face).iter().map(|&id| (id, 0.25)).collect() };
    let add = |into: &mut Weights, from: &Weights, scale: f32| {
        for (&id, &weight) in from {
            let total = into.entry(id).or_default();
            *total = weight.mul_add(scale, *total);
        }
    };
    let faces_of_edge = |a: u64, b: u64| -> Vec<usize> {
        (0..cube.faces.len())
            .filter(|&face| {
                let q = quad(face);
                (0..4).any(|k| (q[k] == a && q[(k + 1) % 4] == b) || (q[k] == b && q[(k + 1) % 4] == a))
            })
            .collect()
    };
    let edge_point = |a: u64, b: u64| -> Weights {
        let mut weights = Weights::from([(a, 0.25), (b, 0.25)]);
        for face in faces_of_edge(a, b) {
            add(&mut weights, &face_point(face), 0.25);
        }
        weights
    };
    let vertex_point = |v: u64| -> Weights {
        let around: Vec<usize> = (0..cube.faces.len()).filter(|&face| quad(face).contains(&v)).collect();
        #[allow(clippy::cast_precision_loss)]
        let n = around.len() as f32;
        let neighbors: BTreeSet<u64> = around
            .iter()
            .flat_map(|&face| {
                let q = quad(face);
                let k = q.iter().position(|&id| id == v).expect("corner");
                [q[(k + 1) % 4], q[(k + 3) % 4]]
            })
            .collect();
        let mut weights = Weights::from([(v, (n - 3.0) / n)]);
        for &face in &around {
            add(&mut weights, &face_point(face), 1.0 / (n * n));
        }
        for &u in &neighbors {
            add(&mut weights, &Weights::from([(v, 0.5), (u, 0.5)]), 2.0 / (n * n));
        }
        weights
    };
    let to_rows = |weights: &Weights| -> Vec<(u32, f32)> { weights.iter().map(|(id, &w)| (row_of[id], w)).collect() };
    let mut stencil = Stencil {
        step,
        origins: Some(Vec::new()),
        corners: Some(Vec::new()),
        ..Stencil::default()
    };
    let (mut indices, mut parents) = (Vec::new(), Vec::new());
    for (face, rows) in cube.faces.iter().enumerate() {
        let q = quad(face);
        let base = u32::try_from(stencil.rows.len()).expect("small");
        let corner_rows = stencil.corners.as_mut().expect("corners");
        let origins = stencil.origins.as_mut().expect("origins");
        for k in 0..4 {
            stencil.rows.push(to_rows(&vertex_point(q[k])));
            corner_rows.push(vec![(rows[k], 1.0)]);
            origins.push(vec![rows[k]]);
        }
        for k in 0..4 {
            stencil.rows.push(to_rows(&edge_point(q[k], q[(k + 1) % 4])));
            corner_rows.push(vec![(rows[k], 0.5), (rows[(k + 1) % 4], 0.5)]);
            origins.push(vec![rows[k], rows[(k + 1) % 4]]);
        }
        stencil.rows.push(to_rows(&face_point(face)));
        corner_rows.push(rows.iter().map(|&row| (row, 0.25)).collect());
        origins.push(rows.to_vec());
        quarter(base, face, &mut indices, &mut parents);
    }
    stencil.indices = indices.into();
    stencil.parents = parents;
    stencil.polygon_sizes = Some([4; 24].into());
    stencil
}

/// The four child quads of a face whose nine new rows start at `base`, as triangles over the old triangle under each.
fn quarter(base: u32, face: usize, indices: &mut Vec<[u32; 3]>, parents: &mut Vec<Option<u32>>) {
    let local = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let at = |row: u32| -> [f32; 2] {
        let i = (row - base) as usize;
        match i {
            0..4 => local[i],
            4..8 => {
                let (a, b) = (local[i - 4], local[(i - 3) % 4]);
                [a[0].midpoint(b[0]), a[1].midpoint(b[1])]
            }
            _ => [0.5, 0.5],
        }
    };
    for k in 0..4 {
        let child = [base + k, base + 4 + k, base + 8, base + 4 + (k + 3) % 4];
        for triangle in [[child[0], child[1], child[2]], [child[0], child[2], child[3]]] {
            let centroid = triangle.iter().fold([0.0, 0.0], |sum, &row| {
                let p = at(row);
                [sum[0] + p[0] / 3.0, sum[1] + p[1] / 3.0]
            });
            let half = u32::from(centroid[1] > centroid[0]);
            indices.push(triangle);
            parents.push(Some(u32::try_from(face * 2).expect("small") + half));
        }
    }
}

/// A head has hundreds of named lines, and working out where its edges went costs far more than one column of them.
#[test]
fn columns_over_one_list_of_edges_follow_it_once() {
    let mut cube = cube();
    let list = [[100_u64, 101], [101, 103]];
    let line = |edges: &[[u64; 2]], values: &[i32]| Attribute {
        level: Level::Edge,
        carry: Carry::EdgeSplit,
        width: 1,
        values: Values::I32(values.into()),
        edges: Some(edges.into()),
    };
    let columns = [
        ("region/a", line(&list, &[1, 0])),
        ("region/b", line(&list, &[0, 1])),
        ("region/c", line(&list[1..], &[1])),
    ];
    for (name, column) in columns {
        cube.mesh.attributes.insert(name.into(), column);
    }
    let split = resample(&cube.mesh, &catmull_clark(&cube, 7)).expect("subdivided").mesh;
    let rows = (0..).take(cube.mesh.positions.len()).collect::<Vec<u32>>();
    let kept = Stencil::select(&cube.mesh, &rows, cube.mesh.indices.clone());
    let kept = resample(&cube.mesh, &kept).expect("selected").mesh;
    for (new, halves) in [(split, 2), (kept, 1)] {
        let [a, b, c] = ["region/a", "region/b", "region/c"].map(|name| &new.attributes[name]);
        let [of_a, of_b, of_c] = [a, b, c].map(|column| column.edges.as_ref().expect("edges"));
        assert!(std::sync::Arc::ptr_eq(of_a, of_b));
        assert_eq!(of_a.len(), 2 * halves);
        assert_eq!(of_a[halves..], of_c[..]);
        let Values::I32(marks) = &a.values else {
            panic!("integers stay integers")
        };
        assert_eq!(marks.iter().sum::<i32>(), i32::try_from(halves).expect("small"));
        assert!(marks[..halves].iter().all(|&mark| mark == 1));
    }
}

#[test]
fn a_catmull_clark_stencil_carries_every_column_by_its_rule() {
    let cube = cube();
    let stencil = catmull_clark(&cube, 7);
    let out = resample(&cube.mesh, &stencil).expect("subdivided");
    assert_eq!(out.dropped, ["attributes.curvature (Recompute)"]);
    let new = &out.mesh;
    let ids = new.point_keys();
    assert_eq!(ids.iter().collect::<BTreeSet<_>>().len(), 26);
    for (a, b) in (0..ids.len()).flat_map(|a| (0..ids.len()).map(move |b| (a, b))) {
        if ids[a] == ids[b] {
            assert_eq!(new.positions[a].map(f32::to_bits), new.positions[b].map(f32::to_bits));
        }
    }
    assert_eq!(ids[..4], [100, 102, 103, 101]);
    let corner = new.positions[0];
    assert!(
        corner.iter().all(|&x| (x.abs() - 5.0 / 9.0).abs() < TOLERANCE),
        "{corner:?}"
    );

    let mut moved = cube.mesh.clone();
    moved.positions = moved
        .positions
        .iter()
        .zip(moved.morphs[0].1.positions.iter())
        .map(|(p, d)| [p[0] + d[0], p[1] + d[1], p[2] + d[2]])
        .collect();
    let moved = resample(&moved, &stencil).expect("moved").mesh;
    for ((rest, delta), target) in new
        .positions
        .iter()
        .zip(new.morphs[0].1.positions.iter())
        .zip(moved.positions.iter())
    {
        for axis in 0..3 {
            assert!((rest[axis] + delta[axis] - target[axis]).abs() < TOLERANCE);
        }
    }

    let uvs = new.uvs.as_ref().expect("uvs");
    for (face, chunk) in uvs.chunks(9).enumerate() {
        let offset = f32::from(u8::try_from(face).expect("six faces")) * 2.0;
        assert!(
            chunk.iter().all(|uv| (offset..=offset + 1.0).contains(&uv[0])),
            "face {face}: {chunk:?}"
        );
    }
    let weights = new.weights.as_ref().expect("weights");
    assert!(weights.iter().all(|w| (w.iter().sum::<f32>() - 1.0).abs() < TOLERANCE));
    let unit = |n: &[f32; 3]| (n.iter().map(|x| x * x).sum::<f32>().sqrt() - 1.0).abs() < TOLERANCE;
    assert!(new.normals.as_ref().expect("normals").iter().all(unit));

    let faces = new.face_keys();
    assert_eq!(faces.iter().collect::<BTreeSet<_>>().len(), 24);
    assert_ne!(
        *faces,
        *resample(&cube.mesh, &catmull_clark(&cube, 8))
            .expect("again")
            .mesh
            .face_keys()
    );
    assert_eq!(*faces, *resample(&cube.mesh, &stencil).expect("again").mesh.face_keys());
    let Values::I32(material) = &new.attributes["material"].values else {
        panic!("material stays i32");
    };
    assert_eq!(&material[..4], [10; 4]);
    assert_eq!(&material[20..], [15; 4]);
    let crease = &new.attributes["crease"];
    assert_eq!(crease.edges.as_ref().map(|edges| edges.len()), Some(2));
    assert_eq!(crease.as_floats(), Some(&[2.5, 2.5][..]));
    assert_eq!(new.attributes["style"].as_floats(), Some(&[3.0][..]));

    let top = &new.regions["top"];
    assert_eq!(top.len(), 8);
    assert!(
        top.iter()
            .all(|&t| stencil.parents[t as usize].is_some_and(|p| p == 2 || p == 3))
    );
    let mid = new.landmarks["mid"];
    assert_eq!(stencil.parents[mid.face as usize], Some(0));
    assert!((mid.barycentric.iter().sum::<f32>() - 1.0).abs() < TOLERANCE);
    new.validate().expect("valid");
}

#[test]
fn bad_stencils_name_the_row_and_the_fix() {
    let cube = cube();
    let mut stencil = catmull_clark(&cube, 1);
    stencil.rows[3] = vec![(99, 1.0)];
    let error = resample(&cube.mesh, &stencil).expect_err("out of range");
    assert_eq!(error, "stencil row 3 reads old row 99; old rows are 0..24");
    stencil.rows[3] = Vec::new();
    assert!(resample(&cube.mesh, &stencil).is_err_and(|error| error.contains("no source")));
}
