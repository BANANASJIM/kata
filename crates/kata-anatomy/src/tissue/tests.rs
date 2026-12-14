use glam::{DMat3, DVec3};
use kata_lib::subd::Sampling;

use super::{
    shell::{Shell, Skin},
    slide::Bond,
    volume::Block,
};

const REST: [DVec3; 4] = [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::Z];

fn check_gradient(points: &[DVec3], evaluate: impl Fn(&[DVec3], &mut [DVec3]) -> f64) {
    let mut gradient = vec![DVec3::ZERO; points.len()];
    evaluate(points, &mut gradient);
    let epsilon = f64::EPSILON.cbrt();
    for (index, force) in gradient.iter().enumerate() {
        for axis in 0..3 {
            let value = |step: f64| {
                let mut shifted = points.to_vec();
                shifted[index][axis] += step;
                evaluate(&shifted, &mut vec![DVec3::ZERO; points.len()])
            };
            let numerical = (value(epsilon) - value(-epsilon)) / (2. * epsilon);
            assert!(
                (numerical - force[axis]).abs() < 1e-7,
                "node {index} axis {axis}: {numerical} vs {}",
                force[axis]
            );
        }
    }
}

fn tet(stretch: f64) -> super::Tet {
    Block {
        cells: vec![[0, 1, 2, 3]],
        density: 1.,
        mu: 2.,
        kappa: 24.,
        fiber: super::volume::Fiber::Uniform([1., 0., 0.]),
        stretch,
    }
    .build(&REST, &mut [0.; 4], &mut [0.; 4])
    .expect("unit tet")
    .remove(0)
}

#[test]
fn rotation_shear_and_compression() {
    let cell = tet(1.);
    let rotated = REST.map(|p| DMat3::from_rotation_z(1.9) * p + DVec3::ONE);
    let mut force = [DVec3::ZERO; 4];
    assert!(cell.energy(&rotated, &mut force, 0.).abs() < 1e-14);
    assert!(force.iter().all(|f| f.length() < 1e-14));
    let shear = [DVec3::ZERO, DVec3::X, DVec3::Y + DVec3::X * 0.25, DVec3::Z];
    let pure = REST.map(|p| p * DVec3::new(2., 0.5, 1.));
    let compressed = REST.map(|p| p * DVec3::new(1., 1., 0.5));
    let energy = |x: &[DVec3]| cell.energy(x, &mut [DVec3::ZERO; 4], 0.) * 6.;
    assert!((energy(&shear) - 0.0625).abs() < 1e-14);
    assert!((energy(&pure) - 2.25).abs() < 1e-14);
    assert!((energy(&compressed) - 3.25).abs() < 1e-14);
    for positions in [shear, pure, compressed] {
        check_gradient(&positions, |x, g| tet(0.85).energy(x, g, 0.8));
    }
    let active = REST.map(|p| p * DVec3::new(0.25, 2., 2.));
    assert!(tet(0.25).energy(&active, &mut [DVec3::ZERO; 4], 0.).abs() < 1e-14);
    assert!(!cell.positive_path(&REST, &REST.map(|p| p * DVec3::new(-1., -1., 1.))));
}

const BOND: Bond = Bond {
    compression: 10.,
    separation: 2.,
    tangent: 0.5,
};

#[test]
fn sliding_layers_balance_force_and_torque() {
    let base = [DVec3::ZERO, DVec3::X, DVec3::Y];
    for (height, normal) in [(-0.2, -2.), (0.2, 0.4)] {
        let plane = base.map(|p| p + DVec3::new(0.5, 0., height));
        let (_, a, b) = BOND.energy(0.5, base, plane);
        assert!((b.iter().sum::<DVec3>() - DVec3::new(0.25, 0., normal) * 0.5).length() < 1e-14);
        assert!((a.iter().chain(&b).sum::<DVec3>()).length() < 1e-14);
        let torque: DVec3 = base
            .into_iter()
            .chain(plane)
            .zip(a.into_iter().chain(b))
            .map(|(x, f)| x.cross(f))
            .sum();
        assert!(torque.length() < 1e-14);
        check_gradient(&[base, plane].concat(), |x, g| {
            let (e, master, slave) = BOND.energy(0.5, [x[0], x[1], x[2]], [x[3], x[4], x[5]]);
            g[..3].copy_from_slice(&master);
            g[3..].copy_from_slice(&slave);
            e
        });
    }
}

#[test]
fn bent_shell_and_joint_pullback() {
    let rest = vec![DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::X + DVec3::Y];
    let map = Sampling {
        controls: rest.clone(),
        columns: vec![0, 1, 2, 3],
        rows: vec![vec![(0, 1.)], vec![(1, 1.)], vec![(2, 1.)], vec![(2, 0.1), (3, 0.9)]],
        triangles: vec![[0, 1, 2], [2, 1, 3]],
    };
    let mut skin = Skin {
        level: 0,
        tension: 1.,
        area_modulus: 1.,
        bending: 1.,
        rest_scale: Some(0.9),
        bond: BOND,
        anchors: None,
        contacts: vec![([0, 3], 1.6, 2.)],
    };
    let mut bent: Vec<_> = rest.iter().map(|p| *p + DVec3::Z * 0.05).collect();
    bent[3].z = 0.4;
    let shell = Shell::new(&map, &skin, 4, &mut [0.; 4]).expect("flat patch");
    check_gradient(&[rest.clone(), bent.clone()].concat(), |x, g| {
        let (gx, gq) = g.split_at_mut(4);
        shell.energy(&x[..4], &x[4..], gx, gq)
    });
    let energy = |skin: &Skin| {
        Shell::new(&map, skin, 4, &mut [0.; 4]).expect("hinge").energy(
            &rest,
            &bent,
            &mut [DVec3::ZERO; 4],
            &mut [DVec3::ZERO; 4],
        )
    };
    let bending = energy(&skin);
    skin.bending = 0.;
    assert!(energy(&skin) < bending);
}

#[test]
fn limit_adjoint() {
    let mesh = kata_model::Mesh {
        positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]].into(),
        indices: vec![[0, 1, 2], [1, 3, 2]].into(),
        ..Default::default()
    };
    let map = kata_lib::subd::sampling(&mesh, 2).expect("two triangles");
    let field: Vec<_> = (0_u32..)
        .zip(&map.rows)
        .map(|(i, _)| {
            let t = f64::from(i);
            DVec3::new(t.cos(), t.sin(), 1.)
        })
        .collect();
    let mut adjoint = [DVec3::ZERO; 4];
    super::shell::scatter(&map.rows, &field, &mut adjoint);
    let pull: f64 = REST.iter().zip(adjoint).map(|(v, g)| v.dot(g)).sum();
    let push: f64 = super::shell::sample(&map.rows, &REST)
        .iter()
        .zip(field)
        .map(|(v, g)| v.dot(g))
        .sum();
    assert!((pull - push).abs() < 1e-12);
}

#[test]
fn contact_sweeps_a_consistent_prism_and_balances_moments() {
    let offset = DVec3::new(0.2, -0.1, 0.05);
    let x = [
        DVec3::ZERO,
        DVec3::X,
        DVec3::Y,
        offset,
        DVec3::X + offset,
        DVec3::Y + offset,
    ];
    let cells = super::contact::wedges([2, 0, 1], [5, 3, 4], 0.5, 0.1, 10.);
    assert_eq!(cells.len(), 3);
    let evaluate = |x: &[DVec3], g: &mut [DVec3]| cells.iter().map(|cell| cell.energy(x, g)).sum::<f64>();
    check_gradient(&x, evaluate);
    let mut g = [DVec3::ZERO; 6];
    evaluate(&x, &mut g);
    assert!(g.iter().sum::<DVec3>().length() < 1e-14);
    assert!(x.iter().zip(g).map(|(p, f)| p.cross(f)).sum::<DVec3>().length() < 1e-14);
    assert!(g[3..].iter().sum::<DVec3>().z < 0.);
    for cell in cells {
        assert!((cell.height(&x) - offset.z).abs() < 1e-14);
    }
    let edge = super::contact::wedges([0, 1, 2], [0, 1, 5], 0.5, 0.1, 10.);
    assert_eq!(edge.len(), 1);
    assert_eq!(edge[0].ids, [2, 0, 1, 5]);
}
