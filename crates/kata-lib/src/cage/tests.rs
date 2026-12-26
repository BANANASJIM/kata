use glam::{DMat3, DQuat, DVec3};

use super::*;

fn unit_cube_surface() -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let verts = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let tris = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    (verts, tris)
}

fn unit_cube_tets() -> (Vec<[f64; 3]>, Vec<[u32; 4]>) {
    let (verts, _) = unit_cube_surface();
    let tets = vec![[0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]];
    (verts, tets)
}

fn rigid_transform(points: &[[f64; 3]], rot: DMat3, shift: DVec3) -> Vec<[f64; 3]> {
    points
        .iter()
        .map(|&p| (rot * DVec3::from(p) + shift).to_array())
        .collect()
}

#[test]
fn polar_rotation_recovers_rotations_and_handles_inversion() {
    let rot = DMat3::from_quat(DQuat::from_euler(glam::EulerRot::XYZ, 0.7, -0.4, 1.1));
    let stretched = rot * DMat3::from_diagonal(DVec3::new(2.5, 0.8, 1.3));
    let recovered = polar_rotation(stretched);
    assert!((recovered.determinant() - 1.0).abs() < 1e-12);
    for k in 0..3 {
        assert!(recovered.col(k).abs_diff_eq(rot.col(k), 1e-12));
    }

    let inverted = rot * DMat3::from_diagonal(DVec3::new(2.0, 1.5, -0.5));
    let inv_rot = polar_rotation(inverted);
    assert!((inv_rot.determinant() - 1.0).abs() < 1e-12);
    assert!((inv_rot.transpose() * inv_rot - DMat3::IDENTITY).abs_diff_eq(DMat3::ZERO, 1e-12));
}

#[test]
fn tet_bind_linear_reproduction_and_rigid_exterior_invariance() {
    let (cage, tets) = unit_cube_tets();
    let targets = vec![[0.25, 0.35, 0.45], [0.5, 0.5, 0.5], [1.3, 0.5, 0.5], [-0.2, 0.8, 1.2]];
    let binding = bind_tet(&targets, &cage, &tets, ExteriorMode::Rigid).expect("tet bind");
    assert_eq!(binding.stats.inside, 2);
    assert_eq!(binding.stats.exterior, 2);
    assert!((binding.stats.max_exterior_m - 0.3).abs() < 1e-6);

    let rest_eval = eval_tet(
        &cage,
        &cage,
        &binding.tet_verts,
        &binding.weights,
        &binding.exterior,
        &binding.offset,
        ExteriorMode::Rigid,
    )
    .expect("rest eval");
    for (a, b) in rest_eval.iter().zip(&targets) {
        assert!(DVec3::from(*a).abs_diff_eq(DVec3::from(*b), 1e-12));
    }

    let rot = DMat3::from_quat(DQuat::from_rotation_y(0.9));
    let shift = DVec3::new(0.4, -0.2, 1.1);
    let moved_cage = rigid_transform(&cage, rot, shift);
    let moved = eval_tet(
        &cage,
        &moved_cage,
        &binding.tet_verts,
        &binding.weights,
        &binding.exterior,
        &binding.offset,
        ExteriorMode::Rigid,
    )
    .expect("rigid eval");
    let expected = rigid_transform(&targets, rot, shift);
    for (a, b) in moved.iter().zip(&expected) {
        assert!(DVec3::from(*a).abs_diff_eq(DVec3::from(*b), 1e-12));
    }

    // Affine linear transform is exact for interior points.
    let linear = DMat3::from_cols(
        DVec3::new(1.3, 0.2, 0.0),
        DVec3::new(0.1, 0.9, -0.1),
        DVec3::new(0.0, 0.15, 1.2),
    );
    let sheared_cage: Vec<[f64; 3]> = cage.iter().map(|&p| (linear * DVec3::from(p)).to_array()).collect();
    let sheared = eval_tet(
        &cage,
        &sheared_cage,
        &binding.tet_verts,
        &binding.weights,
        &binding.exterior,
        &binding.offset,
        ExteriorMode::Rigid,
    )
    .expect("linear eval");
    for i in 0..2 {
        let want = linear * DVec3::from(targets[i]);
        assert!(DVec3::from(sheared[i]).abs_diff_eq(want, 1e-12));
    }
}

#[test]
fn tet_sliver_exterior_rigid_stays_bounded_while_affine_grows() {
    let cage = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.1, 0.1, 0.001]];
    let tets = vec![[0, 1, 2, 3]];
    let target = vec![[0.2, 0.2, 0.1]];
    let rigid = bind_tet(&target, &cage, &tets, ExteriorMode::Rigid).expect("rigid");
    let affine = bind_tet(&target, &cage, &tets, ExteriorMode::Affine).expect("affine");
    assert!(rigid.stats.max_abs_weight <= 1.0 + 1e-9);
    assert!(affine.stats.max_abs_weight > 50.0);
}

#[test]
fn mvc_reproduces_linear_handles_singularities_and_rejects_open_or_inward() {
    let (cage, tris) = unit_cube_surface();
    let targets = vec![
        [0.3, 0.4, 0.6], // interior
        [0.0, 0.0, 0.0], // on vertex
        [0.5, 0.0, 0.0], // on edge
        [0.4, 0.5, 0.0], // on face
        [1.5, 0.5, 0.5], // exterior
    ];
    let binding = bind_mvc(&targets, &cage, &tris).expect("mvc bind");
    assert_eq!(binding.stats.inside, 4);
    assert_eq!(binding.stats.exterior, 1);

    let linear = DMat3::from_cols(
        DVec3::new(1.2, 0.1, -0.05),
        DVec3::new(0.05, 0.85, 0.1),
        DVec3::new(-0.1, 0.05, 1.15),
    );
    let shift = DVec3::new(0.2, -0.3, 0.5);
    let moved_cage: Vec<[f64; 3]> = cage
        .iter()
        .map(|&p| (linear * DVec3::from(p) + shift).to_array())
        .collect();
    let moved = eval_mvc(&moved_cage, &binding.weights, targets.len()).expect("mvc eval");
    for (got, &orig) in moved.iter().zip(&targets) {
        let want = linear * DVec3::from(orig) + shift;
        assert!(DVec3::from(*got).abs_diff_eq(want, 1e-5), "got {got:?} vs {want:?}");
    }

    // Open cage rejected.
    assert!(bind_mvc(&targets, &cage, &tris[..tris.len() - 1]).is_err());
    // Inward-oriented cage rejected.
    let flipped: Vec<[u32; 3]> = tris.iter().map(|&[a, b, c]| [a, c, b]).collect();
    assert!(bind_mvc(&targets, &cage, &flipped).is_err());
}

#[test]
fn green_interior_exact_exterior_fallback_and_collapsed_face_safe() {
    let (cage, tris) = unit_cube_surface();
    let targets = vec![
        [0.25, 0.55, 0.7], // interior
        [0.5, 0.5, 0.0],   // on boundary
        [1.25, 0.5, 0.5],  // exterior
    ];
    let binding = bind_green(&targets, &cage, &tris).expect("green bind");
    assert_eq!(binding.stats.inside, 2);
    assert_eq!(binding.stats.exterior, 1);
    assert_eq!(binding.exterior, vec![0, 0, 1]);

    // Rest reproduction + rigid motion invariance (including exterior).
    let rot = DMat3::from_quat(DQuat::from_rotation_x(0.8));
    let shift = DVec3::new(-0.3, 0.6, 0.2);
    let moved_cage = rigid_transform(&cage, rot, shift);
    let moved = eval_green(
        &cage,
        &moved_cage,
        &tris,
        &binding.phi,
        &binding.psi,
        &binding.exterior,
        &binding.ext_face,
        &binding.ext_bary,
        &binding.ext_offset,
    )
    .expect("green eval");
    let expected = rigid_transform(&targets, rot, shift);
    for (got, want) in moved.iter().zip(&expected) {
        assert!(
            DVec3::from(*got).abs_diff_eq(DVec3::from(*want), 1e-5),
            "got {got:?} vs {want:?}"
        );
    }

    // Uniform scaling is exact for interior points under Green coordinates.
    let scaled_cage: Vec<[f64; 3]> = cage.iter().map(|p| p.map(|c| c * 2.0)).collect();
    let scaled = eval_green(
        &cage,
        &scaled_cage,
        &tris,
        &binding.phi,
        &binding.psi,
        &binding.exterior,
        &binding.ext_face,
        &binding.ext_bary,
        &binding.ext_offset,
    )
    .expect("green scaled");
    assert!(DVec3::from(scaled[0]).abs_diff_eq(DVec3::from(targets[0]) * 2.0, 1e-5));

    // Collapsing a cage face stays finite (zero NaN).
    let mut collapsed = cage.clone();
    collapsed[1] = collapsed[0];
    collapsed[2] = collapsed[0];
    let safe = eval_green(
        &cage,
        &collapsed,
        &tris,
        &binding.phi,
        &binding.psi,
        &binding.exterior,
        &binding.ext_face,
        &binding.ext_bary,
        &binding.ext_offset,
    )
    .expect("collapsed eval");
    assert!(safe.iter().flatten().all(|v| v.is_finite()));
}

#[test]
fn surface_coordinates_keep_signed_and_rim_offsets_under_rigid_motion() -> Result<(), String> {
    let rest = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    let tris = [[0, 1, 2], [0, 2, 3]];
    let targets = [[0.3, 0.45, 0.003], [0.8, 0.5, -0.002], [1.2, 1.2, 0.2], [0.5, 0.5, 0.]];
    let bound = bind_surface(&targets, &rest, &tris)?;
    let coords = SurfaceCoordinates {
        rest: &rest,
        tris: &tris,
        faces: &bound.faces,
        bary: &bound.bary,
        offsets: &bound.offsets,
    };
    let rotation = DMat3::from_quat(DQuat::from_euler(glam::EulerRot::XYZ, -0.8, 0.5, 1.7));
    let shift = DVec3::new(1., 0.4, 0.25);
    let moved = coords.evaluate(&rigid_transform(&rest, rotation, shift), targets.len())?;
    for (i, expected) in rigid_transform(&targets, rotation, shift).into_iter().enumerate() {
        assert!(DVec3::from(moved.positions[i]).abs_diff_eq(expected.into(), 1e-12));
        assert!(moved.rotations[i].abs_diff_eq(rotation, 1e-12));
    }
    assert!(coords.evaluate(&rest[..3], targets.len()).is_err());
    assert!(coords.evaluate(&[[0.; 3]; 4], targets.len()).is_err());
    assert!(coords.evaluate(&[[f64::NAN; 3]; 4], targets.len()).is_err());
    assert!(bind_surface(&targets, &rest, &[[1, 2, 9]]).is_err());
    Ok(())
}
