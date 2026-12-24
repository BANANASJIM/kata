use glam::Vec3;

use crate::fair::{FairMode, FairParams, fair_mesh};

use super::{identity_twins, is_zero, make_grid, make_icosphere, make_quad_sizes};

#[test]
fn uniform_quad_grid_uses_only_four_neighbors() {
    let (mut positions, faces) = make_grid(5, 0.1);
    let quad_sizes = make_quad_sizes(5);
    let center = 2 * 5 + 2;
    let diag = 5 + 1;
    positions[center][2] = 0.08;
    positions[diag][2] = 0.04;
    let twins = identity_twins(positions.len());
    let weights = vec![1.0_f32; positions.len()];
    let params = FairParams {
        mode: FairMode::Uniform,
        radius_m: 0.0,
        relax: 0.5,
        preserve_volume: 0.0,
        iterations: 1,
        fix_boundary: true,
    };

    let quad = fair_mesh(&positions, &faces, &twins, &weights, params, Some(&quad_sizes)).expect("uniform quad");
    let quad_z = positions[center][2] + quad.deltas[center][2];
    assert!(
        (quad_z - 0.04).abs() < 1e-6,
        "expected exact 4-neighbor average step to 0.04, got {quad_z}"
    );
    assert!(is_zero(quad.deltas[0]));
    assert_eq!(quad.stats.solver_iters, 1);
    assert!(quad.stats.solver_residual.abs() <= 0.0);

    let tri = fair_mesh(&positions, &faces, &twins, &weights, params, None).expect("uniform tri");
    let tri_z = positions[center][2] + tri.deltas[center][2];
    let expected_tri_z = 0.5_f32.mul_add(0.04 / 6.0 - 0.08, 0.08);
    assert!(
        (tri_z - expected_tri_z).abs() < 1e-6,
        "expected 6-neighbor triangle fallback {expected_tri_z}, got {tri_z}"
    );
    assert!(tri_z > quad_z + 0.002);
}

#[test]
fn uniform_open_boundary_fixed_vs_free() {
    let (mut positions, faces) = make_grid(5, 0.1);
    let quad_sizes = make_quad_sizes(5);
    let border_mid = 2;
    positions[border_mid][2] = 0.05;
    let twins = identity_twins(positions.len());
    let weights = vec![1.0_f32; positions.len()];

    let fixed = fair_mesh(
        &positions,
        &faces,
        &twins,
        &weights,
        FairParams {
            mode: FairMode::Uniform,
            radius_m: 0.0,
            relax: 0.5,
            preserve_volume: 0.0,
            iterations: 1,
            fix_boundary: true,
        },
        Some(&quad_sizes),
    )
    .expect("fixed boundary");
    assert!(is_zero(fixed.deltas[border_mid]));

    let free = fair_mesh(
        &positions,
        &faces,
        &twins,
        &weights,
        FairParams {
            mode: FairMode::Uniform,
            radius_m: 0.0,
            relax: 0.5,
            preserve_volume: 0.0,
            iterations: 1,
            fix_boundary: false,
        },
        Some(&quad_sizes),
    )
    .expect("free boundary");
    assert!((free.deltas[border_mid][2] + 0.025).abs() < 1e-6);
    assert!((free.deltas[border_mid][1] - (0.05_f32 / 3.0)).abs() < 1e-6);
}

#[test]
fn uniform_weight_mask_pins_zero_and_scales_partial() {
    let (mut positions, faces) = make_grid(5, 0.1);
    let quad_sizes = make_quad_sizes(5);
    let center = 2 * 5 + 2;
    positions[center][2] = 0.08;
    let twins = identity_twins(positions.len());
    let mut weights = vec![0.0_f32; positions.len()];
    let params = FairParams {
        mode: FairMode::Uniform,
        radius_m: 0.0,
        relax: 0.5,
        preserve_volume: 0.0,
        iterations: 1,
        fix_boundary: true,
    };

    let pinned = fair_mesh(&positions, &faces, &twins, &weights, params, Some(&quad_sizes)).expect("pinned");
    assert_eq!(pinned.stats.moved, 0);
    assert!(is_zero(pinned.deltas[center]));

    weights[center] = 0.25;
    let partial = fair_mesh(&positions, &faces, &twins, &weights, params, Some(&quad_sizes)).expect("partial");
    assert_eq!(partial.stats.active, 1);
    assert_eq!(partial.stats.moved, 1);
    assert!((partial.deltas[center][2] + 0.01).abs() < 1e-6);
    for (idx, &d) in partial.deltas.iter().enumerate() {
        if idx != center {
            assert!(is_zero(d));
        }
    }
}

#[test]
fn uniform_uv_seam_twin_welding_stays_bit_identical() {
    let (base_pos, base_faces) = make_grid(5, 0.1);
    let quad_sizes = make_quad_sizes(5);
    let mut positions = base_pos;
    let mut twins = identity_twins(positions.len());
    let mut seam_dup = [0_u32; 5];
    for (y, slot) in seam_dup.iter_mut().enumerate() {
        let orig = u32::try_from(y * 5 + 2).expect("small index");
        let dup = u32::try_from(positions.len()).expect("small index");
        positions.push(positions[orig as usize]);
        twins.push(orig);
        *slot = dup;
    }
    let mut faces = Vec::new();
    for mut face in base_faces {
        if face.iter().any(|&v| v % 5 > 2) {
            for corner in &mut face {
                if *corner % 5 == 2 {
                    *corner = seam_dup[(*corner / 5) as usize];
                }
            }
        }
        faces.push(face);
    }
    let seam_orig = 2 * 5 + 2;
    let seam_copy = seam_dup[2] as usize;
    positions[seam_orig][2] = 0.05;
    positions[seam_copy][2] = 0.05;

    let params = FairParams {
        mode: FairMode::Uniform,
        radius_m: 0.0,
        relax: 0.5,
        preserve_volume: 0.0,
        iterations: 1,
        fix_boundary: true,
    };
    let all_one = vec![1.0_f32; positions.len()];
    let welded = fair_mesh(&positions, &faces, &twins, &all_one, params, Some(&quad_sizes)).expect("welded uniform");
    assert_eq!(
        welded.deltas[seam_orig].map(f32::to_bits),
        welded.deltas[seam_copy].map(f32::to_bits)
    );
    assert!((welded.deltas[seam_orig][2] + 0.025).abs() < 1e-6);

    let mut pinned_one_side = all_one;
    pinned_one_side[seam_copy] = 0.0;
    let pinned = fair_mesh(&positions, &faces, &twins, &pinned_one_side, params, Some(&quad_sizes))
        .expect("pinned uniform seam");
    assert!(is_zero(pinned.deltas[seam_orig]));
    assert!(is_zero(pinned.deltas[seam_copy]));
}

#[test]
fn uniform_volume_preservation_reduces_sphere_shrinkage() {
    let (positions, faces) = make_icosphere(2);
    let twins = identity_twins(positions.len());
    let weights = vec![1.0_f32; positions.len()];

    let shrink = fair_mesh(
        &positions,
        &faces,
        &twins,
        &weights,
        FairParams {
            mode: FairMode::Uniform,
            radius_m: 0.0,
            relax: 0.5,
            preserve_volume: 0.0,
            iterations: 2,
            fix_boundary: true,
        },
        None,
    )
    .expect("shrink uniform sphere");
    let preserved = fair_mesh(
        &positions,
        &faces,
        &twins,
        &weights,
        FairParams {
            mode: FairMode::Uniform,
            radius_m: 0.0,
            relax: 0.5,
            preserve_volume: 1.0,
            iterations: 2,
            fix_boundary: true,
        },
        None,
    )
    .expect("preserved uniform sphere");

    let rel_shrink = shrink.stats.volume_delta_rel.expect("closed sphere");
    let rel_preserved = preserved.stats.volume_delta_rel.expect("closed sphere");
    assert!(rel_shrink < -0.1, "expected clear shrinkage, got {rel_shrink}");
    assert!(
        rel_preserved.abs() < rel_shrink.abs() * 0.25,
        "preserve_volume=1 should retain volume: {rel_preserved} vs {rel_shrink}"
    );
}

#[test]
fn uniform_validation_and_noop() {
    let (positions, faces) = make_grid(5, 0.1);
    let quad_sizes = make_quad_sizes(5);
    let twins = identity_twins(positions.len());
    let ones = vec![1.0_f32; positions.len()];

    let noop = fair_mesh(
        &positions,
        &faces,
        &twins,
        &ones,
        FairParams {
            mode: FairMode::Uniform,
            radius_m: 0.0,
            relax: 0.0,
            preserve_volume: 0.6,
            iterations: 2,
            fix_boundary: true,
        },
        Some(&quad_sizes),
    )
    .expect("noop relax");
    assert_eq!(noop.stats.moved, 0);
    assert!(noop.deltas.iter().all(|&d| is_zero(d)));

    for bad_relax in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
        assert!(
            fair_mesh(
                &positions,
                &faces,
                &twins,
                &ones,
                FairParams {
                    mode: FairMode::Uniform,
                    radius_m: 0.0,
                    relax: bad_relax,
                    preserve_volume: 0.6,
                    iterations: 1,
                    fix_boundary: true,
                },
                Some(&quad_sizes),
            )
            .is_err()
        );
    }

    let bad_sizes = [2_u32];
    assert!(
        fair_mesh(
            &positions,
            &faces,
            &twins,
            &ones,
            FairParams {
                mode: FairMode::Uniform,
                radius_m: 0.0,
                relax: 0.5,
                preserve_volume: 0.0,
                iterations: 1,
                fix_boundary: true,
            },
            Some(&bad_sizes),
        )
        .is_err()
    );

    let short_sizes = [4_u32; 2];
    assert!(
        fair_mesh(
            &positions,
            &faces,
            &twins,
            &ones,
            FairParams {
                mode: FairMode::Uniform,
                radius_m: 0.0,
                relax: 0.5,
                preserve_volume: 0.0,
                iterations: 1,
                fix_boundary: true,
            },
            Some(&short_sizes),
        )
        .is_err()
    );
}

#[test]
fn uniform_high_relax_with_volume_preservation_stays_stable() {
    let (mut grid_pos, grid_faces) = make_grid(5, 0.1);
    let quad_sizes = make_quad_sizes(5);
    for y in 1..4 {
        for x in 1..4 {
            grid_pos[y * 5 + x][2] = if (x + y) % 2 == 0 { 0.05 } else { -0.05 };
        }
    }
    let grid_twins = identity_twins(grid_pos.len());
    let grid_w = vec![1.0_f32; grid_pos.len()];

    let (mut spiked, sphere_faces) = make_icosphere(2);
    spiked[0] = (Vec3::from(spiked[0]) * 1.15).to_array();
    let sphere_twins = identity_twins(spiked.len());
    let sphere_w = vec![1.0_f32; spiked.len()];

    for preserve_volume in [0.6, 1.0] {
        let params = FairParams {
            mode: FairMode::Uniform,
            radius_m: 0.0,
            relax: 1.0,
            preserve_volume,
            iterations: 10,
            fix_boundary: true,
        };
        let grid_res =
            fair_mesh(&grid_pos, &grid_faces, &grid_twins, &grid_w, params, Some(&quad_sizes)).expect("stable grid");
        assert!(grid_res.deltas.iter().flatten().all(|c| c.is_finite()));
        let max_abs_z = grid_pos
            .iter()
            .zip(&grid_res.deltas)
            .map(|(p, d)| (p[2] + d[2]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_abs_z < 0.05,
            "checkerboard must contract at preserve_volume={preserve_volume}, got {max_abs_z}"
        );

        let sphere_res =
            fair_mesh(&spiked, &sphere_faces, &sphere_twins, &sphere_w, params, None).expect("stable sphere");
        assert!(sphere_res.deltas.iter().flatten().all(|c| c.is_finite()));
        let spike_r = (Vec3::from(spiked[0]) + Vec3::from(sphere_res.deltas[0])).length();
        assert!(
            spike_r < 1.15,
            "spike must damp at preserve_volume={preserve_volume}, got r={spike_r}"
        );
    }
}
