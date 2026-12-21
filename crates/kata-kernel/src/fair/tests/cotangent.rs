use glam::Vec3;

use crate::fair::{FairMode, FairParams, fair_mesh};

use super::{identity_twins, is_zero, make_grid, make_icosphere};

#[test]
fn removes_high_frequency_bump_on_grid() {
    let (mut positions, faces) = make_grid(7, 0.1);
    let center = 3 * 7 + 3;
    positions[center][2] = 0.05;
    let twins = identity_twins(positions.len());
    let weights = vec![1.0_f32; positions.len()];
    let params = FairParams {
        mode: FairMode::Cotangent,
        radius_m: 0.25,
        relax: 0.5,
        preserve_volume: 0.0,
        iterations: 1,
        fix_boundary: true,
    };
    let res = fair_mesh(&positions, &faces, &twins, &weights, params, None).expect("fair grid");
    let new_z = positions[center][2] + res.deltas[center][2];
    assert!(new_z > 0.0 && new_z < 0.025, "bump should smooth down, got {new_z}");
    assert!(is_zero(res.deltas[0]));
    assert!(is_zero(res.deltas[6]));
    assert!(res.stats.volume_delta_rel.is_none());
    assert!(res.stats.solver_residual < 1e-8);
}

#[test]
fn volume_preservation_prevents_sphere_shrinkage_while_removing_spike() {
    let (positions, faces) = make_icosphere(2);
    let twins = identity_twins(positions.len());
    let weights = vec![1.0_f32; positions.len()];

    let shrink = fair_mesh(
        &positions,
        &faces,
        &twins,
        &weights,
        FairParams {
            mode: FairMode::Cotangent,
            radius_m: 0.25,
            relax: 0.5,
            preserve_volume: 0.0,
            iterations: 2,
            fix_boundary: true,
        },
        None,
    )
    .expect("shrink sphere");
    let preserved = fair_mesh(
        &positions,
        &faces,
        &twins,
        &weights,
        FairParams {
            mode: FairMode::Cotangent,
            radius_m: 0.25,
            relax: 0.5,
            preserve_volume: 1.0,
            iterations: 2,
            fix_boundary: true,
        },
        None,
    )
    .expect("preserved sphere");

    let rel_shrink = shrink.stats.volume_delta_rel.expect("closed sphere");
    let rel_preserved = preserved.stats.volume_delta_rel.expect("closed sphere");
    assert!(
        rel_shrink < -0.1,
        "expected clear shrinkage at preserve_volume=0, got {rel_shrink}"
    );
    assert!(
        rel_preserved.abs() < rel_shrink.abs() * 0.25,
        "preserve_volume=1 should retain volume: {rel_preserved} vs {rel_shrink}"
    );

    let mut spiked = positions;
    let spike_dir = Vec3::from(spiked[0]).normalize();
    spiked[0] = (Vec3::from(spiked[0]) + spike_dir * 0.15).to_array();
    let smoothed_spike = fair_mesh(
        &spiked,
        &faces,
        &twins,
        &weights,
        FairParams {
            mode: FairMode::Cotangent,
            radius_m: 0.25,
            relax: 0.5,
            preserve_volume: 1.0,
            iterations: 2,
            fix_boundary: true,
        },
        None,
    )
    .expect("smooth spiked sphere");
    let final_radius = (Vec3::from(spiked[0]) + Vec3::from(smoothed_spike.deltas[0])).length();
    assert!(
        final_radius < 1.08,
        "spike should be strongly damped even with preserve_volume=1, got r={final_radius}"
    );
}

#[test]
fn uv_seam_weld_does_not_tear_and_respects_min_weight() {
    let (base_pos, base_faces) = make_grid(5, 0.1);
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
        let touches_right = face.iter().any(|&v| v % 5 > 2);
        if touches_right {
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
        mode: FairMode::Cotangent,
        radius_m: 0.2,
        relax: 0.5,
        preserve_volume: 0.6,
        iterations: 1,
        fix_boundary: true,
    };
    let all_one = vec![1.0_f32; positions.len()];
    let welded = fair_mesh(&positions, &faces, &twins, &all_one, params, None).expect("welded seam");
    assert_eq!(
        welded.deltas[seam_orig].map(f32::to_bits),
        welded.deltas[seam_copy].map(f32::to_bits)
    );
    assert!(welded.deltas[seam_orig][2] < -0.01);

    let mut pinned_one_side = all_one;
    pinned_one_side[seam_copy] = 0.0;
    let pinned = fair_mesh(&positions, &faces, &twins, &pinned_one_side, params, None).expect("pinned seam");
    assert!(is_zero(pinned.deltas[seam_orig]));
    assert!(is_zero(pinned.deltas[seam_copy]));
}

#[test]
fn open_boundary_fixed_vs_free() {
    let (mut positions, faces) = make_grid(5, 0.1);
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
            mode: FairMode::Cotangent,
            radius_m: 0.2,
            relax: 0.5,
            preserve_volume: 0.0,
            iterations: 1,
            fix_boundary: true,
        },
        None,
    )
    .expect("fixed boundary");
    assert!(is_zero(fixed.deltas[border_mid]));

    let free = fair_mesh(
        &positions,
        &faces,
        &twins,
        &weights,
        FairParams {
            mode: FairMode::Cotangent,
            radius_m: 0.2,
            relax: 0.5,
            preserve_volume: 0.0,
            iterations: 1,
            fix_boundary: false,
        },
        None,
    )
    .expect("free boundary");
    assert!(free.deltas[border_mid][2] < -0.005);
}

#[test]
fn masked_boundary_pins_zero_weight_vertices() {
    let (mut positions, faces) = make_grid(7, 0.1);
    for (idx, pos) in positions.iter_mut().enumerate() {
        if idx % 2 == 1 {
            pos[2] = 0.02;
        }
    }
    let twins = identity_twins(positions.len());
    let mut weights = vec![0.0_f32; positions.len()];
    for y in 2..=4 {
        for x in 2..=4 {
            weights[y * 7 + x] = 1.0;
        }
    }
    let res = fair_mesh(
        &positions,
        &faces,
        &twins,
        &weights,
        FairParams {
            mode: FairMode::Cotangent,
            radius_m: 0.2,
            relax: 0.5,
            preserve_volume: 0.6,
            iterations: 2,
            fix_boundary: true,
        },
        None,
    )
    .expect("masked fair");
    assert_eq!(res.stats.active, 9);
    assert!(res.stats.moved > 0);
    for (idx, &w) in weights.iter().enumerate() {
        if w <= 0.0 {
            assert!(is_zero(res.deltas[idx]));
        }
    }
}

#[test]
fn zero_weight_zero_radius_and_validation() {
    let (mut positions, faces) = make_grid(5, 0.1);
    positions[12][2] = 0.05;
    let twins = identity_twins(positions.len());
    let ones = vec![1.0_f32; positions.len()];
    let zeros = vec![0.0_f32; positions.len()];

    for (w, radius_m, iterations) in [(&ones, 0.0, 2), (&ones, 0.2, 0), (&zeros, 0.2, 2)] {
        let res = fair_mesh(
            &positions,
            &faces,
            &twins,
            w,
            FairParams {
                mode: FairMode::Cotangent,
                radius_m,
                relax: 0.5,
                preserve_volume: 0.6,
                iterations,
                fix_boundary: true,
            },
            None,
        )
        .expect("no-op fair");
        assert_eq!(res.stats.moved, 0);
        assert!(res.deltas.iter().all(|&d| is_zero(d)));
    }

    assert!(
        fair_mesh(
            &positions,
            &faces,
            &twins,
            &ones,
            FairParams {
                mode: FairMode::Cotangent,
                radius_m: -0.1,
                relax: 0.5,
                preserve_volume: 0.6,
                iterations: 1,
                fix_boundary: true,
            },
            None,
        )
        .is_err()
    );
    assert!(
        fair_mesh(
            &positions,
            &faces,
            &twins,
            &ones,
            FairParams {
                mode: FairMode::Cotangent,
                radius_m: 0.1,
                relax: 0.5,
                preserve_volume: 1.5,
                iterations: 1,
                fix_boundary: true,
            },
            None,
        )
        .is_err()
    );
    let mut nan_w = ones;
    nan_w[0] = f32::NAN;
    assert!(
        fair_mesh(
            &positions,
            &faces,
            &twins,
            &nan_w,
            FairParams {
                mode: FairMode::Cotangent,
                radius_m: 0.1,
                relax: 0.5,
                preserve_volume: 0.6,
                iterations: 1,
                fix_boundary: true,
            },
            None,
        )
        .is_err()
    );
}

#[test]
fn degenerate_triangles_produce_finite_deltas() {
    let (mut positions, mut faces) = make_grid(5, 0.1);
    positions[12][2] = 0.05;
    let base = u32::try_from(positions.len()).expect("small index");
    positions.push([2.0, 0.0, 0.0]);
    positions.push([2.0, 0.0, 0.0]);
    positions.push([2.0, 0.0, 0.0]);
    faces.push([base, base + 1, base + 2]);
    faces.push([0, 1, 2]);
    let twins = identity_twins(positions.len());
    let weights = vec![1.0_f32; positions.len()];
    let res = fair_mesh(
        &positions,
        &faces,
        &twins,
        &weights,
        FairParams {
            mode: FairMode::Cotangent,
            radius_m: 0.2,
            relax: 0.5,
            preserve_volume: 0.6,
            iterations: 2,
            fix_boundary: false,
        },
        None,
    )
    .expect("degenerate safe");
    assert!(res.deltas.iter().flatten().all(|coord| coord.is_finite()));
    assert!(is_zero(res.deltas[base as usize]));
    assert!(is_zero(res.deltas[(base + 1) as usize]));
    assert!(is_zero(res.deltas[(base + 2) as usize]));
}
