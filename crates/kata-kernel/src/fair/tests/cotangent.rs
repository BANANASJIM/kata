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

fn make_sheared_curved_symmetric_quad_mesh(rotated_corners: bool) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<u32>) {
    // 7x5 symmetric curved and sheared quad patch: x in [-3..3], y in [0..4].
    // Quads on -X are wound in reversed order to mimic mirrored outward-facing cages
    // whose fan diagonals flip relative to +X.
    let nx: usize = 7;
    let ny: usize = 5;
    let mut positions = Vec::with_capacity(nx * ny);
    for row in 0..ny {
        let row_f = f32::from(u16::try_from(row).expect("small grid"));
        let yf = row_f * 0.015;
        for col in 0..nx {
            let gx = f32::from(u16::try_from(col).expect("small grid")) - 3.0;
            let xf = gx * 0.012;
            // Symmetric shear in y proportional to |x|, plus a curved ridge in z.
            let y_sheared = 0.009_f32.mul_add(gx.abs(), yf);
            let ridge = if col == 2 || col == 4 { 0.006 } else { 0.0 };
            let z = 0.025_f32.mul_add(0.08_f32.mul_add(-(gx * gx), 1.0), -0.004 * (row_f - 2.0).powi(2)) + ridge;
            positions.push([xf, y_sheared, z]);
        }
    }
    let mut faces = Vec::new();
    let mut sizes = Vec::new();
    for row in 0..(ny - 1) {
        for col in 0..(nx - 1) {
            let v0 = u32::try_from(row * nx + col).expect("u32");
            let v1 = u32::try_from(row * nx + col + 1).expect("u32");
            let v2 = u32::try_from((row + 1) * nx + col + 1).expect("u32");
            let v3 = u32::try_from((row + 1) * nx + col).expect("u32");
            let mut quad = if col < nx / 2 {
                [v3, v2, v1, v0]
            } else {
                [v0, v1, v2, v3]
            };
            if rotated_corners {
                quad.rotate_left(1);
            }
            faces.push([quad[0], quad[1], quad[2]]);
            faces.push([quad[0], quad[2], quad[3]]);
            sizes.push(4);
        }
    }
    (positions, faces, sizes)
}

#[test]
fn quad_cotangent_preserves_mirror_symmetry_and_corner_rotation_invariance() {
    let (positions, faces, sizes) = make_sheared_curved_symmetric_quad_mesh(false);
    let (_, faces_rot, sizes_rot) = make_sheared_curved_symmetric_quad_mesh(true);
    let twins = identity_twins(positions.len());
    let weights = vec![1.0_f32; positions.len()];
    let params = FairParams {
        mode: FairMode::Cotangent,
        radius_m: 0.018,
        relax: 0.5,
        preserve_volume: 0.28,
        iterations: 3,
        fix_boundary: true,
    };

    let res = fair_mesh(&positions, &faces, &twins, &weights, params, Some(&sizes)).expect("symmetric quad fair");
    let res_rot =
        fair_mesh(&positions, &faces_rot, &twins, &weights, params, Some(&sizes_rot)).expect("rotated quad fair");
    assert!(res.stats.moved > 0);
    assert!(res.stats.solver_residual < 1e-8);

    // Open boundaries must stay pinned despite internal dual-diagonal averaging.
    let nx = 7;
    let ny = 5;
    for row in 0..ny {
        for col in 0..nx {
            let idx = row * nx + col;
            if col == 0 || col == nx - 1 || row == 0 || row == ny - 1 {
                assert!(is_zero(res.deltas[idx]), "boundary vertex ({col},{row}) moved");
            }
        }
    }

    // Exact bilateral mirror symmetry across x = 0.
    for row in 0..ny {
        for col in 0..nx {
            let l = row * nx + col;
            let r = row * nx + (nx - 1 - col);
            let pl = Vec3::from(positions[l]) + Vec3::from(res.deltas[l]);
            let pr = Vec3::from(positions[r]) + Vec3::from(res.deltas[r]);
            let mirror_r = Vec3::new(-pr.x, pr.y, pr.z);
            let err = (pl - mirror_r).length();
            assert!(err < 1e-6, "mirror asymmetry at ({col},{row}): {err}");
        }
    }

    // Exact invariance to cyclic corner rotation of quads.
    for (i, (a, b)) in res.deltas.iter().zip(&res_rot.deltas).enumerate() {
        let diff = (Vec3::from(*a) - Vec3::from(*b)).length();
        assert!(diff < 1e-6, "corner-rotation drift at vertex {i}: {diff}");
    }
}

#[test]
fn asymmetric_quad_mesh_is_not_symmetrized() {
    let (mut positions, faces, sizes) = make_sheared_curved_symmetric_quad_mesh(false);
    // Reset to flat grid and place a bump strictly on +X.
    let nx = 7;
    let ny = 5;
    for row in 0..ny {
        let row_f = f32::from(u16::try_from(row).expect("small grid"));
        for col in 0..nx {
            let col_f = f32::from(u16::try_from(col).expect("small grid"));
            let idx = row * nx + col;
            positions[idx] = [(col_f - 3.0) * 0.02, row_f * 0.02, 0.0];
        }
    }
    let plus_x = 2 * nx + 5;
    let minus_x = 2 * nx + 1;
    positions[plus_x][2] = 0.03;

    let twins = identity_twins(positions.len());
    let weights = vec![1.0_f32; positions.len()];
    let params = FairParams {
        mode: FairMode::Cotangent,
        radius_m: 0.015,
        relax: 0.5,
        preserve_volume: 0.0,
        iterations: 2,
        fix_boundary: true,
    };
    let res = fair_mesh(&positions, &faces, &twins, &weights, params, Some(&sizes)).expect("asymmetric fair");
    let z_plus = positions[plus_x][2] + res.deltas[plus_x][2];
    let z_minus = positions[minus_x][2] + res.deltas[minus_x][2];
    assert!(
        z_plus > 0.003 && z_plus < 0.03,
        "expected smoothed +X bump, got {z_plus}"
    );
    assert!(
        z_minus.abs() < 1e-4,
        "expected flat -X side to stay near 0, got {z_minus}"
    );
}

#[test]
fn malformed_fan_order_rejected_when_polygon_sizes_given() {
    let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    // Valid triangle count (2 for a quad), but second triangle does not fan from corner 0.
    let bad_faces = vec![[0_u32, 1, 2], [1, 2, 3]];
    let twins = identity_twins(positions.len());
    let weights = vec![1.0_f32; positions.len()];
    let params = FairParams {
        mode: FairMode::Cotangent,
        radius_m: 0.1,
        relax: 0.5,
        preserve_volume: 0.0,
        iterations: 1,
        fix_boundary: false,
    };
    let err = fair_mesh(&positions, &bad_faces, &twins, &weights, params, Some(&[4]))
        .expect_err("non-fan quad must be rejected");
    assert!(err.contains("fans from corner"), "unexpected error: {err}");
}

type ClosedQuadSphere = (
    Vec<[f32; 3]>,
    Vec<[u32; 3]>,
    Vec<u32>,
    std::collections::BTreeMap<(i8, i8, i8), u32>,
);

fn make_closed_quad_sphere() -> ClosedQuadSphere {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut index_of = std::collections::BTreeMap::<(i8, i8, i8), u32>::new();
    let mut vertex = |gx: i8, gy: i8, gz: i8| -> u32 {
        *index_of.entry((gx, gy, gz)).or_insert_with(|| {
            let idx = u32::try_from(positions.len()).expect("small cube");
            let mut pos = Vec3::new(f32::from(gx), f32::from(gy), f32::from(gz)).normalize();
            if gx.abs() == 1 && gy.abs() == 1 && gz.abs() == 1 {
                pos *= 1.12;
            }
            positions.push(pos.to_array());
            idx
        })
    };
    let mut faces = Vec::new();
    let mut sizes = Vec::new();
    let mut add_face = |face_quads: [(i8, i8, i8); 4]| {
        let quad = face_quads.map(|(gx, gy, gz)| vertex(gx, gy, gz));
        faces.push([quad[0], quad[1], quad[2]]);
        faces.push([quad[0], quad[2], quad[3]]);
        sizes.push(4_u32);
    };
    for side in [-1_i8, 1] {
        for uu in -1..1_i8 {
            for vv in -1..1_i8 {
                let mut xq = [
                    (side, uu, vv),
                    (side, uu + 1, vv),
                    (side, uu + 1, vv + 1),
                    (side, uu, vv + 1),
                ];
                let mut yq = [
                    (uu, side, vv),
                    (uu, side, vv + 1),
                    (uu + 1, side, vv + 1),
                    (uu + 1, side, vv),
                ];
                let mut zq = [
                    (uu, vv, side),
                    (uu + 1, vv, side),
                    (uu + 1, vv + 1, side),
                    (uu, vv + 1, side),
                ];
                if side < 0 {
                    xq.reverse();
                    yq.reverse();
                    zq.reverse();
                }
                add_face(xq);
                add_face(yq);
                add_face(zq);
            }
        }
    }
    (positions, faces, sizes, index_of)
}

#[test]
fn closed_quad_mesh_reports_relative_volume_and_preserves_symmetry() {
    let (positions, faces, sizes, index_of) = make_closed_quad_sphere();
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
        Some(&sizes),
    )
    .expect("closed quad shrink");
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
        Some(&sizes),
    )
    .expect("closed quad preserve");

    let rel_shrink = shrink.stats.volume_delta_rel.expect("closed quad volume_delta_rel");
    let rel_preserved = preserved.stats.volume_delta_rel.expect("closed quad volume_delta_rel");
    assert!(rel_shrink < -0.05, "expected clear shrinkage, got {rel_shrink}");
    assert!(
        rel_preserved.abs() < rel_shrink.abs() * 0.25,
        "preserve_volume=1 should retain closed quad volume: {rel_preserved} vs {rel_shrink}"
    );
    for (&(gx, gy, gz), &idx) in &index_of {
        let mirror_idx = index_of[&(-gx, gy, gz)] as usize;
        let pa = Vec3::from(positions[idx as usize]) + Vec3::from(preserved.deltas[idx as usize]);
        let pb = Vec3::from(positions[mirror_idx]) + Vec3::from(preserved.deltas[mirror_idx]);
        let err = (pa - Vec3::new(-pb.x, pb.y, pb.z)).length();
        assert!(err < 1e-6, "closed quad mirror drift at ({gx},{gy},{gz}): {err}");
    }
}

#[test]
fn degenerate_and_collinear_quads_with_polygon_sizes_stay_finite() {
    let (mut positions, mut faces, mut sizes) = make_sheared_curved_symmetric_quad_mesh(false);
    let base = u32::try_from(positions.len()).expect("small mesh");
    // Collinear zero-area quad.
    positions.push([2.0, 0.0, 0.0]);
    positions.push([2.1, 0.0, 0.0]);
    positions.push([2.2, 0.0, 0.0]);
    positions.push([2.3, 0.0, 0.0]);
    faces.push([base, base + 1, base + 2]);
    faces.push([base, base + 2, base + 3]);
    sizes.push(4);
    // Coincident collapsed quad.
    let cbase = base + 4;
    for _ in 0..4 {
        positions.push([3.0, 0.0, 0.0]);
    }
    faces.push([cbase, cbase + 1, cbase + 2]);
    faces.push([cbase, cbase + 2, cbase + 3]);
    sizes.push(4);

    let twins = identity_twins(positions.len());
    let weights = vec![1.0_f32; positions.len()];
    let res = fair_mesh(
        &positions,
        &faces,
        &twins,
        &weights,
        FairParams {
            mode: FairMode::Cotangent,
            radius_m: 0.02,
            relax: 0.5,
            preserve_volume: 0.5,
            iterations: 2,
            fix_boundary: false,
        },
        Some(&sizes),
    )
    .expect("degenerate quads safe");
    assert!(res.deltas.iter().flatten().all(|c| c.is_finite()));
    for (idx, &delta) in res.deltas.iter().enumerate().skip(base as usize) {
        assert!(is_zero(delta), "degenerate quad vertex {idx} moved");
    }
}
