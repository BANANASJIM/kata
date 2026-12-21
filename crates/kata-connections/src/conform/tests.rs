use super::solver::{build_adjacency, solve_shell_pde};
use super::{Falloff, Options, conform};
use crate::{components, harmonic, labels};
use glam::{DMat3, DQuat, DVec3, Vec3};
use kata_kernel::field::{DEFAULT_GAP, Transport};
use kata_kernel::fit::rows_by_id;
use kata_kernel::fold::Policy;
use kata_model::Mesh;
use std::f64::consts::{FRAC_PI_2, PI};

fn default_opts(falloff: Falloff) -> Options {
    Options {
        falloff,
        falloff_m: None,
        iterations: 8,
        enforce_clearance: true,
        transport: Transport::Surface,
        update_rest: true,
        folds: Policy::default(),
        gap: DEFAULT_GAP,
    }
}

fn plane_grid(nx: usize, ny: usize, x_range: [f64; 2], y_range: [f64; 2], z_pos: f64) -> Mesh {
    let mut positions = Vec::with_capacity(nx * ny);
    for row_y in 0..ny {
        let tv = f64::from(u32::try_from(row_y).expect("row_y")) / f64::from(u32::try_from(ny - 1).expect("ny"));
        let py = tv.mul_add(y_range[1] - y_range[0], y_range[0]);
        for col_x in 0..nx {
            let tu = f64::from(u32::try_from(col_x).expect("col_x")) / f64::from(u32::try_from(nx - 1).expect("nx"));
            let px = tu.mul_add(x_range[1] - x_range[0], x_range[0]);
            positions.push(DVec3::new(px, py, z_pos).as_vec3().to_array());
        }
    }
    let mut indices = Vec::new();
    for row_y in 0..(ny - 1) {
        for col_x in 0..(nx - 1) {
            let i00 = u32::try_from(row_y * nx + col_x).expect("idx");
            let i10 = i00 + 1;
            let i01 = u32::try_from((row_y + 1) * nx + col_x).expect("idx");
            let i11 = i01 + 1;
            indices.push([i00, i10, i11]);
            indices.push([i00, i11, i01]);
        }
    }
    Mesh {
        point_ids: Some((0..).take(positions.len()).collect()),
        face_ids: Some((0..).take(indices.len()).collect()),
        positions: positions.into(),
        indices: indices.into(),
        ..Mesh::default()
    }
}

fn box_mesh(min: DVec3, max: DVec3) -> (Mesh, Vec<u64>) {
    let corners = [
        DVec3::new(min.x, min.y, min.z),
        DVec3::new(max.x, min.y, min.z),
        DVec3::new(max.x, max.y, min.z),
        DVec3::new(min.x, max.y, min.z),
        DVec3::new(min.x, min.y, max.z),
        DVec3::new(max.x, min.y, max.z),
        DVec3::new(max.x, max.y, max.z),
        DVec3::new(min.x, max.y, max.z),
    ];
    let positions: Vec<[f32; 3]> = corners.iter().map(|p| p.as_vec3().to_array()).collect();
    let indices: Vec<[u32; 3]> = vec![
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
    let mesh = Mesh {
        point_ids: Some((100..108).collect()),
        face_ids: Some((0..12).collect()),
        positions: positions.into(),
        indices: indices.into(),
        ..Mesh::default()
    };
    (mesh, vec![100, 101, 102, 103])
}

fn closed_dome(radius: f64, rings: usize, sides: usize) -> (Mesh, Vec<u64>) {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();
    positions.push(DVec3::new(0.0, 0.0, radius).as_vec3().to_array());
    for ring in 1..=rings {
        let phi =
            FRAC_PI_2 * f64::from(u32::try_from(ring).expect("ring")) / f64::from(u32::try_from(rings).expect("rings"));
        let rr = radius * phi.sin();
        let zz = radius * phi.cos();
        for side in 0..sides {
            let theta = 2.0 * PI * f64::from(u32::try_from(side).expect("side"))
                / f64::from(u32::try_from(sides).expect("sides"));
            positions.push(DVec3::new(rr * theta.cos(), rr * theta.sin(), zz).as_vec3().to_array());
        }
    }
    let rim_base = 1 + (rings - 1) * sides;
    let mut back_rings = vec![rim_base];
    for br in 1..rings {
        let rr = radius * f64::from(u32::try_from(rings - br).expect("br"))
            / f64::from(u32::try_from(rings).expect("rings"));
        let base = positions.len();
        back_rings.push(base);
        for side in 0..sides {
            let theta = 2.0 * PI * f64::from(u32::try_from(side).expect("side"))
                / f64::from(u32::try_from(sides).expect("sides"));
            positions.push(DVec3::new(rr * theta.cos(), rr * theta.sin(), 0.0).as_vec3().to_array());
        }
    }
    let back_center = u32::try_from(positions.len()).expect("bc");
    positions.push([0.0, 0.0, 0.0]);
    for side in 0..sides {
        let i0 = u32::try_from(1 + side).expect("i0");
        let i1 = u32::try_from(1 + (side + 1) % sides).expect("i1");
        indices.push([0, i0, i1]);
    }
    for ring in 1..rings {
        let base0 = 1 + (ring - 1) * sides;
        let base1 = 1 + ring * sides;
        for side in 0..sides {
            let next_side = (side + 1) % sides;
            let i00 = u32::try_from(base0 + side).expect("i00");
            let i10 = u32::try_from(base0 + next_side).expect("i10");
            let i01 = u32::try_from(base1 + side).expect("i01");
            let i11 = u32::try_from(base1 + next_side).expect("i11");
            indices.push([i00, i01, i11]);
            indices.push([i00, i11, i10]);
        }
    }
    for pair in back_rings.windows(2) {
        let (outer_base, inner_base) = (pair[0], pair[1]);
        for side in 0..sides {
            let next_side = (side + 1) % sides;
            let o0 = u32::try_from(outer_base + side).expect("o0");
            let o1 = u32::try_from(outer_base + next_side).expect("o1");
            let n0 = u32::try_from(inner_base + side).expect("n0");
            let n1 = u32::try_from(inner_base + next_side).expect("n1");
            indices.push([o0, n0, o1]);
            indices.push([o1, n0, n1]);
        }
    }
    let innermost = *back_rings.last().expect("innermost");
    for side in 0..sides {
        let next_side = (side + 1) % sides;
        let i0 = u32::try_from(innermost + side).expect("i0");
        let i1 = u32::try_from(innermost + next_side).expect("i1");
        indices.push([back_center, i1, i0]);
    }
    let mut back_ids = vec![u64::from(back_center)];
    for &base in &back_rings {
        for side in 0..sides {
            back_ids.push(u64::try_from(base + side).expect("id"));
        }
    }
    let mesh = Mesh {
        point_ids: Some((0..).take(positions.len()).collect()),
        face_ids: Some((0..).take(indices.len()).collect()),
        positions: positions.into(),
        indices: indices.into(),
        ..Mesh::default()
    };
    (mesh, back_ids)
}

fn curved_cylinder_patch(radius: f64, nx: usize, ny: usize) -> Mesh {
    let mut positions = Vec::with_capacity(nx * ny);
    for row_y in 0..ny {
        let tv = f64::from(u32::try_from(row_y).expect("row_y")) / f64::from(u32::try_from(ny - 1).expect("ny"));
        let py = 0.6_f64.mul_add(tv, -0.3);
        for col_x in 0..nx {
            let tu = f64::from(u32::try_from(col_x).expect("col_x")) / f64::from(u32::try_from(nx - 1).expect("nx"));
            let angle = tu - 0.5;
            let px = radius * angle.sin();
            let pz = radius * (angle.cos() - 1.0);
            positions.push(DVec3::new(px, py, pz).as_vec3().to_array());
        }
    }
    let mut indices = Vec::new();
    for row_y in 0..(ny - 1) {
        for col_x in 0..(nx - 1) {
            let i00 = u32::try_from(row_y * nx + col_x).expect("i00");
            let i10 = i00 + 1;
            let i01 = u32::try_from((row_y + 1) * nx + col_x).expect("i01");
            let i11 = i01 + 1;
            indices.push([i00, i10, i11]);
            indices.push([i00, i11, i01]);
        }
    }
    Mesh {
        point_ids: Some((0..).take(positions.len()).collect()),
        face_ids: Some((0..).take(indices.len()).collect()),
        positions: positions.into(),
        indices: indices.into(),
        ..Mesh::default()
    }
}

#[test]
fn rigid_reproduction_for_all_falloffs() {
    // 1. Exact rigid rotation + translation reproduction through the shell PDE for all 3 falloffs.
    let (cube, bottom_ids) = box_mesh(DVec3::new(-0.1, -0.1, 0.0), DVec3::new(0.1, 0.1, 0.2));
    let lookup = rows_by_id(&cube);
    let (twins, _) = labels(&[], &cube, &lookup).expect("labels");
    let shells = components(&cube, &twins);
    let mut shell_of = vec![None; twins.len()];
    for (s, rows) in shells.iter().enumerate() {
        for &g in rows {
            shell_of[g] = Some(s);
        }
    }
    let graphs = harmonic::build_graphs(&cube, &twins, &shells, &shell_of);
    let rows = &shells[0];
    let positions: Vec<DVec3> = rows.iter().map(|&g| Vec3::from(cube.positions[g]).as_dvec3()).collect();
    let adj = build_adjacency(rows.len(), graphs[0].edges());
    let rot = DMat3::from_quat(DQuat::from_rotation_y(0.7) * DQuat::from_rotation_x(-0.4));
    let shift = DVec3::new(0.05, -0.02, 0.12);
    let pinned: Vec<Option<DVec3>> = rows
        .iter()
        .enumerate()
        .map(|(u, &g)| (g < 4).then(|| (rot * positions[u] + shift) - positions[u]))
        .collect();
    let rot_pinned: Vec<Option<DMat3>> = rows.iter().map(|&g| (g < 4).then_some(rot)).collect();

    for falloff in [Falloff::Arap, Falloff::Poisson, Falloff::Harmonic] {
        let disp = solve_shell_pde(
            graphs[0].edges(),
            &positions,
            &adj,
            &pinned,
            &rot_pinned,
            rot,
            default_opts(falloff),
        );
        for (u, (&p, &d)) in positions.iter().zip(&disp).enumerate() {
            let expected = rot * p + shift;
            assert!(
                (p + d).distance(expected) < 1e-6,
                "{falloff:?} vertex {u}: got {:?}, expected {expected:?}",
                p + d
            );
        }
    }

    // 2. End-to-end conform onto a translated parallel support plane reproduces pure translation exactly.
    let support = plane_grid(5, 5, [-1.0, 1.0], [-1.0, 1.0], 0.15);
    let offsets = vec![0.005; cube.positions.len()];
    for falloff in [Falloff::Arap, Falloff::Poisson, Falloff::Harmonic] {
        let (out, report) = conform(
            &cube,
            &support,
            Some(&bottom_ids),
            None,
            &offsets,
            default_opts(falloff),
        )
        .expect("conform");
        assert_eq!(report.folds.inverted, 0);
        assert_eq!(report.folds.collapsed, 0);
        assert!(report.max_contact_error_m < 1e-5);
        for (&p_in, &p_out) in cube.positions.iter().zip(out.positions.iter()) {
            let expected = Vec3::from(p_in) + Vec3::new(0.0, 0.0, 0.155);
            assert!(Vec3::from(p_out).distance(expected) < 1e-5, "{falloff:?}");
        }
    }
}

#[test]
fn curved_support_closed_dome_conform() {
    let (dome, back_ids) = closed_dome(0.12, 4, 24);
    let support = curved_cylinder_patch(0.35, 13, 9);
    let offsets = vec![0.002; dome.positions.len()];
    let (out, report) = conform(
        &dome,
        &support,
        Some(&back_ids),
        None,
        &offsets,
        default_opts(Falloff::Arap),
    )
    .expect("conform");
    assert_eq!(report.folds.inverted, 0);
    assert_eq!(report.folds.collapsed, 0);
    assert_eq!(report.support_crossings, 0);
    assert_eq!(report.penetrating, 0);
    assert!(report.max_contact_error_m < 1e-3);
    assert!(report.min_gap_m.is_some_and(|g| g > 0.001));
    let apex = Vec3::from(out.positions[0]).as_dvec3();
    assert!(apex.z > 0.08, "apex collapsed or flipped: {apex:?}");
}

#[test]
fn active_set_clearance_resolves_penetration() {
    let mut sheet = plane_grid(5, 5, [-0.2, 0.2], [-0.2, 0.2], 0.02);
    let mut pts = sheet.positions.to_vec();
    pts[12][2] = -0.05;
    sheet.positions = pts.into();
    let support = plane_grid(5, 5, [-0.5, 0.5], [-0.5, 0.5], 0.0);
    let corners = vec![0_u64, 4, 20, 24];
    let offsets = vec![0.005; sheet.positions.len()];

    let mut no_clear = default_opts(Falloff::Harmonic);
    no_clear.enforce_clearance = false;
    let (_, raw_report) = conform(&sheet, &support, Some(&corners), None, &offsets, no_clear).expect("raw");
    assert!(raw_report.penetrating > 0);

    let (fixed, fixed_report) = conform(
        &sheet,
        &support,
        Some(&corners),
        None,
        &offsets,
        default_opts(Falloff::Harmonic),
    )
    .expect("cleared");
    assert_eq!(fixed_report.penetrating, 0);
    assert!(fixed_report.clearance_rounds >= 1);
    assert!(fixed_report.clearance_pins >= 1);
    assert!(fixed.positions[12][2] >= 0.0049);
}

#[test]
fn open_rim_guard_does_not_push_vertices_past_rim() {
    let support = plane_grid(5, 5, [0.0, 0.2], [-0.2, 0.2], 0.0);
    let mut sheet = plane_grid(6, 3, [0.0, 0.5], [-0.1, 0.1], 0.01);
    let mut pts = sheet.positions.to_vec();
    for p in &mut pts {
        if p[0] > 0.25 {
            p[2] = -0.05;
        }
    }
    sheet.positions = pts.into();
    let contacts = [0_u64, 6, 12];
    let offsets = vec![0.01; sheet.positions.len()];
    let (out, report) = conform(
        &sheet,
        &support,
        Some(&contacts),
        None,
        &offsets,
        default_opts(Falloff::Harmonic),
    )
    .expect("conform");
    assert_eq!(report.clearance_pins, 0);
    assert!(out.positions[5][2] < -0.04);
}

#[test]
fn creased_open_support_does_not_skip_interior_penetration() {
    // Open V-valley support z = |x| with a sharp 90-degree interior crease along x = 0.
    let mut support = plane_grid(5, 5, [-0.3, 0.3], [-0.3, 0.3], 0.0);
    let sup_pts: Vec<[f32; 3]> = support.positions.iter().map(|&p| [p[0], p[1], p[0].abs()]).collect();
    support.positions = sup_pts.into();

    // Sheet sitting above the valley except one free vertex offset 5 mm laterally and 4 cm behind the crease.
    let mut sheet = plane_grid(5, 5, [-0.2, 0.2], [-0.2, 0.2], 0.25);
    let mut pts = sheet.positions.to_vec();
    pts[12] = [0.005, 0.0, -0.04];
    sheet.positions = pts.into();
    let corners = [0_u64, 4, 20, 24];
    let offsets = vec![0.005; sheet.positions.len()];
    let (out, report) = conform(
        &sheet,
        &support,
        Some(&corners),
        None,
        &offsets,
        default_opts(Falloff::Harmonic),
    )
    .expect("conform");
    assert_eq!(report.penetrating, 0);
    assert!(report.clearance_pins >= 1);
    assert!(out.positions[12][2] >= 0.0049);
}

#[test]
fn local_falloff_m_pins_far_vertices_at_zero() {
    let strip = plane_grid(11, 3, [0.0, 1.0], [0.0, 0.2], 0.0);
    let support = plane_grid(5, 5, [-0.5, 1.5], [-0.5, 0.5], 0.1);
    let contacts = vec![0_u64, 11, 22];
    let offsets = vec![0.0; strip.positions.len()];
    let mut opts = default_opts(Falloff::Arap);
    opts.falloff_m = Some(0.45);
    opts.enforce_clearance = false;
    let (out, report) = conform(&strip, &support, Some(&contacts), None, &offsets, opts).expect("conform");
    assert!(report.max_contact_error_m < 1e-5);
    for &cid in &contacts {
        let idx = usize::try_from(cid).expect("idx");
        assert!((out.positions[idx][2] - 0.1).abs() < 1e-5);
    }
    for (i, (&orig, &moved)) in strip.positions.iter().zip(out.positions.iter()).enumerate() {
        if orig[0] >= 0.49 {
            assert_eq!(moved, orig, "far vertex {i} at x={} should not move", orig[0]);
        }
    }
}

#[test]
fn uv_seam_twins_get_bit_identical_displacements() {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.0],
    ];
    let mesh = Mesh {
        point_ids: Some([10, 11, 12, 11, 13, 12].into()),
        face_ids: Some([0, 1].into()),
        positions: positions.into(),
        indices: [[0, 1, 2], [3, 4, 5]].into(),
        ..Mesh::default()
    };
    let support = curved_cylinder_patch(0.6, 9, 9);
    let offsets = vec![0.003; 6];
    let (out, _) = conform(
        &mesh,
        &support,
        Some(&[10, 11, 12]),
        None,
        &offsets,
        default_opts(Falloff::Arap),
    )
    .expect("conform");
    assert_eq!(out.positions[1].map(f32::to_bits), out.positions[3].map(f32::to_bits));
    assert_eq!(out.positions[2].map(f32::to_bits), out.positions[5].map(f32::to_bits));
}
