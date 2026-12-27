//! Unit and integration tests for sculpted cross-sections, custom creases, parameterized grooves,
//! decoupled width/thickness taper, root flattening, and feathered multi-tooth cut tips.

use std::collections::{BTreeMap, HashMap};

use glam::{DVec3, Vec3};
use kata_hair::section::SectionProfile;
use kata_hair::{Around, CardsSpec, cards};
use kata_lib::curve::{CUT, CUT_CORNERS, CurveGraph};
use kata_model::{Attribute, Carry, Level, Mesh, Values};

fn straight_strand(n: usize, width: f32, thickness: f32, cut: Option<&[[f64; 2]]>) -> Mesh {
    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let t = i as f64 / (n - 1) as f64;
        pts.push(DVec3::new(0.0, 0.2 * (1.0 - t), 0.0));
    }
    let edges: Vec<[usize; 2]> = (0..(n - 1)).map(|i| [i, i + 1]).collect();
    let mut mesh = CurveGraph::from_parts(
        pts,
        vec![width; n],
        vec![thickness; n],
        vec![0.0; n],
        vec![DVec3::Z; n],
        true,
        edges,
        BTreeMap::new(),
    )
    .expect("graph")
    .to_mesh()
    .expect("mesh");
    if let Some(corners) = cut {
        let mut row = [0.0_f32; 2 * CUT_CORNERS];
        for (k, &[x, y]) in corners.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            {
                row[2 * k] = x as f32;
                row[2 * k + 1] = y as f32;
            }
        }
        let mut flat = Vec::with_capacity(n * 2 * CUT_CORNERS);
        for _ in 0..n {
            flat.extend_from_slice(&row);
        }
        mesh.attributes.insert(
            CUT.to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 2 * CUT_CORNERS,
                values: Values::F32(flat.into()),
                edges: None,
            },
        );
    }
    mesh
}

fn signed_volume(mesh: &Mesh) -> f64 {
    let mut vol6 = 0.0_f64;
    for tri in mesh.indices.iter() {
        let p0 = Vec3::from_array(mesh.positions[tri[0] as usize]).as_dvec3();
        let p1 = Vec3::from_array(mesh.positions[tri[1] as usize]).as_dvec3();
        let p2 = Vec3::from_array(mesh.positions[tri[2] as usize]).as_dvec3();
        vol6 += p0.dot(p1.cross(p2));
    }
    vol6 / 6.0
}

#[test]
fn blade_m_ridge_and_wedge_have_concave_undersides_and_creased_ridges() {
    for name in ["blade", "m_ridge", "wedge"] {
        let p = SectionProfile::resolve(name, None, true, None, 0, 0.5, 0.5).expect(name);
        assert!(p.closed);
        let rim_y = p.vertices[0].y;
        assert!((p.vertices[p.right_edge].y - rim_y).abs() < 1e-9);
        // Every interior underside vertex lies strictly above the rim chord (concave hollow arch).
        for v in &p.vertices[(p.right_edge + 1)..] {
            assert!(
                v.y > rim_y + 0.1,
                "{name} inner vertex y={} is not concave above rim_y={rim_y}",
                v.y
            );
        }
        // At least one interior outer ridge vertex is creased.
        let interior_creases = p.vertices[1..p.right_edge].iter().filter(|v| v.crease).count();
        assert!(interior_creases >= 1, "{name} must have creased outer ridge(s)");
    }

    // Bilateral symmetry check on blade and m_ridge.
    for name in ["blade", "m_ridge"] {
        let p = SectionProfile::resolve(name, None, true, None, 0, 0.5, 0.5).expect(name);
        for k in 0..=p.right_edge {
            let a = p.vertices[k];
            let b = p.vertices[p.right_edge - k];
            assert!((a.x + b.x).abs() < 1e-9, "{name} outer x asymmetric");
            assert!((a.y - b.y).abs() < 1e-9, "{name} outer y asymmetric");
            assert_eq!(a.crease, b.crease, "{name} outer crease asymmetric");
        }
    }

    // Diamond dorsal apex must be creased.
    let diamond = SectionProfile::resolve("diamond", None, true, None, 0, 0.5, 0.5).expect("diamond");
    assert!(diamond.vertices[2].crease);
}

#[test]
fn custom_creases_survive_ccw_reversal_and_rotation() {
    // CCW polygon starting at the dorsal apex [0, 1] (index 0) instead of leftmost [-1, 0].
    let ccw_rotated = [[0.0, 1.0], [-0.5, 0.6], [-1.0, 0.0], [0.0, 0.2], [1.0, 0.0], [0.5, 0.6]];
    let p = SectionProfile::resolve("custom", Some(&ccw_rotated), true, Some(&[0]), 0, 0.5, 0.5).expect("custom");
    let apex = p
        .vertices
        .iter()
        .find(|v| v.x.abs() < 1e-6 && v.y > 0.9)
        .expect("apex vertex");
    assert!(apex.crease, "dorsal apex crease must survive CCW reverse + rotation");
    // Out-of-range index and missing custom_section are rejected cleanly.
    assert!(SectionProfile::resolve("custom", Some(&ccw_rotated), true, Some(&[6]), 0, 0.5, 0.5).is_err());
    assert!(SectionProfile::resolve("crescent", None, true, Some(&[1]), 0, 0.5, 0.5).is_err());
}

#[test]
fn parameterized_grooves_work_on_crescent_blade_and_m_ridge_without_inversion() {
    let curves = straight_strand(9, 0.04, 0.012, None);
    for section in ["crescent", "blade", "m_ridge"] {
        for grooves in 1..=4 {
            for (depth, open_u) in [(0.3, 0.0), (0.65, 0.5), (1.0, 0.8)] {
                let spec = CardsSpec {
                    section: section.into(),
                    grooves,
                    groove_depth: depth,
                    groove_open_u: open_u,
                    tip: Some("blunt_cap".into()),
                    tip_width: Some(1.0),
                    ..CardsSpec::default()
                };
                let (mesh, rep) = cards(&curves, &spec, Around::default()).expect("grooved cards");
                assert_eq!(rep.diagnostics.open_boundary_edges, 0);
                assert_eq!(rep.diagnostics.nonmanifold_edges, 0);
                assert!(
                    rep.diagnostics.zones.iter().all(|z| z.inverted_faces == 0),
                    "{section} g={grooves} d={depth} u={open_u} had inverted faces"
                );
                assert!(signed_volume(&mesh) > 0.0);
            }
        }
    }
    // Unsupported sections and out-of-range parameters are rejected cleanly.
    assert!(SectionProfile::resolve("diamond", None, true, None, 1, 0.5, 0.5).is_err());
    assert!(SectionProfile::resolve("wedge", None, true, None, 1, 0.5, 0.5).is_err());
    assert!(SectionProfile::resolve("blade", None, true, None, 1, -0.1, 0.5).is_err());
    assert!(SectionProfile::resolve("blade", None, true, None, 1, 0.5, 1.2).is_err());
}

#[test]
fn decoupled_tip_thickness_and_root_flatness_scale_thickness_independently() {
    let curves = straight_strand(11, 0.04, 0.012, None);
    let base_spec = CardsSpec {
        section: "blade".into(),
        tip: Some("blunt_cap".into()),
        tip_width: Some(0.6),
        ..CardsSpec::default()
    };
    let thin_spec = CardsSpec {
        tip_thickness: Some(0.08),
        root_flatness: 0.85,
        ..base_spec.clone()
    };
    let (base_mesh, _) = cards(&curves, &base_spec, Around::default()).expect("base");
    let (thin_mesh, thin_rep) = cards(&curves, &thin_spec, Around::default()).expect("thin");
    assert_eq!(thin_rep.diagnostics.open_boundary_edges, 0);
    assert_eq!(thin_rep.diagnostics.nonmanifold_edges, 0);
    assert!(thin_rep.diagnostics.zones.iter().all(|z| z.inverted_faces == 0));

    let span_at = |mesh: &Mesh, target_u: f32| -> (f64, f64) {
        let Values::F32(us) = &mesh.attributes.get("curve_u").expect("curve_u").values else {
            panic!("curve_u");
        };
        let (mut min_x, mut max_x, mut min_z, mut max_z) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for (pos, &u) in mesh.positions.iter().zip(us.iter()) {
            if (u - target_u).abs() < 1e-4 {
                min_x = min_x.min(f64::from(pos[0]));
                max_x = max_x.max(f64::from(pos[0]));
                min_z = min_z.min(f64::from(pos[2]));
                max_z = max_z.max(f64::from(pos[2]));
            }
        }
        (max_x - min_x, max_z - min_z)
    };

    let (base_root_w, base_root_th) = span_at(&base_mesh, 0.0);
    let (thin_root_w, thin_root_th) = span_at(&thin_mesh, 0.0);
    assert!(
        (base_root_w - thin_root_w).abs() < 1e-5,
        "root width should stay unchanged"
    );
    assert!(
        thin_root_th < 0.25 * base_root_th,
        "root_flatness=0.85 must flatten root thickness"
    );

    let (base_mid_w, base_mid_th) = span_at(&base_mesh, 0.5);
    let (thin_mid_w, thin_mid_th) = span_at(&thin_mesh, 0.5);
    assert!((base_mid_w - thin_mid_w).abs() < 1e-5);
    assert!(
        (base_mid_th - thin_mid_th).abs() < 1e-5,
        "mid-strand thickness must remain full"
    );

    let (base_tip_w, base_tip_th) = span_at(&base_mesh, 1.0);
    let (thin_tip_w, thin_tip_th) = span_at(&thin_mesh, 1.0);
    assert!(
        (base_tip_w - thin_tip_w).abs() < 1e-5,
        "tip width must stay independent of tip_thickness"
    );
    assert!(
        thin_tip_th < 0.25 * base_tip_th,
        "tip_thickness=0.08 must make tip razor-thin"
    );
}

#[test]
fn feathered_multi_tooth_cuts_are_watertight_zero_thickness_knife_edges() {
    let cuts: &[(&str, &[[f64; 2]])] = &[
        ("slant", &[[0.0, 1.0], [1.0, 0.88]]),
        ("two_tooth", &[[0.0, 1.0], [0.5, 0.82], [1.0, 0.96]]),
        (
            "three_tooth",
            &[[0.0, 0.96], [0.25, 0.82], [0.5, 1.0], [0.75, 0.84], [1.0, 0.93]],
        ),
    ];
    for &(cut_name, outline) in cuts {
        for n in [2_usize, 5, 11] {
            let curves = straight_strand(n, 0.04, 0.012, Some(outline));
            for section in ["crescent", "diamond", "blade", "m_ridge", "wedge"] {
                let spec = CardsSpec {
                    section: section.into(),
                    cut_tip: "feathered".into(),
                    ..CardsSpec::default()
                };
                let (mesh, rep) = cards(&curves, &spec, Around::default()).expect("feathered cut");
                assert_eq!(rep.diagnostics.open_boundary_edges, 0, "{cut_name}/{section}/n={n}");
                assert_eq!(rep.diagnostics.open_boundary_loops, 0, "{cut_name}/{section}/n={n}");
                assert_eq!(rep.diagnostics.nonmanifold_edges, 0, "{cut_name}/{section}/n={n}");
                assert!(
                    rep.diagnostics.zones.iter().all(|z| z.inverted_faces == 0),
                    "{cut_name}/{section}/n={n} had inverted faces: {:?}",
                    rep.diagnostics.zones
                );
                assert!(
                    rep.diagnostics.zones.iter().all(|z| z.degenerate_triangles == 0),
                    "{cut_name}/{section}/n={n} had degenerate triangles"
                );
                assert!(signed_volume(&mesh) > 0.0, "{cut_name}/{section}/n={n} negative volume");

                // Every terminal point (curve_u == 1.0) is welded to a single Z (0 thickness) shared by outer & inner.
                let Values::F32(us) = &mesh.attributes.get("curve_u").expect("curve_u").values else {
                    panic!("curve_u");
                };
                let pids = mesh.point_ids.as_ref().expect("point_ids");
                let mut tip_z_by_x: HashMap<i64, Vec<f32>> = HashMap::new();
                for ((pos, &u), &_pid) in mesh.positions.iter().zip(us.iter()).zip(pids.iter()) {
                    if (u - 1.0).abs() < 1e-4 {
                        #[allow(clippy::cast_possible_truncation)]
                        let bucket = (f64::from(pos[0]) * 1e4).round() as i64;
                        tip_z_by_x.entry(bucket).or_default().push(pos[2]);
                    }
                }
                assert!(!tip_z_by_x.is_empty());
                for zs in tip_z_by_x.values() {
                    let spread = zs.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                        - zs.iter().copied().fold(f32::INFINITY, f32::min);
                    assert!(
                        spread < 1e-5,
                        "{cut_name}/{section}/n={n} feathered tip had thickness spread {spread}"
                    );
                }
            }
        }
    }
}

#[test]
fn grooved_m_ridge_root_cap_triangles_point_outward() {
    let curves = straight_strand(11, 0.04, 0.014, None);
    for (grooves, depth) in [(2, 0.7), (4, 0.5), (4, 0.9)] {
        let spec = CardsSpec {
            section: "m_ridge".into(),
            grooves,
            groove_depth: depth,
            groove_open_u: 0.5,
            tip: Some("blunt_cap".into()),
            max_turn_deg: None,
            ..CardsSpec::default()
        };
        let (mesh, rep) = cards(&curves, &spec, Around::default()).expect("grooved m_ridge");
        assert_eq!(rep.diagnostics.open_boundary_edges, 0);
        assert_eq!(rep.diagnostics.nonmanifold_edges, 0);
        let Values::F32(us) = &mesh.attributes.get("curve_u").expect("curve_u").values else {
            panic!("curve_u");
        };
        let mut root_tris = 0_usize;
        for tri in mesh.indices.iter() {
            if tri.iter().all(|&vi| us[vi as usize].abs() < 1e-5) {
                let p0 = Vec3::from_array(mesh.positions[tri[0] as usize]).as_dvec3();
                let p1 = Vec3::from_array(mesh.positions[tri[1] as usize]).as_dvec3();
                let p2 = Vec3::from_array(mesh.positions[tri[2] as usize]).as_dvec3();
                let n3d = (p1 - p0).cross(p2 - p0);
                assert!(
                    n3d.y >= 0.0,
                    "m_ridge grooves={grooves} depth={depth} had inverted root cap tri normal {n3d:?}"
                );
                root_tris += 1;
            }
        }
        assert!(root_tris > 0);
    }
}

#[test]
fn grooved_and_arched_feathered_cuts_stay_watertight_and_outward() {
    let cuts: &[(&str, &[[f64; 2]])] = &[
        ("slant", &[[0.0, 1.0], [1.0, 0.85]]),
        ("two_tooth", &[[0.0, 1.0], [0.5, 0.80], [1.0, 0.96]]),
        (
            "three_tooth",
            &[[0.0, 0.96], [0.25, 0.82], [0.5, 1.0], [0.75, 0.84], [1.0, 0.93]],
        ),
    ];
    for &(cname, outline) in cuts {
        let straight = straight_strand(9, 0.04, 0.012, Some(outline));
        for section in ["crescent", "blade", "m_ridge"] {
            for grooves in [2, 4] {
                let spec = CardsSpec {
                    section: section.into(),
                    grooves,
                    groove_depth: 0.8,
                    cut_tip: "feathered".into(),
                    max_turn_deg: None,
                    ..CardsSpec::default()
                };
                let (mesh, rep) = cards(&straight, &spec, Around::default()).expect("grooved feathered");
                assert_eq!(rep.diagnostics.open_boundary_edges, 0, "{section}/g{grooves}/{cname}");
                assert_eq!(rep.diagnostics.nonmanifold_edges, 0, "{section}/g{grooves}/{cname}");
                assert!(rep.diagnostics.zones.iter().all(|z| z.inverted_faces == 0));
                assert!(signed_volume(&mesh) > 0.0);
            }
        }
        // Arched 3 cm Z-arch across all 5 closed sections.
        let n = 11_usize;
        let pts: Vec<DVec3> = (0..n)
            .map(|k| {
                #[allow(clippy::cast_precision_loss)]
                let t = k as f64 / (n - 1) as f64;
                DVec3::new(0.0, 0.25 * (1.0 - t), 0.03 * (std::f64::consts::PI * t).sin())
            })
            .collect();
        let edges: Vec<[usize; 2]> = (0..(n - 1)).map(|i| [i, i + 1]).collect();
        let mut arched = CurveGraph::from_parts(
            pts,
            vec![0.04; n],
            vec![0.012; n],
            vec![0.0; n],
            vec![DVec3::Z; n],
            true,
            edges,
            BTreeMap::new(),
        )
        .expect("graph")
        .to_mesh()
        .expect("mesh");
        let mut row = [0.0_f32; 2 * CUT_CORNERS];
        for (k, &[x, y]) in outline.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            {
                row[2 * k] = x as f32;
                row[2 * k + 1] = y as f32;
            }
        }
        let mut flat = Vec::with_capacity(n * 2 * CUT_CORNERS);
        for _ in 0..n {
            flat.extend_from_slice(&row);
        }
        arched.attributes.insert(
            CUT.to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 2 * CUT_CORNERS,
                values: Values::F32(flat.into()),
                edges: None,
            },
        );
        for section in ["crescent", "diamond", "blade", "m_ridge", "wedge"] {
            let spec = CardsSpec {
                section: section.into(),
                cut_tip: "feathered".into(),
                ..CardsSpec::default()
            };
            let (mesh, rep) = cards(&arched, &spec, Around::default()).expect("arched feathered");
            assert_eq!(rep.diagnostics.open_boundary_edges, 0, "arch/{section}/{cname}");
            assert_eq!(rep.diagnostics.nonmanifold_edges, 0, "arch/{section}/{cname}");
            assert!(rep.diagnostics.zones.iter().all(|z| z.inverted_faces == 0));
            assert!(signed_volume(&mesh) > 0.0);
        }
    }
}
