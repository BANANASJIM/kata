//! Swept cards are closed, consistently oriented two-manifolds with smooth outer shading.

use std::collections::{BTreeMap, HashMap};

use glam::DVec3;
use kata_hair::{Around, CardsSpec, cards};
use kata_lib::curve::CurveGraph;
use kata_model::Mesh;

fn manifold_edge_audit(mesh: &Mesh) -> (usize, usize, usize) {
    let pids = mesh.point_ids.as_ref().expect("point_ids");
    let mut dir_counts: HashMap<(u64, u64), usize> = HashMap::new();
    let mut undir_counts: HashMap<(u64, u64), usize> = HashMap::new();

    for poly in mesh.polygons() {
        let m = poly.corners.len();
        for i in 0..m {
            let a = pids[poly.corners[i] as usize];
            let b = pids[poly.corners[(i + 1) % m] as usize];
            assert_ne!(a, b, "degenerate polygon edge on point_id {a}");
            *dir_counts.entry((a, b)).or_insert(0) += 1;
            let key = if a < b { (a, b) } else { (b, a) };
            *undir_counts.entry(key).or_insert(0) += 1;
        }
    }
    let boundary = undir_counts.values().filter(|&&c| c == 1).count();
    let non_manifold = undir_counts.values().filter(|&&c| c > 2).count();
    let consistent = dir_counts
        .iter()
        .filter(|&(&(a, b), &c)| c != 1 || dir_counts.get(&(b, a)).copied().unwrap_or(0) != 1)
        .count();
    (boundary, non_manifold, consistent)
}

fn simple_strand_mesh() -> Mesh {
    let pts = vec![
        DVec3::new(0.0, 1.0, 0.0),
        DVec3::new(0.0, 0.7, 0.02),
        DVec3::new(0.0, 0.4, 0.03),
        DVec3::new(0.0, 0.1, 0.01),
    ];
    let n = pts.len();
    CurveGraph::from_parts(
        pts,
        vec![0.04, 0.038, 0.03, 0.015],
        vec![0.012, 0.012, 0.01, 0.005],
        vec![0.0; n],
        vec![DVec3::Z; n],
        true,
        vec![[0, 1], [1, 2], [2, 3]],
        BTreeMap::new(),
    )
    .expect("graph")
    .to_mesh()
    .expect("mesh")
}

fn y_split_mesh(branches: usize) -> Mesh {
    let mut pts = vec![
        DVec3::new(0.0, 1.0, 0.0),
        DVec3::new(0.0, 0.7, 0.0),
        DVec3::new(0.0, 0.5, 0.0),
    ];
    let mut widths = vec![0.06_f32, 0.06, 0.06];
    let mut thicks = vec![0.016_f32, 0.016, 0.016];
    let mut edges = vec![[0, 1], [1, 2]];
    for b in 0..branches {
        #[allow(clippy::cast_precision_loss)]
        let frac = if branches == 1 {
            0.0
        } else {
            2.0 * (b as f64) / ((branches - 1) as f64) - 1.0
        };
        let base = pts.len();
        pts.push(DVec3::new(frac * 0.04, 0.3, 0.01));
        pts.push(DVec3::new(frac * 0.08, 0.1, 0.02));
        widths.extend_from_slice(&[0.025, 0.012]);
        thicks.extend_from_slice(&[0.01, 0.005]);
        edges.push([2, base]);
        edges.push([base, base + 1]);
    }
    let n = pts.len();
    CurveGraph::from_parts(
        pts,
        widths,
        thicks,
        vec![0.0; n],
        vec![DVec3::Z; n],
        true,
        edges,
        BTreeMap::new(),
    )
    .expect("graph")
    .to_mesh()
    .expect("mesh")
}

#[test]
fn closed_sections_and_all_tips_are_watertight_manifold() {
    let curves = simple_strand_mesh();
    for (sec, grooves) in [("crescent", 0), ("diamond", 0), ("crescent", 1), ("crescent", 2)] {
        for tip in ["welded_point", "quad_chisel", "blunt_cap"] {
            let spec = CardsSpec {
                section: sec.into(),
                custom_section: None,
                custom_closed: true,
                grooves,
                tip: Some(tip.into()),
                tip_width: Some(1.0),
                taper_from: None,
                max_turn_deg: None,
                root_thickness_floor: 0.01,
                uv_pad: 0.005,
                uv_layout: "atlas_rows".into(),
                uv_density: "area".into(),
                uv_slots: 8,
                uv_slot_attr: None,
                cap_roots: true,
                release_aspect: 1.0,
                release_rings: 4,
            };
            let (mesh, rep) = cards(&curves, &spec, Around::default()).expect("cards");
            assert!(rep.polygons > 0);
            let (boundary, non_manifold, bad_orient) = manifold_edge_audit(&mesh);
            assert_eq!(boundary, 0, "{sec}/{tip} had {boundary} open boundary edges");
            assert_eq!(non_manifold, 0, "{sec}/{tip} had {non_manifold} non-manifold edges");
            assert_eq!(
                bad_orient, 0,
                "{sec}/{tip} had {bad_orient} inconsistently oriented edges"
            );
            if grooves == 0 && tip != "welded_point" {
                let sizes = mesh.polygon_sizes.as_ref().expect("sizes");
                assert!(sizes.iter().all(|&s| s == 4), "{sec}/{tip} must be all-quad");
            }
        }
    }
}

#[test]
fn bifurcation_and_trifurcation_are_watertight_manifold() {
    for branches in [2_usize, 3_usize] {
        let curves = y_split_mesh(branches);
        for (sec, grooves) in [("crescent", 0), ("diamond", 0), ("crescent", 1), ("crescent", 2)] {
            let spec = CardsSpec {
                section: sec.into(),
                custom_section: None,
                custom_closed: true,
                grooves,
                tip: Some("welded_point".into()),
                tip_width: Some(1.0),
                taper_from: None,
                max_turn_deg: None,
                root_thickness_floor: 0.01,
                uv_pad: 0.005,
                uv_layout: "atlas_rows".into(),
                uv_density: "area".into(),
                uv_slots: 8,
                uv_slot_attr: None,
                cap_roots: true,
                release_aspect: 1.0,
                release_rings: 4,
            };
            let (mesh, rep) = cards(&curves, &spec, Around::default()).expect("split cards");
            assert_eq!(rep.splits, 1);
            let (boundary, non_manifold, bad_orient) = manifold_edge_audit(&mesh);
            assert_eq!(boundary, 0, "K={branches} {sec} had {boundary} open boundary edges");
            assert_eq!(
                non_manifold, 0,
                "K={branches} {sec} had {non_manifold} non-manifold edges"
            );
            assert_eq!(
                bad_orient, 0,
                "K={branches} {sec} had {bad_orient} inconsistently oriented edges"
            );
        }
    }
}

fn outer_normal_split_count(mesh: &Mesh) -> usize {
    let pids = mesh.point_ids.as_ref().expect("point_ids");
    let nrms = mesh.normals.as_ref().expect("normals");
    let kata_model::Values::I32(outer_vals) = &mesh.attributes.get("region/outer").expect("region/outer").values else {
        panic!("region/outer must be i32");
    };
    let mut by_pid: HashMap<u64, Vec<DVec3>> = HashMap::new();
    for (fi, poly) in mesh.polygons().into_iter().enumerate() {
        if outer_vals[fi] == 0 {
            continue;
        }
        for &vid in &poly.corners {
            let n = glam::Vec3::from_array(nrms[vid as usize]).as_dvec3();
            by_pid.entry(pids[vid as usize]).or_default().push(n);
        }
    }
    by_pid
        .values()
        .filter(|ns| {
            ns.len() >= 2 && {
                let ref_n = ns[0];
                ns.iter().any(|n| n.dot(ref_n) < 0.999)
            }
        })
        .count()
}

#[test]
fn y_split_and_canopy_preserve_smooth_outer_normals() {
    for sec in ["crescent", "diamond"] {
        let curves = y_split_mesh(2);
        let spec = CardsSpec {
            section: sec.into(),
            custom_section: None,
            custom_closed: true,
            grooves: 0,
            tip: Some("welded_point".into()),
            tip_width: Some(1.0),
            taper_from: None,
            max_turn_deg: None,
            root_thickness_floor: 0.01,
            uv_pad: 0.005,
            uv_layout: "atlas_rows".into(),
            uv_density: "area".into(),
            uv_slots: 8,
            uv_slot_attr: None,
            cap_roots: true,
            release_aspect: 1.0,
            release_rings: 4,
        };
        let (mesh, _) = cards(&curves, &spec, Around::default()).expect("y_split cards");
        assert_eq!(manifold_edge_audit(&mesh), (0, 0, 0));
        assert_eq!(
            outer_normal_split_count(&mesh),
            0,
            "{sec} Y-split introduced hard outer normal splits"
        );
    }
}
