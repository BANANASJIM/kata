use glam::{DVec3, Vec3};
use kata_lib::project::Projector;
use kata_model::{Attribute, Level, Mesh};
use kata_simulate::Settings;
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn patch(cols: u32, rows: u32, span: f64, height: f64, radius: f64) -> Mesh {
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for j in 0..rows {
        let lat = height * (2. * f64::from(j) / f64::from(rows - 1) - 1.);
        for i in 0..cols {
            let lon = span * (2. * f64::from(i) / f64::from(cols - 1) - 1.);
            let dir = DVec3::new(lon.sin() * lat.cos(), lat.sin(), lon.cos() * lat.cos());
            positions.push((radius * dir).as_vec3().to_array());
            if i + 1 < cols && j + 1 < rows {
                let start = j * cols + i;
                indices.extend([
                    [start, start + 1, start + cols + 1],
                    [start, start + cols + 1, start + cols],
                ]);
            }
        }
    }
    Mesh {
        positions: positions.into(),
        indices: indices.into(),
        point_ids: Some((0..u64::from(cols * rows)).collect()),
        ..Mesh::default()
    }
}

fn membrane(mesh: &mut Mesh) {
    let mut moduli = Attribute::floats(2, [10., 30.]);
    moduli.level = Level::Part;
    mesh.attributes.insert("soft_moduli_n_m".into(), moduli);
    mesh.attributes.insert(
        "rest".into(),
        Attribute::floats(3, mesh.positions.as_flattened().to_vec()),
    );
}

fn slide(film: &Mesh, wall: &Mesh) -> Value {
    let projector = Projector::new(wall, None).expect("support");
    let mut targets = Vec::new();
    let mut bary = Vec::new();
    let mut gaps = Vec::new();
    for &p in film.positions.iter() {
        let hit = projector.closest(p);
        let tri = wall.indices[hit.anchor.face as usize];
        let [a, b, c] = tri.map(|i| Vec3::from(wall.positions[i as usize]).as_dvec3());
        let normal = (b - a).cross(c - a).normalize();
        gaps.push((Vec3::from(p).as_dvec3() - a).dot(normal));
        targets.push(tri);
        bary.push(hit.anchor.barycentric);
    }
    json!({"body":"film","support":"wall","kind":"slide","points":film.point_keys(),
        "targets":targets,"bary":bary,"gaps_m":gaps,"stiffness_n_m":1e6,"tolerance_m":1e-4})
}

#[test]
fn spherical_slide_at_a_shared_parallel() {
    let wall = patch(17, 13, 0.85, 0.45, 0.1);
    for (cols, rows) in [(2, 3), (7, 5)] {
        for gap in [0.002, 0., -0.001] {
            let mut film = patch(cols, rows, 0.13, 0.11, 0.1 + gap);
            membrane(&mut film);
            let loads: BTreeMap<_, _> = film
                .point_keys()
                .iter()
                .map(|i| (i.to_string(), [0.09, 0., 0.]))
                .collect();
            let settings: Settings = serde_json::from_value(json!({
                "bodies":{"film":{"guide_n_m":10.,"loads_n":loads},"wall":{}},
                "attachments":[slide(&film,&wall)],"backend":"stark","threads":1,"iterations":180,"tolerance_n":1e-6
            }))
            .expect("settings");
            let meshes = BTreeMap::from([("film".into(), &film), ("wall".into(), &wall)]);
            let result = settings.solve(&meshes, &BTreeMap::new()).expect("slide solve");
            assert_eq!(result["progress"]["converged"], true, "{}", result["progress"]);
            let positions: Vec<[f64; 3]> =
                serde_json::from_value(result["bodies"]["film"]["positions_m"].clone()).expect("positions");
            for (point, before) in positions.into_iter().zip(film.positions.iter()) {
                assert!(point[0] - f64::from(before[0]) > 0.008);
                assert!((DVec3::from(point).length() - 0.1 - gap).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn rigid_and_fully_pinned_soft_obstacles_use_different_references() {
    let mut film = patch(2, 2, 0.3, 0.3, 0.1);
    membrane(&mut film);
    let mut wall = Mesh {
        positions: [[-0.02, 0., 0.08], [0.02, 0., 0.08], [0., 0., 0.12]].into(),
        indices: [[0, 1, 2]].into(),
        point_ids: Some([0, 1, 2].into()),
        ..Mesh::default()
    };
    membrane(&mut wall);
    for mesh in [&mut film, &mut wall] {
        mesh.positions = mesh.positions.iter().map(|&[x, y, z]| [x, y, z + 0.1]).collect();
    }
    let settings: Settings = serde_json::from_value(json!({
        "bodies":{"film":{"guide_n_m":10.,"thickness_m":0.001},"wall":{"fixed":[0,1,2],"thickness_m":0.001}},
        "cross_contact_mode":"ignore_rest_overlap","contacts":[["film","wall"]],
        "iterations":50,"tolerance_n":1e-6,"backend":"stark"
    }))
    .expect("settings");
    let solve = |wall: &Mesh| {
        settings.solve(
            &BTreeMap::from([("film".into(), &film), ("wall".into(), wall)]),
            &BTreeMap::new(),
        )
    };
    let audit = &solve(&wall).expect("pinned membrane")["geometry"];
    assert_eq!(audit["inherited_rest_overlaps"].as_array().expect("overlaps").len(), 1);
    wall.attributes.remove("soft_moduli_n_m");
    assert!(
        solve(&wall)
            .expect_err("new crossing")
            .to_string()
            .contains("crosses at the start")
    );
}

#[test]
fn malformed_slide_samples_are_invalid_before_solving() {
    let mut group = slide(&patch(2, 3, 0.13, 0.11, 0.102), &patch(17, 13, 0.85, 0.45, 0.1));
    for key in ["points", "targets", "bary", "gaps_m"] {
        let saved = group[key][0].take();
        for invalid in [Value::Null, json!(true), json!("1")] {
            group[key][0] = invalid;
            let spec = json!({"bodies":{},"attachments":[group],"iterations":1,"tolerance_n":1e-6});
            assert!(serde_json::from_value::<Settings>(spec).is_err());
        }
        group[key][0] = saved;
    }
}
