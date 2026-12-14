use crate::recipe::edit::rows_by_id;
use kata_kernel::hinge;
use kata_model::{Mesh, interpolated_percentile};
use serde::Serialize;

#[derive(Serialize, Default)]
pub struct Bends {
    edge_point_ids: Vec<[u64; 2]>,
    faces: Vec<[usize; 2]>,
    reference_deg: Vec<Option<f32>>,
    delta_deg: Vec<Option<f32>>,
    p95_abs_deg: Option<f64>,
}

pub fn report(mesh: &Mesh, faces: &[usize], posed: &[[f32; 3]], reference: &[[f32; 3]]) -> Bends {
    let ids = mesh.point_keys();
    let copies = rows_by_id(mesh);
    let faces = faces
        .iter()
        .map(|&i| (i, mesh.indices[i].map(|v| copies[&ids[v as usize]][0])));
    let mut bends = Bends::default();
    let mut errors = Vec::new();
    for hinge in hinge::pairs(faces) {
        let angle = |x: &[[f32; 3]]| hinge::measure(hinge.points.map(|i| x[i].into())).map(|(a, _)| a);
        let base = angle(reference);
        let delta = angle(posed).zip(base).map(|(x, y)| {
            let a = x - y;
            let deg = a.sin().atan2(a.cos()).to_degrees();
            errors.push(f64::from(deg.abs()));
            deg
        });
        let [a, b, _, _] = hinge.points;
        bends.edge_point_ids.push([ids[a], ids[b]]);
        bends.faces.push(hinge.faces);
        bends.reference_deg.push(base.map(f32::to_degrees));
        bends.delta_deg.push(delta);
    }
    bends.p95_abs_deg = (!errors.is_empty()).then(|| interpolated_percentile(&errors, 95.));
    bends
}
