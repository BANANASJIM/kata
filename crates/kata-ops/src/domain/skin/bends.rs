use kata_kernel::hinge;
use kata_model::interpolated_percentile;
use serde::Serialize;

#[derive(Serialize, Default)]
pub struct Bends {
    edge_point_ids: Vec<[u64; 2]>,
    faces: Vec<[usize; 2]>,
    reference_deg: Vec<Option<f32>>,
    delta_deg: Vec<Option<f32>>,
    p95_abs_deg: Option<f64>,
}

pub fn report(ids: &[u64], pairs: &[hinge::Hinge], values: &[[f32; 4]]) -> Bends {
    let mut bends = Bends::default();
    let mut errors = Vec::new();
    for (hinge, &[base, delta, valid, measured]) in pairs.iter().zip(values) {
        let [a, b, _, _] = hinge.points;
        bends.edge_point_ids.push([ids[a], ids[b]]);
        bends.faces.push(hinge.faces);
        bends.reference_deg.push((valid > 0.).then_some(base));
        bends.delta_deg.push((measured > 0.).then_some(delta));
        if measured > 0. {
            errors.push(f64::from(delta.abs()));
        }
    }
    bends.p95_abs_deg = (!errors.is_empty()).then(|| interpolated_percentile(&errors, 95.));
    bends
}
