//! How freely the push-off may move each module point: not at all on the seam, fully a band's width inside.
use kata_kernel::field::geodesic;
use kata_model::Mesh;

pub fn weights(module: &Mesh, seam: &[u32], band_m: f32) -> Vec<f32> {
    let count = module.positions.len();
    let twins: Vec<u32> = (0..).take(count).collect();
    let distance = geodesic::distances(module, &twins, seam.iter().map(|&v| (v as usize, 0.0)));
    distance[..count]
        .iter()
        .map(|&d| {
            let t = (d / band_m).clamp(0.0, 1.0);
            t * t * 2.0_f32.mul_add(-t, 3.0)
        })
        .collect()
}
