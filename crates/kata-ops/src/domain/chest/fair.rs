//! Soften creases: average the shape's offset from the skin over a few rings around the sharp points, seam held.
use glam::Vec3;
use kata_kernel::curves::{Graph, Relaxation};
use kata_model::Mesh;

use super::design::Fold;

/// `offsets` are per module point; `sharp` and `held` are module points.
pub fn smoothed(module: &Mesh, offsets: &[Vec3], sharp: &[usize], held: &[u32], fold: &Fold) -> Vec<Vec3> {
    let mut free = vec![false; offsets.len()];
    for &i in sharp {
        free[i] = true;
    }
    for _ in 0..fold.rings {
        let ring = free.clone();
        for face in module.indices.iter() {
            if face.iter().any(|&v| ring[v as usize]) {
                for &v in face {
                    free[v as usize] = true;
                }
            }
        }
    }
    for &i in held {
        free[i as usize] = false;
    }
    let pinned: Vec<bool> = free.iter().map(|f| !f).collect();
    let mut shifts: Vec<[f32; 3]> = offsets.iter().map(Vec3::to_array).collect();
    let settings = Relaxation {
        smooth: fold.smooth,
        min_area_ratio: 0.0,
        iterations: 0,
    };
    Graph::new(module).relax(module, &mut shifts, &pinned, &settings);
    shifts.into_iter().map(Vec3::from).collect()
}
