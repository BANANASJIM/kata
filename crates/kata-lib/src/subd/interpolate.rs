use super::{Cage, Surface, Topology, float};
use kata_model::Mesh;

/// Invert the Catmark vertex limit masks on a welded quad net by iterative refinement.
/// On regular patches this is a tensor product of two cubic B-spline interpolation solves.
pub fn interpolate(mesh: &mut Mesh, iterations: usize) -> Result<f64, String> {
    let cage = Cage::new(mesh)?;
    if cage.faces.iter().any(|f| f.len() != 4) || cage.positions.len() != mesh.positions.len() {
        return Err("limit interpolation needs a welded all-quad cage".into());
    }
    let target = cage.positions;
    let surface = Surface {
        rows: (0..target.len()).map(|i| vec![(i, 1.)]).collect(),
        faces: cage.faces,
        parents: Vec::new(),
        chains: Vec::new(),
        linear: Vec::new(),
    };
    let topology = Topology::new(&surface)?;
    topology.check_fans(&surface, &cage.first)?;
    let masks: Vec<_> = topology
        .rings
        .iter()
        .enumerate()
        .map(|(i, r)| r.limit(&surface, i))
        .collect();
    let mut points = target.clone();
    let mut next = points.clone();
    for _ in 0..iterations {
        for (i, mask) in masks.iter().enumerate() {
            next[i] = points[i] + (target[i] - super::apply(mask, &points));
        }
        std::mem::swap(&mut points, &mut next);
    }
    mesh.positions = points.iter().copied().map(float).collect::<Vec<_>>().into();
    let stored: Vec<_> = mesh.positions.iter().copied().map(super::double).collect();
    Ok(masks
        .iter()
        .zip(target)
        .map(|(mask, t)| super::apply(mask, &stored).distance(t))
        .fold(0., f64::max))
}
