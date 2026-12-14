use super::{Cage, Topology, float};
use kata_model::Mesh;

/// Invert the Catmark vertex limit masks on a welded quad net by iterative refinement.
///
/// On regular patches this is a tensor product of two cubic B-spline interpolation solves.
/// The first count points specify limit targets. The rest stay fixed in the cage.
/// Return cage positions and maximum target error, leaving limit positions on the mesh.
pub fn interpolate(mesh: &mut Mesh, iterations: usize, count: usize) -> Result<(Vec<[f32; 3]>, f64), String> {
    let cage = Cage::new(mesh)?;
    if cage.faces.iter().any(|f| f.len() != 4) || cage.positions.len() != mesh.positions.len() {
        return Err("limit interpolation needs a welded all-quad cage".into());
    }
    let surface = cage.base(Vec::new(), false);
    let target = cage.positions;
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
        for (i, mask) in masks.iter().take(count).enumerate() {
            next[i] = points[i] + (target[i] - super::apply(mask, &points));
        }
        std::mem::swap(&mut points, &mut next);
    }
    let cage: Vec<_> = points.into_iter().map(float).collect();
    let stored: Vec<_> = cage.iter().copied().map(super::double).collect();
    let limit: Vec<_> = masks.iter().map(|mask| super::apply(mask, &stored)).collect();
    let error = limit
        .iter()
        .take(count)
        .zip(target)
        .map(|(p, t)| p.distance(t))
        .fold(0., f64::max);
    mesh.positions = limit.into_iter().map(float).collect::<Vec<_>>().into();
    Ok((cage, error))
}
