use super::opening::Opening;
use crate::Error;
pub(super) use kata_face::eyes::rim::{describe, identify};
use kata_model::Mesh;
pub(super) fn drivers(mesh: &Mesh, openings: &[Opening]) -> Result<std::collections::BTreeMap<String, String>, Error> {
    use crate::core::structure::{self, Binding};
    let keys = mesh.point_keys();
    let mut drivers = std::collections::BTreeMap::new();
    for (index, step) in mesh
        .recipe
        .iter()
        .enumerate()
        .filter(|(_, step)| step.op == structure::BIND)
    {
        let binding = Binding::read(step)?;
        for o in openings {
            let rim = o
                .ring()
                .into_iter()
                .map(|v| keys[v])
                .collect::<std::collections::BTreeSet<_>>();
            if binding.stations.iter().all(|s| rim.contains(&s.id)) {
                drivers.insert(o.side.to_owned(), step.name(index));
            }
        }
    }
    Ok(drivers)
}
