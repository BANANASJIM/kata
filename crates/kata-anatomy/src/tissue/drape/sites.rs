//! Resolve support locations on the input skin before assembling the membrane.
use super::{Band, Sampling};
use glam::DVec3;
use kata_model::Mesh;
use serde::Deserialize;
use std::cell::LazyCell;
use std::collections::{BTreeMap, HashMap};

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub(super) enum Site {
    World([f64; 3]),
    Material { point_weights: Vec<(u64, f64)> },
}

pub(super) type Paths<'a> = BTreeMap<&'a str, Vec<[f64; 3]>>;

pub(super) fn resolve<'a>(bands: &'a BTreeMap<String, Band>, mesh: &Mesh, map: &Sampling) -> Result<Paths<'a>, String> {
    let columns = LazyCell::new(|| {
        mesh.point_keys()
            .iter()
            .copied()
            .zip(map.columns.iter().copied())
            .collect::<HashMap<_, _>>()
    });
    let mut paths = Paths::new();
    for (name, band) in bands {
        let mut points = Vec::with_capacity(band.path.len());
        for site in &band.path {
            let point = match site {
                Site::World(p) => *p,
                Site::Material { point_weights } => {
                    let mut sum = DVec3::ZERO;
                    let mut total = 0.;
                    for &(id, weight) in point_weights {
                        let &column = columns
                            .get(&id)
                            .ok_or_else(|| format!("{name} refers to unknown skin point ID {id}"))?;
                        sum += map.controls[column] * weight;
                        total += weight;
                    }
                    if total == 0. {
                        return Err(format!("{name} needs point_weights with a nonzero sum"));
                    }
                    (sum / total).to_array()
                }
            };
            points.push(point);
        }
        paths.insert(name, points);
    }
    Ok(paths)
}
