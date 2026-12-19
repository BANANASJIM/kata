use std::collections::BTreeMap;

use kata_kernel::curves::{Graph, Target, reversals};
use pyo3::prelude::*;

use super::{Geometry, from_python, input, vectors};

type Solution<'py> = (BTreeMap<String, Bound<'py, PyAny>>, BTreeMap<String, f32>);

#[pyfunction]
pub(super) fn kernel_expression_bind<'py>(
    py: Python<'py>,
    geometry: Geometry,
    iterations: usize,
    controls: &Bound<'_, PyAny>,
) -> PyResult<Solution<'py>> {
    let controls: BTreeMap<String, Target> = from_python(controls, "controls")?;
    let mesh = &geometry.0;
    let graph = Graph::new(mesh);
    let mut deltas = BTreeMap::new();
    let mut errors = BTreeMap::new();
    for (name, target) in &controls {
        if target.basis.keys().any(|k| {
            k.strip_prefix("expression.")
                .is_some_and(|other| controls.contains_key(other))
        }) {
            return Err(input(format!("{name}: use mixes for authored controls")));
        }
        let (delta, error) = graph.solve(mesh, target, iterations).map_err(input)?;
        deltas.insert(format!("morph/expression.{name}"), vectors(py, &delta)?);
        errors.insert(name.clone(), error);
    }
    Ok((deltas, errors))
}

#[pyfunction]
pub(super) fn kernel_reversals(before: Geometry, after: Geometry) -> PyResult<Vec<(usize, f64)>> {
    if before.0.positions.len() != after.0.positions.len() {
        return Err(input("expected matching point counts"));
    }
    Ok(reversals(&before.0, &after.0))
}
