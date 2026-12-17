//! Fill only the interiors of fully edited material edges and quads.
use std::collections::HashMap;

use glam::DVec3;
use kata_model::{Mesh, SemanticPath};
use serde_json::Value;

use super::super::stations;
use crate::{Error, input, typed};

/// The bounding source samples in current grid indices. Consecutive source
/// stations can both survive only when their spacing spans whole new intervals.
fn bracket(i: u16, old: u16, new: u16) -> Option<([u16; 2], f64)> {
    if (u32::from(i) * u32::from(old)).is_multiple_of(u32::from(new)) {
        return Some(([i, i], 0.));
    }
    if !new.is_multiple_of(old) {
        return None;
    }
    let stride = new / old;
    let left = i - i % stride;
    Some(([left, left + stride], f64::from(i - left) / f64::from(stride)))
}

/// The offsets of points between fully edited ones, and whether some could not be told because the part no longer has
/// the samples around them.
pub(super) fn interpolate(
    mesh: &Mesh,
    resolution: &Value,
    applied: &HashMap<u64, DVec3>,
    rows_by_id: &HashMap<u64, Vec<usize>>,
) -> Result<(Vec<(u64, DVec3)>, bool), Error> {
    let source: HashMap<SemanticPath, [u16; 2]> = typed("panel_resolution", resolution)?;
    let (mut filled, mut missed) = (Vec::new(), false);
    let Some(step) = stations::source(&mesh.recipe) else {
        return Ok((filled, missed));
    };
    let grids = stations::grids(step)?.unwrap_or_default();
    let ids = stations::ids(step, &grids);
    let mut end = 0;
    for grid in &grids {
        let start = end;
        end += (usize::from(grid.steps) + 1) * usize::from(grid.columns);
        let Some(&[rows, cols]) = source.get(&grid.name) else {
            continue;
        };
        if rows < 2 || cols < 2 {
            return Err(input("panel_resolution needs at least two rows and columns"));
        }
        if grid.steps < rows && grid.columns <= cols {
            continue;
        }
        let present = |id: u64| rows_by_id.contains_key(&id);
        let known = ids[start..end].iter().any(|&id| present(id));
        let id = |r: u16, c: u16| ids[start + usize::from(r) * usize::from(grid.columns) + usize::from(c)];
        for r in 0..=grid.steps {
            let Some(([top, bottom], v)) = bracket(r, rows - 1, grid.steps) else {
                continue;
            };
            for c in 0..grid.columns {
                let Some(([left, right], u)) = bracket(c, cols - 1, grid.columns - 1) else {
                    continue;
                };
                if top == bottom && left == right {
                    continue;
                }
                let along = |y| Some(applied.get(&id(y, left))?.lerp(*applied.get(&id(y, right))?, u));
                if let (Some(a), Some(b)) = (along(top), along(bottom)) {
                    filled.push((id(r, c), a.lerp(b, v)));
                } else if !known || present(id(r, c)) {
                    let around = [id(top, left), id(top, right), id(bottom, left), id(bottom, right)];
                    missed |= around.iter().any(|&id| !present(id))
                        && around.iter().all(|id| !present(*id) || applied.contains_key(id));
                }
            }
        }
    }
    Ok((filled, missed))
}
