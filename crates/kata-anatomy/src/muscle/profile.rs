//! Local cross sections without a bone binding. Each connected shell has its own centre line and taper.
use super::{bell, check_rest, unit_scale};
use crate::registration::kernel;
use glam::{DVec2, DVec3, Vec3};
use kata_kernel::{
    field::{displace_mesh, referenced},
    least_squares,
};
use kata_model::Mesh;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    long_axis: [f64; 3],
    width_axis: [f64; 3],
    fixed: Vec<u64>,
    #[serde(default = "unit_scale")]
    width_scale: f64,
    #[serde(default = "unit_scale")]
    depth_scale: f64,
    #[serde(default)]
    guide_m: [f64; 3],
}

// Split seam rows with the same ID share a vertex. Coincident points with different IDs
// can belong to separate shells.
pub(super) fn components(mesh: &Mesh, twins: &[u32]) -> Vec<Vec<usize>> {
    let mut neighbors = vec![Vec::new(); twins.len()];
    for face in mesh.indices.iter() {
        let [a, b, c] = face.map(|i| twins[i as usize] as usize);
        neighbors[a].push(b);
        neighbors[b].push(c);
        neighbors[c].push(a);
    }
    let mut shells = Vec::new();
    for seed in 0..neighbors.len() {
        if neighbors[seed].is_empty() {
            continue;
        }
        let mut rows = Vec::new();
        let mut stack = vec![seed];
        while let Some(i) = stack.pop() {
            if !neighbors[i].is_empty() {
                rows.push(i);
                stack.append(&mut neighbors[i]);
            }
        }
        shells.push(rows);
    }
    shells
}

// Remove the quadratic trend of each transverse coordinate before scaling.
// The fit uses the whole shell, including its fixed points.
fn residual(points: &[DVec3], axis: DVec3, basis: &[Vec<f64>]) -> Result<Vec<f64>, String> {
    let mut values: Vec<_> = points.iter().map(|p| p.dot(axis)).collect();
    let fit = least_squares::solve(basis, &values, &[0.; 3])?;
    for (column, coefficient) in basis.iter().zip(fit) {
        for (value, weight) in values.iter_mut().zip(column) {
            *value -= coefficient * weight;
        }
    }
    Ok(values)
}

impl Profile {
    fn shell(
        &self,
        mesh: &Mesh,
        rows: &[usize],
        [axis, across, normal]: [DVec3; 3],
        fixed: &[bool],
        shifts: &mut [Vec3],
    ) -> Result<usize, String> {
        let points: Vec<_> = rows.iter().map(|&i| Vec3::from(mesh.positions[i]).as_dvec3()).collect();
        let mut t: Vec<_> = points.iter().map(|p| p.dot(axis)).collect();
        let lo = t.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if hi <= lo {
            return Ok(0);
        }
        for u in &mut t {
            *u = (*u - lo) / (hi - lo);
        }
        let weights: Vec<_> = t.iter().copied().map(bell).collect();
        let free = rows
            .iter()
            .zip(&weights)
            .filter(|&(&i, &w)| !fixed[i] && w > 0.)
            .count();
        if free == 0
            || (DVec3::from(self.guide_m) == DVec3::ZERO
                && DVec2::new(self.width_scale, self.depth_scale) == DVec2::ONE)
        {
            return Ok(free);
        }
        let basis = [vec![1.; rows.len()], t, weights];
        let x = residual(&points, across, &basis)?;
        let z = residual(&points, normal, &basis)?;
        // A thin shell has two nearby surfaces. Use a single spatial field
        // for both, tapering independently at every fixed point.
        let radius2 = x.iter().chain(&z).map(|v| v * v).sum::<f64>()
            / f64::from(u32::try_from(rows.len()).expect("mesh indices fit u32"));
        let pins: Vec<_> = rows
            .iter()
            .zip(&points)
            .filter_map(|(&i, &p)| fixed[i].then_some(p))
            .collect();
        for (k, &i) in rows.iter().enumerate() {
            if fixed[i] {
                continue;
            }
            let mut influence = basis[2][k];
            for &pin in &pins {
                let r2 = pin.distance_squared(points[k]);
                if r2 < radius2 {
                    influence *= 1. - kernel(r2 / radius2, true);
                }
            }
            let edit = DVec3::from(self.guide_m)
                + across * (self.width_scale - 1.) * x[k]
                + normal * (self.depth_scale - 1.) * z[k];
            shifts[i] = (influence * edit).as_vec3();
            if !(Vec3::from(mesh.positions[i]) + shifts[i]).is_finite() {
                return Err("non-finite muscle displacement. Reduce the scales or guide_m".into());
            }
        }
        Ok(free)
    }

    pub(super) fn labels(
        fixed_ids: &[u64],
        mesh: &Mesh,
        lookup: &HashMap<u64, Vec<usize>>,
    ) -> Result<(Vec<u32>, Vec<bool>), String> {
        let used = referenced(mesh);
        let mut twins = vec![0; mesh.positions.len()];
        for (id, rows) in lookup {
            let first = rows.iter().copied().find(|&i| used[i]).unwrap_or(rows[0]);
            for &i in rows {
                if used[i] && Vec3::from(mesh.positions[i]) != Vec3::from(mesh.positions[first]) {
                    return Err(format!("separated seam rows for muscle point ID {id}"));
                }
                twins[i] = u32::try_from(first).map_err(|e| e.to_string())?;
            }
        }
        let mut fixed = vec![false; twins.len()];
        for id in fixed_ids {
            let rows = lookup.get(id).ok_or_else(|| {
                format!("no muscle point ID {id}. Select fixed IDs from character.part(path).point_ids")
            })?;
            let first = twins[rows[0]] as usize;
            if !used[first] {
                return Err(format!(
                    "fixed muscle point ID {id} is unused. Select points on the surface"
                ));
            }
            if std::mem::replace(&mut fixed[first], true) {
                return Err(format!("repeated fixed muscle point ID {id}. Use distinct IDs"));
            }
        }
        Ok((twins, fixed))
    }

    pub fn edit(&self, mesh: &Mesh, lookup: &HashMap<u64, Vec<usize>>) -> Result<(Mesh, Value), String> {
        check_rest(mesh, self.width_scale, self.depth_scale)?;
        let axis = DVec3::from(self.long_axis)
            .try_normalize()
            .ok_or("give a nonzero long_axis")?;
        let width = DVec3::from(self.width_axis)
            .try_normalize()
            .ok_or("give a nonzero width_axis")?;
        let cross = axis.cross(width);
        if cross.length_squared() <= f64::EPSILON {
            return Err("give a width_axis transverse to long_axis".into());
        }
        let normal = cross.normalize();
        let across = normal.cross(axis);
        let (twins, fixed) = Self::labels(&self.fixed, mesh, lookup)?;
        let ids = mesh.point_keys();
        let shells = components(mesh, &twins);
        let mut shifts = vec![Vec3::ZERO; twins.len()];
        let mut movable = 0;
        let mut inactive = Vec::new();
        for rows in &shells {
            let count = self.shell(mesh, rows, [axis, across, normal], &fixed, &mut shifts)?;
            if count == 0 {
                inactive.push(ids[rows[0]]);
            }
            movable += count;
        }
        if movable == 0 {
            return Err(
                "no movable interior points. Check long_axis and leave some points between the ends out of fixed"
                    .into(),
            );
        }
        let out = displace_mesh(mesh, &|i, _| shifts[twins[i] as usize]).unwrap_or_else(|| mesh.clone());
        let mut moved = 0;
        let mut peak = 0_f64;
        for &i in shells.iter().flatten() {
            let before = Vec3::from(mesh.positions[i]).as_dvec3();
            let after = Vec3::from(out.positions[i]).as_dvec3();
            if before != after {
                moved += 1;
                peak = peak.max(before.distance(after));
            }
        }
        let notes = json!({
            "long_axis":axis.to_array(), "width_axis":across.to_array(), "depth_axis":normal.to_array(),
            "width_scale":self.width_scale,"depth_scale":self.depth_scale,"guide_m":self.guide_m,
            "fixed":self.fixed,"components":shells.len(),"inactive_component_ids":inactive,
            "movable":movable,"moved":moved,"peak_move_m":peak
        });
        Ok((out, notes))
    }
}
