//! Local cross sections without a bone binding. Each connected shell has its own centre line and taper.
use super::{Sections, bell, check_rest, unit_scale};
use glam::{DVec2, DVec3, Vec3};
use kata_connections::{components, labels};
use kata_kernel::{field::Centres, field::displace_mesh, field::radial_kernel as kernel, least_squares};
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
    #[serde(default)]
    sections: Sections,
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
            || (self.sections.is_empty()
                && DVec3::from(self.guide_m) == DVec3::ZERO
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
            let weight = basis[2][k];
            let mut influence = weight;
            for &pin in &pins {
                let r2 = pin.distance_squared(points[k]);
                if r2 < radius2 {
                    influence *= 1. - kernel(r2 / radius2, true);
                }
            }
            let edit = DVec3::from(self.guide_m)
                + across * (self.width_scale - 1.) * x[k]
                + normal * (self.depth_scale - 1.) * z[k];
            let scale = DVec2::ONE.lerp(DVec2::new(self.width_scale, self.depth_scale), weight);
            let section = self
                .sections
                .shift(basis[1][k], [across, normal], scale * DVec2::new(x[k], z[k]));
            let fade = if weight > 0. { influence / weight } else { 0. };
            shifts[i] = (influence * edit + fade * section).as_vec3();
            if !(Vec3::from(mesh.positions[i]) + shifts[i]).is_finite() {
                return Err("non-finite muscle displacement. Reduce the scales or guide_m".into());
            }
        }
        Ok(free)
    }

    pub fn edit(&self, mesh: &Mesh, lookup: &HashMap<u64, Vec<usize>>) -> Result<(Mesh, Value), String> {
        self.sections.check()?;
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
        let (twins, fixed) = labels(&self.fixed, mesh, lookup)?;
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
        let out = displace_mesh(mesh, Centres::Stay, &|i, _| shifts[twins[i] as usize]).unwrap_or_else(|| mesh.clone());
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
        let mut notes = json!({
            "long_axis":axis.to_array(), "width_axis":across.to_array(), "depth_axis":normal.to_array(),
            "width_scale":self.width_scale,"depth_scale":self.depth_scale,"guide_m":self.guide_m,
            "fixed":self.fixed,"components":shells.len(),"inactive_component_ids":inactive,
            "movable":movable,"moved":moved,"peak_move_m":peak
        });
        if !self.sections.is_empty() {
            notes["sections"] = json!(self.sections);
        }
        Ok((out, notes))
    }
}
