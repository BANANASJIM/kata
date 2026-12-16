//! Shape a rest muscle locally or bind it to two independently moving attachment patches.
mod attachment;
mod profile;
use crate::structure::{spread, volume};
pub use attachment::Binding;
use attachment::Motion;
use glam::{DVec3, Vec3};
use kata_kernel::field::{displace_mesh, geodesic};
use kata_lib::mesh::position_remap;
use kata_model::Mesh;
pub use profile::Profile;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub bone: String,
    point_ids: Vec<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    pub origin: Region,
    pub insertion: Region,
    width_axis: [f64; 3],
    #[serde(default = "unit_scale")]
    width_scale: f64,
    #[serde(default = "unit_scale")]
    depth_scale: f64,
    #[serde(default)]
    guide_m: [f64; 3],
}

// Intrinsic distances keep the profile locked at both broad attachments, including on a bent muscle.
fn stations(mesh: &Mesh, ends: [&Motion; 2]) -> Result<Vec<f64>, String> {
    let twins = position_remap(&mesh.positions);
    let [a, b] = ends.map(|end| geodesic::distances(mesh, &twins, end.rows.iter().map(|&v| (v, 0.))));
    twins
        .iter()
        .map(|&r| {
            let u = f64::from(a[r as usize]);
            let v = f64::from(b[r as usize]);
            if !(u + v).is_finite() {
                return Err("each muscle component must reach both attachments".into());
            }
            if u + v == 0. {
                return Err("overlapping muscle attachments".into());
            }
            Ok(u / (u + v))
        })
        .collect()
}

fn bell(t: f64) -> f64 {
    4. * t * (1. - t)
}

// Least-squares quadratic through both patch centres. The residual retains the atlas' original profile.
fn curvature(points: &[DVec3], ts: &[f64], a: DVec3, b: DVec3) -> Result<DVec3, String> {
    let mut bend = DVec3::ZERO;
    let mut mass = 0.;
    for (&p, &t) in points.iter().zip(ts) {
        let w = bell(t);
        bend += w * (p - a.lerp(b, t));
        mass = w.mul_add(w, mass);
    }
    if mass == 0. {
        return Err("select attachments leaving interior muscle vertices".into());
    }
    Ok(bend / mass)
}

const fn unit_scale() -> f64 {
    1.
}

fn check_rest(mesh: &Mesh, width: f64, depth: f64) -> Result<(), String> {
    if !(width > 0. && depth > 0. && width.is_finite() && depth.is_finite()) {
        return Err("width_scale and depth_scale must be positive and finite".into());
    }
    if !mesh.morphs.is_empty() {
        return Err("use a rest muscle without morph targets".into());
    }
    Ok(())
}

impl Shape {
    #[must_use]
    pub fn defaults() -> Value {
        json!({"width_scale":unit_scale(),"depth_scale":unit_scale(),"guide_m":<[f64;3]>::default()})
    }

    pub fn edit(
        &self,
        mesh: &Mesh,
        bones: [&Mesh; 2],
        bindings: &[Binding; 2],
        lookup: &HashMap<u64, Vec<usize>>,
    ) -> Result<(Mesh, Value), String> {
        let width = self.width_scale;
        let depth = self.depth_scale;
        check_rest(mesh, width, depth)?;
        let mut pins = vec![None; mesh.positions.len()];
        let a = bindings[0].follow(&self.origin, bones[0], mesh, lookup, &mut pins)?;
        let b = bindings[1].follow(&self.insertion, bones[1], mesh, lookup, &mut pins)?;
        let ts = stations(mesh, [&a, &b])?;
        let points: Vec<_> = mesh.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
        let bend = curvature(&points, &ts, a.center, b.center)?;
        let axis = (b.center - a.center)
            .try_normalize()
            .ok_or("coincident attachment centres")?;
        let across = DVec3::from(self.width_axis)
            .reject_from_normalized(axis)
            .try_normalize()
            .ok_or("give a nonzero width_axis transverse to the muscle")?;
        let normal = axis.cross(across);
        let mut shifts = Vec::with_capacity(points.len());
        for ((&p, &t), pin) in points.iter().zip(&ts).zip(&pins) {
            let delta = pin.unwrap_or_else(|| {
                let centre = a.center.lerp(b.center, t);
                let radial = p - centre - bell(t) * bend;
                let edit = DVec3::from(self.guide_m)
                    + across * (width - 1.) * across.dot(radial)
                    + normal * (depth - 1.) * normal.dot(radial);
                let turn = a.rotation.slerp(b.rotation, t);
                a.shift.lerp(b.shift, t) + turn * (p - centre + bell(t) * edit) - (p - centre)
            });
            if !delta.as_vec3().is_finite() {
                return Err("non-finite muscle displacement".into());
            }
            shifts.push(delta.as_vec3());
        }
        let out = displace_mesh(mesh, &|i, _| shifts[i]).unwrap_or_else(|| mesh.clone());
        let after: Vec<_> = out.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
        let ids = mesh.point_keys();
        let end = |r: &Region, e: &Motion| {
            json!({
                "bone":r.bone,
                "count":e.rows.len(),
                "point_ids":e.rows.iter().map(|&i|ids[i]).collect::<Vec<_>>(),
                "offset_m":spread(e.offsets.clone()),
                "center_m":(e.center+e.shift).to_array()
            })
        };
        let volume_ratio = if kata_lib::mesh::boundary_loops(&mesh.positions, &mesh.indices).is_empty() {
            Some(volume(&after, &out.indices) / volume(&points, &mesh.indices))
        } else {
            None
        };
        let notes = json!({
            "origin":end(&self.origin,&a), "insertion":end(&self.insertion,&b),
            "width_scale":width,"depth_scale":depth,"guide_m":self.guide_m,
            "width_axis":across.to_array(), "depth_axis":normal.to_array(),
            "volume_ratio":volume_ratio,"peak_move_m":shifts.iter().map(|d|d.length()).fold(0_f32,f32::max)});
        Ok((out, notes))
    }
}
