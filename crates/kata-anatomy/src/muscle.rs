//! Local muscle profiles, two-ended shaping and independently driven surface patches.
mod attachment;
pub mod connections;
mod field;
pub mod follow;
mod profile;
use crate::structure::{spread, volume};
pub use attachment::Binding;
use attachment::Motion;
use glam::{DMat3, DVec3, Vec3};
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
fn stations(mesh: &Mesh, twins: &[u32], ends: [&[usize]; 2]) -> Result<Vec<f64>, String> {
    let [a, b] = ends.map(|end| geodesic::distances(mesh, twins, end.iter().map(|&v| (twins[v] as usize, 0.))));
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

const REBIND: &str =
    "changed attachment selection requires a new muscle binding. Use muscle_connection to edit the selected patch.";

fn check_rest(mesh: &Mesh, width: f64, depth: f64) -> Result<(), String> {
    if !(width > 0. && depth > 0. && width.is_finite() && depth.is_finite()) {
        return Err("width_scale and depth_scale must be positive and finite".into());
    }
    if !mesh.morphs.is_empty() {
        return Err("use a rest muscle without morph targets".into());
    }
    Ok(())
}

struct Taper {
    points: Vec<DVec3>,
    twins: Vec<u32>,
    centers: [DVec3; 2],
    across: DVec3,
    normal: DVec3,
    local: Vec<DVec3>,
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
        let mut placements = HashMap::new();
        bindings[0].placements(&self.origin, bones[0], &mut placements)?;
        bindings[1].placements(&self.insertion, bones[1], &mut placements)?;
        self.deform(mesh, lookup, placements)
    }

    fn taper(&self, mesh: &Mesh, lookup: &HashMap<u64, Vec<usize>>) -> Result<Taper, String> {
        let width = self.width_scale;
        let depth = self.depth_scale;
        check_rest(mesh, width, depth)?;
        let twins = position_remap(&mesh.positions);
        let rows = |region: &Region| {
            region
                .point_ids
                .iter()
                .map(|id| {
                    lookup
                        .get(id)
                        .map(|r| r[0])
                        .ok_or_else(|| format!("missing attached muscle point {id}"))
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let ends = [rows(&self.origin)?, rows(&self.insertion)?];
        let ts = stations(mesh, &twins, [&ends[0], &ends[1]])?;
        let points: Vec<_> = mesh.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
        let [a, b] = ends.each_ref().map(|rows| {
            let n = f64::from(u32::try_from(rows.len()).expect("mesh indices fit u32"));
            rows.iter().map(|&i| points[i]).sum::<DVec3>() / n
        });
        let bend = curvature(&points, &ts, a, b)?;
        let axis = (b - a).try_normalize().ok_or("coincident attachment centres")?;
        let across = DVec3::from(self.width_axis)
            .reject_from_normalized(axis)
            .try_normalize()
            .ok_or("give a nonzero width_axis transverse to the muscle")?;
        let normal = axis.cross(across);
        let local = points
            .iter()
            .zip(&ts)
            .map(|(&p, &t)| {
                let centre = a.lerp(b, t);
                let radial = p - centre - bell(t) * bend;
                let edit = DVec3::from(self.guide_m)
                    + across * (width - 1.) * across.dot(radial)
                    + normal * (depth - 1.) * normal.dot(radial);
                bell(t) * edit
            })
            .collect();
        Ok(Taper {
            points,
            twins,
            centers: [a, b],
            across,
            normal,
            local,
        })
    }

    fn deform(
        &self,
        mesh: &Mesh,
        lookup: &HashMap<u64, Vec<usize>>,
        mut placements: HashMap<u64, attachment::Placement>,
    ) -> Result<(Mesh, Value), String> {
        let Taper {
            points,
            twins,
            centers,
            across,
            normal,
            local,
        } = self.taper(mesh, lookup)?;
        let mut pins = vec![None; mesh.positions.len()];
        let a = self.origin.follow(&mut placements, mesh, lookup, &mut pins, &local)?;
        let b = self
            .insertion
            .follow(&mut placements, mesh, lookup, &mut pins, &local)?;
        for (id, placement) in placements {
            attachment::constrain(mesh, lookup, &mut pins, id, placement, &local)?;
        }
        // The geodesic graph welds coincident positions even when their
        // stable IDs differ. A selected copy constrains its representative.
        for (i, &row) in twins.iter().enumerate() {
            if let Some(delta) = pins[i]
                && pins[row as usize].replace(delta).is_some_and(|d| d != delta)
            {
                return Err("conflicting attachments at one welded muscle point".into());
            }
        }
        let mut shifts = vec![Vec3::ZERO; mesh.positions.len()];
        let prior = DMat3::from_quat(a.rotation.slerp(b.rotation, 0.5)) - DMat3::IDENTITY;
        for rows in profile::components(mesh, &twins) {
            // Added pins may lie on the shaped belly, where the local edit is nonzero.
            let sites = rows
                .iter()
                .filter_map(|&i| pins[i].map(|d| (points[i] + local[i], d - local[i])));
            let field = field::Field::new(sites, prior);
            for i in rows {
                let delta = pins[i].unwrap_or_else(|| {
                    let edit = local[i];
                    edit + field.shift(points[i] + edit)
                });
                if !delta.as_vec3().is_finite() {
                    return Err("non-finite muscle displacement".into());
                }
                shifts[i] = delta.as_vec3();
            }
        }
        let out = displace_mesh(mesh, &|i, _| shifts[twins[i] as usize]).unwrap_or_else(|| mesh.clone());
        let after: Vec<_> = out.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
        let end = |r: &Region, e: &Motion, center: DVec3| {
            json!({
                "bone":r.bone,
                "count":r.point_ids.len(),
                "point_ids":r.point_ids,
                "offset_m":spread(e.offsets.clone()),
                "center_m":(center+e.shift).to_array()
            })
        };
        let volume_ratio = if kata_lib::mesh::boundary_loops(&mesh.positions, &mesh.indices).is_empty() {
            Some(volume(&after, &out.indices) / volume(&points, &mesh.indices))
        } else {
            None
        };
        let notes = json!({
            "origin":end(&self.origin,&a,centers[0]), "insertion":end(&self.insertion,&b,centers[1]),
            "width_scale":self.width_scale,"depth_scale":self.depth_scale,"guide_m":self.guide_m,
            "width_axis":across.to_array(), "depth_axis":normal.to_array(),
            "volume_ratio":volume_ratio,"peak_move_m":shifts.iter().map(|d|d.length()).fold(0_f32,f32::max)});
        Ok((out, notes))
    }
}
