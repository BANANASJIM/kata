//! Local muscle profiles, two-ended shaping and independently driven surface patches.
mod attachment;
pub mod connections;
pub mod follow;
mod profile;
mod sections;
use crate::structure::{spread, volume};
pub use attachment::Binding;
use attachment::Motion;
use glam::{DMat3, DVec2, DVec3, Vec3};
use kata_connections::{Contour, Field, Placement, components};
use kata_kernel::field::{displace_mesh, geodesic};
use kata_lib::mesh::position_remap;
use kata_model::Mesh;
pub use profile::Profile;
use sections::Sections;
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
pub struct TwoEnds<T> {
    pub origin: T,
    pub insertion: T,
    width_axis: [f64; 3],
    #[serde(default = "unit_scale")]
    width_scale: f64,
    #[serde(default = "unit_scale")]
    depth_scale: f64,
    #[serde(default)]
    guide_m: [f64; 3],
    #[serde(default)]
    sections: Sections,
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
    "changed attachment selection requires a new muscle binding. Use edit_connection to edit the selected patch.";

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
    across: DVec3,
    normal: DVec3,
    local: Vec<DVec3>,
}

pub type Shape = TwoEnds<Region>;

impl Shape {
    #[must_use]
    pub fn defaults() -> Value {
        json!({"width_scale":unit_scale(),"depth_scale":unit_scale(),"guide_m":<[f64;3]>::default(),"sections":Sections::default()})
    }
}

impl TwoEnds<Vec<u64>> {
    pub fn edit(&self, mesh: &Mesh, lookup: &HashMap<u64, Vec<usize>>) -> Result<(Mesh, Value), String> {
        for (name, ids) in [("origin", &self.origin), ("insertion", &self.insertion)] {
            if ids.is_empty() {
                return Err(format!("{name}_ids must not be empty"));
            }
            let mut seen = std::collections::HashSet::new();
            if let Some(id) = ids.iter().find(|&&id| !seen.insert(id)) {
                return Err(format!("duplicate point ID {id} in {name}_ids"));
            }
        }
        let taper = self.taper(mesh, lookup, [&self.origin, &self.insertion])?;
        for (&point, shift) in mesh.positions.iter().zip(&taper.local) {
            if !(Vec3::from(point) + shift.as_vec3()).is_finite() {
                return Err("non-finite muscle displacement. Reduce the scales or guide_m".into());
            }
        }
        let out = displace_mesh(mesh, &|i, _| taper.local[i].as_vec3()).unwrap_or_else(|| mesh.clone());
        Ok((
            out,
            json!({"width_axis":taper.across.to_array(), "depth_axis":taper.normal.to_array(),
            "peak_move_m":taper.local.iter().map(|d|d.length()).fold(0_f64,f64::max)}),
        ))
    }
}

impl<T> TwoEnds<T> {
    fn taper(&self, mesh: &Mesh, lookup: &HashMap<u64, Vec<usize>>, ids: [&[u64]; 2]) -> Result<Taper, String> {
        let width = self.width_scale;
        let depth = self.depth_scale;
        self.sections.check()?;
        check_rest(mesh, width, depth)?;
        let twins = position_remap(&mesh.positions);
        let used = kata_kernel::field::referenced(mesh);
        let [origin, insertion] = ids.map(|points| kata_connections::selected_rows(&used, lookup, points));
        let ends = [origin?, insertion?];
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
                let section = DVec2::new(across.dot(radial), normal.dot(radial))
                    * DVec2::ONE.lerp(DVec2::new(width, depth), bell(t));
                bell(t) * edit + self.sections.shift(t, [across, normal], section)
            })
            .collect();
        Ok(Taper {
            points,
            twins,
            across,
            normal,
            local,
        })
    }
}

impl Shape {
    fn deform(
        &self,
        mesh: &Mesh,
        lookup: &HashMap<u64, Vec<usize>>,
        mut placements: HashMap<u64, Placement>,
        mut contour: Contour<'_>,
    ) -> Result<(Mesh, Value), String> {
        let Taper {
            points,
            twins,
            across,
            normal,
            mut local,
        } = self.taper(mesh, lookup, [&self.origin.point_ids, &self.insertion.point_ids])?;
        let mut pins = vec![None; mesh.positions.len()];
        let a = self.origin.follow(&mut placements, mesh, lookup, &mut pins)?;
        let b = self.insertion.follow(&mut placements, mesh, lookup, &mut pins)?;
        let mut extra_frames = DMat3::ZERO;
        for (id, placement) in placements {
            extra_frames += DMat3::from_cols_array_2d(&placement.rotation);
            attachment::constrain(mesh, lookup, &mut pins, id, placement)?;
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
        let ids = mesh.point_keys();
        for (edit, id) in local.iter_mut().zip(ids.iter()) {
            *edit += contour.baseline(*id).as_dvec3();
        }
        let rotation = match (a.offsets.is_empty(), b.offsets.is_empty()) {
            (false, false) => a.rotation.slerp(b.rotation, 0.5),
            (false, true) => a.rotation,
            (true, false) => b.rotation,
            (true, true) => glam::DQuat::from_mat3(&kata_kernel::field::polar_rotation(extra_frames)).normalize(),
        };
        let frame = DMat3::from_quat(rotation);
        let prior = frame - DMat3::IDENTITY;
        for rows in components(mesh, &twins) {
            // Added pins may lie on the shaped belly, where the local edit is nonzero.
            let sites = rows
                .iter()
                .filter_map(|&i| pins[i].map(|d| (points[i] + local[i], d - local[i])));
            let field = Field::new(sites, prior);
            for i in rows {
                let delta = pins[i].unwrap_or_else(|| {
                    let edit = local[i];
                    edit + field.shift(points[i] + edit)
                });
                shifts[i] = delta.as_vec3();
                if pins[i].is_none() {
                    let point = Vec3::from(mesh.positions[i]) + shifts[i];
                    shifts[i] += contour.shift(ids[i], i, frame, point);
                }
                if !shifts[i].is_finite() {
                    return Err("non-finite muscle displacement".into());
                }
            }
        }
        let out = displace_mesh(mesh, &|i, _| shifts[twins[i] as usize]).unwrap_or_else(|| mesh.clone());
        let after: Vec<_> = out.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
        let end = |r: &Region, e: &Motion| {
            let n = f64::from(u32::try_from(r.point_ids.len()).expect("mesh indices fit u32"));
            let center = r.point_ids.iter().map(|id| after[lookup[id][0]]).sum::<DVec3>() / n;
            json!({
                "bone":r.bone,
                "count":r.point_ids.len(),
                "point_ids":r.point_ids,
                "offset_m":spread(e.offsets.clone()),
                "center_m":center.to_array()
            })
        };
        let volume_ratio = if kata_lib::mesh::boundary_loops(&mesh.positions, &mesh.indices).is_empty() {
            Some(volume(&after, &out.indices) / volume(&points, &mesh.indices))
        } else {
            None
        };
        let mut notes = json!({
            "origin":end(&self.origin,&a), "insertion":end(&self.insertion,&b),
            "width_scale":self.width_scale,"depth_scale":self.depth_scale,"guide_m":self.guide_m,
            "width_axis":across.to_array(), "depth_axis":normal.to_array(),
            "volume_ratio":volume_ratio,"peak_move_m":shifts.iter().map(|d|d.length()).fold(0_f32,f32::max)});
        if !self.sections.is_empty() {
            notes["sections"] = json!(self.sections);
        }
        Ok((out, notes))
    }
}
