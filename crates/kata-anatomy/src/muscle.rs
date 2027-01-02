//! Local muscle profiles and two-ended shaping.
mod profile;
mod sections;
use glam::{DVec2, DVec3, Vec3};
use kata_kernel::field::{Centres, displace_mesh, geodesic};
use kata_lib::mesh::position_remap;
use kata_model::Mesh;
pub use profile::Profile;
use sections::Sections;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TwoEnds {
    origin: Vec<u64>,
    insertion: Vec<u64>,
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
    across: DVec3,
    normal: DVec3,
    local: Vec<DVec3>,
}

impl TwoEnds {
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
        let taper = self.taper(mesh, lookup)?;
        for (&point, shift) in mesh.positions.iter().zip(&taper.local) {
            if !(Vec3::from(point) + shift.as_vec3()).is_finite() {
                return Err("non-finite muscle displacement. Reduce the scales or guide_m".into());
            }
        }
        let out = displace_mesh(mesh, Centres::Stay, &|i, _| taper.local[i].as_vec3()).unwrap_or_else(|| mesh.clone());
        let moved = mesh
            .positions
            .iter()
            .zip(out.positions.iter())
            .filter(|&(&before, &after)| Vec3::from(before) != Vec3::from(after))
            .count();
        Ok((
            out,
            json!({
                "width_axis": taper.across.to_array(),
                "depth_axis": taper.normal.to_array(),
                "moved": moved,
                "peak_move_m": taper.local.iter().map(|d| d.length()).fold(0_f64, f64::max),
            }),
        ))
    }

    fn taper(&self, mesh: &Mesh, lookup: &HashMap<u64, Vec<usize>>) -> Result<Taper, String> {
        let width = self.width_scale;
        let depth = self.depth_scale;
        self.sections.check()?;
        check_rest(mesh, width, depth)?;
        let twins = position_remap(&mesh.positions);
        let used = kata_kernel::field::referenced(mesh);
        let [origin, insertion] =
            [&self.origin, &self.insertion].map(|points| kata_connections::selected_rows(&used, lookup, points));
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
        Ok(Taper { across, normal, local })
    }
}
