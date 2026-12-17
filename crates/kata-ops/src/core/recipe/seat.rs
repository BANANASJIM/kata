//! Translate a rigid trim from outside along one axis until its first
//! contact. Over a projected triangle overlap the depth difference is
//! affine, so its extrema are at a vertex or an edge crossing.
use glam::{Mat2, Mat3, Quat, Vec2, Vec3};
use kata_kernel::field::mean;
use kata_lib::intersect::surface;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Seat {
    axis: [f32; 3],
    #[serde(default)]
    clearance: f32,
    base: Option<String>,
    #[serde(default)]
    pub pins: BTreeMap<String, usize>,
    #[serde(default)]
    tolerance: f32,
}

fn depth(point: Vec2, [root, end, tip]: [Vec3; 3]) -> Option<f32> {
    let (first, second) = (end - root, tip - root);
    let delta = point - root.truncate();
    let det = first.truncate().perp_dot(second.truncate());
    let s = delta.perp_dot(second.truncate()) / det;
    let t = first.truncate().perp_dot(delta) / det;
    (s >= 0. && t >= 0. && s + t <= 1.).then(|| first.z.mul_add(s, second.z.mul_add(t, root.z)))
}

fn separation(trim: [Vec3; 3], driver: [Vec3; 3]) -> f32 {
    let mut max = f32::NEG_INFINITY;
    for p in trim {
        if let Some(z) = depth(p.truncate(), driver) {
            max = max.max(z - p.z);
        }
    }
    for p in driver {
        if let Some(z) = depth(p.truncate(), trim) {
            max = max.max(p.z - z);
        }
    }
    let edges = |[a, b, c]: [Vec3; 3]| [(a, b - a), (b, c - b), (c, a - c)];
    for (p, u) in edges(trim) {
        for (q, v) in edges(driver) {
            let d = (q - p).truncate();
            let det = u.truncate().perp_dot(v.truncate());
            let s = d.perp_dot(v.truncate()) / det;
            let t = d.perp_dot(u.truncate()) / det;
            if (0.0..=1.).contains(&s) && (0.0..=1.).contains(&t) {
                max = max.max(v.z.mul_add(t, q.z) - u.z.mul_add(s, p.z));
            }
        }
    }
    max
}

#[derive(Serialize)]
pub struct Pin {
    gap_m: Option<f32>,
    floating: bool,
}

fn faces(part: &Mesh, region: Option<&str>) -> Result<kata_model::Column<[u32; 3]>, String> {
    let Some(key) = region else {
        return Ok(part.indices.clone());
    };
    Ok(part
        .regions
        .get(key)
        .ok_or_else(|| format!("no contact region {key}"))?
        .iter()
        .map(|&i| part.indices[i as usize])
        .collect())
}

struct Support {
    frame: Mat3,
    cloth: Vec<Vec3>,
    faces: kata_model::Column<[u32; 3]>,
}

impl Support {
    fn new(seat: &Seat, driver: &Mesh, region: Option<&str>) -> Result<Self, String> {
        let normal = Vec3::from(seat.axis)
            .try_normalize()
            .ok_or("seat needs a nonzero outward axis")?;
        let (right, up) = normal.any_orthonormal_pair();
        let frame = Mat3::from_cols(right, up, normal);
        let cloth = driver
            .positions
            .iter()
            .map(|&p| frame.transpose() * Vec3::from(p))
            .collect();
        Ok(Self {
            frame,
            cloth,
            faces: faces(driver, region)?,
        })
    }

    fn gap(&self, p: Vec3) -> Option<f32> {
        self.faces
            .iter()
            .filter_map(|f| depth(p.truncate(), f.map(|i| self.cloth[i as usize])))
            .max_by(f32::total_cmp)
            .map(|z| p.z - z)
    }

    fn tilt(&self, seat: &Seat, mesh: &mut Mesh) -> Result<(), String> {
        let mut origins = vec![];
        let mut targets = vec![];
        for &i in seat.pins.values() {
            let p = self.frame.transpose() * Vec3::from(*mesh.positions.get(i).ok_or("pin outside trim")?);
            if let Some(gap) = self.gap(p) {
                origins.push(p);
                targets.push(p - Vec3::Z * gap);
            }
        }
        if origins.len() < 2 {
            return Ok(());
        }
        let center = mean(origins.iter().copied());
        let rotation = Quat::from_rotation_arc(plane(&origins), plane(&targets));
        for p in Arc::make_mut(&mut mesh.positions) {
            let local = self.frame.transpose() * Vec3::from(*p);
            *p = (self.frame * (center + rotation * (local - center))).to_array();
        }
        Ok(())
    }
}

// Least squares plane over the projected pins. Collinear pins constrain
// the slope along their span only, leaving the other tilt unchanged.
fn plane(points: &[Vec3]) -> Vec3 {
    let center = mean(points.iter().copied());
    let mut matrix = Mat2::ZERO;
    let mut rhs = Vec2::ZERO;
    for &p in points {
        let d = p - center;
        let xy = d.truncate();
        matrix += Mat2::from_cols(xy * d.x, xy * d.y);
        rhs += xy * d.z;
    }
    let trace = matrix.x_axis.x + matrix.y_axis.y;
    let slope = if matrix.determinant() > f32::EPSILON * trace.powi(2) {
        matrix.inverse() * rhs
    } else if trace > 0. {
        rhs / trace
    } else {
        Vec2::ZERO
    };
    (-slope).extend(1.).normalize()
}

impl Seat {
    pub fn inspect(&self, mesh: &Mesh, driver: &Mesh, region: Option<&str>) -> Result<BTreeMap<String, Pin>, String> {
        let support = Support::new(self, driver, region)?;
        Ok(self
            .pins
            .iter()
            .map(|(name, &i)| {
                let p = support.frame.transpose() * Vec3::from(mesh.positions[i]);
                let gap_m = support.gap(p);
                let floating = gap_m
                    .is_none_or(|d| d > f32::EPSILON.mul_add(p.abs().max_element(), self.clearance + self.tolerance));
                (name.clone(), Pin { gap_m, floating })
            })
            .collect())
    }

    pub fn apply(&self, mesh: &mut Mesh, driver: &Mesh, region: Option<&str>) -> Result<(), String> {
        if self.tolerance < 0. {
            return Err("give a nonnegative pin tolerance".into());
        }
        let support = Support::new(self, driver, region)?;
        support.tilt(self, mesh)?;
        let trim = mesh
            .positions
            .iter()
            .map(|&p| support.frame.transpose() * Vec3::from(p))
            .collect::<Vec<_>>();
        let base = faces(mesh, self.base.as_deref())?;
        let flat = |points: &[Vec3], faces: &[[u32; 3]]| {
            let xy: Vec<_> = points.iter().map(|p| [p.x, p.y, 0.]).collect();
            surface(&xy, faces).ok_or("seat needs triangles")
        };
        let a = flat(&trim, &base)?;
        let b = flat(&support.cloth, &support.faces)?;
        let offset = a
            .nearby(Some(&b), 0.)
            .map(|(i, j)| {
                separation(
                    base[i as usize].map(|v| trim[v as usize]),
                    support.faces[j as usize].map(|v| support.cloth[v as usize]),
                )
            })
            .chain(self.pins.values().filter_map(|&i| support.gap(trim[i]).map(|d| -d)))
            .fold(f32::NEG_INFINITY, f32::max);
        if !offset.is_finite() {
            return Err("seat misses the driver, adjust placement, region or axis".into());
        }
        for p in Arc::make_mut(&mut mesh.positions) {
            *p = (Vec3::from(*p) + support.frame.z_axis * (offset + self.clearance)).to_array();
        }
        Ok(())
    }
}
