//! Translate a rigid trim from outside along one axis until its first
//! contact. Over a projected triangle overlap the depth difference is
//! affine, so its extrema are at a vertex or an edge crossing.
use glam::{Vec2, Vec3};
use kata_lib::intersect::surface;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Seat {
    axis: [f32; 3],
    #[serde(default)]
    clearance: f32,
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

impl Seat {
    pub fn apply(&self, mesh: &mut Mesh, driver: &Mesh, region: Option<&str>) -> Result<(), String> {
        let normal = Vec3::from(self.axis)
            .try_normalize()
            .ok_or("seat needs a nonzero outward axis")?;
        let (right, up) = normal.any_orthonormal_pair();
        let project = |part: &Mesh| {
            part.positions
                .iter()
                .map(|&pos| {
                    let p = Vec3::from(pos);
                    Vec3::new(right.dot(p), up.dot(p), normal.dot(p))
                })
                .collect::<Vec<_>>()
        };
        let trim = project(mesh);
        let cloth = project(driver);
        let flat = |points: &[Vec3], faces: &[[u32; 3]]| {
            let xy: Vec<_> = points.iter().map(|p| [p.x, p.y, 0.]).collect();
            surface(&xy, faces).ok_or("seat needs triangles")
        };
        let faces = if let Some(key) = region {
            driver
                .regions
                .get(key)
                .ok_or_else(|| format!("no driver region {key}"))?
                .iter()
                .map(|&i| driver.indices[i as usize])
                .collect()
        } else {
            driver.indices.clone()
        };
        let a = flat(&trim, &mesh.indices)?;
        let b = flat(&cloth, &faces)?;
        let offset = a
            .nearby(Some(&b), 0.)
            .map(|(i, j)| {
                separation(
                    mesh.indices[i as usize].map(|v| trim[v as usize]),
                    faces[j as usize].map(|v| cloth[v as usize]),
                )
            })
            .fold(f32::NEG_INFINITY, f32::max);
        if !offset.is_finite() {
            return Err("seat misses the driver, adjust placement, region or axis".into());
        }
        for p in Arc::make_mut(&mut mesh.positions) {
            *p = (Vec3::from(*p) + normal * (offset + self.clearance)).to_array();
        }
        Ok(())
    }
}
