//! Local surface coordinates for open or closed simulation cages.
use super::{BindStats, ON_FACE_EPS, as_dvecs, polar_rotation, validate_surface};
use crate::project::PreciseProjector;
use glam::{DMat3, DVec3};

pub struct SurfaceBinding {
    pub faces: Vec<u32>,
    pub bary: Vec<[f64; 3]>,
    pub offsets: Vec<[f64; 3]>,
    pub stats: BindStats,
}

pub fn bind_surface(targets: &[[f64; 3]], rest: &[[f64; 3]], tris: &[[u32; 3]]) -> Result<SurfaceBinding, String> {
    let points = as_dvecs(rest, "cage")?;
    validate_surface(&points, tris)?;
    let projector = PreciseProjector::new(&points, tris.to_vec())?;
    let mut binding = SurfaceBinding {
        faces: Vec::with_capacity(targets.len()),
        bary: Vec::with_capacity(targets.len()),
        offsets: Vec::with_capacity(targets.len()),
        stats: BindStats::default(),
    };
    for point in as_dvecs(targets, "target")? {
        let (_, face, weights) = projector.closest(point)?;
        // The closest point lies on the closed triangle, even when roundoff puts it just past an edge.
        let positive = weights.map(|w| w.clamp(0., 1.));
        let sum = positive.iter().sum::<f64>();
        let bary = positive.map(|w| w / sum);
        let vertices = tris[face as usize].map(|i| points[i as usize]);
        // Keep the whole residual, including the tangential component beyond an open rim.
        let offset = point - interpolate(vertices, bary);
        let distance = offset.length();
        binding.faces.push(face);
        binding.bary.push(bary);
        binding.offsets.push(offset.to_array());
        let stats = &mut binding.stats;
        if distance > ON_FACE_EPS {
            stats.exterior += 1;
        } else {
            stats.inside += 1;
        }
        stats.max_exterior_m = stats.max_exterior_m.max(distance);
        stats.max_abs_weight = bary.into_iter().fold(stats.max_abs_weight, f64::max);
    }
    Ok(binding)
}

fn interpolate([a, b, c]: [DVec3; 3], [_, second, third]: [f64; 3]) -> DVec3 {
    a + (b - a) * second + (c - a) * third
}

fn basis([a, b, c]: [DVec3; 3]) -> DMat3 {
    DMat3::from_cols(b - a, c - a, (b - a).cross(c - a).normalize())
}

pub struct SurfaceCoordinates<'a> {
    pub rest: &'a [[f64; 3]],
    pub tris: &'a [[u32; 3]],
    pub faces: &'a [u32],
    pub bary: &'a [[f64; 3]],
    pub offsets: &'a [[f64; 3]],
}

pub struct Placement {
    pub positions: Vec<[f64; 3]>,
    pub rotations: Vec<DMat3>,
}

impl SurfaceCoordinates<'_> {
    pub fn evaluate(&self, current: &[[f64; 3]], count: usize) -> Result<Placement, String> {
        if current.len() != self.rest.len()
            || self.faces.len() != count
            || self.bary.len() != count
            || self.offsets.len() != count
        {
            return Err("surface binding dimensions do not match cage or bound points".into());
        }
        let before = as_dvecs(self.rest, "rest cage")?;
        let after = as_dvecs(current, "deformed cage")?;
        validate_surface(&before, self.tris)?;
        validate_surface(&after, self.tris)?;
        let mut frames = vec![DMat3::ZERO; before.len()];
        for &tri in self.tris {
            let [a, b, c] = tri.map(|i| before[i as usize]);
            let gradient = basis(tri.map(|i| after[i as usize])) * basis([a, b, c]).inverse();
            let rotation = polar_rotation(gradient) * (b - a).cross(c - a).length();
            for v in tri {
                frames[v as usize] += rotation;
            }
        }
        // Shared vertex frames give the same offset rotation from either side of an edge.
        for frame in &mut frames {
            *frame = polar_rotation(*frame);
        }
        let mut positions = Vec::with_capacity(count);
        let mut rotations = Vec::with_capacity(count);
        for ((&face, &bary), offset) in self.faces.iter().zip(self.bary).zip(as_dvecs(self.offsets, "offset")?) {
            let &tri = self
                .tris
                .get(face as usize)
                .ok_or("invalid surface binding triangle index")?;
            if bary.iter().any(|w| !w.is_finite() || *w < 0.) || (bary.iter().sum::<f64>() - 1.).abs() > ON_FACE_EPS {
                return Err("invalid surface binding barycentric weights".into());
            }
            let frame = tri.into_iter().zip(bary).map(|(v, w)| frames[v as usize] * w).sum();
            let rotation = polar_rotation(frame);
            let foot = interpolate(tri.map(|i| after[i as usize]), bary);
            positions.push((foot + rotation * offset).to_array());
            rotations.push(rotation);
        }
        Ok(Placement { positions, rotations })
    }
}
