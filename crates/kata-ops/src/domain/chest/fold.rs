//! Creases the module adds over the flat skin: how much each dihedral angle on or around the module grows.
use std::collections::HashMap;

use glam::Vec3;
use kata_model::Mesh;

pub struct Folds {
    /// Largest growth of a dihedral angle, degrees.
    pub max_deg: f32,
    /// Skin rows on edges that grow past the limit.
    pub sharp: Vec<usize>,
}

pub fn added(skin: &Mesh, assembled: &[[f32; 3]], faces: &[u32], limit_deg: f32) -> Folds {
    let mut by_edge: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (f, face) in skin.indices.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (face[k], face[(k + 1) % 3]);
            by_edge.entry((a.min(b), a.max(b))).or_default().push(f);
        }
    }
    let normal = |points: &[[f32; 3]], f: usize| {
        let [a, b, c] = skin.indices[f].map(|v| Vec3::from(points[v as usize]));
        (b - a).cross(c - a).normalize_or_zero()
    };
    let dihedral = |points: &[[f32; 3]], pair: &[usize]| normal(points, pair[0]).angle_between(normal(points, pair[1]));
    let mut out = Folds {
        max_deg: 0.0,
        sharp: Vec::new(),
    };
    for &f in faces {
        let face = skin.indices[f as usize];
        for k in 0..3 {
            let (a, b) = (face[k], face[(k + 1) % 3]);
            let Some(pair) = by_edge.get(&(a.min(b), a.max(b))).filter(|p| p.len() == 2) else {
                continue;
            };
            let grown = (dihedral(assembled, pair) - dihedral(&skin.positions, pair)).to_degrees();
            out.max_deg = out.max_deg.max(grown);
            if grown > limit_deg {
                out.sharp.extend([a as usize, b as usize]);
            }
        }
    }
    out
}
