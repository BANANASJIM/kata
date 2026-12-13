use kata_lib::intersect;
use kata_model::{PartTree, SemanticPath};
use serde::Serialize;

use super::Template;

#[derive(Serialize)]
pub struct Crossing {
    a: SemanticPath,
    b: SemanticPath,
    faces: Vec<[u32; 2]>,
}

#[derive(Default, Serialize)]
pub struct EyeCheck {
    pub pairs: usize,
    pub missing: Vec<SemanticPath>,
    pub crossings: Vec<Crossing>,
}

impl EyeCheck {
    #[must_use]
    pub const fn status(&self) -> &'static str {
        if !self.crossings.is_empty() {
            "fail"
        } else if self.pairs == 0 || !self.missing.is_empty() {
            "unknown"
        } else {
            "pass"
        }
    }
}

impl Template {
    #[must_use]
    pub fn eyes(&self, tree: &PartTree) -> EyeCheck {
        let mut check = EyeCheck::default();
        let layers = &self.definition.eye_layers;
        if layers.is_empty() {
            return check;
        }
        let surfaces: Vec<_> = std::iter::once(&self.driver)
            .chain(layers.keys())
            .filter_map(|path| {
                let surface = tree
                    .parts
                    .get(path)
                    .and_then(|m| intersect::surface(&m.positions, &m.indices));
                if surface.is_none() {
                    check.missing.push(path.clone());
                }
                surface.map(|s| (path, s))
            })
            .collect();
        for (i, &(a, ref surface)) in surfaces.iter().enumerate() {
            for &(b, ref other) in &surfaces[..i] {
                if layers.get(a) == layers.get(b) {
                    continue;
                }
                check.pairs += 1;
                let faces = intersect::intersecting_faces(surface, other, 0.0).crossing;
                if !faces.is_empty() {
                    check.crossings.push(Crossing {
                        a: a.clone(),
                        b: b.clone(),
                        faces,
                    });
                }
            }
        }
        check
    }
}
