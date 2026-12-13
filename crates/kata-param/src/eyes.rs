use std::collections::BTreeMap;

use kata_kernel::{Pose, evaluate, pose};
use kata_lib::intersect;
use kata_model::{PartTree, SemanticPath};
use serde::Serialize;

use super::Template;

#[derive(Serialize)]
pub struct Crossing {
    #[serde(skip_serializing_if = "Option::is_none")]
    pose: Option<String>,
    a: SemanticPath,
    b: SemanticPath,
    faces: Vec<[u32; 2]>,
}

#[derive(Default, Serialize)]
pub struct EyeCheck {
    pub pairs: usize,
    pub missing: Vec<SemanticPath>,
    pub crossings: Vec<Crossing>,
    pub sampled: Vec<String>,
    pub skipped: Vec<String>,
}

impl EyeCheck {
    #[must_use]
    pub const fn status(&self) -> &'static str {
        if !self.crossings.is_empty() {
            "fail"
        } else if self.pairs == 0 || !self.missing.is_empty() || !self.skipped.is_empty() {
            "unknown"
        } else {
            "pass"
        }
    }

    fn sample(
        &mut self,
        tree: &PartTree,
        layers: &BTreeMap<SemanticPath, String>,
        driver: Option<&SemanticPath>,
        name: Option<&str>,
    ) {
        let positions = evaluate(tree);
        let surfaces: Vec<_> = driver
            .into_iter()
            .chain(layers.keys())
            .filter_map(|path| {
                let surface = tree
                    .parts
                    .get(path)
                    .and_then(|m| intersect::surface(&positions[path], &m.indices));
                if surface.is_none() && !self.missing.contains(path) {
                    self.missing.push(path.clone());
                }
                surface.map(|s| (path, s))
            })
            .collect();
        for (i, &(a, ref surface)) in surfaces.iter().enumerate() {
            for &(b, ref other) in &surfaces[..i] {
                if layers.get(a) == layers.get(b) {
                    continue;
                }
                self.pairs += 1;
                let faces = intersect::intersecting_faces(surface, other, 0.0).crossing;
                if !faces.is_empty() {
                    self.crossings.push(Crossing {
                        pose: name.map(str::to_owned),
                        a: a.clone(),
                        b: b.clone(),
                        faces,
                    });
                }
            }
        }
    }
}

#[must_use]
pub fn check_layers(
    tree: &PartTree,
    layers: &BTreeMap<SemanticPath, String>,
    driver: Option<&SemanticPath>,
    poses: &[Pose],
) -> EyeCheck {
    let mut check = EyeCheck::default();
    if layers.is_empty() {
        return check;
    }
    check.sample(tree, layers, driver, None);
    for sample in poses {
        match pose(tree, sample, Some(&tree.mapping)) {
            Ok(frame) => {
                check.sample(&frame, layers, driver, Some(&sample.name));
                check.sampled.push(sample.name.clone());
            }
            Err(error) => check.skipped.push(error.to_string()),
        }
    }
    check
}

impl Template {
    #[must_use]
    pub fn eyes(&self, tree: &PartTree, poses: &[Pose]) -> EyeCheck {
        check_layers(tree, &self.definition.eye_layers, Some(&self.driver), poses)
    }
}
