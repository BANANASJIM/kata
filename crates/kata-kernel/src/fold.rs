use std::collections::BTreeMap;

use glam::{DMat3, DVec3, Vec3};
use kata_model::{Mesh, PartTree, SemanticPath};
use serde::{Deserialize, Serialize};

use crate::field::FieldError;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Policy {
    pub min_area_ratio: f32,
    pub squashed: f32,
}

type ByLayer<T> = BTreeMap<SemanticPath, BTreeMap<String, Vec<T>>>;

/// Triangles an edit turned over or flattened, on the rest shape and on each morph target.
#[derive(Debug, Default, Serialize)]
pub struct Folds {
    pub inverted: usize,
    pub collapsed: usize,
    pub triangles: usize,
    /// Both kinds as triangle indices, by part, then `rest` or the morph's name.
    pub faces: ByLayer<usize>,
    pub kinds: ByLayer<&'static str>,
}

fn layers(mesh: &Mesh) -> impl Iterator<Item = (&str, Option<&[[f32; 3]]>)> {
    std::iter::once(("rest", None)).chain(
        mesh.morphs
            .iter()
            .map(|(name, m)| (name.as_str(), Some(m.positions.as_ref()))),
    )
}
fn triangle(mesh: &Mesh, face: [u32; 3], delta: Option<&[[f32; 3]]>) -> [Vec3; 3] {
    face.map(|i| {
        let v = i as usize;
        Vec3::from(mesh.positions[v]) + delta.map_or(Vec3::ZERO, |d| Vec3::from(d[v]))
    })
}
fn area([a, b, c]: [Vec3; 3]) -> DVec3 {
    (b.as_dvec3() - a.as_dvec3()).cross(c.as_dvec3() - a.as_dvec3())
}

impl Folds {
    pub fn find(
        tree: &PartTree,
        edited: &PartTree,
        policy: Policy,
        rigid: &BTreeMap<SemanticPath, DMat3>,
    ) -> Result<Self, FieldError> {
        let mut folds = Self::default();
        for (path, new) in &edited.parts {
            let old = &tree.parts[path];
            if old.positions == new.positions && old.morphs == new.morphs {
                continue;
            }
            // A fitted proper similarity can turn a face through more than
            // 90 degrees. Check winding relative to its transported normal.
            let reference = rigid.get(path).copied().unwrap_or(DMat3::IDENTITY);
            for ((name, delta), (_, target)) in layers(old).zip(layers(new)) {
                for (i, &face) in old.indices.iter().enumerate() {
                    let before = triangle(old, face, delta);
                    let after = triangle(new, face, target);
                    if !after.iter().all(|p| p.is_finite()) {
                        return Err(FieldError(format!("non-finite geometry at {path}/{name} face {i}")));
                    }
                    folds.triangles += 1;
                    if before == after {
                        continue;
                    }
                    let a = area(before);
                    let b = area(after);
                    // A morph target that squashes a triangle, like an eye white
                    // under a closed lid, leaves it no orientation worth keeping.
                    if a.length_squared() == 0.0
                        || a.length() <= area(triangle(old, face, None)).length() * f64::from(policy.squashed)
                    {
                        continue;
                    }
                    let kind = if b.length() <= a.length() * f64::from(policy.min_area_ratio) {
                        folds.collapsed += 1;
                        "collapsed"
                    } else if (reference * a).dot(b) < 0.0 {
                        folds.inverted += 1;
                        "inverted"
                    } else {
                        continue;
                    };
                    let kinds = folds.kinds.entry(path.clone()).or_default();
                    kinds.entry(name.to_owned()).or_default().push(kind);
                    let faces = folds.faces.entry(path.clone()).or_default();
                    faces.entry(name.to_owned()).or_default().push(i);
                }
            }
        }
        Ok(folds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_model::Morph;

    #[test]
    fn names_a_face_folded_or_collapsed_on_a_morph_even_when_rest_is_fixed() {
        let path: SemanticPath = "part".parse().expect("path");
        let mesh = Mesh {
            indices: [[0, 1, 2]].into(),
            positions: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].into(),
            morphs: vec![(
                "target".into(),
                Morph {
                    positions: [[0., 0., 1.]; 3].into(),
                    normals: None,
                },
            )],
            ..Mesh::default()
        };
        let mut tree = PartTree::default();
        tree.parts.insert(path.clone(), mesh.clone());
        let policy = Policy {
            min_area_ratio: 1e-5,
            squashed: 0.1,
        };
        for (scale, inverted, collapsed) in [(0.5, 0, 0), (1.0, 0, 1), (2.0, 1, 0)] {
            let shift = |p: Vec3| Vec3::NEG_X * (scale * p.x * p.z);
            let mut edited = tree.clone();
            edited.parts.insert(
                path.clone(),
                crate::field::displace_mesh(&mesh, &|_, p| shift(p)).expect("target changed"),
            );
            let folds = Folds::find(&tree, &edited, policy, &BTreeMap::new()).expect("finite");
            assert_eq!((folds.inverted, folds.collapsed), (inverted, collapsed));
            let faces = folds.faces.get(&path).map(|layers| &layers["target"]);
            assert_eq!(faces, (scale > 0.5).then(|| vec![0]).as_ref());
        }
    }
}
