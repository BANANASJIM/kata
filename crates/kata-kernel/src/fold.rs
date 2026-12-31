mod patch;
use patch::Winding;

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

impl Default for Policy {
    fn default() -> Self {
        Self {
            min_area_ratio: 1e-5,
            squashed: 0.1,
        }
    }
}

type ByLayer<T> = BTreeMap<SemanticPath, BTreeMap<String, Vec<T>>>;

/// Triangles an edit turned over or flattened on one mesh, on rest and on each morph target.
#[derive(Debug, Default, Serialize)]
pub struct MeshFolds {
    /// Flagged triangles, including both candidates for an ambiguous fold.
    pub inverted: usize,
    pub collapsed: usize,
    pub triangles: usize,
    /// Both kinds as triangle indices, by `rest` or the morph's name.
    pub faces: BTreeMap<String, Vec<usize>>,
    pub kinds: BTreeMap<String, Vec<&'static str>>,
}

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

#[derive(Clone, Copy)]
pub enum Reference<'a> {
    Rigid(DMat3),
    Surface(&'a [DMat3]),
}

impl Winding {
    const fn on_morph(self, flips: bool) -> Self {
        match (self, flips) {
            (Self::Reversed, true) => Self::Forward,
            (Self::Forward, true) => Self::Reversed,
            (base, _) => base,
        }
    }
}

impl MeshFolds {
    pub fn find(old: &Mesh, new: &Mesh, policy: Policy, reference: Reference<'_>) -> Result<Self, FieldError> {
        if old.positions.len() != new.positions.len() || old.indices != new.indices {
            return Err(FieldError("fold check needs matching topology".into()));
        }
        let mut folds = Self::default();
        let winding = match reference {
            Reference::Rigid(_) => Vec::new(),
            Reference::Surface(frames) => {
                if frames.len() != old.positions.len() {
                    return Err(FieldError("fold check needs one frame per vertex".into()));
                }
                patch::winding(old, new, frames, policy)
            }
        };
        for (name, delta) in layers(old) {
            let target = if name == "rest" {
                None
            } else {
                let Some((_, morph)) = new.morphs.iter().find(|(other, _)| other == name) else {
                    continue;
                };
                Some(morph.positions.as_ref())
            };
            for (i, &face) in old.indices.iter().enumerate() {
                let before = triangle(old, face, delta);
                let after = triangle(new, face, target);
                if !after.iter().all(|p| p.is_finite()) {
                    return Err(FieldError(format!("non-finite geometry at {name} face {i}")));
                }
                folds.triangles += 1;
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
                } else {
                    let orientation = match reference {
                        Reference::Rigid(frame) => {
                            if (frame * a).dot(b) < 0. {
                                Winding::Reversed
                            } else {
                                Winding::Forward
                            }
                        }
                        Reference::Surface(_) => {
                            // Compare a morph with its own base in each pose's local frame.
                            let changed = delta.is_some()
                                && (a.dot(area(triangle(old, face, None))) < 0.)
                                    != (b.dot(area(triangle(new, face, None))) < 0.);
                            winding[i].on_morph(changed)
                        }
                    };
                    if orientation == Winding::Forward {
                        continue;
                    }
                    folds.inverted += 1;
                    if orientation == Winding::Ambiguous {
                        "ambiguous"
                    } else {
                        "inverted"
                    }
                };
                folds.kinds.entry(name.to_owned()).or_default().push(kind);
                folds.faces.entry(name.to_owned()).or_default().push(i);
            }
        }
        Ok(folds)
    }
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
            // A fitted proper similarity can turn a face through more than
            // 90 degrees. Check winding relative to its transported normal.
            let reference = rigid.get(path).copied().unwrap_or(DMat3::IDENTITY);
            let found = MeshFolds::find(old, new, policy, Reference::Rigid(reference))
                .map_err(|e| FieldError(e.0.replace("at ", &format!("at {path}/"))))?;
            folds.inverted += found.inverted;
            folds.collapsed += found.collapsed;
            folds.triangles += found.triangles;
            if !found.faces.is_empty() {
                folds.faces.insert(path.clone(), found.faces);
                folds.kinds.insert(path.clone(), found.kinds);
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
                crate::field::displace_mesh(&mesh, crate::field::Centres::Move, &|_, p| shift(p))
                    .expect("target changed"),
            );
            let folds = Folds::find(&tree, &edited, policy, &BTreeMap::new()).expect("finite");
            assert_eq!((folds.inverted, folds.collapsed), (inverted, collapsed));
            let faces = folds.faces.get(&path).map(|layers| &layers["target"]);
            assert_eq!(faces, (scale > 0.5).then(|| vec![0]).as_ref());
        }
    }
}
