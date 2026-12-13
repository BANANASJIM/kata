use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, Mat3, Vec3};
use kata_model::{Mesh, PartTree, SemanticPath};
use serde::{Deserialize, Serialize};

use crate::field::FieldError;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub step: f32,
    pub factor: f32,
    pub attempts: usize,
    pub min_area_ratio: f32,
    pub squashed: f32,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub factor: f32,
    pub backtracks: usize,
    pub requested: Option<Samples>,
    pub applied: Samples,
}

#[derive(Debug, Serialize)]
pub struct Samples {
    pub min_determinant: f32,
    pub minimum_at: Option<(SemanticPath, String, usize)>,
    pub inverted: usize,
    pub collapsed: usize,
    pub triangles: usize,
    #[serde(skip)]
    discrete: BTreeSet<SemanticPath>,
    #[serde(skip)]
    rigid: BTreeMap<SemanticPath, DMat3>,
}

impl Default for Samples {
    fn default() -> Self {
        Self {
            min_determinant: f32::INFINITY,
            minimum_at: None,
            inverted: 0,
            collapsed: 0,
            triangles: 0,
            discrete: BTreeSet::new(),
            rigid: BTreeMap::new(),
        }
    }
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
fn area([a, b, c]: [Vec3; 3]) -> glam::DVec3 {
    (b.as_dvec3() - a.as_dvec3()).cross(c.as_dvec3() - a.as_dvec3())
}

impl Samples {
    pub(crate) fn rigid(&mut self, path: &SemanticPath, linear: DMat3) -> Result<(), FieldError> {
        self.rigid.insert(path.clone(), linear);
        self.record(path, "rest", 0, linear.as_mat3().determinant())
    }

    pub fn displacement(&mut self, path: SemanticPath) {
        self.discrete.insert(path);
    }

    pub(crate) fn record(&mut self, path: &SemanticPath, name: &str, index: usize, det: f32) -> Result<(), FieldError> {
        if !det.is_finite() {
            return Err(FieldError(format!("non-finite Jacobian at {path}/{name} face {index}")));
        }
        if det < self.min_determinant {
            self.min_determinant = det;
            self.minimum_at = Some((path.clone(), name.to_owned(), index));
        }
        Ok(())
    }

    pub(crate) fn sample(
        &mut self,
        path: &SemanticPath,
        mesh: &Mesh,
        step: f32,
        shift: impl Fn([u32; 3], Vec3) -> Vec3,
    ) -> Result<(), FieldError> {
        for (name, delta) in layers(mesh) {
            for (i, &face) in mesh.indices.iter().enumerate() {
                if delta.is_some_and(|d| face.iter().all(|&v| Vec3::from(d[v as usize]) == Vec3::ZERO)) {
                    continue;
                }
                let p = triangle(mesh, face, delta).into_iter().sum::<Vec3>() / 3.0;
                let [x, y, z] = Vec3::AXES.map(|axis| {
                    let (lo, hi) = (p - axis * step, p + axis * step);
                    let width = (hi - lo).dot(axis);
                    if width == 0.0 {
                        return Vec3::NAN;
                    }
                    axis + (shift(face, hi) - shift(face, lo)) / width
                });
                self.record(path, name, i, Mat3::from_cols(x, y, z).determinant())?;
            }
        }
        Ok(())
    }

    fn inspect(&mut self, tree: &PartTree, edited: &PartTree, policy: Policy) -> Result<(), FieldError> {
        for (path, new) in &edited.parts {
            let old = &tree.parts[path];
            if old.positions == new.positions && old.morphs == new.morphs {
                continue;
            }
            // A fitted proper similarity can turn a face through more than
            // 90 degrees. Check winding relative to its transported normal.
            let reference = self.rigid.get(path).copied().unwrap_or(DMat3::IDENTITY);
            for ((name, delta), (_, target)) in layers(old).zip(layers(new)) {
                for (i, &face) in old.indices.iter().enumerate() {
                    let before = triangle(old, face, delta);
                    let after = triangle(new, face, target);
                    if !after.iter().all(|p| p.is_finite()) {
                        return Err(FieldError(format!("non-finite geometry at {path}/{name} face {i}")));
                    }
                    self.triangles += 1;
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
                    // Extend a per-vertex displacement linearly across the
                    // triangle and constantly in its original normal direction.
                    if self.discrete.contains(path) && reference.determinant() > 0.0 {
                        #[allow(clippy::cast_possible_truncation)]
                        let det = ((reference * a).normalize().dot(b) / a.length()) as f32;
                        self.record(path, name, i, det)?;
                    }
                    if b.length() <= a.length() * f64::from(policy.min_area_ratio) {
                        self.collapsed += 1;
                    } else if (reference * a).dot(b) < 0.0 {
                        self.inverted += 1;
                    }
                }
            }
        }
        Ok(())
    }
}

// Retry the entire edit from its immutable input. A zero final factor is
// an explicit no-op if no positive trial passes the sampling policy.
pub fn guard<E: From<FieldError>>(
    tree: &PartTree,
    policy: Policy,
    mut edit: impl FnMut(f32, &mut Samples) -> Result<PartTree, E>,
) -> Result<(PartTree, Report), E> {
    if !(policy.step.is_finite()
        && policy.step > 0.0
        && policy.factor > 0.0
        && policy.factor < 1.0
        && (0.0..1.0).contains(&policy.min_area_ratio)
        && (0.0..1.0).contains(&policy.squashed))
    {
        return Err(FieldError(
            "folds needs a positive finite step, factor in (0,1), and min_area_ratio and squashed in [0,1)".into(),
        )
        .into());
    }
    let mut requested = None;
    let mut factor = 1.0;
    for backtracks in 0.. {
        let mut applied = Samples::default();
        let edited = edit(factor, &mut applied)?;
        applied.inspect(tree, &edited, policy)?;
        if applied.minimum_at.is_none() {
            applied.min_determinant = 1.0;
        }
        if applied.min_determinant > 0.0 && applied.inverted == 0 && applied.collapsed == 0 {
            return Ok((
                edited,
                Report {
                    factor,
                    backtracks,
                    requested,
                    applied,
                },
            ));
        }
        requested.get_or_insert(applied);
        factor = if backtracks == policy.attempts {
            0.0
        } else {
            factor * policy.factor
        };
    }
    unreachable!("the identity passes")
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_model::Morph;

    #[test]
    fn rejects_a_fold_or_collapse_on_a_morph_even_when_rest_is_fixed() {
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
            step: 0.0001,
            factor: 0.5,
            attempts: 4,
            min_area_ratio: 1e-5,
            squashed: 0.1,
        };
        for scale in [1.0, 2.0] {
            let (_, report) = guard(&tree, policy, |factor, samples| -> Result<_, FieldError> {
                let shift = |p: Vec3| Vec3::NEG_X * (scale * factor * p.x * p.z);
                samples.sample(&path, &mesh, policy.step, |_, p| shift(p))?;
                let mut edited = tree.clone();
                edited.parts.insert(
                    path.clone(),
                    crate::field::displace_mesh(&mesh, &|_, p| shift(p)).expect("target changed"),
                );
                Ok(edited)
            })
            .expect("fold check");
            let first = report.requested.expect("backtracked");
            assert_eq!(first.minimum_at, Some((path.clone(), "target".into(), 0)));
            assert_eq!(first.inverted + first.collapsed, 1);
            assert!(first.min_determinant <= 0.0);
            assert!(report.applied.min_determinant > 0.0);
            assert_eq!((report.applied.inverted, report.applied.collapsed), (0, 0));
            assert!(scale.mul_add(report.factor, -0.5).abs() < 1e-6);
        }
    }
}
