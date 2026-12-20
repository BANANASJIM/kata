//! Surface samples stay on the captured triangle even if another face becomes nearer.
use crate::attachment::Target;
use glam::Vec3;
use kata_kernel::{field::Similarity, surface};
use kata_lib::project::Projector;
use kata_model::{Anchor, Mesh};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub anchor: Anchor,
    pub keys: [u64; 3],
    pub rest: [[f32; 3]; 3],
    pub distance: f32,
    pub shift: [f32; 3],
    /// For a sliding point, where it landed on its support when it started sliding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub landed: Option<crate::slide::Reference>,
}

type Triangle = [u64; 3];

fn canonical(mut ids: Triangle) -> (Triangle, usize) {
    let first = (0..3).min_by_key(|&i| ids[i]).expect("three corners");
    ids.rotate_left(first);
    (ids, first)
}

fn explicit(support: &Mesh, keys: &[u64], tris: &[Triangle], weights: &[[f32; 3]]) -> Result<Vec<Anchor>, String> {
    let mut faces = HashMap::new();
    for (i, face) in support.indices.iter().enumerate() {
        let (key, turn) = canonical(face.map(|row| keys[row as usize]));
        faces
            .entry(key)
            .and_modify(|entry| *entry = None)
            .or_insert(Some((i, turn)));
    }
    tris.iter()
        .zip(weights)
        .map(|(&tri, &bary)| {
            let (key, turn) = canonical(tri);
            let &(i, start) = faces
                .get(&key)
                .ok_or_else(|| format!("missing oriented support triangle {tri:?}"))?
                .as_ref()
                .ok_or_else(|| format!("ambiguous support triangle {tri:?}"))?;
            let mut barycentric = bary;
            barycentric.rotate_left(turn);
            barycentric.rotate_right(start);
            let anchor = Anchor {
                face: u32::try_from(i).map_err(|e| e.to_string())?,
                barycentric,
            };
            anchor.validate_weights()?;
            Ok(anchor)
        })
        .collect()
}

fn triangle(support: &Mesh, anchor: Anchor) -> [[f32; 3]; 3] {
    support.indices[anchor.face as usize].map(|row| support.positions[row as usize])
}

fn corners(mesh: &Mesh, keys: &[u64], anchor: Anchor) -> Result<[u64; 3], String> {
    let f = mesh
        .indices
        .get(anchor.face as usize)
        .ok_or_else(|| format!("missing attachment face {}", anchor.face))?;
    Ok(f.map(|r| keys[r as usize]))
}

impl Target {
    pub(crate) fn samples(&self, support: &Mesh, positions: &[[f32; 3]]) -> Result<Vec<Sample>, String> {
        let keys = support.point_keys();
        let anchors = match (&self.support_ids, &self.bary) {
            (None, None) => {
                let projector = Projector::new(support, None)?;
                positions.iter().map(|&p| projector.closest(p).anchor).collect()
            }
            (Some(tris), Some(weights)) if tris.len() == positions.len() && weights.len() == positions.len() => {
                explicit(support, &keys, tris, weights)?
            }
            _ => return Err("supply one support_ids triangle and one bary triple per point ID, or omit both".into()),
        };
        anchors
            .into_iter()
            .zip(positions)
            .map(|(anchor, &p)| {
                let (foot, _) = surface::frame(support, anchor)?;
                Ok(Sample {
                    anchor,
                    keys: corners(support, &keys, anchor)?,
                    rest: triangle(support, anchor),
                    distance: foot.distance(p.into()),
                    shift: [0.; 3],
                    landed: None,
                })
            })
            .collect()
    }
}

impl Sample {
    pub(super) fn reference(&self) -> Result<&crate::slide::Reference, String> {
        self.landed.as_ref().ok_or_else(|| "missing sliding reference".into())
    }

    pub(crate) fn position(&self, support: &Mesh, keys: &[u64]) -> Result<[[f32; 3]; 3], String> {
        if corners(support, keys, self.anchor)? != self.keys {
            return Err(format!("attachment face {} changed topology", self.anchor.face));
        }
        surface::frame(support, self.anchor)?;
        Ok(triangle(support, self.anchor))
    }

    pub(super) fn shifts(&self, now: [[f32; 3]; 3]) -> [(Vec3, Vec3); 3] {
        std::array::from_fn(|i| {
            let before = Vec3::from(self.rest[i]);
            (before, Vec3::from(now[i]) - before)
        })
    }

    // Move the barycentric foot exactly. Only the offset follows the local similarity.
    pub(crate) fn pin(&self, samples: &[(Vec3, Vec3); 3], point: Vec3) -> Result<Vec3, String> {
        let base = Vec3::from(self.shift);
        if samples.iter().all(|(_, d)| *d == Vec3::ZERO) {
            return Ok(base);
        }
        let fit = Similarity::fit(samples).map_err(|e| e.to_string())?;
        let weights = self.anchor.barycentric;
        let foot = samples.iter().zip(weights).map(|(&(p, _), w)| p * w).sum::<Vec3>();
        let shift = samples.iter().zip(weights).map(|(&(_, d), w)| d * w).sum::<Vec3>();
        Ok(base + shift + (fit.shift(point + base) - fit.shift(foot)))
    }
}
