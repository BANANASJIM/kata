use std::collections::BTreeMap;

use glam::{DQuat, DVec3};
use kata_kernel::weights::pack_row;
use kata_model::{Anchor, Column, Mesh, Morph};

use super::frame::Eye;
use super::patch::{Follow, Patch};
use crate::{Error, input};

/// A layer's rows as they fill: skin and the face morphs that move them.
struct Rows {
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    offsets: BTreeMap<usize, Vec<[f32; 3]>>,
}

impl Rows {
    fn offset(&mut self, morph: usize, row: usize, delta: [f32; 3]) {
        let total = self.joints.len();
        self.offsets.entry(morph).or_insert_with(|| vec![[0.; 3]; total])[row] = delta;
    }
}

/// The face, whose skin and morphs the layers follow.
struct Face<'a>(&'a Mesh);

impl Face<'_> {
    fn skin(&self, v: usize) -> Option<([u16; 4], [f32; 4])> {
        Some((*self.0.joints.as_ref()?.get(v)?, *self.0.weights.as_ref()?.get(v)?))
    }

    fn follow(&self, patch: &Patch, start: usize, rows: &mut Rows, lash: Option<&Lash>) {
        match &patch.follow {
            Follow::Vertex(ids) => {
                for (at, id) in ids.iter().enumerate().filter_map(|(at, id)| Some((start + at, (*id)?))) {
                    if let Some((joints, weights)) = self.skin(id) {
                        (rows.joints[at], rows.weights[at]) = (joints, weights);
                    }
                    for (m, (_, morph)) in self.0.morphs.iter().enumerate() {
                        if morph.positions[id] != [0.; 3] {
                            rows.offset(m, at, morph.positions[id]);
                        }
                    }
                }
            }
            Follow::Curve { ids, weights } => {
                if self.0.joints.is_some() {
                    for (at, basis) in weights.iter().enumerate() {
                        let influences = ids.iter().zip(basis).flat_map(|(&id, &w)| {
                            let (joints, mass) = self.skin(id).unwrap_or_default();
                            (0..4).map(move |c| (joints[c], (w.max(0.) * f64::from(mass[c])) as f32))
                        });
                        let packed = pack_row(influences, 4).expect("a limit of four");
                        (rows.joints[start + at], rows.weights[start + at]) = (packed.joints, packed.weights);
                    }
                }
                for (m, (name, morph)) in self.0.morphs.iter().enumerate() {
                    if ids.iter().any(|&id| morph.positions[id] != [0.; 3]) {
                        for (at, basis) in weights.iter().enumerate() {
                            let interpolate = |points: &[[f32; 3]]| -> DVec3 {
                                ids.iter()
                                    .zip(basis)
                                    .map(|(&id, &w)| DVec3::from(points[id].map(f64::from)) * w)
                                    .sum()
                            };
                            let mut delta = interpolate(&morph.positions);
                            if let Some(lash) = lash.filter(|_| name.starts_with("eye.")) {
                                let root = interpolate(&self.0.positions);
                                delta += lash.sweep(patch.xyz[at] - root, root, delta);
                            }
                            rows.offset(m, start + at, delta.as_vec3().to_array());
                        }
                    }
                }
            }
        }
    }
}

// In a vertical section the normal to the flattened globe is proportional to (flatten² y, z).
struct Lash {
    pivot: DVec3,
    curvature: f64,
}

impl Lash {
    fn sweep(&self, offset: DVec3, root: DVec3, delta: DVec3) -> DVec3 {
        let pitch = |p: DVec3| ((p.y - self.pivot.y) * self.curvature).atan2(p.z - self.pivot.z);
        DQuat::from_rotation_x(pitch(root) - pitch(root + delta)) * offset - offset
    }
}

pub(super) struct Layer<'a> {
    pub eye: &'a Eye<'a>,
    pub joint: u16,
    pub patches: &'a [Patch],
}

/// One layer's part: each eye's patches in turn, with the eye's region and joint, following the face.
pub(super) fn part(face: &Mesh, role: &str, moving: bool, eyes: &[Layer<'_>], material: &str) -> Result<Mesh, Error> {
    let count = |n: usize| u32::try_from(n).map_err(|_| input("a layer has more than 2^32 points"));
    let vertices: usize = eyes.iter().flat_map(|layer| layer.patches).map(|p| p.xyz.len()).sum();
    let mut rows = Rows {
        joints: vec![[0; 4]; vertices],
        weights: vec![[1., 0., 0., 0.]; vertices],
        offsets: BTreeMap::new(),
    };
    let (mut positions, mut uvs, mut indices) =
        (Vec::with_capacity(vertices), Vec::with_capacity(vertices), Vec::new());
    let (mut regions, mut landmarks) = (BTreeMap::new(), BTreeMap::new());
    let source = Face(face);
    for Layer { eye, joint, patches } in eyes {
        let side = eye.o.side;
        let lash = (role == "lashes").then(|| Lash {
            pivot: eye.world_pivot(),
            curvature: eye.d.ball_flatten.powi(2),
        });
        let first = count(indices.len())?;
        if moving && role != "sclera" {
            landmarks.insert(
                format!("eye.{side}.{role}.center"),
                Anchor {
                    face: first,
                    barycentric: [1., 0., 0.],
                },
            );
        }
        for patch in *patches {
            let start = positions.len();
            let base = count(start)?;
            positions.extend(patch.xyz.iter().map(|p| p.as_vec3().to_array()));
            uvs.extend(patch.uv.iter().map(|p| p.as_vec2().to_array()));
            indices.extend(patch.triangles.iter().map(|t| t.map(|v| v + base)));
            rows.joints[start..positions.len()].fill([*joint, 0, 0, 0]);
            source.follow(patch, start, &mut rows, lash.as_ref());
        }
        let region: Column<u32> = (first..count(indices.len())?).collect();
        regions.insert(format!("eye.{side}.{role}"), region);
    }
    let morphs = rows
        .offsets
        .into_iter()
        .map(|(m, delta)| {
            let positions = delta.into();
            (
                face.morphs[m].0.clone(),
                Morph {
                    positions,
                    normals: None,
                },
            )
        })
        .collect();
    Ok(Mesh {
        normals: Some(kata_lib::mesh::vertex_normals(&positions, &indices)),
        positions: positions.into(),
        indices: indices.into(),
        uvs: Some(uvs.into()),
        joints: Some(rows.joints.into()),
        weights: Some(rows.weights.into()),
        regions,
        landmarks,
        morphs,
        material: Some(material.to_owned()),
        ..Mesh::default()
    })
}
