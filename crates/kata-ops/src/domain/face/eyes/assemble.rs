use std::collections::BTreeMap;

use glam::{DQuat, DVec3};
use kata_kernel::weights::normalized;
use kata_model::{Anchor, Column, Mesh, Morph, PartTree};

use super::frame::Eye;
use super::patch::{Follow, Patch};
use crate::{Error, input};

/// A layer's rows as they fill: skin and the face morphs that move them.
struct Rows {
    skin: Vec<Vec<(u16, f32)>>,
    offsets: BTreeMap<usize, Vec<[f32; 3]>>,
}

impl Rows {
    fn offset(&mut self, morph: usize, row: usize, delta: [f32; 3]) {
        let total = self.skin.len();
        self.offsets.entry(morph).or_insert_with(|| vec![[0.; 3]; total])[row] = delta;
    }
}

/// The face, whose skin and morphs the layers follow.
struct Face<'a>(&'a Mesh);

impl Face<'_> {
    fn skin(&self, v: usize) -> Option<(&[u16], &[f32])> {
        Some((self.0.joints.as_ref()?.get(v)?, self.0.weights.as_ref()?.get(v)?))
    }

    fn follow(&self, patch: &Patch, start: usize, rows: &mut Rows, lash: Option<&Eye<'_>>) {
        match &patch.follow {
            Follow::Vertex(ids) => {
                for (at, id) in ids.iter().enumerate().filter_map(|(at, id)| Some((start + at, (*id)?))) {
                    if let Some((joints, weights)) = self.skin(id) {
                        rows.skin[at] = joints.iter().copied().zip(weights.iter().copied()).collect();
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
                            (0..joints.len()).map(move |c| (joints[c], (w.max(0.) * f64::from(mass[c])) as f32))
                        });
                        rows.skin[start + at] = normalized(influences);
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
                                delta += lash.lash_sweep(patch.xyz[at] - root, root, delta);
                            }
                            rows.offset(m, start + at, delta.as_vec3().to_array());
                        }
                    }
                }
            }
        }
    }
}

impl Eye<'_> {
    fn wall_motion(&self, xyz: &[DVec3], delta: &mut [[f32; 3]]) {
        let n = xyz.len() / 3;
        let inset = 1. - self.d.lid_inset as f32;
        for [x, y, _] in &mut delta[n..] {
            *x *= inset;
            *y *= inset;
        }
        if self.d.lid_flare() == 0. {
            return;
        }
        // Measure closure per station from the rim motion, including custom
        // expressions. The lower chain runs in reverse and can have a different
        // number of samples. The two corners already have straight returns.
        let outer = self.o.upper.len() - 1;
        let straight = xyz[2 * n] - xyz[n];
        let (rim, back) = delta.split_at_mut(2 * n);
        let movement = |i: usize| DVec3::from(rim[i].map(f64::from));
        for (i, row) in back.iter_mut().enumerate() {
            if i == 0 || i == outer {
                continue;
            }
            let opposite = if i < outer {
                n as f64 - i as f64 * (n - outer) as f64 / outer as f64
            } else {
                (n - i) as f64 * outer as f64 / (n - outer) as f64
            };
            let (a, b, t) = (
                opposite.floor() as usize,
                opposite.ceil() as usize % n,
                opposite.fract(),
            );
            let gap = xyz[i] - xyz[a].lerp(xyz[b], t);
            let change = movement(a).lerp(movement(b), t) - movement(i);
            let closed = (change.dot(gap) / gap.length_squared().max(f64::EPSILON)).clamp(0., 1.);
            let base = xyz[2 * n + i];
            let unflared = xyz[n + i] + straight;
            // Keep the original tuck in depth until the gap closes. Pitch and
            // lower-lid lift can contribute to the same pose additively.
            let mut target = unflared + DVec3::from(row.map(f64::from));
            target.z += (base.z - unflared.z) * (1. - closed);
            let flare = (base.y - unflared.y) * (1. - closed) / self.scale.y;
            let tucked = self.tuck((target - self.center) / self.scale, flare);
            *row = (self.center + self.scale * tucked - base).as_vec3().to_array();
        }
    }

    fn pitch(&self, p: DVec3) -> f64 {
        self.support.pitch((p - self.center) / self.scale)
    }

    fn lash_sweep(&self, offset: DVec3, root: DVec3, delta: DVec3) -> DVec3 {
        DQuat::from_rotation_x(self.pitch(root) - self.pitch(root + delta)) * offset - offset
    }
}

struct Layer<'a> {
    pub eye: &'a Eye<'a>,
    pub joint: u16,
    pub patches: &'a [Patch],
}

/// One layer's part: each eye's patches in turn, with the eye's region and joint, following the face.
fn part(face: &Mesh, role: &str, moving: bool, eyes: &[Layer<'_>], material: &str) -> Result<Mesh, Error> {
    let count = |n: usize| u32::try_from(n).map_err(|_| input("a layer has more than 2^32 points"));
    let vertices: usize = eyes.iter().flat_map(|layer| layer.patches).map(|p| p.xyz.len()).sum();
    let mut rows = Rows {
        skin: vec![vec![(0, 1.)]; vertices],
        offsets: BTreeMap::new(),
    };
    let (mut positions, mut uvs, mut indices) =
        (Vec::with_capacity(vertices), Vec::with_capacity(vertices), Vec::new());
    let (mut regions, mut landmarks) = (BTreeMap::new(), BTreeMap::new());
    let source = Face(face);
    for Layer { eye, joint, patches } in eyes {
        let side = eye.o.side;
        let lash = (role == "lashes").then_some(*eye);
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
            rows.skin[start..positions.len()].fill(vec![(*joint, 1.)]);
            source.follow(patch, start, &mut rows, lash);
            if role == "lid" && !eye.support.moving_white() {
                for delta in rows.offsets.values_mut() {
                    eye.wall_motion(&patch.xyz, &mut delta[start..positions.len()]);
                }
            }
        }
        let region: Column<u32> = (first..count(indices.len())?).collect();
        let key = if role == "brow" {
            format!("brow.{side}")
        } else {
            format!("eye.{side}.{role}")
        };
        regions.insert(key, region);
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
    let (joints, weights) = kata_model::skin_columns(rows.skin, 4);
    Ok(Mesh {
        normals: Some(kata_lib::mesh::vertex_normals(&positions, &indices)),
        positions: positions.into(),
        indices: indices.into(),
        uvs: Some(uvs.into()),
        joints: Some(joints),
        weights: Some(weights),
        regions,
        landmarks,
        morphs,
        material: Some(material.to_owned()),
        ..Mesh::default()
    })
}

pub(super) fn build(
    tree: &PartTree,
    face: &Mesh,
    frames: &[Eye<'_>],
    built: &[Vec<(String, Vec<Patch>)>],
    at: usize,
    material: &str,
) -> Result<Mesh, Error> {
    let role = built[0][at].0.as_str();
    let moving = frames[0].moving(role);
    let joints = &frames[0].t.joints;
    let head = super::joint(tree, &joints.fixed)?;
    let eyes = frames
        .iter()
        .zip(built)
        .map(|(eye, layers)| {
            let joint = if moving {
                super::joint(tree, &format!("{}{}", joints.moving, eye.o.side))?
            } else {
                head
            };
            Ok(Layer {
                eye,
                joint,
                patches: &layers[at].1,
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let mut mesh = part(face, role, moving, &eyes, material)?;
    if moving {
        super::motion::optics(&mut mesh, role, frames, head);
    }
    if role == "brow" {
        super::brow::poses(&mut mesh, face, frames);
    }
    Ok(mesh)
}
