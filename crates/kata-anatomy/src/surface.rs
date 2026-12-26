use std::collections::BTreeMap;

use glam::{DMat3, DVec3};
use kata_model::{Anchor, Mesh, MorphBind, SemanticPath};

use crate::{Error, Hints, Openings, Positions};

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub tri: usize,
    pub bary: [f64; 3],
    pub p: DVec3,
}

pub struct Surface {
    pub parts: Vec<SemanticPath>,
    pub world: Vec<DVec3>,
    pub at: Vec<DVec3>,
    pub tris: Vec<[usize; 3]>,
    pub origin: Vec<(usize, u32)>,
    pub controls: BTreeMap<String, Vec<DVec3>>,
    pub mapped: bool,
    pub landmarks: BTreeMap<String, Hit>,
    remap: Vec<u32>,
    corner: Vec<Option<(usize, usize)>>,
}

impl Surface {
    pub fn new(
        meshes: &BTreeMap<SemanticPath, Mesh>,
        expressions: &BTreeMap<String, Vec<MorphBind>>,
        positions: &Positions,
        parts: &[SemanticPath],
        rules: Option<&Openings>,
        hints: &Hints,
    ) -> Result<Self, Error> {
        let requested = |name: &String| hints.blink.as_ref() == Some(name) || hints.open.as_ref() == Some(name);
        let mut surface = Self {
            parts: parts.to_vec(),
            world: Vec::new(),
            at: Vec::new(),
            tris: Vec::new(),
            origin: Vec::new(),
            controls: BTreeMap::new(),
            mapped: !expressions.is_empty(),
            landmarks: BTreeMap::new(),
            remap: Vec::new(),
            corner: Vec::new(),
        };
        for (index, path) in parts.iter().enumerate() {
            let mesh = &meshes[path];
            let column = positions
                .get(path)
                .ok_or_else(|| Error(format!("no positions for part {path}")))?;
            let offset = surface.world.len();
            let tri_offset = surface.tris.len();
            surface
                .world
                .extend(column.iter().map(|&p| DVec3::from(p.map(f64::from))));
            // An expression can combine several morphs. Each bind applies only
            // to its own part, even if another part has a morph of the same name.
            let mut add = |name: &String, morph: &kata_model::Morph, weight: f32| {
                let deltas = surface.controls.entry(name.clone()).or_default();
                deltas.resize(surface.world.len(), DVec3::ZERO);
                for (delta, &d) in deltas[offset..].iter_mut().zip(morph.positions.iter()) {
                    *delta += DVec3::from(d.map(f64::from)) * f64::from(weight);
                }
            };
            if let Some(rules) = rules {
                for (name, binds) in expressions {
                    if !rules.closing_expressions.contains(name)
                        && !rules.opening_expressions.contains(name)
                        && !requested(name)
                    {
                        continue;
                    }
                    for bind in binds.iter().filter(|bind| bind.part == *path) {
                        let (_, morph) = mesh.morphs.iter().find(|(key, _)| *key == bind.morph).ok_or_else(|| {
                            Error(format!(
                                "expression {name} needs missing morph {} on {path}",
                                bind.morph
                            ))
                        })?;
                        add(name, morph, bind.weight);
                    }
                }
                // A raw import can be inspected before annotation. Once mapped,
                // use source morphs only when the caller explicitly selects one.
                for (name, morph) in &mesh.morphs {
                    if !surface.mapped || (requested(name) && !expressions.contains_key(name)) {
                        add(name, morph, 1.0);
                    }
                }
            }
            surface
                .tris
                .extend(mesh.indices.iter().map(|face| face.map(|v| v as usize + offset)));
            surface
                .origin
                .extend((0_u32..).take(mesh.indices.len()).map(|face| (index, face)));
            for (name, anchor) in &mesh.landmarks {
                let hit = surface.anchor(tri_offset + anchor.face as usize, *anchor);
                surface.landmarks.insert(name.clone(), hit);
            }
        }
        if surface.world.iter().any(|p| !p.is_finite()) {
            return Err(Error("face positions must be finite".into()));
        }
        let count = surface.world.len();
        for deltas in surface.controls.values_mut() {
            deltas.resize(count, DVec3::ZERO);
        }
        surface.remap = kata_lib::mesh::position_remap(&surface.single());
        surface.corner = vec![None; count];
        for (tri, face) in surface.tris.iter().enumerate() {
            for (slot, &vertex) in face.iter().enumerate() {
                surface.corner[surface.remap[vertex] as usize].get_or_insert((tri, slot));
            }
        }
        surface.at.clone_from(&surface.world);
        Ok(surface)
    }

    fn anchor(&self, tri: usize, anchor: Anchor) -> Hit {
        let bary = anchor.barycentric.map(f64::from);
        let p = self.tris[tri].iter().zip(bary).map(|(&v, w)| self.world[v] * w).sum();
        Hit { tri, bary, p }
    }

    pub fn reframe(&mut self, axes: DMat3, origin: DVec3, scale: f64) {
        let transform = axes.transpose() / scale;
        for p in &mut self.at {
            *p = transform * (*p - origin);
        }
        for hit in self.landmarks.values_mut() {
            hit.p = transform * (hit.p - origin);
        }
        for d in self.controls.values_mut().flatten() {
            *d = transform * *d;
        }
    }

    pub fn vertex(&self, vertex: usize) -> Hit {
        let (tri, slot) = self.corner[self.remap[vertex] as usize].expect("loop vertices lie on faces");
        let mut bary = [0.0; 3];
        bary[slot] = 1.0;
        Hit {
            tri,
            bary,
            p: self.at[vertex],
        }
    }

    pub fn locate(&self, hit: &Hit) -> Hit {
        let p = self.tris[hit.tri]
            .iter()
            .zip(hit.bary)
            .map(|(&v, w)| self.at[v] * w)
            .sum();
        Hit { p, ..*hit }
    }

    pub fn used(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.world.len()).filter(|&v| self.corner[v].is_some())
    }

    pub fn anchor_of(&self, hit: &Hit) -> (SemanticPath, u32, DVec3) {
        let (part, face) = self.origin[hit.tri];
        let world = self.tris[hit.tri]
            .iter()
            .zip(hit.bary)
            .map(|(&v, w)| self.world[v] * w)
            .sum();
        (self.parts[part].clone(), face, world)
    }

    fn single(&self) -> Vec<[f32; 3]> {
        #[allow(clippy::cast_possible_truncation)]
        self.world.iter().map(|p| p.to_array().map(|c| c as f32)).collect()
    }

    pub fn loops(&self) -> Vec<Vec<usize>> {
        #[allow(clippy::cast_possible_truncation)]
        let faces: Vec<[u32; 3]> = self.tris.iter().map(|t| t.map(|v| v as u32)).collect();
        kata_lib::mesh::boundary_loops(&self.single(), &faces)
            .into_iter()
            .map(|chain| chain.into_iter().map(|v| v as usize).collect())
            .collect()
    }

    pub fn slice(&self, axis: usize, level: f64) -> Vec<[Hit; 2]> {
        let mut normal = DVec3::ZERO;
        normal[axis] = 1.0;
        let mut origin = DVec3::ZERO;
        origin[axis] = level;
        self.slice_plane(origin, normal)
    }

    pub fn slice_plane(&self, origin: DVec3, normal: DVec3) -> Vec<[Hit; 2]> {
        let mut segments = Vec::new();
        for (tri, face) in self.tris.iter().enumerate() {
            let signed = face.map(|v| (self.at[v] - origin).dot(normal));
            let above = signed.map(|d| d > 0.0);
            let count = above.iter().filter(|&&a| a).count();
            if count == 0 || count == 3 {
                continue;
            }
            let odd = (0..3).find(|&i| above[i] == (count == 1)).expect("one corner is alone");
            let a = self.at[face[odd]];
            let da = signed[odd];
            let end = |step: usize| {
                let other = (odd + step) % 3;
                let b = self.at[face[other]];
                let db = signed[other];
                let w = (-da) / (db - da);
                let mut bary = [0.0; 3];
                bary[odd] = 1.0 - w;
                bary[other] = w;
                Hit {
                    tri,
                    bary,
                    p: a + (b - a) * w,
                }
            };
            segments.push([end(1), end(2)]);
        }
        segments
    }
}

pub fn cut(segments: &[[Hit; 2]], axis: usize, level: f64) -> Vec<Hit> {
    segments
        .iter()
        .filter(|[a, b]| (a.p[axis] <= level) != (b.p[axis] <= level))
        .map(|[a, b]| {
            let w = (level - a.p[axis]) / (b.p[axis] - a.p[axis]);
            let mut bary = [0.0; 3];
            for (slot, value) in bary.iter_mut().enumerate() {
                *value = (b.bary[slot] - a.bary[slot]).mul_add(w, a.bary[slot]);
            }
            Hit {
                tri: a.tri,
                bary,
                p: a.p + (b.p - a.p) * w,
            }
        })
        .collect()
}
