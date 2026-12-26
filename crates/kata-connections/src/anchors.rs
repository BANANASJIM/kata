//! Surface samples stay on the captured triangle even if another face becomes nearer, or the support's faces change.
use crate::attachment::Target;
use glam::Vec3;
use kata_kernel::{field::Similarity, surface};
use kata_lib::project::Projector;
use kata_model::{Anchor, Mesh};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CapturedAnchor {
    pub face_id: u64,
    pub triangle_row: u32,
    pub barycentric: [f32; 3],
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub anchor: CapturedAnchor,
    pub keys: [u64; 3],
    pub rest: [[f32; 3]; 3],
    pub distance: f32,
    pub shift: [f32; 3],
    /// For a sliding point, where it landed on its support when it started sliding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub landed: Option<crate::slide::Reference>,
    /// Rows of `keys` on the support it was captured on, and then, by `Attachment::find`, on the one that is followed.
    #[serde(skip)]
    pub rows: [u32; 3],
}

type Triangle = [u64; 3];

fn canonical(mut ids: Triangle) -> (Triangle, usize) {
    let first = (0..3).min_by_key(|&i| ids[i]).expect("three corners");
    ids.rotate_left(first);
    (ids, first)
}

fn cross(mesh: &Mesh, rows: [u32; 3]) -> Vec3 {
    let [a, b, c] = rows.map(|row| Vec3::from(mesh.positions[row as usize]));
    (b - a).cross(c - a)
}

/// Why a support that was mirrored since the bind cannot be followed.
#[must_use]
pub fn mirrored(id: &str, support: &str) -> String {
    format!(
        "connection {id}: the faces of {support} are wound the other way since the bind. If {support} was mirrored, \
         mirror the driven part too instead of following; if its faces were flipped, bind again. If neither, \
         look whether the part stands where {support} folds over: bind it beside the fold"
    )
}

/// What to know where faces of the support were cut since the bind.
#[must_use]
pub fn cut_since(id: &str, support: &str, cut: usize, points: usize) -> String {
    let all = if cut == points {
        ". If this is a subdivided cage, follow the cage: its points lie elsewhere on the smooth surface"
    } else {
        ""
    };
    format!(
        "{id}: {cut} of its {points} points stand on faces of {support} that were cut since the bind; they follow the \
         three points each face had{all}"
    )
}

/// The faces and points of a support by stable ID, to find captured triangles on it again.
pub struct Places {
    rows: HashMap<u64, u32>,
    faces: HashMap<Triangle, (u32, usize)>,
    /// The way the faces around each point look, longer the larger they are.
    outward: HashMap<u64, Vec3>,
}

/// What became of a captured triangle.
pub enum Found {
    /// It is this face, which begins with this corner of it.
    Face(u32, usize),
    /// Its points are there, and no face joins the three.
    Cut,
    /// The face of its points is wound the other way.
    Turned,
}

impl Places {
    #[must_use]
    pub fn new(support: &Mesh) -> Self {
        let keys = support.point_keys();
        let mut rows = HashMap::new();
        for (row, &key) in (0..).zip(keys.iter()) {
            rows.entry(key).or_insert(row);
        }
        let faces = (0..)
            .zip(support.indices.iter())
            .map(|(i, face)| {
                let (key, turn) = canonical(face.map(|row| keys[row as usize]));
                (key, (i, turn))
            })
            .collect();
        let mut outward = HashMap::new();
        for face in support.indices.iter() {
            let normal = cross(support, *face);
            for row in *face {
                *outward.entry(keys[row as usize]).or_insert(Vec3::ZERO) += normal;
            }
        }
        Self { rows, faces, outward }
    }

    /// How far a triangle whose points are at `rows`, in the order it was captured in, looks the way the support's
    /// faces around them do. It is negative where the support was mirrored, even if no face joins the three any more.
    #[must_use]
    pub fn agrees(&self, support: &Mesh, tri: Triangle, rows: [u32; 3]) -> f32 {
        let around = tri.iter().filter_map(|key| self.outward.get(key)).sum::<Vec3>();
        cross(support, rows).normalize_or_zero().dot(around.normalize_or_zero())
    }

    #[must_use]
    pub fn row(&self, key: u64) -> Option<u32> {
        self.rows.get(&key).copied()
    }

    #[must_use]
    pub fn find(&self, tri: Triangle) -> Found {
        let (key, turn) = canonical(tri);
        if let Some(&(face, start)) = self.faces.get(&key) {
            return Found::Face(face, (turn + 3 - start) % 3);
        }
        let [a, b, c] = key;
        if self.faces.contains_key(&[a, c, b]) {
            Found::Turned
        } else {
            Found::Cut
        }
    }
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
        let face_ids = support.triangle_face_ids();
        anchors
            .into_iter()
            .zip(positions)
            .map(|(anchor, &p)| {
                let (foot, _) = surface::frame(support, anchor)?;
                Ok(Sample {
                    anchor: CapturedAnchor {
                        face_id: face_ids[anchor.face as usize],
                        triangle_row: anchor.face,
                        barycentric: anchor.barycentric,
                    },
                    keys: corners(support, &keys, anchor)?,
                    rest: triangle(support, anchor),
                    distance: foot.distance(p.into()),
                    shift: [0.; 3],
                    landed: None,
                    rows: support.indices[anchor.face as usize],
                })
            })
            .collect()
    }
}

impl Sample {
    pub(super) fn reference(&self) -> Result<&crate::slide::Reference, String> {
        self.landed.as_ref().ok_or_else(|| "missing sliding reference".into())
    }

    pub(crate) fn position(&self, support: &Mesh) -> Result<[[f32; 3]; 3], String> {
        let corners = self.rows.map(|row| support.positions[row as usize]);
        surface::frame_of(corners.map(Vec3::from), self.anchor.barycentric)?;
        Ok(corners)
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
