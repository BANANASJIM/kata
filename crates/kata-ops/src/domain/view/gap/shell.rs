//! One head resampled onto the frontal E grid: the nearest skin per ray and its section shape.
use std::collections::BTreeMap;

use kata_anatomy::{Hints, Report, Scale, Standard};
use kata_lib::mesh::vertex_normals;
use kata_model::{Anchor, PartTree};
use serde_json::{Value, json};

use super::super::address::Address;
use super::bands::{self, Vec3, unit};
use super::grid::Grid;
use super::settings::Settings;
use crate::{Error, input};

#[allow(clippy::cast_possible_truncation)]
const fn narrow(v: f64) -> f32 {
    v as f32
}

/// A part in E, with the vertex normals the renderer would interpolate and each triangle's own.
struct Surface {
    positions: Vec<Vec3>,
    indices: Vec<[u32; 3]>,
    normals: Vec<Vec3>,
    facing: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Hit {
    part: usize,
    face: u32,
    weights: [f64; 3],
    point: Vec3,
}

pub(super) struct Shell {
    pub report: Report,
    scale: Scale,
    surfaces: Vec<Surface>,
    hits: Vec<Option<Hit>>,
    pub valid: Vec<bool>,
    /// Depth in E toward the viewer, NaN without valid skin.
    pub depth: Vec<f64>,
    pub shape: bands::Shape,
}

fn to_e(tree: &PartTree, report: &Report, scale: &Scale) -> Vec<Surface> {
    report
        .parts
        .iter()
        .map(|path| {
            let mesh = &tree.parts[path];
            let positions: Vec<Vec3> = mesh
                .positions
                .iter()
                .map(|p| {
                    let d: Vec3 = std::array::from_fn(|i| f64::from(p[i]) - scale.origin[i]);
                    std::array::from_fn(|j| (0..3).map(|i| d[i] * scale.axes[j][i]).sum::<f64>() / scale.e)
                })
                .collect();
            let single: Vec<[f32; 3]> = positions.iter().map(|p| p.map(narrow)).collect();
            let normals = vertex_normals(&single, &mesh.indices)
                .iter()
                .map(|n| n.map(f64::from))
                .collect();
            let facing = mesh
                .indices
                .iter()
                .map(|t| {
                    let [p0, p1, p2] = t.map(|v| positions[v as usize]);
                    let (e1, e2) = (bands::sub(p1, p0), bands::sub(p2, p0));
                    unit([
                        e1[1] * e2[2] - e1[2] * e2[1],
                        e1[2] * e2[0] - e1[0] * e2[2],
                        e1[0] * e2[1] - e1[1] * e2[0],
                    ])[2]
                })
                .collect();
            Surface {
                positions,
                indices: mesh.indices.to_vec(),
                normals,
                facing,
            }
        })
        .collect()
}

/// Nearest surface along +Z in every pixel centre.
fn cast(grid: Grid, surfaces: &[Surface]) -> Vec<Option<Hit>> {
    let mut hits: Vec<Option<Hit>> = vec![None; grid.len()];
    for (part, surface) in surfaces.iter().enumerate() {
        for (face, tri) in (0u32..).zip(&surface.indices) {
            let [p0, p1, p2] = tri.map(|v| surface.positions[v as usize]);
            let det = (p1[0] - p0[0]).mul_add(p2[1] - p0[1], -((p2[0] - p0[0]) * (p1[1] - p0[1])));
            if det == 0.0 {
                continue;
            }
            let low = [p0[0].min(p1[0]).min(p2[0]), p0[1].min(p1[1]).min(p2[1])];
            let high = [p0[0].max(p1[0]).max(p2[0]), p0[1].max(p1[1]).max(p2[1])];
            let Some(([c0, c1], [r0, r1])) = grid.span(low, high) else {
                continue;
            };
            for row in r0..=r1 {
                for col in c0..=c1 {
                    let at = [grid.x(col), grid.t(row)];
                    let w1 = (at[0] - p0[0]).mul_add(p2[1] - p0[1], -((p2[0] - p0[0]) * (at[1] - p0[1]))) / det;
                    let w2 = (p1[0] - p0[0]).mul_add(at[1] - p0[1], -((at[0] - p0[0]) * (p1[1] - p0[1]))) / det;
                    let weights = [1.0 - w1 - w2, w1, w2];
                    if weights.iter().any(|&w| w < 0.0) {
                        continue;
                    }
                    let depth = weights[0].mul_add(p0[2], weights[1].mul_add(p1[2], weights[2] * p2[2]));
                    let slot = &mut hits[row * grid.width + col];
                    if slot.is_none_or(|old| old.point[2] < depth) {
                        *slot = Some(Hit {
                            part,
                            face,
                            weights,
                            point: [at[0], at[1], depth],
                        });
                    }
                }
            }
        }
    }
    hits
}

impl Shell {
    pub fn sample(
        tree: &PartTree,
        parts: Option<&[String]>,
        hints: &Hints,
        standard: &Standard,
        settings: &Settings,
    ) -> Result<Self, Error> {
        let report = crate::measure::extract(tree, "head", parts.map(<[String]>::to_vec), hints, standard)?;
        let scale = match &report.scale {
            kata_anatomy::Found::Known(scale) => scale.clone(),
            kata_anatomy::Found::Unknown(why) => {
                return Err(input(format!("cannot register {:?}: {}", report.parts, why.unknown)));
            }
        };
        let grid = settings.grid;
        let surfaces = to_e(tree, &report, &scale);
        let rays = cast(grid, &surfaces);
        let mut normal = vec![[0.0; 3]; grid.len()];
        let mut depth = vec![f64::NAN; grid.len()];
        let mut valid = vec![false; grid.len()];
        for (i, hit) in rays.iter().enumerate() {
            let Some(hit) = hit else { continue };
            let surface = &surfaces[hit.part];
            // Rear skin seen through openings and near-tangent rays are left to the outlines.
            let ok = hit.point[2] > settings.min_depth && surface.facing[hit.face as usize] > settings.min_facing;
            valid[i] = ok;
            if ok {
                depth[i] = hit.point[2];
                let corners = surface.indices[hit.face as usize].map(|v| surface.normals[v as usize]);
                normal[i] = unit(std::array::from_fn(|k| {
                    (0..3).map(|c| hit.weights[c] * corners[c][k]).sum::<f64>()
                }));
            }
        }
        let shape = bands::shape(&normal, &valid, grid, &settings.bands);
        Ok(Self {
            report,
            scale,
            surfaces,
            hits: rays,
            valid,
            depth,
            shape,
        })
    }

    /// The source triangle under one pixel as an editable address, with its point in E and in the source frame.
    pub fn anchor(&self, tree: &PartTree, index: usize) -> Value {
        let Some(hit) = self.hits[index] else {
            return Value::Null;
        };
        let path = &self.report.parts[hit.part];
        let anchor = Anchor {
            face: hit.face,
            barycentric: hit.weights.map(narrow),
        };
        let mut sample = json!(Address::new(path, &tree.parts[path], anchor));
        sample["point"] = json!(hit.point);
        let world: Vec<f64> = (0..3)
            .map(|i| {
                (0..3).map(|j| hit.point[j] * self.scale.axes[j][i]).sum::<f64>() * self.scale.e + self.scale.origin[i]
            })
            .collect();
        sample["position"] = json!(world);
        sample
    }

    pub fn registration(&self) -> Value {
        let mut scale = json!(self.report.scale);
        scale["parts"] = json!(
            self.report
                .parts
                .iter()
                .zip(&self.surfaces)
                .map(|(path, s)| (path.to_string(), s.indices.len()))
                .collect::<BTreeMap<_, _>>()
        );
        scale["unknown"] = json!(
            self.report
                .curves
                .iter()
                .filter_map(|(name, curve)| match curve {
                    kata_anatomy::Found::Unknown(why) => Some((name.clone(), why.unknown.clone())),
                    kata_anatomy::Found::Known(_) => None,
                })
                .collect::<BTreeMap<_, _>>()
        );
        scale
    }

    /// Part meshes in E, for sections that need the triangles.
    pub fn meshes(&self) -> impl Iterator<Item = (&[Vec3], &[[u32; 3]])> {
        self.surfaces
            .iter()
            .map(|s| (s.positions.as_slice(), s.indices.as_slice()))
    }
}
