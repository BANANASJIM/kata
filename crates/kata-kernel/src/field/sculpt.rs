//! Freeze a field's support at material vertices. Reapply the brush to the current surface.
use glam::Vec3;
use kata_model::{Anchor, Mesh, PartTree, SemanticPath, area_sums_f64};
use serde::{Deserialize, Serialize};

use super::{FieldError, Term, Tools, geodesic, mean, mirror, referenced, smootherstep};
use crate::curves::Graph;
use crate::spec::{self, Extent, Frame, Point, TermSpec, point, round};

const fn falloff() -> [f32; 2] {
    [0., 1.]
}

const fn surface() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Selection {
    pub at: Option<Point>,
    pub anchor: Option<Anchor>,
    pub region: Option<String>,
    pub faces: Option<Vec<u32>>,
    pub extent: Option<Extent>,
    #[serde(default = "round")]
    pub shape: [f32; 3],
    #[serde(default)]
    pub frame: Frame,
    #[serde(default = "falloff")]
    pub falloff: [f32; 2],
    #[serde(default = "surface")]
    pub geodesic: bool,
    #[serde(default)]
    pub mirror: bool,
}

/// (vertex, weight, mirrored share of the motion).
pub type Mask = Vec<(usize, f32, f32)>;

impl Selection {
    pub fn select(&self, tree: &PartTree, path: &SemanticPath, tools: Tools) -> Result<Mask, FieldError> {
        let mesh = tree
            .parts
            .get(path)
            .ok_or_else(|| FieldError(format!("no part {path}")))?;
        let twins = &(tools.remap)(&mesh.positions);
        let used = referenced(mesh);
        let (weights, reflected) = match (&self.at, self.anchor, &self.region, &self.faces) {
            (None, None, region, faces) if region.is_none() || faces.is_none() => {
                let faces = if let Some(name) = region {
                    Some(
                        mesh.regions
                            .get(name)
                            .ok_or_else(|| {
                                FieldError(format!(
                                    "no region {name} on {path}; regions: {:?}",
                                    mesh.regions.keys()
                                ))
                            })?
                            .as_ref(),
                    )
                } else {
                    faces.as_deref()
                };
                (self.patch(mesh, faces, twins)?, None)
            }
            (at, anchor, None, None) if at.is_some() != anchor.is_some() => {
                let (term, seed) = self.term(tree, path)?;
                let seeds = seed.as_ref().map(std::slice::from_ref).or_else(|| {
                    let (part, region) = term.seeds.as_ref()?;
                    (part == path).then(|| mesh.regions[region].as_ref())
                });
                let weights = |term: &Term, faces: Option<&[u32]>| {
                    let detours = self
                        .geodesic
                        .then(|| geodesic::detours(mesh, twins, term.origin, faces));
                    mesh.positions
                        .iter()
                        .enumerate()
                        .map(|(v, &p)| {
                            detours
                                .as_ref()
                                .map_or(Some(1.), |d| d[v])
                                .map_or(0., |d| term.pull(p.into(), d).0)
                        })
                        .collect::<Vec<_>>()
                };
                let reflected = if self.mirror {
                    let other = term.mirrored();
                    // An interior hit can be closer to a vertex on a hidden sheet.
                    // Start on the reflected surface too, even on a coarse mesh.
                    let face = if self.geodesic && seed.is_some() {
                        Some((tools.project)(mesh).map_err(FieldError)?(other.origin).face)
                    } else {
                        None
                    };
                    Some(weights(&other, face.as_ref().map(std::slice::from_ref)))
                } else {
                    None
                };
                (weights(&term, seeds), reflected)
            }
            _ => return Err(FieldError("select by one of at, anchor, region or faces".into())),
        };
        Ok(weights
            .into_iter()
            .enumerate()
            .filter_map(|(v, w)| {
                let other = reflected.as_ref().map_or(0., |r| r[v]);
                (used[v] && w + other > 0.).then(|| (v, w.max(other), other / (w + other)))
            })
            .collect())
    }

    fn term(&self, tree: &PartTree, path: &SemanticPath) -> Result<(Term, Option<u32>), FieldError> {
        let mesh = &tree.parts[path];
        let (center, seed) = if let Some(anchor) = self.anchor {
            let w = Vec3::from(anchor.barycentric);
            if anchor.face as usize >= mesh.indices.len()
                || !w.is_finite()
                || (w.element_sum() - 1.).abs() > spec::MIX_SUM
            {
                return Err(FieldError(format!(
                    "give a face on {path} and barycentric weights summing to one"
                )));
            }
            (
                Point::Point(point(mesh, &mesh.positions, anchor).to_array()),
                Some(anchor.face),
            )
        } else {
            let at = self.at.as_ref().expect("point or anchor");
            let seed = match at {
                Point::Landmark(part, name) if part == path => mesh.landmarks.get(name).map(|a| a.face),
                _ => None,
            };
            (at.clone(), seed)
        };
        let spec = TermSpec {
            at: center,
            extent: self
                .extent
                .clone()
                .ok_or_else(|| FieldError("give extent around at or anchor".into()))?,
            shape: self.shape,
            frame: self.frame.clone(),
            falloff: self.falloff,
            space: None,
            pivot: [0.; 3],
            shift: [0.; 3],
            scale: [0.; 3],
            turn: None,
            parts: None,
            geodesic: vec![],
            seeds: None,
            mirror: self.mirror,
            group: None,
        };
        let term = spec::term(tree, &tree.mapping.bones, &spec, 0)?;
        Ok((term, seed))
    }

    fn patch(&self, mesh: &Mesh, faces: Option<&[u32]>, twins: &[u32]) -> Result<Vec<f32>, FieldError> {
        if self.mirror || self.frame != Frame::World || Vec3::from(self.shape) != Vec3::ONE {
            return Err(FieldError("give at or anchor for a mirrored or oriented field".into()));
        }
        if faces.is_some_and(|fs| fs.iter().any(|&f| f as usize >= mesh.indices.len())) {
            return Err(FieldError(format!("give face indices below {}", mesh.indices.len())));
        }
        let seeds = faces.map_or_else(
            || mesh.indices.as_flattened().iter().copied().collect(),
            |fs| mesh.face_vertices(fs),
        );
        let mut weights = vec![0.; twins.len()];
        if let Some(extent) = self.extent.as_ref() {
            let [low, high] = self.falloff;
            let Extent::Meters(radius) = *extent else {
                return Err(FieldError("give a patch extent in meters".into()));
            };
            if !(radius > 0. && radius.is_finite() && low >= 0. && high > low && high.is_finite() && self.geodesic) {
                return Err(FieldError(
                    "feather a patch with positive extent, geodesic and ordered falloff".into(),
                ));
            }
            let distances = geodesic::distances(mesh, twins, seeds.into_iter().map(|v| (v as usize, 0.)));
            for &v in twins {
                weights[v as usize] = (1. - smootherstep(self.falloff, distances[v as usize] / radius)).clamp(0., 1.);
            }
        } else {
            for v in seeds {
                weights[twins[v as usize] as usize] = 1.;
            }
        }
        Ok(twins.iter().map(|&v| weights[v as usize]).collect())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Brush {
    Grab([f32; 3]),
    Smooth {
        iterations: usize,
        strength: f32,
    },
    Inflate(f32),
    Flatten {
        normal: Option<[f32; 3]>,
        through: Option<[f32; 3]>,
    },
    Pin,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Layer {
    pub name: String,
    pub brush: Brush,
    pub selection: Selection,
    pub scale: f32,
    pub enabled: bool,
    pub mask: Mask,
}

impl Layer {
    pub fn protect(&self, free: &mut [f32]) {
        if self.enabled && matches!(self.brush, Brush::Pin) {
            for &(v, w, _) in &self.mask {
                free[v] *= 1. - (w * self.scale).clamp(0., 1.);
            }
        }
    }
}

fn normals(points: &[[f32; 3]], faces: &[[u32; 3]], twins: &[u32]) -> Vec<Vec3> {
    let sums = area_sums_f64(faces, points);
    twins
        .iter()
        .map(|&v| sums[v as usize].normalize_or_zero().as_vec3())
        .collect()
}

/// Compute in stack order. Only the combined displacement needs morph and normal transport.
pub fn offsets(mesh: &Mesh, twins: &[u32], layers: &[Layer]) -> Result<Vec<[f32; 3]>, FieldError> {
    let mut points = mesh.positions.to_vec();
    let mut free = vec![1.; points.len()];
    let faces: Vec<_> = mesh.indices.iter().map(|f| f.map(|v| twins[v as usize])).collect();
    for layer in layers
        .iter()
        .filter(|l| l.enabled && l.scale != 0. && !l.mask.is_empty())
    {
        let mask = &layer.mask;
        let weight = |v: usize, w: f32| w * free[v];
        let mut shift = vec![Vec3::ZERO; points.len()];
        match layer.brush {
            Brush::Pin => {
                layer.protect(&mut free);
                continue;
            }
            Brush::Grab(delta) => {
                let delta = Vec3::from(delta);
                for &(v, w, share) in mask {
                    shift[v] = delta.lerp(mirror(delta), share) * weight(v, w);
                }
            }
            Brush::Inflate(distance) => {
                let directions = normals(&points, &faces, twins);
                for &(v, w, _) in mask {
                    shift[v] = directions[v] * (weight(v, w) * distance);
                }
            }
            Brush::Flatten { normal, through } => {
                let directions = normals(&points, &faces, twins);
                let sum = mask.iter().map(|&(v, w, _)| weight(v, w)).sum::<f32>();
                if sum == 0. {
                    continue;
                }
                let average = |get: &dyn Fn(usize) -> Vec3| {
                    mask.iter().map(|&(v, w, _)| get(v) * weight(v, w)).sum::<Vec3>() / sum
                };
                let center = through.map_or_else(|| average(&|v| points[v].into()), Vec3::from);
                let axis = normal
                    .map_or_else(|| average(&|v| directions[v]), Vec3::from)
                    .try_normalize()
                    .ok_or_else(|| FieldError("give a nonzero flatten normal; the patch has no mean normal".into()))?;
                for &(v, w, _) in mask {
                    shift[v] = axis * ((center - Vec3::from(points[v])).dot(axis) * weight(v, w));
                }
            }
            Brush::Smooth { iterations, strength } => {
                let graph = Graph::from_faces(points.len(), &faces);
                let mut smooth = points.clone();
                for _ in 0..iterations {
                    let directions = normals(&smooth, &faces, twins);
                    for &(v, w, _) in mask {
                        let neighbors = &graph.0[twins[v] as usize];
                        if !neighbors.is_empty() {
                            let delta = mean(neighbors.iter().map(|&j| Vec3::from(smooth[j]) - Vec3::from(smooth[v])));
                            let n = directions[v];
                            shift[v] += n * (delta.dot(n) * strength * weight(v, w));
                        }
                    }
                    for &(v, _, _) in mask {
                        smooth[v] = (Vec3::from(points[v]) + shift[v]).to_array();
                        smooth[twins[v] as usize] = smooth[v];
                    }
                }
            }
        }
        for &(v, _, _) in mask {
            points[v] = (Vec3::from(points[v]) + shift[v] * layer.scale).to_array();
        }
        // An unreferenced row can be the representative of a welded seam.
        for &(v, _, _) in mask {
            points[twins[v] as usize] = points[v];
        }
    }
    Ok(points
        .into_iter()
        .zip(mesh.positions.iter())
        .map(|(p, &base)| (Vec3::from(p) - Vec3::from(base)).to_array())
        .collect())
}
