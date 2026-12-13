use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_model::{Column, Mesh, OutlineMode, PartTree, SemanticPath, glob};

use crate::bind::{self, Coverage};
use crate::program::Program;
use crate::recipe::{Camera, Recipe, Shape, Target};
use crate::{Error, Geometry};

pub struct Scene<'a> {
    pub shown: Vec<Shown<'a>>,
    pub hidden: Vec<SemanticPath>,
    pub shape: Shape,
}

pub struct Shown<'a> {
    pub path: &'a SemanticPath,
    pub mesh: &'a Mesh,
    pub points: &'a Column<[f32; 3]>,
    pub normals: Column<[f32; 3]>,
}

impl<'a> Scene<'a> {
    pub fn new(
        tree: &'a PartTree,
        geometry: &'a BTreeMap<SemanticPath, Geometry>,
        recipe: &Recipe,
    ) -> Result<Self, Error> {
        let prefix = match &recipe.target {
            Target::Part(path) => Some(path),
            _ => None,
        };
        let within = |path: &SemanticPath| prefix.is_none_or(|prefix| path.is_within(prefix));
        let framed = || {
            geometry
                .iter()
                .filter(|(path, _)| within(path))
                .flat_map(|(_, geometry)| geometry.positions.iter().copied().map(Vec3::from))
        };
        let shape = match &recipe.target {
            Target::Point { at, radius } => Shape::Sphere {
                center: (*at).into(),
                radius: *radius,
            },
            Target::Bounds { min, max } => Shape::Box([(*min).into(), (*max).into()]),
            Target::Bone(bone) | Target::BoneSphere(bone) => return Err(Error::Unresolved(bone.clone())),
            Target::Whole | Target::Part(_) => {
                if framed().next().is_none() {
                    return Err(Error::Target {
                        target: prefix.map_or_else(String::new, ToString::to_string),
                        known: geometry.keys().map(SemanticPath::as_str).collect::<Vec<_>>().join(", "),
                    });
                }
                Shape::Box(kata_model::bounds(framed().map(|p| p.to_array())).map(Vec3::from))
            }
        };
        let known = || {
            tree.parts
                .keys()
                .map(SemanticPath::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        };
        if let Some(pattern) = recipe
            .hide
            .iter()
            .find(|pattern| !tree.parts.keys().any(|path| hides(pattern, path)))
        {
            return Err(Error::Hide {
                pattern: pattern.clone(),
                known: known(),
            });
        }
        let hidden: Vec<SemanticPath> = tree
            .parts
            .keys()
            .filter(|path| recipe.hide.iter().any(|pattern| hides(pattern, path)))
            .cloned()
            .collect();
        let shown = tree
            .parts
            .iter()
            .filter(|(path, _)| (!recipe.isolate || within(path)) && !hidden.contains(path))
            .map(|(path, mesh)| {
                let posed = &geometry[path];
                Shown {
                    path,
                    mesh,
                    points: &posed.positions,
                    normals: posed
                        .normals
                        .clone()
                        .unwrap_or_else(|| vertex_normals(&posed.positions, &mesh.indices)),
                }
            })
            .collect();
        Ok(Self { shown, hidden, shape })
    }

    pub fn far(&self, camera: &Camera) -> f32 {
        let (eye, forward) = (Vec3::from(camera.eye), Vec3::from(camera.forward));
        self.shown
            .iter()
            .flat_map(|part| part.points.iter())
            .map(|&point| (Vec3::from(point) - eye).dot(forward))
            .fold(camera.near, f32::max)
            + camera.near
    }

    /// Per material shown, what `program` leaves unread and the defaults its inputs take.
    pub fn coverage(&self, tree: &PartTree, program: &Program, fallback: [f32; 3]) -> Vec<Coverage> {
        self.shown
            .iter()
            .filter_map(|part| part.mesh.material.as_ref())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .filter_map(|name| Some((name, tree.materials.get(name)?)))
            .map(|(name, material)| bind::coverage(name, material, program, fallback))
            .collect()
    }

    pub fn losses(&self, tree: &PartTree, program: &Program) -> Vec<String> {
        let materials: BTreeMap<_, _> = self
            .shown
            .iter()
            .filter_map(|part| part.mesh.material.as_ref())
            .filter_map(|name| tree.materials.get(name).map(|material| (name, material)))
            .collect();
        let mut losses = BTreeSet::new();
        for (name, material) in materials {
            let mut note = |what: &str| losses.insert(format!("material {name}: {what}"));
            if material.double_sided != Some(true) {
                note("double_sided false is ignored; every face is drawn two-sided");
            }
            for (channel, texture) in material.bindings() {
                if texture.tex_coord.is_some_and(|n| n > 1) {
                    note(&format!("{channel}: only TEXCOORD_0 and TEXCOORD_1 are bound"));
                }
                if !matches!(channel, "base")
                    && !program
                        .reads
                        .inputs
                        .iter()
                        .any(|key| program.manifest.inputs[key].semantic == channel)
                {
                    note(&format!("{channel} texture is not drawn"));
                }
            }
            if let Some(toon) = &material.toon {
                if toon.class.as_deref() == Some("face")
                    && !toon.channels.contains_key("face.threshold")
                    && program.reads.inputs.contains("face_threshold")
                {
                    note("missing face.threshold, using the regional ramp");
                }
                if !program.reads.material.contains("regional_ramp")
                    && toon.ramp.as_ref().is_some_and(|ramp| {
                        ramp.stops.len() > 2 || ramp.interpolation != kata_model::Interpolation::Linear
                    })
                {
                    note("the ramp is drawn linearly between its first and last stops");
                }
                if program.pass("hull").is_none()
                    && toon
                        .outline
                        .as_ref()
                        .is_some_and(|outline| outline.mode != OutlineMode::None)
                {
                    note("the outline is not drawn");
                }
            }
        }
        losses.into_iter().collect()
    }
}

#[must_use]
pub fn hides(pattern: &str, path: &SemanticPath) -> bool {
    matches_name(pattern, path.as_str())
}

pub fn matches_name(pattern: &str, text: &str) -> bool {
    text.match_indices('.')
        .map(|(at, _)| &text[..at])
        .chain([text])
        .any(|prefix| glob(pattern, prefix))
}

fn vertex_normals(points: &[[f32; 3]], faces: &[[u32; 3]]) -> Column<[f32; 3]> {
    let mut sums = vec![Vec3::ZERO; points.len()];
    for face in faces {
        let [a, b, c] = face.map(|corner| Vec3::from(points[corner as usize]));
        let area_normal = (b - a).cross(c - a);
        for corner in face {
            sums[*corner as usize] += area_normal;
        }
    }
    sums.into_iter().map(|sum| sum.normalize_or_zero().to_array()).collect()
}
