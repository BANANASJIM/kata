//! The states, and the views that hold still over all of them.
use std::collections::BTreeSet;

use glam::Vec3;
use kata_kernel::resolve;
use kata_model::{AlphaMode, Column, Mesh, PartTree, SemanticPath};
use kata_view::{Camera, Recipe, Render, SAME, Shape, Target};
use serde_json::{Value, json};

use super::{Bundle, SWEEP};
use crate::review::{sized, views};
use crate::{Args, Error, Overrides, Pose, bundled, input, render_recipe, render_through};

pub struct Stage<'a> {
    pub bundle: Bundle,
    pub tree: &'a PartTree,
    /// Every part, which findings name by index.
    pub paths: Vec<&'a SemanticPath>,
    /// The poses each state combines, one index per axis.
    states: Vec<(Vec<usize>, Pose)>,
    names: Vec<Vec<String>>,
    pub views: Vec<View>,
    pub region: Option<(Vec3, f32)>,
    overrides: Overrides,
}

pub struct View {
    pub name: String,
    pub recipe: Recipe,
    camera: Camera,
}

/// The character in one state.
pub struct Posed {
    pub tree: PartTree,
    /// World positions by the part's index in `paths`.
    pub positions: Vec<Column<[f32; 3]>>,
}

/// A surface on the viewing ray.
#[derive(Clone, Copy)]
pub struct Layer {
    pub part: usize,
    pub face: u32,
    pub back: bool,
    /// The base texture's alpha removes it there.
    pub cut: bool,
    pub depth: f32,
}

impl Layer {
    /// The surface drawn at an offset.
    pub fn drawn(render: &Render, parts: &[usize], at: usize) -> Option<Self> {
        let [part, face] = render.id[at];
        Some(Self {
            part: parts[usize::try_from(part).ok()?],
            face: face.cast_unsigned(),
            back: render.away(at).is_some_and(|away| away > 0.0),
            cut: false,
            depth: render.depth[at],
        })
    }

    pub const fn side(&self) -> &'static str {
        if self.back { "back" } else { "front" }
    }
}

fn combined(axes: &[Vec<Pose>]) -> Vec<(Vec<usize>, Pose)> {
    axes.iter().fold(vec![(Vec::new(), Pose::default())], |states, axis| {
        states
            .iter()
            .flat_map(|(picked, pose)| {
                axis.iter().enumerate().map(move |(at, next)| {
                    let picked = picked.iter().copied().chain([at]).collect();
                    (picked, pose.clone().then(next.clone()))
                })
            })
            .collect()
    })
}

impl<'a> Stage<'a> {
    pub fn new(args: &'a Args<'_>, given: Option<&[Value]>) -> Result<Self, Error> {
        let bundle: Bundle = bundled("bundled sweep", SWEEP)?;
        let tree = args.character("character")?;
        let mapping = args.json_opt("mapping")?;
        let axes: Vec<Vec<Pose>> = args.json("states")?;
        if axes.iter().any(Vec::is_empty) {
            return Err(input("give at least one pose on every axis of states"));
        }
        for axis in &axes {
            let mut known = BTreeSet::new();
            if let Some(pose) = axis.iter().find(|pose| !known.insert(&pose.name)) {
                return Err(input(format!("pose {} appears twice on one axis of states", pose.name)));
            }
        }
        let names = axes
            .iter()
            .map(|axis| axis.iter().map(|pose| pose.name.clone()).collect())
            .collect();
        let axes: Vec<Vec<Pose>> = axes
            .iter()
            .map(|axis| {
                axis.iter()
                    .map(|pose| resolve(pose, Some(mapping.as_ref().unwrap_or(&tree.mapping))))
                    .collect()
            })
            .collect::<Result<_, _>>()
            .map_err(input)?;
        let region = match (args.json_opt::<[f32; 3]>("at")?, args.json_opt::<f32>("radius")?) {
            (None, None) => None,
            (Some(at), Some(radius)) => Some((Vec3::from(at), radius)),
            _ => return Err(input("give at and radius together")),
        };
        let mut stage = Self {
            overrides: Overrides {
                mapping,
                ..sized(args.json_opt("size")?, bundle.size, crate::args::backend(args)?)
            },
            states: combined(&axes),
            names,
            paths: tree.parts.keys().collect(),
            views: Vec::new(),
            region,
            tree,
            bundle,
        };
        let recipes = views(given, &stage.bundle.views)?;
        stage.views = stage.framed(recipes)?;
        Ok(stage)
    }

    /// Each recipe on one target that holds every state, so a pixel means the same in all of them.
    fn framed(&self, mut recipes: Vec<(String, Recipe)>) -> Result<Vec<View>, Error> {
        for (_, recipe) in &mut recipes {
            recipe.shading = Some(self.bundle.shading.clone());
            recipe.outline = None;
            recipe.shadows.resolution = 0;
            if let Some((at, radius)) = self.region {
                recipe.frame(Target::Point {
                    at: at.to_array(),
                    radius,
                });
            }
        }
        let moving = |target: &Target| !matches!(target, Target::Point { .. } | Target::Bounds { .. });
        let mut targets: Vec<(Target, Recipe, Vec<[f32; 3]>)> = Vec::new();
        for (_, recipe) in recipes.iter().filter(|(_, recipe)| moving(&recipe.target)) {
            if targets.iter().all(|(known, ..)| *known != recipe.target) {
                targets.push((recipe.target.clone(), recipe.clone(), Vec::new()));
            }
        }
        let probe = Overrides {
            size: Some([1, 1]),
            ..self.overrides.clone()
        };
        let mut all = Vec::new();
        for state in 0..self.count() {
            let posed = self.posed(state)?;
            for (_, recipe, corners) in &mut targets {
                corners.extend(render_recipe(&posed.tree, recipe.clone(), &probe, None)?.bounds);
            }
            all.extend(kata_model::bounds(
                posed.positions.iter().flat_map(|rows| rows.iter().copied()),
            ));
        }
        let [low, high] = kata_model::bounds(all).map(Vec3::from);
        let size = self.overrides.size.expect("a sweep has a size");
        recipes
            .into_iter()
            .map(|(name, mut recipe)| {
                if let Some((.., corners)) = targets.iter().find(|(target, ..)| *target == recipe.target) {
                    let [min, max] = kata_model::bounds(corners.iter().copied());
                    recipe.target = Target::Bounds { min, max };
                }
                let shape = match recipe.target {
                    Target::Point { at, radius } => Shape::Sphere {
                        center: at.into(),
                        radius,
                    },
                    Target::Bounds { min, max } => Shape::Box([min.into(), max.into()]),
                    _ => unreachable!("every other target was fitted"),
                };
                let mut camera = Camera::fit(&recipe, shape, size, [0, 0, size[0], size[1]])?;
                // A close target must not cut open what stands in front of it.
                let nearest = |axis: usize| {
                    let sides = [low[axis], high[axis]].map(|side| (side - camera.eye[axis]) * camera.forward[axis]);
                    sides[0].min(sides[1])
                };
                camera.back_off((0..3).map(nearest).sum());
                Ok(View { name, recipe, camera })
            })
            .collect()
    }

    pub const fn count(&self) -> usize {
        self.states.len()
    }

    pub fn posed(&self, state: usize) -> Result<Posed, Error> {
        let tree = kata_kernel::pose(self.tree, &self.states[state].1, None).map_err(input)?;
        let positions = crate::evaluate(&tree).into_values().collect();
        Ok(Posed { tree, positions })
    }

    /// The pose names of a state, one per axis.
    pub fn state(&self, state: usize) -> Vec<&str> {
        self.states[state]
            .0
            .iter()
            .zip(&self.names)
            .map(|(&at, axis)| axis[at].as_str())
            .collect()
    }

    /// The pose names that occur in some states, per axis in the order given; an axis they cover is "all".
    pub fn span(&self, states: &BTreeSet<usize>) -> Value {
        let axes = self.names.iter().enumerate().map(|(axis, names)| {
            let used: BTreeSet<_> = states.iter().map(|&state| self.states[state].0[axis]).collect();
            if used.len() == names.len() {
                return json!("all");
            }
            json!(used.into_iter().map(|at| names[at].as_str()).collect::<Vec<_>>())
        });
        json!(axes.collect::<Vec<_>>())
    }

    pub fn knows(&self, name: &str) -> bool {
        self.names.iter().flatten().any(|known| known == name)
    }

    /// Per part, the faces that any pattern names by part path or region; a pattern that names none is an error.
    pub fn select(&self, patterns: &[String]) -> Result<Vec<Vec<bool>>, Error> {
        let faces = |patterns: &[String]| -> Vec<Vec<bool>> {
            let pick = |mesh: &Mesh, path| kata_view::selected_faces(path, &mesh.regions, mesh.indices.len(), patterns);
            self.tree.parts.iter().map(|(path, mesh)| pick(mesh, path)).collect()
        };
        for pattern in patterns {
            if !faces(std::slice::from_ref(pattern)).iter().flatten().any(|on| *on) {
                let known = self
                    .paths
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(input(format!(
                    "{pattern:?} names no part or region with faces; parts: {known}"
                )));
            }
        }
        Ok(faces(patterns))
    }

    /// A posed character from a view; `only` draws the parts with any of these faces alone.
    pub fn draw(&self, posed: &Posed, view: usize, only: Option<&[Vec<bool>]>) -> Result<Render, Error> {
        let view = &self.views[view];
        let include = only.map(|only| {
            self.paths
                .iter()
                .zip(only)
                .filter(|(_, faces)| faces.contains(&true))
                .map(|(path, _)| path.to_string())
                .collect()
        });
        let overrides = Overrides {
            include,
            ..self.overrides.clone()
        };
        render_through(&posed.tree, view.recipe.clone(), &overrides, None, Some(&view.camera))
    }

    /// The index in `paths` of each part a render drew.
    pub fn drawn(&self, render: &Render) -> Vec<usize> {
        let find = |path| {
            self.paths
                .binary_search(&path)
                .expect("a render draws parts of the character")
        };
        render.parts.iter().map(find).collect()
    }

    fn cuts(&self, part: usize) -> bool {
        let material = self.tree.parts[self.paths[part]].material.as_ref();
        material
            .and_then(|name| self.tree.materials.get(name)?.alpha_mode.as_ref())
            .is_some_and(|mode| *mode != AlphaMode::Opaque)
    }

    /// Whether the character's relations let these parts touch.
    pub fn allowed(&self, parts: &BTreeSet<usize>) -> bool {
        let (Some(&a), Some(&b)) = (parts.first(), parts.last()) else {
            return false;
        };
        let (a, b) = (self.paths[a], self.paths[b]);
        self.tree.relations.allowed_contacts.iter().any(|contact| {
            (a.is_within(&contact.a) && b.is_within(&contact.b)) || (a.is_within(&contact.b) && b.is_within(&contact.a))
        })
    }

    pub fn double_sided(&self, part: usize) -> bool {
        let material = self.tree.parts[self.paths[part]].material.as_ref();
        material.and_then(|name| self.tree.materials.get(name)?.double_sided) == Some(true)
    }

    /// The surfaces under each offset: what the texture cuts away in front, what is drawn, and what lies behind.
    pub fn layers(&self, render: &Render, offsets: &[usize], limit: usize, mut visit: impl FnMut(usize, &[Layer])) {
        let drawn = self.drawn(render);
        let mut stack = Vec::new();
        render.layers(offsets, |at, crossings| {
            stack.clear();
            let depth = render.depth[at];
            let layer = |hit: &kata_view::Crossing, cut| Layer {
                part: drawn[hit.part],
                face: hit.anchor.face,
                back: !hit.front,
                cut,
                depth: hit.depth,
            };
            // A solid surface in front of the drawn one was missed at its edge by less than a pixel.
            let cut = |hit: &&kata_view::Crossing| hit.depth < depth - SAME && self.cuts(drawn[hit.part]);
            stack.extend(crossings.iter().filter(cut).map(|hit| layer(hit, true)));
            if let Some(top) = Layer::drawn(render, &drawn, at) {
                stack.push(top);
                let behind = |hit: &&kata_view::Crossing| {
                    hit.depth > depth + SAME && (drawn[hit.part], hit.anchor.face) != (top.part, top.face)
                };
                stack.extend(crossings.iter().filter(behind).map(|hit| layer(hit, false)));
            }
            visit(at, &stack[..stack.len().min(limit)]);
        });
    }

    /// Whether the exact ray through each background pixel meets a solid surface, so the gap is the rasterizer's.
    pub fn solid(&self, render: &Render, offsets: &[usize]) -> Vec<bool> {
        let drawn = self.drawn(render);
        let mut solid = Vec::with_capacity(offsets.len());
        render.layers(offsets, |_, hits| {
            solid.push(hits.iter().any(|hit| !self.cuts(drawn[hit.part])));
        });
        solid
    }
}
