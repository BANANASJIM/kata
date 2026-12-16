//! Rendering a character from a recipe, shared by every op that draws.
use std::collections::BTreeMap;

use kata_kernel::Pose;
use kata_model::{Column, HAIR_HIGHLIGHT, Mapping, OUTLINE_NORMAL, PartTree, SHADING_NORMAL, SemanticPath};
use kata_view::{Backend, Recipe, Render};
use serde::{Deserialize, Serialize};

use crate::{Error, RECIPES, bundled};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Registration {
    pub scale: f32,
    pub offset: [f32; 3],
}

impl Default for Registration {
    fn default() -> Self {
        Self {
            scale: 1.,
            offset: [0.; 3],
        }
    }
}

impl Registration {
    pub fn positions(self, tree: &PartTree) -> BTreeMap<SemanticPath, Column<[f32; 3]>> {
        let mut positions = kata_kernel::evaluate(tree);
        if self != Self::default() {
            for rows in positions.values_mut() {
                for p in std::sync::Arc::make_mut(rows) {
                    *p = (glam::Vec3::from(*p) * self.scale + glam::Vec3::from(self.offset)).to_array();
                }
            }
        }
        positions
    }
}

#[derive(Clone, Debug, Default)]
pub struct Overrides {
    pub registration: Registration,
    pub review_regions: BTreeMap<String, crate::review::Region>,
    pub include: Option<Vec<String>>,
    pub isolate: Option<bool>,
    pub size: Option<[u32; 2]>,
    pub crop: Option<[u32; 4]>,
    pub backend: Option<Backend>,
    pub mapping: Option<Mapping>,
    pub lighting: Option<kata_view::LightingChoice>,
    pub shading: Option<kata_view::ShadingChoice>,
}

impl Overrides {
    fn selection(&self, tree: &PartTree) -> Option<PartTree> {
        let include = self.include.as_ref()?;
        let mut selected = tree.clone();
        selected
            .parts
            .retain(|path, _| include.iter().any(|pattern| kata_view::selects(pattern, path)));
        Some(selected)
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bundle {
    pub options: kata_view::Options,
    pub default: Recipe,
    pub recipes: BTreeMap<String, Recipe>,
}

pub fn render_recipe(
    tree: &PartTree,
    recipe: Recipe,
    overrides: &Overrides,
    pose: Option<&Pose>,
) -> Result<Render, Error> {
    render_through(tree, recipe, overrides, pose, None)
}

/// [`render_recipe`] from the camera of another render, so the two compare pixel for pixel; a bone target is not resolved then.
pub fn render_through(
    tree: &PartTree,
    mut recipe: Recipe,
    overrides: &Overrides,
    pose: Option<&Pose>,
    camera: Option<&kata_view::Camera>,
) -> Result<Render, Error> {
    let status = crate::recipe::pending::status(tree);
    let mut options = bundled::<Bundle>("bundled recipes", RECIPES)?.options;
    let mut defaults = vec!["shading: the bundled base and background".to_owned()];
    if recipe.lighting.is_none() && overrides.lighting.is_none() {
        defaults.push(format!("lighting: {} (bundled)", options.shading.lighting));
    }
    if overrides.size.is_none() {
        defaults.push(format!("size: {:?} (bundled)", options.size));
    }
    if overrides.backend.is_none() {
        defaults.push(format!("backend: {:?} (bundled)", options.backend));
    }
    options.size = overrides.size.unwrap_or(options.size);
    options.crop = overrides.crop.or(options.crop);
    options.backend = overrides.backend.unwrap_or(options.backend);
    recipe.isolate = overrides.isolate.unwrap_or(recipe.isolate);
    recipe.lighting = overrides.lighting.clone().or(recipe.lighting);
    let program = match &overrides.shading {
        Some(kata_view::ShadingChoice::Named(name)) => {
            recipe.shading = Some(name.clone());
            None
        }
        Some(kata_view::ShadingChoice::Given(value)) => Some(kata_view::Program::load(&value.manifest, &value.source)?),
        None => None,
    };
    if recipe.shading.is_none() && program.is_none() {
        defaults.push(format!("shading: {} (bundled)", options.shading.program));
    }
    let posed = pose
        .map(|pose| crate::pose(tree, pose, overrides.mapping.as_ref()))
        .transpose()?;
    let tree = posed.as_ref().unwrap_or(tree);
    let selected = overrides.selection(tree);
    let tree = selected.as_ref().unwrap_or(tree);
    let positions = overrides.registration.positions(tree);
    if camera.is_some()
        && matches!(
            recipe.target,
            kata_view::Target::Bone(_) | kata_view::Target::BoneSphere(_)
        )
    {
        recipe.target = kata_view::Target::Whole;
    }
    if let kata_view::Target::Bone(bone) | kata_view::Target::BoneSphere(bone) = &recipe.target {
        let [min, max] = bone_bounds(
            tree,
            &positions,
            bone,
            Some(overrides.mapping.as_ref().unwrap_or(&tree.mapping)),
        )?;
        recipe.target = if matches!(recipe.target, kata_view::Target::BoneSphere(_)) {
            let (low, high) = (glam::Vec3::from(min), glam::Vec3::from(max));
            kata_view::Target::Point {
                at: ((low + high) * 0.5).to_array(),
                radius: (high - low).length() * 0.5,
            }
        } else {
            kata_view::Target::Bounds { min, max }
        };
    }
    let mut normals = kata_kernel::evaluate_normals(tree);
    let shaded = shade_directions(tree);
    let tree = shaded.as_ref().unwrap_or(tree);
    let geometry = positions
        .into_iter()
        .map(|(path, positions)| {
            let normals = normals.remove(&path);
            (path, kata_view::Geometry { positions, normals })
        })
        .collect();
    let mapping = overrides.mapping.as_ref().unwrap_or(&tree.mapping);
    let setup = kata_view::Setup {
        camera,
        frames: frames(tree, &options.frames, mapping),
        program: program.as_ref(),
    };
    let mut render = kata_view::render_through(tree, &geometry, &recipe, &options, &setup)?;
    defaults.append(&mut render.defaults);
    render.defaults = defaults;
    (render.pending, render.warnings) = status;
    Ok(render)
}

fn shade_directions(tree: &PartTree) -> Option<PartTree> {
    let custom = tree.parts.values().any(|m| {
        [HAIR_HIGHLIGHT, OUTLINE_NORMAL, SHADING_NORMAL]
            .iter()
            .any(|n| m.attributes.contains_key(*n))
    });
    custom.then(|| {
        let mut shaded = tree.clone();
        kata_kernel::skin_directions(&mut shaded, &[OUTLINE_NORMAL, SHADING_NORMAL], &[HAIR_HIGHLIGHT]);
        shaded
    })
}

/// The posed world axes of each frame's joint: its rest model axes carried by the joint's skinning.
fn frames(tree: &PartTree, joints: &BTreeMap<kata_view::Frame, String>, mapping: &Mapping) -> kata_view::Frames {
    let Some(skeleton) = &tree.skeleton else {
        return kata_view::Frames::new();
    };
    let worlds = kata_kernel::world_matrices(skeleton);
    joints
        .iter()
        .filter_map(|(frame, bone)| {
            let joint = mapping.bones.get(bone).map_or(bone.as_str(), String::as_str);
            let index = skeleton.names.iter().position(|name| name == joint)?;
            let skinning = kata_kernel::matrix(&worlds[index]) * kata_kernel::matrix(&skeleton.inverse_binds[index]);
            let axis = |axis: glam::Vec3| skinning.transform_vector3(axis).normalize().to_array();
            Some((*frame, [axis(glam::Vec3::X), axis(glam::Vec3::Y), axis(glam::Vec3::Z)]))
        })
        .collect()
}

fn bone_bounds(
    tree: &PartTree,
    positions: &BTreeMap<SemanticPath, Column<[f32; 3]>>,
    bone: &str,
    mapping: Option<&Mapping>,
) -> Result<[[f32; 3]; 2], Error> {
    let skeleton = tree
        .skeleton
        .as_ref()
        .ok_or_else(|| Error::Input(format!("target bone {bone} needs a skeleton")))?;
    let joint = mapping
        .and_then(|mapping| mapping.bones.get(bone))
        .map_or(bone, String::as_str);
    let root = skeleton
        .names
        .iter()
        .position(|name| name.as_str() == joint)
        .ok_or_else(|| {
            Error::Input(format!(
                "no joint {joint} for bone {bone}; give a mapping that names it, or use a joint: {}",
                skeleton.names.join(", ")
            ))
        })?;
    let points = tree.parts.iter().flat_map(|(path, mesh)| {
        let skin = mesh
            .joints
            .iter()
            .zip(mesh.weights.iter())
            .flat_map(|(joints, weights)| joints.iter().zip(weights.iter()));
        skin.zip(positions[path].iter())
            .filter_map(move |((joints, weights), point)| {
                let weight: f32 = joints
                    .iter()
                    .zip(weights)
                    .filter(|&(&joint, _)| usize::from(joint) == root)
                    .map(|(_, weight)| weight)
                    .sum();
                (weight > 0.5).then_some(*point)
            })
    });
    let points: Vec<[f32; 3]> = points.collect();
    if points.is_empty() {
        return Err(Error::Input(format!("no vertex is mainly skinned to {joint}")));
    }
    Ok(kata_model::bounds(points))
}
