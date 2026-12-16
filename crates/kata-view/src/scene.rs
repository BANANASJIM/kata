use std::collections::{BTreeMap, BTreeSet};

use kata_model::{Column, Mesh, OutlineMode, PartTree, SemanticPath, glob};

use crate::bind::{self, Coverage};
use crate::program::Program;
use crate::recipe::Recipe;
use crate::{Error, Geometry};

pub struct Scene<'a> {
    pub shown: Vec<Shown<'a>>,
    pub hidden: Vec<SemanticPath>,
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
        let mut named = recipe.hide.iter().chain(recipe.only.iter().flatten());
        if let Some(pattern) = named.find(|pattern| !tree.parts.keys().any(|path| selects(pattern, path))) {
            let known: Vec<_> = tree.parts.keys().map(SemanticPath::as_str).collect();
            return Err(Error::Pattern {
                pattern: pattern.clone(),
                known: known.join(", "),
            });
        }
        let any = |patterns: &[String], path| patterns.iter().any(|pattern| selects(pattern, path));
        let visible = |path| !any(&recipe.hide, path) && recipe.only.as_ref().is_none_or(|only| any(only, path));
        let hidden: Vec<SemanticPath> = tree.parts.keys().filter(|path| !visible(path)).cloned().collect();
        let shown = tree
            .parts
            .iter()
            .filter(|(path, _)| visible(path))
            .map(|(path, mesh)| {
                let posed = &geometry[path];
                Shown {
                    path,
                    mesh,
                    points: &posed.positions,
                    normals: posed
                        .normals
                        .clone()
                        .unwrap_or_else(|| kata_model::area_normals(&posed.positions, &mesh.indices)),
                }
            })
            .collect();
        Ok(Self { shown, hidden })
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
pub fn selects(pattern: &str, path: &SemanticPath) -> bool {
    matches_name(pattern, path.as_str())
}

pub fn matches_name(pattern: &str, text: &str) -> bool {
    text.match_indices('.')
        .map(|(at, _)| &text[..at])
        .chain([text])
        .any(|prefix| glob(pattern, prefix))
}
