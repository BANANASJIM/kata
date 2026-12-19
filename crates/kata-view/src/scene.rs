use std::collections::{BTreeMap, BTreeSet};

use kata_model::{Column, Material, Mesh, OutlineMode, SemanticPath, glob};

use crate::Error;
use crate::bind::{self, Coverage};
use crate::program::Program;
use crate::recipe::Recipe;

#[derive(Clone, Debug)]
pub struct PartInput<'a> {
    pub name: &'a str,
    pub mesh: &'a Mesh,
    pub positions: &'a Column<[f32; 3]>,
    pub normals: Option<Column<[f32; 3]>>,
}

pub struct Scene<'a> {
    pub shown: Vec<Shown<'a>>,
    pub hidden: Vec<String>,
}

pub struct Shown<'a> {
    pub name: &'a str,
    pub mesh: &'a Mesh,
    pub points: &'a Column<[f32; 3]>,
    pub normals: Column<[f32; 3]>,
}

impl<'a> Scene<'a> {
    pub fn from_parts(parts: &[PartInput<'a>], recipe: &Recipe) -> Result<Self, Error> {
        let mut named = recipe.hide.iter().chain(recipe.only.iter().flatten());
        if let Some(pattern) = named.find(|pattern| !parts.iter().any(|part| matches_name(pattern, part.name))) {
            let known: Vec<_> = parts.iter().map(|part| part.name).collect();
            return Err(Error::Pattern {
                pattern: pattern.clone(),
                known: known.join(", "),
            });
        }
        let any = |patterns: &[String], name| patterns.iter().any(|pattern| matches_name(pattern, name));
        let visible = |name| !any(&recipe.hide, name) && recipe.only.as_ref().is_none_or(|only| any(only, name));
        let hidden = parts
            .iter()
            .filter(|part| !visible(part.name))
            .map(|part| part.name.to_owned())
            .collect();
        let shown = parts
            .iter()
            .filter(|part| visible(part.name))
            .map(|part| Shown {
                name: part.name,
                mesh: part.mesh,
                points: part.positions,
                normals: part
                    .normals
                    .clone()
                    .unwrap_or_else(|| kata_model::area_normals(part.positions, &part.mesh.indices)),
            })
            .collect();
        Ok(Self { shown, hidden })
    }

    /// Per material shown, what `program` leaves unread and the defaults its inputs take.
    pub fn coverage(
        &self,
        materials: &BTreeMap<String, Material>,
        program: &Program,
        fallback: [f32; 3],
    ) -> Vec<Coverage> {
        self.shown
            .iter()
            .filter_map(|part| part.mesh.material.as_ref())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .filter_map(|name| Some((name, materials.get(name)?)))
            .map(|(name, material)| bind::coverage(name, material, program, fallback))
            .collect()
    }

    pub fn losses(&self, materials: &BTreeMap<String, Material>, program: &Program) -> Vec<String> {
        let materials: BTreeMap<_, _> = self
            .shown
            .iter()
            .filter_map(|part| part.mesh.material.as_ref())
            .filter_map(|name| materials.get(name).map(|material| (name, material)))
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
    text.match_indices(['.', '/'])
        .map(|(at, _)| &text[..at])
        .chain([text])
        .any(|prefix| glob(pattern, prefix))
}
