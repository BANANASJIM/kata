use std::collections::{BTreeMap, BTreeSet};

use kata_model::{Column, Level, Mesh, glob};

use crate::Error;
use crate::material::{self, Coverage, Interpolation, OutlineMode, StructuredMaterial};
use crate::program::Program;
use crate::recipe::Recipe;

#[derive(Clone, Debug)]
pub struct PartInput<'a> {
    pub slots: &'a [String],
    pub assignments: &'a [usize],
    pub name: &'a str,
    pub mesh: &'a Mesh,
    pub positions: &'a Column<[f32; 3]>,
    pub normals: Option<Column<[f32; 3]>>,
    pub edges: &'a [[u32; 2]],
    pub triangle_colors: &'a [[f32; 4]],
    pub edge_colors: &'a [[f32; 4]],
}

pub struct Scene<'a> {
    pub shown: Vec<Shown<'a>>,
    pub hidden: Vec<String>,
}

#[derive(Clone, Copy)]
pub struct Checker<'a> {
    uv: Option<&'a [[f32; 2]]>,
}

impl<'a> Checker<'a> {
    pub fn new(mesh: &'a Mesh, set: &str) -> Result<Self, Error> {
        let uv = if set == "uv" {
            mesh.uvs.as_deref()
        } else if let Some(column) = mesh.column(Level::Corner, set) {
            let Some(values) = column.as_floats().filter(|_| column.width == 2) else {
                return Err(Error::Geometry(format!("uv_set {set:?} needs two floats per corner")));
            };
            Some(values.as_chunks::<2>().0)
        } else {
            None
        };
        Ok(Self { uv })
    }

    // Carry the coordinates separately from the two UV sets used for material opacity.
    pub fn color(self, index: usize, alpha: f32) -> [f32; 4] {
        self.uv
            .map_or([0., 0., 0., alpha], |uv| [uv[index][0], uv[index][1], 1., alpha])
    }
}

#[derive(Clone)]
pub struct Shown<'a> {
    pub material: Option<&'a str>,
    pub triangles: Vec<usize>,
    pub original: usize,
    pub checker: Option<Checker<'a>>,
    slots: &'a [String],
    assignments: &'a [usize],
    pub name: &'a str,
    pub mesh: &'a Mesh,
    pub points: &'a Column<[f32; 3]>,
    pub normals: Column<[f32; 3]>,
    pub edges: &'a [[u32; 2]],
    pub triangle_colors: &'a [[f32; 4]],
    pub edge_colors: &'a [[f32; 4]],
}

impl Shown<'_> {
    #[must_use]
    pub fn is_curves(&self) -> bool {
        !self.edges.is_empty() && self.mesh.indices.is_empty()
    }
}

impl<'a> Scene<'a> {
    pub fn from_parts(parts: &[PartInput<'a>], recipe: &Recipe) -> Result<Self, Error> {
        for part in parts {
            let vertices = part.positions.len();
            if let Some(&bad) = part.edges.iter().flatten().find(|&&index| index as usize >= vertices) {
                return Err(Error::Geometry(format!(
                    "{}: edge references vertex {bad}; valid vertices are 0..{vertices}",
                    part.name
                )));
            }
            if !part.triangle_colors.is_empty() && part.triangle_colors.len() != part.mesh.indices.len() {
                return Err(Error::Geometry(format!(
                    "{}: triangle_colors has {} rows; mesh has {} triangles",
                    part.name,
                    part.triangle_colors.len(),
                    part.mesh.indices.len()
                )));
            }
            if !part.edge_colors.is_empty() && part.edge_colors.len() != part.edges.len() {
                return Err(Error::Geometry(format!(
                    "{}: edge_colors has {} rows; part has {} edges",
                    part.name,
                    part.edge_colors.len(),
                    part.edges.len()
                )));
            }
            if !part.edges.is_empty()
                && part.mesh.indices.is_empty()
                && let Some(widths) = part.mesh.column(Level::Point, "curve_width")
            {
                if widths.width != 1 {
                    return Err(Error::Geometry(format!(
                        "{}: curve_width must be scalar (width 1), got width {}",
                        part.name, widths.width
                    )));
                }
                let Some(values) = widths.as_floats() else {
                    return Err(Error::Geometry(format!(
                        "{}: curve_width must hold finite non-negative floats",
                        part.name
                    )));
                };
                if let Some(&bad) = values.iter().find(|&&w| !w.is_finite() || w < 0.0) {
                    return Err(Error::Geometry(format!(
                        "{}: curve_width must be finite and >= 0.0, got {bad}",
                        part.name
                    )));
                }
            }
        }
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
            .enumerate()
            .map(|(original, part)| Shown {
                slots: part.slots,
                assignments: part.assignments,
                original,
                checker: None,
                triangles: vec![],
                material: None,
                name: part.name,
                mesh: part.mesh,
                points: part.positions,
                normals: part
                    .normals
                    .clone()
                    .unwrap_or_else(|| kata_model::area_normals(part.positions, &part.mesh.indices)),
                edges: part.edges,
                triangle_colors: part.triangle_colors,
                edge_colors: part.edge_colors,
            })
            .collect();
        Ok(Self { shown, hidden })
    }

    /// Per part shown, its normals by `kata_model::shape_normals`.
    pub fn shape_normals(&self, hard_edge_deg: f32) -> Vec<kata_model::ShapeNormals> {
        let meshes: Vec<kata_model::Shaded> = self
            .shown
            .iter()
            .map(|part| (&part.points[..], part.mesh, &part.normals[..]))
            .collect();
        kata_model::shape_normals(&meshes, hard_edge_deg)
    }

    pub fn batches(&self) -> Result<Self, Error> {
        let mut shown = vec![];
        for part in &self.shown {
            let mut groups = BTreeMap::<_, Vec<_>>::new();
            if part.is_curves() {
                let material = part.slots.first().filter(|slot| !slot.is_empty()).map(String::as_str);
                groups.insert(material, vec![]);
            } else if part.assignments.is_empty() {
                groups.insert(None, vec![]);
            } else {
                if part.assignments.len() != part.mesh.indices.len() {
                    return Err(Error::Material(format!(
                        "{} needs one assignment per triangle",
                        part.name
                    )));
                }
                for (triangle, &index) in part.assignments.iter().enumerate() {
                    let slot = part
                        .slots
                        .get(index)
                        .ok_or_else(|| Error::Material(format!("{} has no material index {index}", part.name)))?;
                    groups
                        .entry((!slot.is_empty()).then_some(slot.as_str()))
                        .or_default()
                        .push(triangle);
                }
            }
            for (material, triangles) in groups {
                shown.push(Shown {
                    material,
                    triangles,
                    ..part.clone()
                });
            }
        }
        Ok(Self { shown, hidden: vec![] })
    }

    pub fn remap(&self, ids: &mut [[u32; 2]]) {
        for [part, triangle] in ids {
            if *part == u32::MAX {
                continue;
            }
            let batch = &self.shown[*part as usize];
            *part = u32::try_from(batch.original).expect("parts fit");
            if batch.is_curves() {
                *triangle /= 2;
            } else if !batch.triangles.is_empty() {
                *triangle = u32::try_from(batch.triangles[*triangle as usize]).expect("triangles fit");
            }
        }
    }

    /// Per material shown, what `program` leaves unread and the defaults its inputs take.
    pub fn coverage(&self, materials: &BTreeMap<String, StructuredMaterial>, program: &Program) -> Vec<Coverage> {
        self.shown
            .iter()
            .filter_map(|part| part.material)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .filter_map(|name| Some((name, materials.get(name)?)))
            .map(|(name, material)| material::coverage(name, material, program))
            .collect()
    }

    pub fn losses(&self, materials: &BTreeMap<String, StructuredMaterial>, program: &Program) -> Vec<String> {
        let materials: BTreeMap<_, _> = self
            .shown
            .iter()
            .filter_map(|part| part.material)
            .filter_map(|name| materials.get(name).map(|material| (name, material)))
            .collect();
        let mut losses = BTreeSet::new();
        for (name, material) in materials {
            let mut note = |what: &str| losses.insert(format!("material {name}: {what}"));
            for (path, texture) in &material.textures {
                if texture.tex_coord > 1 {
                    note(&format!("{path}: only TEXCOORD_0 and TEXCOORD_1 are bound"));
                }
                if path != "open_pbr.base_color"
                    && !program
                        .reads
                        .inputs
                        .iter()
                        .any(|key| program.manifest.inputs[key].path == *path)
                {
                    note(&format!("{path} texture is not drawn"));
                }
            }
            if !program.reads.material.contains("regional_ramp")
                && material.ramp.explicit
                && (material.ramp.stops.len() > 2 || material.ramp.interpolation != Interpolation::Linear)
            {
                note("the ramp is drawn linearly between its first and last stops");
            }
            if !program.has_extrude_pass()
                && material
                    .outline
                    .as_ref()
                    .is_some_and(|outline| outline.mode != OutlineMode::None)
            {
                note("the outline is not drawn");
            }
        }
        losses.into_iter().collect()
    }
}

pub fn matches_name(pattern: &str, text: &str) -> bool {
    text.match_indices(['.', '/'])
        .map(|(at, _)| &text[..at])
        .chain([text])
        .any(|prefix| glob(pattern, prefix))
}
