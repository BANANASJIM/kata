//! Garments: panels sewn and draped by a GPU cloth solver, and fitted shells with contact against frozen surfaces.
pub mod blend;
pub mod drape;
pub mod fit;

use blend::{Blend, Sample};
use kata_kernel::surface::{attachments, offset};
use kata_kernel::weights::{self, interpolate};
use kata_lib::panels::{Boundary, Layout, Panel, sheets};
use kata_lib::project::Projector;
use kata_model::{Mesh, SemanticPath};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pattern {
    pub panels: BTreeMap<SemanticPath, Panel>,
    #[serde(default)]
    pub seams: Vec<[Boundary; 2]>,
    #[serde(default)]
    pub thickness: f32,
    #[serde(default)]
    pub flow_attribute: Option<String>,
    pub body: Option<SemanticPath>,
    pub region: Option<String>,
    pub layer: Option<i32>,
    pub blend: Option<Blend>,
    pub material: Option<String>,
}

pub fn panels(body: Option<&Mesh>, names: &[String], pattern: &Pattern) -> Result<(Mesh, Layout), String> {
    if body.is_none() && pattern.region.is_some() {
        return Err("a region needs a body".into());
    }
    let surface = body.map(|m| Projector::new(m, pattern.region.as_deref())).transpose()?;
    let (mut mesh, layout) = sheets(
        &pattern.panels,
        &pattern.seams,
        surface.as_ref(),
        pattern.thickness,
        pattern.flow_attribute.as_deref(),
    )?;
    mesh.layer = pattern.layer;
    mesh.material.clone_from(&pattern.material);
    let twin = kata_lib::mesh::position_remap(&mesh.positions);
    let count = twin.len() / if pattern.thickness > 0.0 { 2 } else { 1 };
    bind(
        &mut mesh,
        body.zip(surface.as_ref()),
        names,
        pattern.blend.as_ref(),
        count,
        |i| twin[i % count] as usize,
    )?;
    Ok((mesh, layout))
}

fn bind(
    mesh: &mut Mesh,
    target: Option<(&Mesh, &Projector)>,
    names: &[String],
    blend: Option<&Blend>,
    count: usize,
    index: impl Fn(usize) -> usize,
) -> Result<(), String> {
    let mut anchors = Vec::new();
    if let Some((body, surface)) = target {
        anchors = mesh.positions.iter().map(|&p| surface.closest(p).anchor).collect();
        let offsets: Vec<_> = anchors
            .iter()
            .zip(mesh.positions.iter())
            .map(|(&anchor, &p)| offset(body, anchor, p.into()))
            .collect::<Result<_, _>>()?;
        mesh.attributes.extend(attachments(&anchors, &offsets));
    }
    if target.is_some_and(|(b, _)| b.weights.is_some()) || blend.is_some() {
        let mut skin = Vec::with_capacity(mesh.positions.len());
        for (i, &point) in mesh.positions.iter().enumerate() {
            let mut influences = if let Some((body, _)) = target
                && body.weights.is_some()
            {
                interpolate(body, anchors[i]).map_err(|e| format!("vertex {i}: {e}"))?
            } else {
                Vec::new()
            };
            if let Some(blend) = blend {
                let sample = Sample {
                    names,
                    position: point,
                    index: index(i),
                    count,
                };
                blend
                    .apply(&sample, &mut influences)
                    .map_err(|e| format!("vertex {i}: {e}"))?;
            }
            skin.push(weights::normalized(influences.into_iter()));
        }
        weights::bind(mesh, skin);
    }
    Ok(())
}
