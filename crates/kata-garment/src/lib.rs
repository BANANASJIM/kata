//! Garments: panels sewn and draped by Stark, and fitted shells with contact against frozen surfaces.
pub mod blend;
pub mod drape;
pub mod fit;

use blend::{Blend, Sample};
use kata_kernel::surface::{attachments, offset};
use kata_kernel::weights::{self, interpolate};
use kata_lib::panels::{Boundary, Layout, Panel, sheets, station};
use kata_lib::project::Projector;
use kata_model::{Attribute, Carry, Level, Mesh, SemanticPath, Values};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PanelSpec {
    pub panels: BTreeMap<SemanticPath, Panel>,
    #[serde(default)]
    pub seams: Vec<[Boundary; 2]>,
    #[serde(default)]
    pub thickness: f32,
    #[serde(default)]
    pub flow_attribute: Option<String>,
    pub region: Option<String>,
    pub blend: Option<Blend>,
}

pub fn build_panels(body: Option<&Mesh>, names: &[String], spec: &PanelSpec) -> Result<(Mesh, Layout), String> {
    if body.is_none() && spec.region.is_some() {
        return Err("a region needs a body".into());
    }
    let surface = body.map(|m| Projector::new(m, spec.region.as_deref())).transpose()?;
    let (mut mesh, layout) = sheets(
        &spec.panels,
        &spec.seams,
        surface.as_ref(),
        spec.thickness,
        spec.flow_attribute.as_deref(),
    )?;
    let mut point_ids = Vec::with_capacity(mesh.positions.len());
    for (name, chart) in &layout {
        let grid = chart.grid(name.clone())?;
        point_ids.extend(grid.samples().map(|s| s.id()));
    }
    if spec.thickness > 0.0 {
        for (name, chart) in &layout {
            let mut grid = chart.grid(name.clone())?;
            grid.wall = station::Wall::Inner;
            point_ids.extend(grid.samples().map(|s| s.id()));
        }
    }
    station::identify(&mut mesh, point_ids);
    let face_count = mesh.polygon_count();
    for (name, faces) in &mesh.regions {
        let mut mask = vec![0_i32; face_count];
        for &face in faces.iter() {
            mask[face as usize] = 1;
        }
        mesh.attributes.insert(
            format!("region/{name}"),
            Attribute {
                level: Level::Face,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(mask.into()),
                edges: None,
            },
        );
    }
    let twin = kata_lib::mesh::position_remap(&mesh.positions);
    let count = twin.len() / if spec.thickness > 0.0 { 2 } else { 1 };
    bind_skin(
        Binding::Skin,
        &mut mesh,
        body.zip(surface.as_ref()),
        names,
        spec.blend.as_ref(),
        count,
        |i| twin[i % count] as usize,
    )?;
    Ok((mesh, layout))
}

#[derive(Clone, Copy)]
enum Binding {
    Skin,
    Attached,
}

fn bind_skin(
    binding: Binding,
    mesh: &mut Mesh,
    target: Option<(&Mesh, &Projector)>,
    names: &[String],
    blend: Option<&Blend>,
    count: usize,
    index: impl Fn(usize) -> usize,
) -> Result<(), String> {
    let mut anchors = Vec::new();
    if matches!(binding, Binding::Attached)
        && let Some((body, surface)) = target
    {
        anchors = mesh.positions.iter().map(|&p| surface.closest(p).anchor).collect();
        let offsets = anchors
            .iter()
            .zip(mesh.positions.iter())
            .map(|(&a, &p)| offset(body, a, p.into()))
            .collect::<Result<Vec<_>, _>>()?;
        mesh.attributes.extend(attachments(&anchors, &offsets));
    }
    if target.is_none_or(|(b, _)| b.weights.is_none()) && blend.is_none() {
        return Ok(());
    }
    let mut skin = Vec::with_capacity(mesh.positions.len());
    for (i, &point) in mesh.positions.iter().enumerate() {
        let mut influences = if let Some((body, surface)) = target
            && body.weights.is_some()
        {
            let anchor = match binding {
                Binding::Skin => surface.closest(point).anchor,
                Binding::Attached => anchors[i],
            };
            interpolate(body, anchor).map_err(|e| format!("vertex {i}: {e}"))?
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
    match binding {
        Binding::Attached => weights::bind(mesh, skin),
        Binding::Skin => {
            let (joints, weights) = kata_model::skin_columns(skin, weights::INFLUENCES);
            mesh.joints = Some(joints);
            mesh.weights = Some(weights);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Binding, Mesh, Projector, bind_skin};
    use kata_model::{ANCHOR, DROPPED_WEIGHT, OFFSET, skin_columns};

    #[test]
    fn panels_and_drapes_share_skin_but_only_drapes_store_attachments() {
        let (joints, weights) = skin_columns(vec![vec![(0, 1.)]; 3], 1);
        let body = Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].into(),
            indices: vec![[0, 1, 2]].into(),
            joints: Some(joints),
            weights: Some(weights),
            ..Mesh::default()
        };
        let surface = Projector::new(&body, None).expect("surface");
        let [panel, drape] = [Binding::Skin, Binding::Attached].map(|binding| {
            let mut mesh = Mesh {
                positions: vec![[0.25, 0.25, 0.1]].into(),
                ..Mesh::default()
            };
            bind_skin(binding, &mut mesh, Some((&body, &surface)), &[], None, 1, |i| i).expect("bind");
            mesh
        });
        assert!(panel.weights.is_some());
        assert_eq!(panel.weights, drape.weights);
        assert_eq!(panel.joints, drape.joints);
        for key in [ANCHOR, OFFSET, DROPPED_WEIGHT] {
            assert!(!panel.attributes.contains_key(key));
            assert!(drape.attributes.contains_key(key));
        }
    }
}
