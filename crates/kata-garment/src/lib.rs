//! Garments: panel construction and cloth preparation, and fitted shells with contact against frozen surfaces.
pub mod blend;
pub mod drape;
pub mod fit;

use blend::{Blend, Sample};
use kata_kernel::weights::{self, interpolate};
use kata_lib::panels::{Boundary, Layout, Panel, sheets, station};
use kata_lib::project::Projector;
use kata_model::{Attribute, Carry, Level, Mesh, SemanticPath, Values, insert_column};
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
    pub quads: bool,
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
    if spec.quads && spec.thickness != 0.0 {
        return Err("give quad panels thickness with surface_shell after subdivision".into());
    }
    let (mut mesh, layout, sewn) = sheets(
        &spec.panels,
        &spec.seams,
        surface.as_ref(),
        spec.thickness,
        spec.flow_attribute.as_deref(),
        spec.quads,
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
    if spec.quads {
        let cells: usize = layout.values().map(|c| (c.rows - 1) * (c.columns - 1)).sum();
        if mesh.indices.len() != cells * 2 {
            return Err("quad panels need two nondegenerate triangles in every cell".into());
        }
        // Fan both strip triangles from the same end of their shared diagonal.
        for cell in std::sync::Arc::make_mut(&mut mesh.indices).as_chunks_mut::<2>().0 {
            cell[0].rotate_right(1);
        }
        mesh.polygon_sizes = Some(vec![4; cells].into());
        for (i, leader) in sewn.into_iter().enumerate() {
            point_ids[i] = point_ids[leader];
        }
    }
    station::identify(&mut mesh, point_ids);
    region_columns(&mut mesh);
    let twin = kata_lib::mesh::position_remap(&mesh.positions);
    let count = twin.len() / if spec.thickness > 0.0 { 2 } else { 1 };
    bind_skin(
        &mut mesh,
        body.zip(surface.as_ref()),
        names,
        spec.blend.as_ref(),
        count,
        |i| twin[i % count] as usize,
    )?;
    Ok((mesh, layout))
}

/// Convert triangle selections to canonical polygon masks.
pub fn region_columns(mesh: &mut Mesh) {
    let face_count = mesh.polygon_count();
    let polygons = mesh.triangle_polygons();
    for (name, faces) in &mesh.regions {
        let mut mask = vec![0_i32; face_count];
        for &face in faces.iter() {
            mask[polygons[face as usize] as usize] = 1;
        }
        insert_column(
            &mut mesh.attributes,
            &format!("region/{name}"),
            Attribute {
                level: Level::Face,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(mask.into()),
                edges: None,
            },
        );
    }
}

fn bind_skin(
    mesh: &mut Mesh,
    target: Option<(&Mesh, &Projector)>,
    names: &[String],
    blend: Option<&Blend>,
    count: usize,
    index: impl Fn(usize) -> usize,
) -> Result<(), String> {
    if target.is_none_or(|(b, _)| b.weights.is_none()) && blend.is_none() {
        return Ok(());
    }
    let mut skin = Vec::with_capacity(mesh.positions.len());
    for (i, &point) in mesh.positions.iter().enumerate() {
        let mut influences = if let Some((body, surface)) = target
            && body.weights.is_some()
        {
            let anchor = surface.closest(point).anchor;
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
    let (joints, weights) = kata_model::skin_columns(skin, weights::INFLUENCES);
    mesh.joints = Some(joints);
    mesh.weights = Some(weights);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Mesh, Projector, bind_skin};
    use kata_model::{ANCHOR, DROPPED_WEIGHT, OFFSET, skin_columns};

    #[test]
    fn panels_receive_skin_without_attachments() {
        let (joints, weights) = skin_columns(vec![vec![(0, 1.)]; 3], 1);
        let body = Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].into(),
            indices: vec![[0, 1, 2]].into(),
            joints: Some(joints),
            weights: Some(weights),
            ..Mesh::default()
        };
        let surface = Projector::new(&body, None).expect("surface");
        let mut panel = Mesh {
            positions: vec![[0.25, 0.25, 0.1]].into(),
            ..Mesh::default()
        };
        bind_skin(&mut panel, Some((&body, &surface)), &[], None, 1, |i| i).expect("bind");
        assert!(panel.weights.is_some());
        for key in [ANCHOR, OFFSET, DROPPED_WEIGHT] {
            assert!(!panel.attributes.contains_key(key));
        }
    }
}
