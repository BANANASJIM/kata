pub mod drape;
pub mod fit;
pub mod seat;

use glam::Vec3;
use kata_kernel::surface::{attachments, offset};
use kata_kernel::weights::{self, interpolate};
use kata_lib::blend::{Blend, Joints, Sample};
use kata_lib::panels::{Boundary, Layout, Panel, sheets};
use kata_lib::project::Projector;
use kata_lib::strip::{Profile, Strip};
use kata_model::{Mesh, SemanticPath};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

type Influences = Vec<(u16, f32)>;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shell {
    pub body: SemanticPath,
    pub region: Option<String>,
    pub layer: i32,
    pub rows: Vec<Row>,
    #[serde(default)]
    pub open: bool,
    pub blend: Option<Blend>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub points: Vec<[f32; 3]>,
    pub clearance: Profile,
}

fn fit(shell: &Shell, surface: &Projector, i: usize) -> Result<Vec<[f32; 3]>, String> {
    let row = &shell.rows[i];
    let n = row.points.len();
    let clearance = row.clearance.values("clearance", n)?;
    let mut points = Vec::new();
    for (j, (&point, c)) in row.points.iter().zip(clearance).enumerate() {
        let hit = surface.closest(point);
        let distance = hit.signed_distance.unwrap_or(hit.distance);
        if distance >= c {
            points.push(point);
            continue;
        }
        let foot = Vec3::from(hit.point);
        let outward = if distance == 0.0 {
            let next = &shell.rows[(i + 1).min(shell.rows.len() - 1)];
            let prev = &shell.rows[i.saturating_sub(1)];
            let down = Vec3::from(next.points[j]) - Vec3::from(prev.points[j]);
            let left = if shell.open {
                j.saturating_sub(1)
            } else {
                (j + n - 1) % n
            };
            let right = if shell.open { (j + 1).min(n - 1) } else { (j + 1) % n };
            let across = Vec3::from(row.points[right]) - Vec3::from(row.points[left]);
            down.cross(across).normalize_or_zero()
        } else {
            (Vec3::from(point) - foot) / distance
        };
        points.push((foot + c * outward).to_array());
    }
    if !shell.open {
        points.push(points[0]);
    }
    Ok(points)
}

pub fn loft(body: &Mesh, joints: Joints<'_>, shell: &Shell) -> Result<Mesh, String> {
    let rows = shell.rows.len();
    if rows < 2 {
        return Err("a loft needs at least two rows".into());
    }
    let columns = shell.rows[0].points.len();
    let minimum = if shell.open { 2 } else { 3 };
    if columns < minimum {
        return Err(format!("give at least {minimum} points per row"));
    }
    if let Some(i) = shell.rows.iter().position(|r| r.points.len() != columns) {
        return Err(format!("row {i}: give {columns} points, as in row 0"));
    }
    let surface = Projector::new(body, shell.region.as_deref()).map_err(|e| format!("{}: {e}", shell.body))?;
    let mut strip = Strip::default();
    let last = u16::try_from(rows - 1).map_err(|_| "too many rows")?;
    for i in 0..=last {
        let points = fit(shell, &surface, usize::from(i)).map_err(|e| format!("row {i}: {e}"))?;
        strip.row(&points, f32::from(i) / f32::from(last), i == 0)?;
    }
    let mut mesh = strip.finish();
    mesh.layer = Some(shell.layer);
    let stride = columns + usize::from(!shell.open);
    bind(
        &mut mesh,
        Some((body, &surface)),
        joints,
        &[],
        shell.blend.as_ref(),
        rows * columns,
        |i| i / stride * columns + (i % stride) % columns,
    )?;
    Ok(mesh)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pattern {
    pub panels: BTreeMap<SemanticPath, Panel>,
    #[serde(default)]
    pub seams: Vec<[Boundary; 2]>,
    #[serde(default)]
    pub thickness: f32,
    #[serde(default)]
    pub hair: bool,
    pub body: Option<SemanticPath>,
    pub region: Option<String>,
    pub layer: Option<i32>,
    pub blend: Option<Blend>,
    pub material: Option<String>,
}

pub fn panels(body: Option<&Mesh>, joints: Joints<'_>, pattern: &Pattern) -> Result<(Mesh, Layout), String> {
    if body.is_none() && pattern.region.is_some() {
        return Err("a region needs a body".into());
    }
    let surface = body.map(|m| Projector::new(m, pattern.region.as_deref())).transpose()?;
    let (mut mesh, layout) = sheets(
        &pattern.panels,
        &pattern.seams,
        surface.as_ref(),
        pattern.thickness,
        pattern.hair,
    )?;
    let skinned = body.is_some_and(|b| b.weights.is_some()) || pattern.blend.is_some();
    let loose: Vec<_> = (pattern.panels.iter().filter(|(_, panel)| panel.joint.is_none()))
        .map(|(name, _)| name.as_str())
        .collect();
    if !skinned && !loose.is_empty() && loose.len() < pattern.panels.len() {
        return Err(format!(
            "{}: give a joint, as other panels have one, or a skinned body to take weights from",
            loose.join(", ")
        ));
    }
    mesh.layer = pattern.layer;
    mesh.material.clone_from(&pattern.material);
    let count = mesh.positions.len() / if pattern.thickness > 0.0 { 2 } else { 1 };
    let mut first = HashMap::new();
    let points: Vec<_> = mesh
        .point_keys()
        .iter()
        .enumerate()
        .map(|(i, &id)| *first.entry(id).or_insert(i))
        .collect();
    let own = driven(&mesh, joints, &pattern.panels, &layout)?;
    bind(
        &mut mesh,
        body.zip(surface.as_ref()),
        joints,
        &own,
        pattern.blend.as_ref(),
        count,
        |i| points[i % count],
    )?;
    Ok((mesh, layout))
}

/// The weights of each front sample whose panel names its own joint.
fn driven(
    mesh: &Mesh,
    joints: Joints<'_>,
    panels: &BTreeMap<SemanticPath, Panel>,
    layout: &Layout,
) -> Result<Vec<Option<Influences>>, String> {
    let mut own = Vec::new();
    for (name, chart) in layout {
        let panel = &panels[name];
        for i in 0..chart.rows * chart.columns {
            let (index, count) = panel.place(chart, i);
            let sample = Sample {
                joints,
                position: mesh.positions[chart.start + i],
                index,
                count,
            };
            let weights = panel.joint.as_ref().map(|driver| {
                let mut weights = Vec::new();
                driver.add(&sample, 1.0, &mut weights).map(|()| weights)
            });
            own.push(weights.transpose().map_err(|e| format!("{name}: joint: {e}"))?);
        }
    }
    Ok(own)
}

fn bind(
    mesh: &mut Mesh,
    target: Option<(&Mesh, &Projector)>,
    joints: Joints<'_>,
    own: &[Option<Influences>],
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
    if target.is_some_and(|(b, _)| b.weights.is_some()) || blend.is_some() || own.iter().any(Option::is_some) {
        let mut skin = Vec::with_capacity(mesh.positions.len());
        for (i, &point) in mesh.positions.iter().enumerate() {
            let mut influences = if let Some(Some(weights)) = own.get(i % count) {
                weights.clone()
            } else if let Some((body, _)) = target
                && body.weights.is_some()
            {
                interpolate(body, anchors[i]).map_err(|e| format!("vertex {i}: {e}"))?
            } else {
                Vec::new()
            };
            if let Some(blend) = blend {
                let sample = Sample {
                    joints,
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

/// How the lofted mesh sits against the clearance asked of it.
#[derive(Debug, Serialize)]
pub struct Audit {
    pub vertices: usize,
    /// Vertices with no signed distance, because the body (region) is an open surface.
    pub unknown: usize,
    /// Of those, vertices on the back side of the closest body face.
    pub behind: usize,
    /// Vertices closer to the body than their clearance, or behind it.
    pub short: usize,
    /// The smallest distance past the clearance, in meters; negative where short.
    pub margin: f32,
}

/// Measures each vertex of the loft against its clearance; where the body is open, the side of the closest face.
pub fn audit(body: &Mesh, shell: &Shell, mesh: &Mesh) -> Result<Audit, String> {
    let surface = Projector::new(body, shell.region.as_deref()).map_err(|e| format!("{}: {e}", shell.body))?;
    let columns = shell.rows[0].points.len();
    let stride = columns + usize::from(!shell.open);
    let clearance = shell
        .rows
        .iter()
        .map(|row| row.clearance.values("clearance", columns))
        .collect::<Result<Vec<_>, _>>()?;
    let mut audit = Audit {
        vertices: mesh.positions.len(),
        unknown: 0,
        behind: 0,
        short: 0,
        margin: f32::INFINITY,
    };
    for (i, &point) in mesh.positions.iter().enumerate() {
        let hit = surface.closest(point);
        let wanted = clearance[i / stride][i % stride % columns];
        let depth = hit
            .signed_distance
            .unwrap_or(if hit.behind { -hit.distance } else { hit.distance });
        audit.unknown += usize::from(hit.signed_distance.is_none());
        audit.behind += usize::from(hit.signed_distance.is_none() && hit.behind);
        audit.short += usize::from(depth < wanted - SLACK);
        audit.margin = audit.margin.min(depth - wanted);
    }
    Ok(audit)
}

/// Meters a vertex may sit inside its clearance before it counts as short, for rounding in the fit.
const SLACK: f32 = 1e-5;
