use glam::Vec3;
use kata_kernel::skin::transfer;
use kata_kernel::strip::{Profile, Strip};
use kata_lib::project::Projector;
use kata_model::{Attribute, Mesh, SemanticPath, Source};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shell {
    pub body: SemanticPath,
    pub region: Option<String>,
    pub layer: i32,
    pub rows: Vec<Row>,
    #[serde(default)]
    pub open: bool,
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

pub fn loft(path: &SemanticPath, body: &Mesh, shell: &Shell) -> Result<Mesh, String> {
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
        strip.row(&points, f32::from(i) / f32::from(last), i == 0, !shell.open)?;
    }
    let mut mesh = strip.finish();
    mesh.layer = Some(shell.layer);
    mesh.source = Some(
        Source {
            op: "garment_shell".into(),
            params: json!({"path":path,"shell":shell}),
        }
        .into(),
    );
    if body.weights.is_some() {
        let mut joints = Vec::new();
        let mut weights = Vec::new();
        let mut dropped = Vec::new();
        for (i, &point) in mesh.positions.iter().enumerate() {
            let result = transfer(body, surface.closest(point).anchor)
                .map_err(|e| format!("vertex {i} from {}: {e}", shell.body))?;
            joints.push(result.joints);
            weights.push(result.weights);
            dropped.push(result.dropped);
        }
        mesh.joints = Some(joints.into());
        mesh.weights = Some(weights.into());
        mesh.attributes.insert(
            "_DROPPED_WEIGHT".into(),
            Attribute {
                width: 1,
                values: dropped.into(),
            },
        );
    }
    Ok(mesh)
}
