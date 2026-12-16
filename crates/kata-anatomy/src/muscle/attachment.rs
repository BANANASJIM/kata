//! Capture a patch once. Reprojection after a bone edit would lose its rotation and slide the attachment.
use super::Region;
use glam::{DMat3, DQuat, DVec3, Vec3};
use kata_kernel::{
    field::{Axes, polar_rotation},
    surface,
};
use kata_lib::project::Projector;
use kata_model::{Anchor, Mesh};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Serialize, Deserialize)]
struct Pin {
    id: u64,
    anchor: Anchor,
    corners: [u64; 3],
    offset: [f32; 3],
    placed: [f32; 3],
    frame: [[f32; 3]; 3],
}

#[derive(Serialize, Deserialize)]
pub struct Binding {
    region: Region,
    pins: Vec<Pin>,
}

pub(super) struct Motion {
    pub rows: Vec<usize>,
    pub center: DVec3,
    pub shift: DVec3,
    pub rotation: DQuat,
    pub offsets: Vec<f64>,
}

pub(super) fn corners(mesh: &Mesh, keys: &[u64], anchor: Anchor) -> Result<[u64; 3], String> {
    let f = mesh
        .indices
        .get(anchor.face as usize)
        .ok_or_else(|| format!("missing attachment face {}", anchor.face))?;
    Ok(f.map(|r| keys[r as usize]))
}

fn basis(axes: Axes) -> [[f32; 3]; 3] {
    axes.0.map(|a| a.to_array())
}

fn matrix(frame: [[f32; 3]; 3]) -> DMat3 {
    DMat3::from_cols_array_2d(&frame.map(|row| row.map(f64::from)))
}

impl Binding {
    pub fn capture(
        mesh: &Mesh,
        bone: &Mesh,
        region: &Region,
        lookup: &HashMap<u64, Vec<usize>>,
    ) -> Result<Self, String> {
        if region.point_ids.len() < 2 {
            return Err(format!("select a multi-point attachment on {}", region.bone));
        }
        let keys = bone.point_keys();
        let projector = Projector::new(bone, None)?;
        let mut pins = Vec::new();
        for &id in &region.point_ids {
            let rows = lookup.get(&id).ok_or_else(|| {
                format!("no muscle point ID {id}; read character.part(path).point_ids rather than row numbers")
            })?;
            let p = mesh.positions[rows[0]];
            let anchor = projector.closest(p).anchor;
            let (_, axes) = surface::frame(bone, anchor)?;
            let offset = surface::offset(bone, anchor, p.into())?;
            pins.push(Pin {
                id,
                anchor,
                corners: corners(bone, &keys, anchor)?,
                offset: offset.to_array(),
                placed: surface::place(bone, anchor, offset)?.to_array(),
                frame: basis(axes),
            });
        }
        Ok(Self {
            region: region.clone(),
            pins,
        })
    }

    pub(super) fn follow(
        &self,
        region: &Region,
        bone: &Mesh,
        mesh: &Mesh,
        lookup: &HashMap<u64, Vec<usize>>,
        pinned: &mut [Option<DVec3>],
    ) -> Result<Motion, String> {
        if &self.region != region || self.pins.len() != region.point_ids.len() || self.pins.is_empty() {
            return Err("changed attachment selection requires a new muscle binding".into());
        }
        let keys = bone.point_keys();
        let mut rows = Vec::new();
        let mut offsets = Vec::new();
        let mut frames = DMat3::ZERO;
        let mut center = DVec3::ZERO;
        let mut shift = DVec3::ZERO;
        for pin in &self.pins {
            let matches = lookup
                .get(&pin.id)
                .ok_or_else(|| format!("missing attached muscle point {}", pin.id))?;
            let row = matches[0];
            if corners(bone, &keys, pin.anchor)? != pin.corners {
                return Err(format!(
                    "{} attachment face {} changed topology",
                    region.bone, pin.anchor.face
                ));
            }
            let (_, axes) = surface::frame(bone, pin.anchor)?;
            let offset = Vec3::from(pin.offset);
            let delta = (surface::place(bone, pin.anchor, offset)? - Vec3::from(pin.placed)).as_dvec3();
            for &j in matches {
                if Vec3::from(mesh.positions[j]) != Vec3::from(mesh.positions[row]) {
                    return Err(format!("separated seam rows for muscle point ID {}", pin.id));
                }
                if pinned[j].replace(delta).is_some() {
                    return Err(format!("repeated or overlapping muscle point ID {}", pin.id));
                }
            }
            rows.push(row);
            offsets.push(f64::from(offset.length()));
            center += Vec3::from(mesh.positions[row]).as_dvec3();
            shift += delta;
            let now = basis(axes);
            frames += if now == pin.frame {
                DMat3::IDENTITY
            } else {
                matrix(now) * matrix(pin.frame).transpose()
            };
        }
        let n = f64::from(u32::try_from(rows.len()).map_err(|_| "too many attachment vertices")?);
        Ok(Motion {
            rows,
            center: center / n,
            shift: shift / n,
            rotation: DQuat::from_mat3(&polar_rotation(frames)).normalize(),
            offsets,
        })
    }
}
