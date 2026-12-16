//! Capture a patch once. Reprojection after a bone edit would lose its rotation and slide the attachment.
use super::Region;
use glam::{DMat3, DQuat, DVec3, Vec3};
use kata_connections::{Pin, Placement};
use kata_kernel::{field::polar_rotation, surface};
use kata_lib::project::Projector;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Serialize, Deserialize)]
pub struct Binding {
    pub(super) region: Region,
    pub(super) pins: Vec<Pin>,
}

pub(super) struct Motion {
    pub rotation: DQuat,
    pub offsets: Vec<f64>,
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
            let offset = surface::offset(bone, anchor, p.into())?;
            pins.push(Pin::capture(id, bone, &keys, anchor, offset, None)?);
        }
        Ok(Self {
            region: region.clone(),
            pins,
        })
    }

    pub(super) fn placements(
        &self,
        region: &Region,
        bone: &Mesh,
        out: &mut HashMap<u64, Placement>,
    ) -> Result<(), String> {
        if &self.region != region
            || self.pins.is_empty()
            || self.pins.iter().map(|pin| pin.id).ne(region.point_ids.iter().copied())
        {
            return Err(crate::muscle::REBIND.into());
        }
        let keys = bone.point_keys();
        for pin in &self.pins {
            let placement = pin.place(bone, &keys).map_err(|e| format!("{} {e}", region.bone))?;
            if out.insert(pin.id, placement).is_some() {
                return Err(format!("repeated or overlapping muscle point ID {}", pin.id));
            }
        }
        Ok(())
    }
}

pub(super) fn constrain(
    mesh: &Mesh,
    lookup: &HashMap<u64, Vec<usize>>,
    pinned: &mut [Option<DVec3>],
    id: u64,
    placement: Placement,
) -> Result<(), String> {
    let matches = lookup
        .get(&id)
        .ok_or_else(|| format!("missing attached muscle point {id}"))?;
    let row = matches[0];
    let delta = Vec3::from(placement.delta).as_dvec3();
    for &j in matches {
        if Vec3::from(mesh.positions[j]) != Vec3::from(mesh.positions[row]) {
            return Err(format!("separated seam rows for muscle point ID {id}"));
        }
        if pinned[j].replace(delta).is_some() {
            return Err(format!("repeated or overlapping muscle point ID {id}"));
        }
    }
    Ok(())
}

impl Region {
    pub(super) fn follow(
        &self,
        placements: &mut HashMap<u64, Placement>,
        mesh: &Mesh,
        lookup: &HashMap<u64, Vec<usize>>,
        pinned: &mut [Option<DVec3>],
    ) -> Result<Motion, String> {
        let mut offsets = Vec::new();
        let mut frames = DMat3::ZERO;
        for &id in &self.point_ids {
            let Some(placement) = placements.remove(&id) else {
                continue;
            };
            constrain(mesh, lookup, pinned, id, placement)?;
            offsets.push(placement.offset);
            frames += DMat3::from_cols_array_2d(&placement.rotation);
        }
        Ok(Motion {
            rotation: DQuat::from_mat3(&polar_rotation(frames)).normalize(),
            offsets,
        })
    }
}
