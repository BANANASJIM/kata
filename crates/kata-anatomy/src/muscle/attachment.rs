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
pub(super) struct Pin {
    pub id: u64,
    pub anchor: Anchor,
    pub corners: [u64; 3],
    offset: [f32; 3],
    placed: [f32; 3],
    frame: [[f32; 3]; 3],
}

#[derive(Serialize, Deserialize)]
pub struct Binding {
    pub(super) region: Region,
    pub(super) pins: Vec<Pin>,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct Placement {
    delta: [f32; 3],
    rotation: [[f64; 3]; 3],
    offset: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub released: Option<[f64; 3]>,
}

pub(super) struct Motion {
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

impl Pin {
    pub(super) fn capture(
        id: u64,
        bone: &Mesh,
        keys: &[u64],
        anchor: Anchor,
        offset: Vec3,
        base: Option<[f32; 3]>,
    ) -> Result<Self, String> {
        let (_, axes) = surface::frame(bone, anchor)?;
        Ok(Self {
            id,
            anchor,
            corners: corners(bone, keys, anchor)?,
            offset: offset.to_array(),
            placed: base.unwrap_or(surface::place(bone, anchor, offset)?.to_array()),
            frame: basis(axes),
        })
    }

    pub(super) fn place(&self, bone: &Mesh, keys: &[u64]) -> Result<Placement, String> {
        if corners(bone, keys, self.anchor)? != self.corners {
            return Err(format!("attachment face {} changed topology", self.anchor.face));
        }
        let (foot, axes) = surface::frame(bone, self.anchor)?;
        let offset = Vec3::from(self.offset);
        let now = basis(axes);
        let rotation = if now == self.frame {
            DMat3::IDENTITY
        } else {
            matrix(now) * matrix(self.frame).transpose()
        };
        Ok(Placement {
            delta: (foot + axes.world(offset) - Vec3::from(self.placed)).to_array(),
            rotation: rotation.to_cols_array_2d(),
            offset: f64::from(offset.length()),
            released: None,
        })
    }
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
            out.insert(
                pin.id,
                pin.place(bone, &keys).map_err(|e| format!("{} {e}", region.bone))?,
            );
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
    local: &[DVec3],
) -> Result<(), String> {
    let matches = lookup
        .get(&id)
        .ok_or_else(|| format!("missing attached muscle point {id}"))?;
    let row = matches[0];
    let mut delta = Vec3::from(placement.delta).as_dvec3();
    if let Some(released) = placement.released {
        delta += local[row] - DVec3::from(released);
    }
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
        local: &[DVec3],
    ) -> Result<Motion, String> {
        let mut offsets = Vec::new();
        let mut frames = DMat3::ZERO;
        let mut shift = DVec3::ZERO;
        for &id in &self.point_ids {
            let placement = placements
                .remove(&id)
                .ok_or_else(|| format!("missing or repeated overlapping muscle point ID {id}"))?;
            constrain(mesh, lookup, pinned, id, placement, local)?;
            offsets.push(placement.offset);
            shift += Vec3::from(placement.delta).as_dvec3();
            frames += DMat3::from_cols_array_2d(&placement.rotation);
        }
        let n = f64::from(u32::try_from(self.point_ids.len()).map_err(|_| "too many attachment vertices")?);
        Ok(Motion {
            shift: shift / n,
            rotation: DQuat::from_mat3(&polar_rotation(frames)).normalize(),
            offsets,
        })
    }
}
