//! A point with an offset expressed in a triangle's local frame.
use glam::{DMat3, Vec3};
use kata_kernel::{field::Axes, surface};
use kata_model::{Anchor, Mesh};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct Pin {
    pub id: u64,
    pub anchor: Anchor,
    pub corners: [u64; 3],
    offset: [f32; 3],
    placed: [f32; 3],
    frame: [[f32; 3]; 3],
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Placement {
    pub delta: [f32; 3],
    pub rotation: [[f64; 3]; 3],
    pub offset: f64,
}

pub fn corners(mesh: &Mesh, keys: &[u64], anchor: Anchor) -> Result<[u64; 3], String> {
    let f = mesh
        .indices
        .get(anchor.face as usize)
        .ok_or_else(|| format!("missing attachment face {}", anchor.face))?;
    Ok(f.map(|r| keys[r as usize]))
}

pub fn captured_frame(mesh: &Mesh, keys: &[u64], anchor: Anchor, ids: [u64; 3]) -> Result<(Vec3, Axes), String> {
    if corners(mesh, keys, anchor)? != ids {
        return Err(format!("attachment face {} changed topology", anchor.face));
    }
    surface::frame(mesh, anchor)
}

fn basis(axes: Axes) -> [[f32; 3]; 3] {
    axes.0.map(|a| a.to_array())
}

fn matrix(frame: [[f32; 3]; 3]) -> DMat3 {
    DMat3::from_cols_array_2d(&frame.map(|row| row.map(f64::from)))
}

impl Pin {
    pub fn capture(
        id: u64,
        support: &Mesh,
        keys: &[u64],
        anchor: Anchor,
        offset: Vec3,
        base: Option<[f32; 3]>,
    ) -> Result<Self, String> {
        let (_, axes) = surface::frame(support, anchor)?;
        Ok(Self {
            id,
            anchor,
            corners: corners(support, keys, anchor)?,
            offset: offset.to_array(),
            placed: base.unwrap_or(surface::place(support, anchor, offset)?.to_array()),
            frame: basis(axes),
        })
    }

    pub fn place(&self, support: &Mesh, keys: &[u64]) -> Result<Placement, String> {
        let (foot, axes) = captured_frame(support, keys, self.anchor, self.corners)?;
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
        })
    }
}
