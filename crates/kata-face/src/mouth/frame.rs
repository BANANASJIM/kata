use glam::{DVec3, Mat4, Quat};
use kata_kernel::{rows, skeleton::append_chains};
use kata_model::{Mesh, PartTree, Skeleton};
use serde::{Deserialize, Serialize};

use super::{
    data::{Data, Design},
    joint,
    opening::MouthOpening,
};
use crate::{Error, input};

/// Orthonormal frame anchored at the mouth interior origin.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CavityFrame {
    pub origin: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub forward: [f64; 3],
}

/// Parametric metadata stored in `whole["mouth"]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MouthMeta {
    pub center: [f64; 3],
    pub width: f64,
    pub corner_l: [f64; 3],
    pub corner_r: [f64; 3],
    pub upper_mid: [f64; 3],
    pub lower_mid: [f64; 3],
    pub jaw_pivot: [f64; 3],
    pub cavity_frame: CavityFrame,
}

/// Working frame of the mouth in head/world coordinates.
#[derive(Clone, Debug)]
pub struct MouthFrame {
    pub center: DVec3,
    pub width: f64,
    pub corner_r: DVec3,
    pub corner_l: DVec3,
    pub upper_mid: DVec3,
    pub lower_mid: DVec3,
    pub jaw_pivot: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub forward: DVec3,
}

impl MouthFrame {
    #[must_use]
    pub fn from_mesh(face: &Mesh, opening: &MouthOpening, d: &Design, existing_jaw: Option<DVec3>) -> Self {
        let pos = |v: usize| DVec3::from(face.positions[v].map(f64::from));
        let corner_r = pos(opening.right_corner());
        let corner_l = pos(opening.left_corner());
        let upper_mid = pos(opening.upper[opening.upper.len() / 2]);
        let lower_mid = pos(opening.lower[opening.lower.len() / 2]);

        // Orthonormal basis: +right goes from right corner (-X) to left corner (+X) (character left / +X).
        let across = (corner_l - corner_r).normalize_or(DVec3::X);
        let right = if across.x >= 0.0 { across } else { -across };
        let up_hint = DVec3::Y;
        let forward = right.cross(up_hint).normalize_or(DVec3::Z);
        let forward = if forward.z >= 0.0 { forward } else { -forward };
        let up = forward.cross(right).normalize_or(DVec3::Y);

        let mid_lip = upper_mid.midpoint(lower_mid);
        let mid_corners = corner_r.midpoint(corner_l);
        // Center vertically at the midpoint of the lip midline, horizontally at the corner midpoint, and in depth at
        // the front of the lip center so cavity/teeth sit cleanly behind the inner lip rim.
        let center = DVec3::new(mid_corners.x, mid_lip.y, mid_lip.z);
        let width = (corner_l - corner_r).length().max(opening.width);

        let jaw_pivot = existing_jaw
            .unwrap_or_else(|| center - forward * (d.jaw_pivot_back * width) + up * (d.jaw_pivot_up * width));

        Self {
            center,
            width,
            corner_r,
            corner_l,
            upper_mid,
            lower_mid,
            jaw_pivot,
            right,
            up,
            forward,
        }
    }

    #[must_use]
    pub fn to_world(&self, local: DVec3) -> DVec3 {
        self.center + (self.right * local.x + self.up * local.y + self.forward * local.z) * self.width
    }

    #[must_use]
    pub fn to_local(&self, world: DVec3) -> DVec3 {
        let d = (world - self.center) / self.width;
        DVec3::new(d.dot(self.right), d.dot(self.up), d.dot(self.forward))
    }

    #[must_use]
    pub fn meta(&self, d: &Design) -> MouthMeta {
        let origin = self.center - self.forward * (d.cavity_inset * self.width);
        MouthMeta {
            center: self.center.to_array(),
            width: self.width,
            corner_l: self.corner_l.to_array(),
            corner_r: self.corner_r.to_array(),
            upper_mid: self.upper_mid.to_array(),
            lower_mid: self.lower_mid.to_array(),
            jaw_pivot: self.jaw_pivot.to_array(),
            cavity_frame: CavityFrame {
                origin: origin.to_array(),
                right: self.right.to_array(),
                up: self.up.to_array(),
                forward: self.forward.to_array(),
            },
        }
    }
}

/// Ensure `head` and `jaw` joints exist in `tree.skeleton`, placing a newly added `jaw` at `jaw_pivot`.
pub fn ensure_jaw_joint(tree: &mut PartTree, data: &Data, jaw_pivot: DVec3) -> Result<(u16, u16), Error> {
    let head_name = tree
        .mapping
        .bones
        .entry(data.joints.fixed.clone())
        .or_insert_with(|| data.joints.fixed.clone())
        .clone();
    let jaw_name = tree
        .mapping
        .bones
        .entry(data.joints.moving.clone())
        .or_insert_with(|| data.joints.moving.clone())
        .clone();

    let needs_jaw = {
        let skeleton = tree.skeleton.get_or_insert_with(|| Skeleton {
            names: [head_name.clone()].into(),
            parents: [-1].into(),
            translations: [[0.0; 3]].into(),
            rotations: [Quat::IDENTITY.to_array()].into(),
            scales: [[1.0; 3]].into(),
            inverse_binds: [rows(Mat4::IDENTITY)].into(),
            bind_reference: None,
        });
        skeleton.index(&jaw_name).is_none()
    };

    let head = joint(tree, &data.joints.fixed)?;
    if needs_jaw {
        let rig = tree.skeleton.as_mut().expect("skeleton initialized");
        let saved = rig.bind_reference.take();
        let chain = vec![vec![(jaw_name, jaw_pivot.as_vec3().to_array())]];
        append_chains(rig, Some(head), &chain).map_err(input)?;
        rig.bind_reference = saved.map(|reference| {
            reference
                .iter()
                .copied()
                .chain(std::iter::once(glam::DMat4::IDENTITY.to_cols_array_2d()))
                .collect()
        });
    }
    let jaw = joint(tree, &data.joints.moving)?;
    if head == jaw {
        return Err(input("map head and jaw to distinct joints"));
    }
    Ok((head, jaw))
}

/// Read an existing jaw joint world translation from `tree` if present.
#[must_use]
pub fn existing_jaw_pivot(tree: &PartTree, data: &Data) -> Option<DVec3> {
    let rig = tree.skeleton.as_ref()?;
    let target = tree
        .mapping
        .bones
        .get(&data.joints.moving)
        .map_or(data.joints.moving.as_str(), String::as_str);
    let idx = rig.index(target)?;
    let world = kata_kernel::world_matrices(rig);
    let m = kata_kernel::matrix(&world[idx]).as_dmat4();
    Some(m.w_axis.truncate())
}
