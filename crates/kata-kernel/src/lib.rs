//! Pure algorithms shared across domains: posing, skin weight fitting, fields, curves, least squares, resampling. No domain rules.
mod bake;
pub mod corrective;
pub mod curves;
pub mod driver;
pub mod fair;
pub mod field;
pub mod fit;
pub mod fold;
pub mod graph;
pub mod hinge;
pub mod joints;
pub mod laplacian;
mod lbs;
pub mod least_squares;
mod pose;
pub mod report;
pub mod resample;
pub mod skeleton;
pub mod spec;
pub mod surface;
pub mod tet;
pub mod tet_metrics;
pub mod weights;

pub use bake::{
    bake, bake_mesh, bake_mesh_with_normals, bake_with_normals, morph_positions, morphed, skin_mesh, skin_points,
};
pub use kata_model::smooth_vertex_normals;
use pose::worlds;
pub use pose::{
    Aimed, NormalPolicy, Pose, PoseError, Rested, Turn, aim, evaluate, facing_sign, inverse_binds, joint_positions,
    matrix, normal_matrices, pose, posed_skeleton, resolve, rest_to, rotation, rows, skinning, turned, world_matrices,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use glam::{Mat4, Quat};
    use kata_model::{Attribute, Carry, Level, Mesh, Skeleton, Values};

    use super::{NormalPolicy, Turn, bake_mesh_with_normals, normal_matrices, turned};

    #[test]
    fn turned_handles_mirrored_and_zero_scale_parent_without_panicking() {
        for parent_scale in [[-1.0, 1.0, 1.0], [0.0, 1.0, 1.0]] {
            let skeleton = Skeleton {
                names: vec!["root".into(), "child".into()].into(),
                parents: vec![-1, 0].into(),
                translations: vec![[0.0; 3], [0.0, 1.0, 0.0]].into(),
                rotations: vec![[0.0, 0.0, 0.0, 1.0]; 2].into(),
                scales: vec![parent_scale, [1.0; 3]].into(),
                inverse_binds: vec![Mat4::IDENTITY.to_cols_array_2d(); 2].into(),
                bind_reference: None,
            };
            let turns = BTreeMap::from([(
                "child".to_owned(),
                Turn {
                    axis: [0.0, 0.0, 1.0],
                    degrees: 45.0,
                },
            )]);
            let out = turned(&skeleton, &turns);
            assert!(out.rotations[1].iter().all(|v| v.is_finite()));
            assert!((Quat::from_array(out.rotations[1]).length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn bake_mesh_with_normals_rotates_shading_and_outline_normals_on_transform_policy() {
        let mut mesh = Mesh {
            positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].into(),
            indices: vec![[0, 1, 2]].into(),
            normals: Some(vec![[1.0, 0.0, 0.0]; 3].into()),
            ..Mesh::default()
        };
        let (joints, weights) = kata_model::skin_columns(vec![vec![(0, 1.0)]; 3], 1);
        mesh.joints = Some(joints);
        mesh.weights = Some(weights);
        mesh.attributes.insert(
            "outline_normal".into(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0].into()),
                edges: None,
            },
        );
        mesh.attributes.insert(
            "shading_normal".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0].into()),
                edges: None,
            },
        );
        let rot = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let turning = normal_matrices(&[rot]);
        let Ok(baked) = bake_mesh_with_normals(&mesh, &[rot], &turning, NormalPolicy::Transform) else {
            return; // skip GPU execution on headless builds without a wgpu adapter
        };
        let outline = baked.attributes["outline_normal"].as_floats().expect("floats");
        let shading = baked.attributes["shading_normal"].as_floats().expect("floats");
        assert!((outline[0]).abs() < 1e-5 && (outline[1] - 1.0).abs() < 1e-5);
        assert!((shading[0] + 1.0).abs() < 1e-5 && (shading[1]).abs() < 1e-5);
    }

    #[test]
    fn bake_mesh_with_normals_rotates_tangent_xyz_and_preserves_w_sign() {
        let mut mesh = Mesh {
            positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].into(),
            indices: vec![[0, 1, 2]].into(),
            normals: Some(vec![[0.0, 0.0, 1.0]; 3].into()),
            ..Mesh::default()
        };
        let (joints, weights) = kata_model::skin_columns(vec![vec![(0, 1.0)]; 3], 1);
        mesh.joints = Some(joints);
        mesh.weights = Some(weights);
        mesh.attributes.insert(
            "tangent".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0].into()),
                edges: None,
            },
        );
        mesh.attributes.insert(
            "TANGENT".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 4,
                values: Values::F32(vec![0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0].into()),
                edges: None,
            },
        );
        let rot = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let turning = normal_matrices(&[rot]);
        let Ok(baked) = bake_mesh_with_normals(&mesh, &[rot], &turning, NormalPolicy::Transform) else {
            return;
        };
        let tan3 = baked.attributes["tangent"].as_floats().expect("floats");
        assert!((tan3[0]).abs() < 1e-5 && (tan3[1] - 1.0).abs() < 1e-5 && (tan3[2]).abs() < 1e-5);
        let tan4 = baked.attributes["TANGENT"].as_floats().expect("floats");
        assert!((tan4[0] + 1.0).abs() < 1e-5 && (tan4[1]).abs() < 1e-5 && (tan4[3] + 1.0).abs() < 1e-5);
    }

    #[test]
    fn bake_mesh_with_normals_recompute_rotates_tangent_outline_and_shading_normals() {
        let mut mesh = Mesh {
            positions: vec![[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 1.0]].into(),
            indices: vec![[0, 1, 2]].into(),
            normals: Some(vec![[0.0, -1.0, 0.0]; 3].into()),
            ..Mesh::default()
        };
        let (joints, weights) = kata_model::skin_columns(vec![vec![(0, 1.0)]; 3], 1);
        mesh.joints = Some(joints);
        mesh.weights = Some(weights);
        mesh.attributes.insert(
            "outline_normal".into(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0].into()),
                edges: None,
            },
        );
        mesh.attributes.insert(
            "shading_normal".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0].into()),
                edges: None,
            },
        );
        mesh.attributes.insert(
            "tangent".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 4,
                values: Values::F32(vec![1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, -1.0].into()),
                edges: None,
            },
        );
        mesh.attributes.insert(
            "TANGENT".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 4,
                values: Values::F32(vec![0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0].into()),
                edges: None,
            },
        );
        let rot = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let turning = normal_matrices(&[rot]);
        let Ok(baked) = bake_mesh_with_normals(&mesh, &[rot], &turning, NormalPolicy::Recompute) else {
            return;
        };
        let base_normals = baked.normals.as_deref().expect("recomputed normals");
        assert!((base_normals[0][0] - 1.0).abs() < 1e-5 && base_normals[0][1].abs() < 1e-5);
        let outline = baked.attributes["outline_normal"].as_floats().expect("floats");
        assert!(outline[0].abs() < 1e-5 && (outline[1] - 1.0).abs() < 1e-5 && outline[2].abs() < 1e-5);
        let shading = baked.attributes["shading_normal"].as_floats().expect("floats");
        assert!((shading[0] + 1.0).abs() < 1e-5 && shading[1].abs() < 1e-5 && shading[2].abs() < 1e-5);
        let tan = baked.attributes["tangent"].as_floats().expect("floats");
        for (i, expected_w) in [-1.0_f32, 1.0, -1.0].into_iter().enumerate() {
            let row = &tan[i * 4..(i + 1) * 4];
            assert!(row.iter().all(|v| v.is_finite()));
            assert!(row[0].abs() < 1e-5 && (row[1] - 1.0).abs() < 1e-5 && row[2].abs() < 1e-5);
            assert!((row[3] - expected_w).abs() < 1e-5);
        }
        let tan_upper = baked.attributes["TANGENT"].as_floats().expect("floats");
        assert!(
            (tan_upper[0] + 1.0).abs() < 1e-5
                && tan_upper[1].abs() < 1e-5
                && tan_upper[2].abs() < 1e-5
                && (tan_upper[3] + 1.0).abs() < 1e-5
        );
    }

    #[test]
    fn bake_and_skin_mesh_rotate_curve_normal_on_faceless_curves() {
        let mut mesh = Mesh {
            positions: vec![[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]].into(),
            ..Mesh::default()
        };
        let (joints, weights) = kata_model::skin_columns(vec![vec![(0, 1.0)]; 3], 1);
        mesh.joints = Some(joints);
        mesh.weights = Some(weights);
        mesh.attributes.insert(
            "curve_normal".into(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0].into()),
                edges: None,
            },
        );
        let rot = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let turning = normal_matrices(&[rot]);
        for out in [
            bake_mesh_with_normals(&mesh, &[rot], &turning, NormalPolicy::Transform),
            crate::skin_mesh(&mesh, &[rot], false),
        ] {
            let Ok(out) = out else {
                return;
            };
            let cn = out.attributes["curve_normal"].as_floats().expect("floats");
            assert!(cn[0].abs() < 1e-5 && (cn[1] - 1.0).abs() < 1e-5 && cn[2].abs() < 1e-5);
            assert!((cn[3] + 1.0).abs() < 1e-5 && cn[4].abs() < 1e-5 && cn[5].abs() < 1e-5);
            assert!(cn[6].abs() < 1e-5 && cn[7].abs() < 1e-5 && (cn[8] - 1.0).abs() < 1e-5);
        }
    }
}
