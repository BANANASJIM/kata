//! Pure algorithms shared across domains: posing, skin weight fitting, fields, curves, least squares, resampling. No domain rules.
mod bake;
pub mod corrective;
pub mod curves;
pub mod dqs;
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
pub mod rbf;
pub mod report;
pub mod resample;
pub mod skeleton;
pub mod spec;
pub mod surface;
pub mod tet;
pub mod tet_metrics;
pub mod transfer;
pub mod weights;

pub use bake::{
    bake, bake_mesh, bake_mesh_with_normals, bake_with_normals, morph_positions, morphed, skin_mesh, skin_points,
};
pub use kata_model::smooth_vertex_normals;
use pose::worlds;
pub use pose::{
    Aimed, NormalPolicy, Pose, PoseError, Rested, Turn, TurnSpace, aim, evaluate, facing_sign, inverse_binds, inverted,
    joint_positions, matrix, pose, posed_skeleton, resolve, rest_to, rotation, rows, skinning, turned, turned_in,
    world_matrices,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use glam::{Mat4, Quat, Vec3};
    use kata_model::{Attribute, Carry, Level, Mesh, Morph, Skeleton, Values};

    use super::{NormalPolicy, Turn, bake_mesh_with_normals, turned};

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
        let Ok(baked) = bake_mesh_with_normals(&mesh, &[rot], NormalPolicy::Transform) else {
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
        let rot = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let Ok(baked3) = bake_mesh_with_normals(&mesh, &[rot], NormalPolicy::Transform) else {
            return;
        };
        let tan3 = baked3.attributes["tangent"].as_floats().expect("floats");
        assert!((tan3[0]).abs() < 1e-5 && (tan3[1] - 1.0).abs() < 1e-5 && (tan3[2]).abs() < 1e-5);

        mesh.attributes.insert(
            "tangent".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 4,
                values: Values::F32(vec![0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0].into()),
                edges: None,
            },
        );
        let Ok(baked4) = bake_mesh_with_normals(&mesh, &[rot], NormalPolicy::Transform) else {
            return;
        };
        let tan4 = baked4.attributes["tangent"].as_floats().expect("floats");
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
        let rot = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let Ok(baked) = bake_mesh_with_normals(&mesh, &[rot], NormalPolicy::Recompute) else {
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
        for out in [
            bake_mesh_with_normals(&mesh, &[rot], NormalPolicy::Transform),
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

    fn triangle() -> Mesh {
        let (joints, weights) = kata_model::skin_columns(vec![vec![(0, 1.0)]; 3], 1);
        Mesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
            indices: vec![[0, 1, 2]].into(),
            normals: Some(vec![[0.0, 0.0, 1.0]; 3].into()),
            joints: Some(joints),
            weights: Some(weights),
            attributes: [(
                "tangent".into(),
                Attribute {
                    level: Level::Corner,
                    ..Attribute::floats(4, [1.0, 0.0, 0.0, 1.0].repeat(3))
                },
            )]
            .into(),
            ..Mesh::default()
        }
    }

    #[test]
    fn baked_morph_normals_reach_the_turned_unit_normal_at_any_scale() {
        let tilted = Vec3::new(0.0, 1.0, 1.0).normalize();
        let mesh = Mesh {
            morphs: vec![(
                "tilt".into(),
                Morph {
                    positions: vec![[0.0; 3]; 3].into(),
                    normals: Some(vec![(tilted - Vec3::Z).to_array(); 3].into()),
                },
            )],
            ..triangle()
        };
        for scale in [0.01, 1.0, 100.0] {
            let skin = Mat4::from_rotation_x(0.5) * Mat4::from_scale(Vec3::splat(scale));
            let Ok(baked) = bake_mesh_with_normals(&mesh, &[skin], NormalPolicy::Transform) else {
                return;
            };
            let base = Vec3::from(baked.normals.as_ref().expect("normals")[0]);
            let delta = Vec3::from(baked.morphs[0].1.normals.as_ref().expect("deltas")[0]);
            let expected = Quat::from_rotation_x(0.5) * tilted;
            assert!((base + delta).abs_diff_eq(expected, 1e-5), "{scale}: {}", base + delta);
            let weights = [("tilt".to_owned(), 0.5)].into();
            let half = crate::morph_positions(&baked, &weights).expect("blended");
            let half = Vec3::from(half.normals.expect("normals")[0]);
            assert!((half.length() - 1.0).abs() < 1e-5, "{scale}: {half}");
        }
    }

    #[test]
    fn position_morphs_turn_authored_directions_and_uv_seam_copies_alike() {
        // Two triangles share the edge 1-2, whose points a UV seam splits into rows 3 and 4.
        let (joints, weights) = kata_model::skin_columns(vec![vec![(0, 1.0)]; 6], 1);
        let tilt = |rows: &[[f32; 3]]| rows.iter().map(|&[x, _, _]| [0.0, 0.0, x]).collect();
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        let mut mesh = Mesh {
            positions: positions.into(),
            indices: vec![[0, 1, 2], [4, 3, 5]].into(),
            point_ids: Some(vec![0, 1, 2, 1, 2, 3].into()),
            normals: Some(vec![[0.0, 0.0, 1.0]; 6].into()),
            joints: Some(joints),
            weights: Some(weights),
            attributes: [(
                "tangent".into(),
                Attribute {
                    level: Level::Corner,
                    ..Attribute::floats(4, [1.0, 0.0, 0.0, -1.0].repeat(6))
                },
            )]
            .into(),
            ..Mesh::default()
        };
        mesh.morphs = vec![(
            "tilt".into(),
            Morph {
                positions: tilt(&positions),
                normals: None,
            },
        )];
        let pose = |mesh: &Mesh| crate::morph_positions(mesh, &[("tilt".to_owned(), 1.0)].into());
        let Ok(out) = pose(&mesh) else {
            return;
        };
        for (normal, tangent) in out.normals.expect("normals").iter().zip(
            out.attributes["tangent"]
                .as_floats()
                .expect("floats")
                .as_chunks::<4>()
                .0,
        ) {
            assert!(Vec3::from(*normal).abs_diff_eq(Vec3::new(-1.0, 0.0, 1.0).normalize(), 1e-5));
            let expected = Vec3::new(1.0, 0.0, 1.0).normalize().extend(-1.0);
            assert!(glam::Vec4::from(*tangent).abs_diff_eq(expected, 1e-5));
        }
        // A bend that lifts only point 3 turns each side differently, and the seam still agrees.
        let mut lift = vec![[0.0; 3]; 6];
        lift[5] = [0.0, 0.0, 1.0];
        mesh.morphs[0].1.positions = lift.into();
        let bent = pose(&mesh).expect("blended").normals.expect("normals");
        assert!(bent[1][2] < 0.99);
        assert_eq!((bent[1], bent[2]), (bent[3], bent[4]));
    }

    #[test]
    fn seam_copies_turn_alike_when_their_normals_differ_in_the_sign_of_zero() {
        let mesh = Mesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ]
            .into(),
            indices: vec![[0, 1, 2], [4, 3, 5]].into(),
            point_ids: Some(vec![0, 1, 2, 1, 2, 3].into()),
            normals: Some([[[0.0, 0.0, 1.0]; 3], [[-0.0, -0.0, 1.0]; 3]].concat().into()),
            ..Mesh::default()
        };
        let mut lifted = mesh.positions.to_vec();
        lifted[5][2] = 1.0;
        let bent = super::field::moved_to(&mesh, lifted.into()).normals.expect("normals");
        assert!(bent[1][2] < 0.99);
        assert_eq!((bent[1], bent[2]), (bent[3], bent[4]));
    }

    #[test]
    fn position_morphs_turn_normals_beside_morphs_with_their_own_normals() {
        // `tilt` turns the +Z normal to -X+Z by position alone; `lean` brings its own delta.
        let lean = [0.0, 0.5, 0.0];
        let mut mesh = triangle();
        mesh.morphs = vec![
            (
                "lean".into(),
                Morph {
                    positions: vec![[0.0; 3]; 3].into(),
                    normals: Some(vec![lean; 3].into()),
                },
            ),
            (
                "tilt".into(),
                Morph {
                    positions: vec![[0.0; 3], [0.0, 0.0, 1.0], [0.0; 3]].into(),
                    normals: None,
                },
            ),
        ];
        let normal = |lean: f32, tilt: f32| {
            let weights = [("lean".to_owned(), lean), ("tilt".to_owned(), tilt)].into();
            let out = crate::morph_positions(&mesh, &weights).ok()?;
            Some(Vec3::from(out.normals.expect("normals")[0]))
        };
        let tilted = Vec3::new(-1.0, 0.0, 1.0).normalize();
        let leant = Vec3::from(lean);
        for (weights, expected) in [
            ((0.0, 0.0), Vec3::Z),
            ((0.0, 1.0), tilted),
            ((1.0, 0.0), Vec3::Z + leant),
            ((1.0, 1.0), tilted + leant),
            ((0.5, 1.0), tilted + 0.5 * leant),
        ] {
            let Some(normal) = normal(weights.0, weights.1) else {
                return;
            };
            assert!(
                normal.abs_diff_eq(expected.normalize(), 1e-5),
                "{weights:?}: {normal} vs {expected}"
            );
        }
    }

    #[test]
    fn a_mirrored_skin_matrix_reverses_tangent_handedness() {
        let mirror = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        for (skin, handedness) in [(mirror, -1.0), (Mat4::IDENTITY, 1.0)] {
            for bake in [false, true] {
                let Ok(out) = crate::skin_mesh(&triangle(), &[skin], bake) else {
                    return;
                };
                let tangent = out.attributes["tangent"].as_floats().expect("floats");
                assert_eq!(tangent[..4], [handedness, 0.0, 0.0, handedness]);
            }
        }
    }
}
