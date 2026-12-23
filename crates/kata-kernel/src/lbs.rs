use glam::{Mat3, Mat4};
use kata_gpu::compute::{self as gpu, Program};
use kata_model::{Column, Mesh};
use std::sync::OnceLock;

pub const INFLUENCE: &str = "struct Influence { joint:u32, weight:f32 }";
pub fn entries(j: &kata_model::SkinRows<u16>, v: &kata_model::SkinRows<f32>) -> Vec<[u32; 2]> {
    j.values
        .iter()
        .zip(v.values.iter())
        .map(|(&joint, &weight)| [u32::from(joint), weight.to_bits()])
        .collect()
}

fn validated_entries(
    j: &kata_model::SkinRows<u16>,
    v: &kata_model::SkinRows<f32>,
    vertex_count: usize,
    joint_count: usize,
) -> Result<Vec<[u32; 2]>, String> {
    if j.width == 0
        || j.width != v.width
        || j.values.len() != v.values.len()
        || j.values.len() != vertex_count.saturating_mul(j.width)
        || j.len() != vertex_count
    {
        return Err(format!(
            "skin rows ({}x{} joints, {}x{} weights) do not match {vertex_count} vertices",
            j.len(),
            j.width,
            v.len(),
            v.width
        ));
    }
    let mut out = Vec::with_capacity(j.values.len());
    for (vertex, (joints, weights)) in j.iter().zip(v.iter()).enumerate() {
        for (&joint, &weight) in joints.iter().zip(weights.iter()) {
            if usize::from(joint) >= joint_count {
                if weight != 0.0 {
                    return Err(format!(
                        "vertex {vertex} references out-of-range joint {joint} with weight {weight}; \
                         skeleton has {joint_count} joints"
                    ));
                }
                out.push([0, 0.0_f32.to_bits()]);
            } else {
                out.push([u32::from(joint), weight.to_bits()]);
            }
        }
    }
    Ok(out)
}
fn program() -> Result<&'static Program, String> {
    static CACHE: OnceLock<Program> = OnceLock::new();
    Program::shared(&CACHE, source, &["skin", "skin_normal", "pull", "morph"])
}

fn source() -> String {
    gpu::wgsl(&[
        INFLUENCE,
        &format!("const EPSILON = {}f;", f32::EPSILON),
        include_str!("lbs.wgsl"),
    ])
}

fn transform(
    mesh: &Mesh,
    values: &[[f32; 3]],
    matrices: &[Mat4],
    w: f32,
    goals: Option<&[[f32; 4]]>,
    normal: bool,
) -> Result<Column<[f32; 3]>, String> {
    if values.is_empty() {
        return Ok(Column::default());
    }
    let (transforms, skin_entries) = if let (Some(j), Some(v)) = (&mesh.joints, &mesh.weights) {
        let entries = validated_entries(j, v, values.len(), matrices.len())?;
        let transforms = if matrices.is_empty() {
            &[Mat4::IDENTITY][..]
        } else {
            matrices
        };
        (transforms, entries)
    } else {
        (&[Mat4::IDENTITY][..], vec![[0u32, 1f32.to_bits()]; values.len()])
    };
    let ctx = gpu::context()?;
    let rows: Vec<_> = values.iter().map(|&[x, y, z]| [x, y, z, w]).collect();
    let input = ctx.upload(&rows)?;
    let skin = ctx.upload(&skin_entries)?;
    let palette = ctx.upload(&transforms.iter().map(Mat4::to_cols_array).collect::<Vec<_>>())?;
    let out = ctx.array::<[f32; 4]>(rows.len())?;
    let mut bindings = vec![(0, &input), (1, &palette), (2, &out), (5, &skin)];
    let goal;
    let kernel = if let Some(data) = goals {
        goal = ctx.upload(data)?;
        bindings.push((3, &goal));
        "pull"
    } else if normal {
        "skin_normal"
    } else {
        "skin"
    };
    ctx.run(&[program()?.bind(kernel, rows.len(), &bindings)], 1);
    ctx.read::<[f32; 4]>(&out)?
        .into_iter()
        .enumerate()
        .map(|(i, [x, y, z, status])| {
            if goals.is_some() && status != 0. {
                return Err(format!(
                    "vertex {i}: singular skin, change the weights or bake the pose"
                ));
            }
            Ok([x, y, z])
        })
        .collect()
}

pub fn skinned(
    mesh: &Mesh,
    values: &[[f32; 3]],
    matrices: &[Mat4],
    w: f32,
) -> Result<Column<[f32; 3]>, kata_gpu::Error> {
    if mesh.joints.is_none() || mesh.weights.is_none() {
        return Ok(values.into());
    }
    transform(mesh, values, matrices, w, None, false).map_err(kata_gpu::Error)
}

pub fn skinned_normals(
    mesh: &Mesh,
    values: &[[f32; 3]],
    matrices: &[Mat4],
) -> Result<Column<[f32; 3]>, kata_gpu::Error> {
    if mesh.joints.is_none() || mesh.weights.is_none() {
        return Ok(values.into());
    }
    transform(mesh, values, matrices, 0., None, true).map_err(kata_gpu::Error)
}

/// Whether each vertex's blended linear matrix mirrors, which reverses the handedness of its tangent frame.
#[must_use]
pub fn mirrored(mesh: &Mesh, matrices: &[Mat4]) -> Vec<bool> {
    let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
        return vec![false; mesh.positions.len()];
    };
    joints
        .iter()
        .zip(weights.iter())
        .map(|(joints, weights)| {
            let blended = joints
                .iter()
                .zip(weights)
                .filter(|&(_, &weight)| weight != 0.0)
                .fold(Mat3::ZERO, |sum, (&joint, &weight)| {
                    sum + Mat3::from_mat4(matrices[usize::from(joint)]) * weight
                });
            blended.determinant() < 0.0
        })
        .collect()
}

pub fn pull(mesh: &Mesh, matrices: &[Mat4], goals: &[[f32; 4]], relative: bool) -> Result<Column<[f32; 3]>, String> {
    if relative {
        transform(mesh, &vec![[0.; 3]; goals.len()], matrices, 0., Some(goals), false)
    } else {
        transform(mesh, &mesh.positions, matrices, 1., Some(goals), false)
    }
}

pub fn morph<'a>(
    base: &[[f32; 3]],
    deltas: impl Iterator<Item = (f32, &'a Column<[f32; 3]>)>,
) -> Result<Column<[f32; 3]>, String> {
    if base.is_empty() {
        return Ok(Column::default());
    }
    let mut shapes: Vec<_> = base.iter().map(|&[x, y, z]| [x, y, z, 1.]).collect();
    for (weight, delta) in deltas {
        shapes.extend(delta.iter().map(|&[x, y, z]| [x, y, z, weight]));
    }
    let ctx = gpu::context()?;
    let input = ctx.upload(&shapes)?;
    let out = ctx.array::<[f32; 4]>(base.len())?;
    ctx.run(&[program()?.bind("morph", base.len(), &[(2, &out), (4, &input)])], 1);
    Ok(ctx
        .read::<[f32; 4]>(&out)?
        .into_iter()
        .map(|[x, y, z, _]| [x, y, z])
        .collect())
}

#[cfg(test)]
mod tests {
    use glam::Mat4;
    use kata_model::{Mesh, SkinRows};

    #[test]
    fn wgsl_is_valid() {
        kata_gpu::validate_wgsl(&super::source()).expect("WGSL validates");
    }

    #[test]
    fn validated_entries_rejects_mismatch_and_oob_nonzero_and_clamps_zero_oob() {
        let joints = SkinRows {
            values: vec![0_u16, 9, 1, 7].into(),
            width: 2,
        };
        let weights = SkinRows {
            values: vec![1.0_f32, 0.0, 0.5, 0.0].into(),
            width: 2,
        };
        let sanitized = super::validated_entries(&joints, &weights, 2, 2).expect("zero-weight OOB clamped");
        assert_eq!(sanitized[1], [0, 0.0_f32.to_bits()]);
        assert_eq!(sanitized[3], [0, 0.0_f32.to_bits()]);
        assert_eq!(sanitized[2], [1, 0.5_f32.to_bits()]);

        assert!(super::validated_entries(&joints, &weights, 3, 2).is_err());

        let bad_weights = SkinRows {
            values: vec![0.5_f32, 0.5, 1.0, 0.0].into(),
            width: 2,
        };
        assert!(super::validated_entries(&joints, &bad_weights, 2, 2).is_err());

        let mesh = Mesh {
            positions: vec![[0.0; 3]; 2].into(),
            joints: Some(joints),
            weights: Some(bad_weights),
            ..Mesh::default()
        };
        assert!(super::skinned(&mesh, &mesh.positions, &[Mat4::IDENTITY; 2], 1.0).is_err());
        assert!(super::skinned(&mesh, &[[0.0; 3]], &[Mat4::IDENTITY; 10], 1.0).is_err());
    }

    #[test]
    fn blended_skin_normals_stay_orthogonal_to_tangents_and_pull_is_scale_invariant() {
        let joints = SkinRows {
            values: vec![0_u16, 1].into(),
            width: 2,
        };
        let weights = SkinRows {
            values: vec![0.5_f32, 0.5].into(),
            width: 2,
        };
        let mesh = Mesh {
            positions: vec![[0.0, 0.0, 0.0]].into(),
            normals: Some(vec![[1.0, -1.0, 0.0]].into()),
            joints: Some(joints),
            weights: Some(weights),
            ..Mesh::default()
        };
        // Blended linear matrix A = 0.5 * diag(1, 1, 1) + 0.5 * diag(3, 1, 1) = diag(2, 1, 1).
        let mats = [Mat4::IDENTITY, Mat4::from_scale(glam::Vec3::new(3.0, 1.0, 1.0))];
        let Ok(tangents) = super::skinned(&mesh, &[[1.0, 1.0, 0.0]], &mats, 0.0) else {
            return;
        };
        let normals = super::skinned_normals(&mesh, &[[1.0, -1.0, 0.0]], &mats).expect("skinned_normals");
        let t = glam::Vec3::from(tangents[0]).normalize();
        let n = glam::Vec3::from(normals[0]).normalize();
        assert!(
            t.dot(n).abs() < 1e-6,
            "normal {n:?} not orthogonal to tangent {t:?} (dot={})",
            t.dot(n)
        );

        // Uniform 0.001 * I has det = 1e-9 < f32::EPSILON, yet is perfectly well-conditioned.
        let small_mesh = Mesh {
            positions: vec![[1.0, 2.0, 3.0]].into(),
            joints: Some(SkinRows {
                values: vec![0_u16].into(),
                width: 1,
            }),
            weights: Some(SkinRows {
                values: vec![1.0_f32].into(),
                width: 1,
            }),
            ..Mesh::default()
        };
        let small_mat = [Mat4::from_scale(glam::Vec3::splat(0.001))];
        let pulled = super::pull(&small_mesh, &small_mat, &[[0.002, 0.004, 0.006, 1.0]], true)
            .expect("uniform 0.001 scale must not be rejected as singular");
        assert!((pulled[0][0] - 2.0).abs() < 1e-3, "pulled={:?}", pulled[0]);
        assert!((pulled[0][1] - 4.0).abs() < 1e-3, "pulled={:?}", pulled[0]);
        assert!((pulled[0][2] - 6.0).abs() < 1e-3, "pulled={:?}", pulled[0]);
    }
}
