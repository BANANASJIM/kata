use glam::{Mat3, Vec3};
use kata_model::{Column, Mesh, PartTree};

/// Pull a displacement back through the actual weighted skin matrix.
/// Inverting the individual bones before blending would change the result.
pub fn unskin(tree: &PartTree, mesh: &Mesh, delta: &[Vec3]) -> Result<Column<[f32; 3]>, String> {
    if mesh.positions.len() != delta.len() {
        return Err("give one displacement per vertex".into());
    }
    let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
        return Ok(delta.iter().map(Vec3::to_array).collect());
    };
    let matrices: Vec<_> = super::skinning(tree).into_iter().map(Mat3::from_mat4).collect();
    delta
        .iter()
        .enumerate()
        .map(|(i, &d)| {
            if d == Vec3::ZERO {
                return Ok(d.to_array());
            }
            let mut linear = Mat3::ZERO;
            for (joint, weight) in joints[i].into_iter().zip(weights[i]) {
                linear += matrices[usize::from(joint)] * weight;
            }
            if linear.determinant().abs() <= f32::EPSILON {
                return Err(format!(
                    "vertex {i}: singular skin, change the weights or bake the pose"
                ));
            }
            Ok((linear.inverse() * d).to_array())
        })
        .collect()
}
