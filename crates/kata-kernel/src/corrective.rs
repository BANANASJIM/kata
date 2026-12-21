use glam::Vec3;
use kata_model::{Column, Mesh, PartTree};

pub fn unskin(tree: &PartTree, mesh: &Mesh, delta: &[Vec3]) -> Result<Column<[f32; 3]>, String> {
    if mesh.positions.len() != delta.len() {
        return Err("give one displacement per vertex".into());
    }
    let goals: Vec<_> = delta.iter().map(|d| d.extend(1.).to_array()).collect();
    super::lbs::pull(mesh, &super::skinning(tree), &goals, true)
}

pub fn residual(
    matrices: &[glam::Mat4],
    mesh: &Mesh,
    positions: &[[f32; 3]],
    mask: Option<&[f32]>,
) -> Result<Column<[f32; 3]>, String> {
    if positions.len() != mesh.positions.len() {
        return Err(format!(
            "positions length ({}) must match mesh vertex count ({})",
            positions.len(),
            mesh.positions.len()
        ));
    }
    if let Some(m) = mask
        && m.len() != positions.len()
    {
        return Err(format!(
            "mask length ({}) must match vertex count ({})",
            m.len(),
            positions.len()
        ));
    }
    let goals: Vec<_> = positions
        .iter()
        .enumerate()
        .map(|(i, &[x, y, z])| [x, y, z, mask.map_or(1., |m| m[i])])
        .collect();
    super::lbs::pull(mesh, matrices, &goals, false)
}

#[cfg(test)]
mod tests {
    use super::residual;
    use glam::Mat4;
    use kata_model::Mesh;

    #[test]
    fn residual_rejects_mismatched_positions_or_mask() {
        let mesh = Mesh {
            positions: vec![[0.0; 3]; 3].into(),
            ..Mesh::default()
        };
        assert!(residual(&[Mat4::IDENTITY], &mesh, &[[0.0; 3]; 2], None).is_err());
        assert!(residual(&[Mat4::IDENTITY], &mesh, &[[0.0; 3]; 3], Some(&[1.0; 2])).is_err());
    }
}
