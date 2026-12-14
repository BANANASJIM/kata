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
    tree: &PartTree,
    mesh: &Mesh,
    positions: &[[f32; 3]],
    mask: Option<&[f32]>,
) -> Result<Column<[f32; 3]>, String> {
    let goals: Vec<_> = positions
        .iter()
        .enumerate()
        .map(|(i, &[x, y, z])| [x, y, z, mask.map_or(1., |m| m[i])])
        .collect();
    super::lbs::pull(mesh, &super::skinning(tree), &goals, false)
}
