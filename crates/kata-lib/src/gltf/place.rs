//! Node transforms of meshes without a skin, baked into the mesh because Kata parts have no node.
use glam::{Mat3, Mat4, Vec3};
use gltf::Document;
use kata_model::standard::core_standard;
use kata_model::{Column, Mesh, Values, VectorTransform};

use super::Error;

pub(super) fn parents(document: &Document) -> Vec<Option<usize>> {
    let mut parents = vec![None; document.nodes().len()];
    for node in document.nodes() {
        for child in node.children() {
            parents[child.index()] = Some(node.index());
        }
    }
    parents
}

/// A node and the nodes above it, nearest first.
pub(super) fn lineage(parents: &[Option<usize>], node: usize) -> Result<Vec<usize>, Error> {
    let mut line = vec![node];
    while let Some(above) = parents[line[line.len() - 1]] {
        if line.len() == parents.len() {
            return Err(Error::Unsupported(format!(
                "the nodes above node {node} form a cycle; glTF nodes form trees"
            )));
        }
        line.push(above);
    }
    Ok(line)
}

pub(super) fn place(mesh: &mut Mesh, world: Mat4) {
    if world == Mat4::IDENTITY {
        return;
    }
    let linear = Mat3::from_mat4(world);
    let mirrored = linear.determinant() < 0.0;
    let normal_matrix = cofactor(linear) * if mirrored { -1.0 } else { 1.0 };
    let turned = |v: Vec3| (normal_matrix * v).normalize_or_zero();
    let rest = mesh.normals.take();
    let normals: Option<Column<[f32; 3]>> = rest
        .as_ref()
        .map(|rows| rows.iter().map(|&n| turned(n.into()).to_array()).collect());
    for (_, morph) in &mut mesh.morphs {
        morph.positions = morph
            .positions
            .iter()
            .map(|&d| (linear * Vec3::from(d)).to_array())
            .collect();
        if let Some(deltas) = &mut morph.normals {
            *deltas = deltas
                .iter()
                .enumerate()
                .map(|(v, &delta)| {
                    let delta = Vec3::from(delta);
                    let moved = match (&rest, &normals) {
                        (Some(rest), Some(normals)) => turned(Vec3::from(rest[v]) + delta) - Vec3::from(normals[v]),
                        // Without a normal to turn, a delta keeps its own length.
                        _ => turned(delta) * delta.length(),
                    };
                    moved.to_array()
                })
                .collect();
        }
    }
    mesh.normals = normals;
    mesh.positions = mesh
        .positions
        .iter()
        .map(|&p| world.transform_point3(p.into()).to_array())
        .collect();
    for (name, attribute) in &mut mesh.attributes {
        let (Some(transform), Values::F32(values), 3 | 4) = (
            core_standard().vector_transform(attribute.level, name),
            &mut attribute.values,
            attribute.width,
        ) else {
            continue;
        };
        let mut rows = values.to_vec();
        for row in rows.chunks_exact_mut(attribute.width) {
            let v = Vec3::from_slice(row);
            let v = match transform {
                VectorTransform::Normal => turned(v),
                VectorTransform::Tangent => (linear * v).normalize_or_zero(),
                VectorTransform::Offset => linear * v,
            };
            row[..3].copy_from_slice(&v.to_array());
            if mirrored && let Some(handedness) = row.get_mut(3) {
                *handedness = -*handedness;
            }
        }
        *values = rows.into();
    }
    if mirrored {
        mesh.indices = mesh.indices.iter().map(|&[a, b, c]| [a, c, b]).collect();
    }
}

/// The inverse transpose times the determinant, which a flattening transform also has.
fn cofactor(m: Mat3) -> Mat3 {
    Mat3::from_cols(
        m.y_axis.cross(m.z_axis),
        m.z_axis.cross(m.x_axis),
        m.x_axis.cross(m.y_axis),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_model::Morph;

    #[test]
    fn morph_normals_turn_with_and_without_base_normals() {
        let world = Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2) * Mat4::from_scale(Vec3::splat(10.0));
        for normals in [None, Some(vec![[0.0, 0.0, 1.0]].into())] {
            let mut mesh = Mesh {
                positions: vec![[0.0; 3]].into(),
                normals,
                morphs: vec![(
                    "lean".into(),
                    Morph {
                        positions: vec![[0.0; 3]].into(),
                        normals: Some(vec![[0.0, 0.6, -0.2]].into()),
                    },
                )],
                ..Mesh::default()
            };
            place(&mut mesh, world);
            let delta = Vec3::from(mesh.morphs[0].1.normals.as_ref().expect("deltas")[0]);
            assert!(
                delta.abs_diff_eq(Vec3::new(0.0, 0.2, 0.6), 1e-5),
                "{:?}: {delta}",
                mesh.normals
            );
        }
    }
}
