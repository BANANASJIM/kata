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
        if let (Some(deltas), Some(rest), Some(normals)) = (&mut morph.normals, &rest, &normals) {
            *deltas = deltas
                .iter()
                .zip(rest.iter())
                .zip(normals.iter())
                .map(|((&d, &n), &now)| (turned(Vec3::from(n) + Vec3::from(d)) - Vec3::from(now)).to_array())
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
