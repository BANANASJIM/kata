use std::collections::BTreeMap;

use glam::{Mat4, Vec3};
use kata_model::standard::core_standard;
use kata_model::{
    Column, Mesh, Morph, MorphBind, PartTree, SemanticPath, Skeleton, Values, VectorTransform, smooth_vertex_normals,
};

use crate::field::moved_to;
use crate::lbs::{self, skinned, skinned_normals};
use crate::pose::{NormalPolicy, inverse_binds, skinning};
use crate::surface::shifted;

fn unit_normals(values: &[[f32; 3]]) -> Column<[f32; 3]> {
    values
        .iter()
        .map(|&v| Vec3::from(v).normalize_or_zero().to_array())
        .collect()
}

fn transformed<E>(
    mesh: &Mesh,
    positions: Column<[f32; 3]>,
    vector: impl Fn(&[[f32; 3]]) -> Result<Column<[f32; 3]>, E>,
    normal: impl Fn(&[[f32; 3]]) -> Result<Column<[f32; 3]>, E>,
) -> Result<Mesh, E> {
    let unit = |rows: &[[f32; 3]]| normal(rows).map(|n| unit_normals(&n));
    let normals = mesh.normals.as_deref().map(unit).transpose()?;
    // A delta follows its base normal, whose unit length drops the scale of the skin matrix.
    let normal_delta = |deltas: &Column<[f32; 3]>| {
        let (Some(rest), Some(baked)) = (&mesh.normals, &normals) else {
            return normal(deltas);
        };
        let morphed: Vec<_> = shifted(rest, deltas).map(|n| n.to_array()).collect();
        let turned = unit(&morphed)?;
        Ok(turned
            .iter()
            .zip(baked.iter())
            .map(|(&to, &from)| (Vec3::from(to) - Vec3::from(from)).to_array())
            .collect())
    };
    let morphs = mesh
        .morphs
        .iter()
        .map(|(name, morph)| {
            let morph = Morph {
                positions: vector(&morph.positions)?,
                normals: morph.normals.as_ref().map(normal_delta).transpose()?,
            };
            Ok((name.clone(), morph))
        })
        .collect::<Result<_, E>>()?;
    Ok(Mesh {
        positions,
        normals,
        morphs,
        ..mesh.clone()
    })
}

fn transform_normal_attributes(mesh: &Mesh, out: &mut Mesh, skinning: &[Mat4]) -> Result<(), kata_gpu::Error> {
    let std = core_standard();
    let normal = |values: &[[f32; 3]]| skinned_normals(mesh, values, skinning).map(|n| unit_normals(&n));
    let tangent = |values: &[[f32; 3]]| skinned(mesh, values, skinning, 0.).map(|t| unit_normals(&t));
    for (name, attr) in &mut out.attributes {
        let Some(transform) = std.vector_transform(attr.level, name) else {
            continue;
        };
        let Some(data) = attr.as_floats() else {
            continue;
        };
        match transform {
            VectorTransform::Normal if attr.width == 3 => {
                let values = normal(data.as_chunks::<3>().0)?;
                attr.values = Values::F32(values.as_flattened().into());
            }
            VectorTransform::Tangent if attr.width == 3 => {
                let values = tangent(data.as_chunks::<3>().0)?;
                attr.values = Values::F32(values.as_flattened().into());
            }
            VectorTransform::Tangent if attr.width == 4 => {
                let rows = data.as_chunks::<4>().0;
                let xyz: Vec<[f32; 3]> = rows.iter().map(|&[x, y, z, _]| [x, y, z]).collect();
                let turned = tangent(&xyz)?;
                let combined: Vec<[f32; 4]> = turned
                    .iter()
                    .zip(rows)
                    .zip(lbs::mirrored(mesh, skinning))
                    .map(|((&[x, y, z], &[_, _, _, w]), mirrored)| [x, y, z, if mirrored { -w } else { w }])
                    .collect();
                attr.values = Values::F32(combined.as_flattened().into());
            }
            VectorTransform::Offset if attr.width == 3 => {
                let values = skinned(mesh, data.as_chunks::<3>().0, skinning, 0.)?;
                attr.values = Values::F32(values.as_flattened().into());
            }
            _ => {}
        }
    }
    Ok(())
}

pub fn bake_mesh(mesh: &Mesh, skinning: &[Mat4]) -> Result<Mesh, kata_gpu::Error> {
    bake_mesh_with_normals(mesh, skinning, NormalPolicy::Transform)
}

pub fn bake_mesh_with_normals(mesh: &Mesh, skinning: &[Mat4], normals: NormalPolicy) -> Result<Mesh, kata_gpu::Error> {
    if normals == NormalPolicy::Transform || mesh.indices.is_empty() {
        let mut out = transformed(
            mesh,
            skin_points(mesh, skinning)?,
            |values| skinned(mesh, values, skinning, 0.),
            |values| skinned_normals(mesh, values, skinning),
        )?;
        transform_normal_attributes(mesh, &mut out, skinning)?;
        return Ok(out);
    }
    let positions = skin_points(mesh, skinning)?;
    let base_mesh = Mesh {
        positions: positions.clone(),
        ..mesh.clone()
    };
    let base_normals = smooth_vertex_normals(&base_mesh);
    let morphs = mesh
        .morphs
        .iter()
        .map(|(name, morph)| {
            let morph_positions = skinned(mesh, &morph.positions, skinning, 0.)?;
            let morph_normals = morph.normals.is_some().then(|| {
                let morphed_positions: Column<[f32; 3]> = positions
                    .iter()
                    .zip(morph_positions.iter())
                    .map(|(&p, &d)| (Vec3::from(p) + Vec3::from(d)).to_array())
                    .collect();
                let morphed_mesh = Mesh {
                    positions: morphed_positions,
                    indices: mesh.indices.clone(),
                    polygon_sizes: mesh.polygon_sizes.clone(),
                    ..Mesh::default()
                };
                let morphed_normals = smooth_vertex_normals(&morphed_mesh);
                morphed_normals
                    .iter()
                    .zip(base_normals.iter())
                    .map(|(&mn, &bn)| (Vec3::from(mn) - Vec3::from(bn)).to_array())
                    .collect()
            });
            Ok((
                name.clone(),
                Morph {
                    positions: morph_positions,
                    normals: morph_normals,
                },
            ))
        })
        .collect::<Result<_, kata_gpu::Error>>()?;
    let mut out = Mesh {
        positions,
        normals: Some(base_normals),
        morphs,
        ..mesh.clone()
    };
    transform_normal_attributes(mesh, &mut out, skinning)?;
    Ok(out)
}

pub fn bake(tree: &PartTree) -> Result<PartTree, kata_gpu::Error> {
    bake_with_normals(tree, NormalPolicy::Transform)
}

pub fn bake_with_normals(tree: &PartTree, normals: NormalPolicy) -> Result<PartTree, kata_gpu::Error> {
    let skinning = skinning(tree);
    let parts = tree
        .parts
        .iter()
        .map(|(path, mesh)| {
            if mesh.joints.is_none() || mesh.weights.is_none() {
                return Ok((path.clone(), mesh.clone()));
            }
            Ok((path.clone(), bake_mesh_with_normals(mesh, &skinning, normals)?))
        })
        .collect::<Result<_, kata_gpu::Error>>()?;
    Ok(PartTree {
        parts,
        skeleton: tree.skeleton.as_ref().map(|skeleton| Skeleton {
            bind_reference: None,
            inverse_binds: inverse_binds(skeleton),
            ..skeleton.clone()
        }),
        ..tree.clone()
    })
}

pub fn morphed(path: &SemanticPath, mesh: &Mesh, binds: &[MorphBind]) -> Result<Mesh, kata_gpu::Error> {
    let active: Vec<_> = binds
        .iter()
        .filter(|bind| bind.part == *path)
        .filter_map(|bind| {
            let (_, morph) = mesh.morphs.iter().find(|(name, _)| *name == bind.morph)?;
            Some((bind.weight, morph))
        })
        .collect();
    blend_mesh(mesh, &active)
}

pub fn morph_positions(mesh: &Mesh, weights: &BTreeMap<String, f32>) -> Result<Mesh, kata_gpu::Error> {
    let active: Vec<_> = mesh
        .morphs
        .iter()
        .filter_map(|(name, m)| Some((*weights.get(name)?, m)))
        .collect();
    blend_mesh(mesh, &active)
}

fn blend_mesh(mesh: &Mesh, binds: &[(f32, &Morph)]) -> Result<Mesh, kata_gpu::Error> {
    type Delta = fn(&Morph) -> Option<&Column<[f32; 3]>>;
    let active: Vec<_> = binds.iter().copied().filter(|(weight, _)| *weight != 0.0).collect();
    if active.is_empty() {
        return Ok(mesh.clone());
    }
    let blend = |base: &[[f32; 3]], delta: Delta| {
        let deltas = active
            .iter()
            .filter_map(|&(weight, morph)| Some((weight, delta(morph)?)));
        lbs::morph(base, deltas).map_err(kata_gpu::Error)
    };
    let mut out = moved_to(mesh, blend(&mesh.positions, |morph| Some(&morph.positions))?);
    let authored = active.iter().filter(|(_, morph)| morph.normals.is_some()).count();
    if authored == 0 {
        return Ok(out);
    }
    // Morphs with their own normal deltas add them to normals that only the other morphs turn.
    let turned = if authored == active.len() {
        mesh.normals.clone()
    } else {
        let positions = blend(&mesh.positions, |morph| {
            morph.normals.is_none().then_some(&morph.positions)
        })?;
        moved_to(mesh, positions).normals
    };
    out.normals = turned
        .map(|normals| blend(&normals, |morph| morph.normals.as_ref()).map(|n| unit_normals(&n)))
        .transpose()?;
    Ok(out)
}

pub fn skin_points(mesh: &Mesh, matrices: &[Mat4]) -> Result<Column<[f32; 3]>, kata_gpu::Error> {
    skinned(mesh, &mesh.positions, matrices, 1.)
}

pub fn skin_mesh(mesh: &Mesh, matrices: &[Mat4], bake: bool) -> Result<Mesh, kata_gpu::Error> {
    if bake {
        return bake_mesh(mesh, matrices);
    }
    let normal = |values: &[[f32; 3]]| skinned_normals(mesh, values, matrices).map(|n| unit_normals(&n));
    let mut out = Mesh {
        positions: skin_points(mesh, matrices)?,
        normals: mesh.normals.as_deref().map(normal).transpose()?,
        ..mesh.clone()
    };
    transform_normal_attributes(mesh, &mut out, matrices)?;
    Ok(out)
}
