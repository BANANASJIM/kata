use super::{Map, jacobian};
use crate::{Error, input};
use glam::{DMat3, DMat4, DQuat};
use kata_kernel::{
    field::polar_rotation,
    field::{rebind, rest_worlds},
};
use kata_model::{PartTree, SemanticPath, Step};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Rest {
    names: Vec<String>,
    parents: Vec<i32>,
    worlds: Vec<[[f64; 4]; 4]>,
    binds: Vec<[[f32; 4]; 4]>,
}

pub fn capture(tree: &PartTree) -> Value {
    let Some(s) = &tree.skeleton else { return Value::Null };
    let worlds: Vec<_> = rest_worlds(s).iter().map(DMat4::to_cols_array_2d).collect();
    json!({"names":&s.names[..],"parents":&s.parents[..],"worlds":worlds,"binds":&s.inverse_binds[..]})
}

pub fn sync(tree: &mut PartTree, _: &SemanticPath, step: &Step) -> Result<Option<String>, Error> {
    if step.stash.is_null() {
        return Ok(None);
    }
    let rest: Rest = serde_json::from_value(step.stash.clone()).map_err(input)?;
    let Some(s) = &tree.skeleton else {
        return Err(input("missing atlas skeleton"));
    };
    if rest.names != s.names[..]
        || rest.parents != s.parents[..]
        || rest.worlds.len() != s.names.len()
        || rest.binds.len() != s.names.len()
    {
        return Err(input("the atlas joint hierarchy changed"));
    }
    let registration = Map::read(step)?;
    let map = registration.function();
    let old: Vec<_> = rest.worlds.iter().map(DMat4::from_cols_array_2d).collect();
    let new: Vec<_> = old
        .iter()
        .map(|&world| {
            let p = world.w_axis.truncate();
            let axes = jacobian(&map, p, registration.fit.probe_m) * DMat3::from_mat4(world);
            DMat4::from_rotation_translation(DQuat::from_mat3(&polar_rotation(axes)), map(p))
        })
        .collect();
    let local: Vec<_> = new
        .iter()
        .zip(s.parents.iter())
        .map(|(&m, &parent)| usize::try_from(parent).map_or(m, |p| new[p].inverse() * m))
        .collect();
    let mut moved = s.clone();
    moved.translations = local.iter().map(|m| m.w_axis.truncate().as_vec3().to_array()).collect();
    moved.rotations = local.iter().map(|m| DQuat::from_mat4(m).as_quat().to_array()).collect();
    moved.scales = vec![[1.; 3]; local.len()].into();
    moved.inverse_binds = rest.binds.into();
    moved.bind_reference = None;
    tree.skeleton = Some(rebind(moved, &old));
    Ok(None)
}
