use crate::recipe::{
    JOINT_POSE, expression, layer,
    replay::{self, Ran, Replay, Replayed, articulation, timeline},
};
use crate::{Error, input, part, typed};
use kata_model::{Freeze, Mesh, PartTree, SemanticPath, Step};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub const REPLAY: Replay = Replay {
    revised: Some(revised),
    freeze_error: Some(
        "A joint pose moves its members together. Revise transforms on the driver or start a different selection.",
    ),
    ..Replay::new(JOINT_POSE, run)
};

fn selection(params: &Value) -> Result<BTreeSet<SemanticPath>, Error> {
    let objects: BTreeMap<String, Vec<SemanticPath>> = typed("objects", &params["objects"])?;
    let skin: Vec<SemanticPath> = typed("skin", &params["skin"])?;
    let mut paths = BTreeSet::new();
    for name in objects.keys() {
        if params["joints"].get(name).is_none() {
            return Err(input(format!("unknown joint {name} in objects")));
        }
    }
    for path in objects.into_values().flatten().chain(skin) {
        if !paths.insert(path.clone()) {
            return Err(input(format!("assign {path} just once across objects and skin")));
        }
    }
    Ok(paths)
}

fn revised(prior: &Step, next: &mut Step, _: Option<&Freeze>) -> Result<(), Error> {
    if let Some(driver) = prior.reads.first() {
        return Err(input(format!("revise the shared joint pose on {driver}")));
    }
    for (name, empty) in [("transforms", json!({})), ("targets", json!([]))] {
        if next.params.get(name).is_none() {
            next.params[name] = empty;
        }
    }
    if selection(&next.params)? != typed("members", &prior.stash["members"])? {
        return Err(input(
            "keep the same set of direct parts when reassigning joints, or start another pose",
        ));
    }

    Ok(())
}

pub(super) fn matrix(solution: &Value, name: &str) -> Result<glam::Mat4, Error> {
    let raw = solution["matrices"]
        .get(name)
        .ok_or_else(|| input(format!("supply a joint frame for {name}")))?;
    Ok(kata_kernel::matrix(&typed("joint matrix", raw)?))
}

pub(super) fn skin_matrix(stash: &Value, name: &str) -> Result<glam::Mat4, Error> {
    match stash["palette"].get(name) {
        Some(v) => Ok(kata_kernel::matrix(&typed("skin motion", v)?)),
        None => matrix(&stash["solution"], name),
    }
}

fn weighted(tree: &PartTree, path: &SemanticPath, mesh: &Mesh, stash: &Value) -> Result<Mesh, Error> {
    let Some(sk) = &tree.skeleton else {
        return Err(input(format!("skin on {path} needs a skeleton")));
    };
    let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
        return Err(input(format!(
            "{path} needs skin weights, or assign it to a joint in objects"
        )));
    };
    crate::validate::check_skin(path, mesh, Some(sk))?;
    let palette = sk
        .names
        .iter()
        .map(|name| skin_matrix(stash, name))
        .collect::<Result<Vec<_>, _>>()?;
    if joints
        .values
        .iter()
        .zip(weights.values.iter())
        .all(|(&joint, &w)| w == 0. || palette[usize::from(joint)] == glam::Mat4::IDENTITY)
    {
        return Ok(mesh.clone());
    }
    Ok(kata_kernel::bake_mesh(
        mesh,
        &palette,
        &kata_kernel::normal_matrices(&palette),
    )?)
}

pub(super) fn object<'a>(owner: &'a Step, path: &SemanticPath) -> Result<Option<&'a str>, Error> {
    let objects = owner.params["objects"]
        .as_object()
        .ok_or_else(|| input("expected joint to paths in objects"))?;
    let name = objects.iter().find(|(_, paths)| {
        paths
            .as_array()
            .is_some_and(|list| list.iter().any(|p| p == path.as_str()))
    });
    Ok(name.map(|(joint, _)| joint.as_str()))
}

fn apply(tree: &PartTree, path: &SemanticPath, mesh: &Mesh, owner: &Step) -> Result<Mesh, Error> {
    if layer::active(mesh).is_some() {
        return Err(input(format!(
            "pose the driver of bound layer {path} or detach it first"
        )));
    }
    let mut moved = if let Some(name) = object(owner, path)? {
        kata_kernel::affine_mesh(mesh, matrix(&owner.stash["solution"], name)?)
    } else {
        weighted(tree, path, mesh, &owner.stash)?
    };
    expression::refresh_mesh(&mut moved)?;
    Ok(moved)
}

fn run(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let owner = replay::members::owner(tree, step)?;
    let mut mesh = tree.parts[path].clone();
    // A native file can add skin columns directly to a generated mesh. The
    // geometry recipe then reconstructs the same rows without their binding.
    if mesh.joints.is_none()
        && let Some(saved) = step.output.as_deref().filter(|m| m.joints.is_some())
    {
        if saved.point_keys() != mesh.point_keys() || saved.indices != mesh.indices {
            return Err(input(format!(
                "the saved skin of {path} needs its original sampling. Supply weights on the new mesh"
            )));
        }
        mesh.joints.clone_from(&saved.joints);
        mesh.weights.clone_from(&saved.weights);
    }
    let mut ran = Ran::from(apply(tree, path, &mesh, owner)?);
    if step.reads.is_empty() {
        ran.notes = json!({"solution": owner.stash["solution"]});
        if let Some(warnings) = owner.stash["solution"].get("warnings") {
            ran.notes["warnings"] = warnings.clone();
        }
    }
    Ok(ran)
}

pub(super) fn install(tree: &PartTree, params: Value) -> Result<(PartTree, Replayed, SemanticPath), Error> {
    let paths = selection(&params)?;
    for path in &paths {
        part(tree, path.as_str())?;
    }
    let driver = replay::ordered(tree, &tree.parts.keys().cloned().collect())?
        .into_iter()
        .find(|path| paths.contains(path))
        .ok_or_else(|| input("assign parts in objects or select weighted parts in skin"))?;
    let at = timeline::next(tree);
    let mut value = tree.clone();
    let mut root = Step::new(JOINT_POSE, params);
    root.stash = json!({"members":paths});
    articulation::capture(tree, &mut root)?;
    articulation::rig::advance(&mut value, &root)?;
    for path in &paths {
        let before = &tree.parts[path];
        let mut mesh = apply(tree, path, before, &root)?;
        let mut step = if path == &driver {
            root.clone()
        } else {
            let mut member = Step::new(JOINT_POSE, json!({}));
            member.reads.push(driver.clone());
            member
        };
        step.stash["transform"] = json!(at);
        step.stash["part"] = json!(path);
        if before.joints.is_some()
            && !before.recipe.is_empty()
            && !before
                .recipe
                .iter()
                .any(|s| s.stash.get("skin").is_some() || s.output.as_ref().is_some_and(|m| m.joints.is_some()))
        {
            step.output = Some(Arc::new(mesh.bare()));
        }
        timeline::stamp(before, &mut mesh, step, at);
        value.parts.insert(path.clone(), mesh);
    }
    let mut report = Replayed::default();
    if let Some(warnings) = root.stash["solution"].get("warnings") {
        report.warnings = typed("warnings", warnings)?;
    }
    let value = timeline::Placements::default().advance(tree, value, paths, &mut report)?;
    Ok((value, report, driver))
}
