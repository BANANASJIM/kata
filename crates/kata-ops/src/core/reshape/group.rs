//! An explicit static field has one owner. Members evaluate the same field on their
//! own input, never on another member's already transformed coordinates.
use super::{ControlSet, FieldSpec, Request, TOOLS, record};
use crate::recipe::{
    DEFORM, edit, expression, layer,
    replay::{self, Ran},
};
use crate::{Error, input, part};
use kata_model::{PartTree, SemanticPath, Step};
use serde_json::{Value, json};
use std::{collections::BTreeSet, sync::Arc};

pub fn selection(tree: &PartTree, field: &FieldSpec) -> Result<BTreeSet<SemanticPath>, Error> {
    let mut paths: BTreeSet<_> = field.parts.as_ref().map_or_else(
        || tree.parts.keys().cloned().collect(),
        |parts| parts.iter().cloned().collect(),
    );
    paths.retain(|path| {
        field
            .terms
            .iter()
            .any(|t| t.parts.as_ref().is_none_or(|p| p.contains(path)))
    });
    paths.extend(field.fixed.iter().cloned());
    for path in &paths {
        part(tree, path.as_str())?;
    }
    Ok(paths)
}

pub fn stamp(tree: &PartTree, edited: &mut PartTree, request: &Request, set: &ControlSet) -> Result<bool, Error> {
    let Some(field) = request.field else { return Ok(false) };
    if request.displacements.is_some()
        || request.controls.is_some()
        || !field.joints.as_ref().is_some_and(Vec::is_empty)
        || field.rigid.as_ref().is_some_and(|r| !r.is_empty())
        || (field.rigid.is_none() && !tree.relations.rigid_attachments.is_empty())
    {
        if !field.fixed.is_empty() {
            return Err(input(
                "fixed requires a static field with joints=[], no rigid groups, controls, layers or displacements",
            ));
        }
        return Ok(false);
    }
    let paths = selection(tree, field)?;
    if paths.len() < 2 || paths.iter().any(|p| layer::active(&tree.parts[p]).is_some()) {
        return Ok(false);
    }
    let mut refs = Vec::new();
    for t in &field.terms {
        t.collect_parts(&mut refs);
    }
    let order = replay::ordered(tree, tree.parts.keys().cloned().collect())?;
    let driver = order.iter().find(|p| paths.contains(*p)).expect("nonempty selection");
    if refs.iter().any(|p| paths.contains(p) && p != driver) {
        return Err(input(format!(
            "Use a pivot outside the group or on its first support {driver}"
        )));
    }
    let group = tree
        .parts
        .values()
        .flat_map(|m| &m.recipe)
        .filter_map(|s| s.stash["transform"].as_u64())
        .max()
        .unwrap_or_default()
        + 1;
    for path in &paths {
        let before = &tree.parts[path];
        let mesh = edited.parts.get_mut(path).expect("selected");
        let mut step = Step::new(DEFORM, json!({}));
        step.version = record::REPLAY.version;
        if path == driver {
            step.params = record::params(request, set, None);
            step.stash["members"] = json!(paths);
            step.stash["local"] = json!(refs.contains(path));
        } else {
            step.reads.push(driver.clone());
        }
        step.stash["transform"] = json!(group);
        step.stash["part"] = json!(path);
        step.before = Some(Arc::new(before.bare()));
        mesh.recipe.clone_from(&before.recipe);
        edit::checkpoint(&mut mesh.recipe, before);
        mesh.recipe.push(Arc::new(step));
    }
    Ok(true)
}

pub fn run(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let mut view = std::borrow::Cow::Borrowed(tree);
    let owner = if let Some(driver) = step.reads.first() {
        if step.params != json!({}) {
            return Err(input(format!("revise the shared deform on {driver}")));
        }
        let mesh = part(tree, driver.as_str())?;
        let (i, source) = mesh
            .recipe
            .iter()
            .enumerate()
            .find(|(_, s)| s.op == DEFORM && s.stash["transform"] == step.stash["transform"])
            .ok_or_else(|| input(format!("missing shared deform on {driver}")))?;
        if source.stash["local"] == true {
            let before = replay::rewind(tree, driver, i, &mut replay::Replayed::default())?;
            view.to_mut().parts.insert(driver.clone(), before);
        }
        source.as_ref()
    } else {
        step
    };
    let mut field: FieldSpec = crate::typed("field", &owner.params["field"])?;
    if !field.joints.as_ref().is_some_and(Vec::is_empty)
        || field.rigid.as_ref().is_some_and(|g| !g.is_empty())
        || !owner.params["controls"].is_null()
        || !owner.params["displacements"].is_null()
    {
        return Err(input("shared deforms take a static field with joints=[]"));
    }
    if field.fixed.contains(path) {
        return Ok(Ran::from(tree.parts[path].clone()));
    }
    field.parts = Some(vec![path.clone()]);
    let set = super::control_set(crate::typed("control_set", &owner.params["control_set"])?)?;
    let mapping: Option<kata_model::Mapping> = crate::typed("mapping", &owner.params["mapping"])?;
    let resolved = kata_kernel::spec::resolve(
        &view,
        &field,
        &mapping.as_ref().unwrap_or(&tree.mapping).bones,
        set.tolerance,
    )
    .map_err(input)?;
    let mut value =
        kata_kernel::field::apply(&view, &resolved, TOOLS, &mut kata_kernel::field::Diagnostics::default())?;
    let mut mesh = value.parts.remove(path).expect("member");
    expression::refresh_mesh(&mut mesh)?;
    Ok(Ran::from(mesh))
}

pub fn describe(tree: &PartTree, changed: &PartTree, field: &FieldSpec) -> Result<Value, Error> {
    let paths = selection(tree, field)?;
    let mut result = replay::members::selection(tree, changed, &paths, &field.fixed);
    if let Some((path, i, step)) = changed.parts.iter().find_map(|(p, m)| {
        let i = m.recipe.len().checked_sub(1)?;
        let step = &m.recipe[i];
        (step.stash.get("members").is_some() && tree.parts[p].recipe.len() < m.recipe.len()).then_some((p, i, step))
    }) {
        result["driver"] = json!(path);
        result["step"] = json!(step.name(i));
    }
    Ok(result)
}

pub fn revised(prior: &Step, next: &mut Step, freeze: Option<&kata_model::Freeze>) -> Result<(), Error> {
    if prior.stash.get("transform").is_none() {
        return Ok(());
    }
    if freeze.is_some_and(|state| !state.is_off()) {
        return Err(input(
            "use field.fixed on the shared deform instead of freezing one member",
        ));
    }
    if let Some(owner) = prior.reads.first() {
        return Err(input(format!("revise the shared deform on {owner}")));
    }
    let before = &prior.params["field"];
    let after = &next.params["field"];
    if before["parts"] != after["parts"] {
        return Err(input(
            "keep the recorded selection or start another field for a different set of parts",
        ));
    }
    let field: FieldSpec = crate::typed("field", after)?;
    let members: BTreeSet<SemanticPath> = crate::typed("members", &prior.stash["members"])?;
    if field.fixed.iter().any(|p| !members.contains(p)) {
        return Err(input("fixed must name members of this step"));
    }
    let mut refs = Vec::new();
    for term in &field.terms {
        term.collect_parts(&mut refs);
    }
    let owner: SemanticPath = crate::typed("driver", &prior.stash["part"])?;
    if refs.iter().any(|p| members.contains(p) && p != &owner) {
        return Err(input(format!(
            "use a pivot outside this group or on its driver {owner}"
        )));
    }
    next.stash["local"] = json!(refs.contains(&owner));
    Ok(())
}
