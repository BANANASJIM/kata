use std::collections::BTreeMap;

use kata_kernel::resample::{Stencil, resample};
use kata_lib::subd;
use kata_model::{Mesh, PartTree, SemanticPath, Step};
use serde_json::{Value, json};

use crate::{Error, input};

pub const FAIR: &str = "subd_fair";
pub const FIT: &str = "subd_fit";
pub const ADAPT: &str = "subd_adapt";

pub fn has_constraints(step: &Step) -> bool {
    matches!(step.op.as_str(), super::structure::BIND | FIT | ADAPT)
}

pub fn check(mesh: &Mesh, step: &Step) -> Result<Option<Value>, Error> {
    if !has_constraints(step) {
        return Ok(None);
    }
    if step.op == super::structure::BIND {
        let binding = super::structure::Binding::read(step)?;
        return binding.guide()?.check(mesh).map(Some).map_err(input);
    }

    let Some(saved) = step.stash.get("constraints") else {
        return Ok(Some(
            json!({"satisfied":null,"groups":{},"unknown":"fit predates saved constraints"}),
        ));
    };
    let rules: subd::Constraints = crate::typed("constraints", saved)?;
    Ok(Some(rules.check(mesh)))
}

pub type Levels = BTreeMap<SemanticPath, u32>;
pub type Sources = BTreeMap<SemanticPath, Source>;

pub struct Source {
    pub cage: Mesh,
    pub basis: subd::Basis,
}

pub fn apply(tree: &mut PartTree, levels: &Levels) -> Result<Sources, Error> {
    let mut sources = Sources::new();
    for (path, &level) in levels {
        let part = tree
            .parts
            .get_mut(path)
            .ok_or_else(|| input(format!("no part {path} for subdivision")))?;
        let (view, basis, _) = evaluate(part, level)?;
        let cage = std::mem::replace(part, view);
        sources.insert(path.clone(), Source { cage, basis });
    }
    Ok(sources)
}

pub fn evaluate(mesh: &Mesh, level: u32) -> Result<(Mesh, subd::Basis, Vec<String>), Error> {
    let eval = subd::evaluate(mesh, level).map_err(input)?;
    let stencil = Stencil {
        placement: None,
        step: u64::from_le_bytes(*b"subdview"),
        origins: Some(
            eval.corners
                .iter()
                .map(|row| row.iter().map(|&(i, _)| i).collect())
                .collect(),
        ),
        rows: eval.rows,
        corners: Some(eval.corners),
        polygon_sizes: Some(vec![4; eval.indices.len() / 2].into()),
        indices: eval.indices,
        parents: eval.parents,
    };
    let sampled = resample(mesh, &stencil).map_err(input)?;
    let mut view = sampled.mesh;
    // Round the f64 limit evaluation only once, exactly as in the fit audit.
    view.positions = eval.positions;
    view.regions = eval.regions;
    for name in [subd::LEVEL_KEY, subd::crease::EDGE_KEY, subd::crease::CORNER_KEY] {
        view.attributes.remove(name);
    }
    view.recipe.clear();
    view.normals = Some(kata_lib::mesh::vertex_normals(&view.positions, &view.indices));
    Ok((view, eval.basis, sampled.dropped))
}
