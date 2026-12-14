use std::collections::BTreeMap;
use std::sync::Arc;

use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};

use super::{plan::Plan, row, strip};
use crate::core::structure::{self, Binding};
use crate::recipe::{
    edit,
    replay::{self, Parameter, Ran, Replayed},
};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, typed};

pub(super) const BIND: OpSpec = op(
    structure::BIND,
    "Bind a named curve to a directed cage chain. Refit only its cage points to paired limit samples on each replay. \
     Revise curve or divisions before hand layers. Edited stations stay in the chain across density changes. \
     replay.notes[path:name] reports stations, marks and fit before hand edits. constraints measures the final mesh.",
    &[
        CHARACTER,
        PATH,
        param("name", "Unique recipe step name.").of(Ty::Str),
        param("vertices", "Ordered cage vertex indices in one UV island. Omit the closing duplicate.")
            .of(Ty::List(&Ty::Int))
            .unit("vertex index"),
        param("curve", "Directed Curve in bind space, e.g. curve_fit output field curve.")
            .of(Ty::Object("Curve"))
            .unit("m"),
        param(
            "settings",
            "{t: material parameters per input vertex (default chord), marks: {name: offset into vertices}, \
             pins: mark names fixed at original cage positions, plane: {origin, normal} on all cage stations including splits, \
             divisions: segments per input edge, level: limit sample subdivision, tolerance_m: paired limit tolerance}. \
             Fixed pins take precedence over the plane. Conflicts are measured.",
        )
        .of(Ty::Object("CurveBinding"))
        .keyword()
        .optional(),
    ],
    &["<path>/*", "<parts reading path>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "bound = kata.curve_bind(character, path, 'ridge', vertices, fit['curve'])\ndense = kata.revise(bound, path, 'ridge', {'divisions': 2})",
]);

pub(super) fn run_bind(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let mesh = crate::part(tree, path)?;
    let name = args.str("name")?;
    let step = structure::bind(
        mesh,
        name,
        &args.json::<Vec<usize>>("vertices")?,
        &args.json("curve")?,
        args.json_opt("settings")?.unwrap_or_else(|| json!({})),
    )?;
    let path = crate::parse(path)?;
    let mut work = tree.clone();
    edit::checkpoint(&mut work.parts.get_mut(&path).expect("part").recipe, mesh);
    let mut report = Replayed::default();
    let value = replay::replay(
        &work,
        &path,
        work.parts[&path].recipe.len(),
        &[Arc::new(step)],
        &mut report,
    )?;
    let mut receipt = Receipt::new(BIND.name, tree, &value).with("step", name);
    report.annotate(&mut receipt);
    Ok(Out::edit(receipt.into_edit(value)))
}

fn refine(mesh: &Mesh, binding: &Binding) -> Result<(Mesh, Vec<u32>, Value), Error> {
    let closed = binding.rules.curve.closed;
    let mut plan = Plan::new(mesh, structure::BIND);
    let indices: BTreeMap<_, _> = plan.ids.iter().copied().zip(0u32..).collect();
    let vertices: Vec<_> = binding
        .source
        .ids
        .iter()
        .map(|id| {
            indices
                .get(id)
                .copied()
                .ok_or_else(|| input(format!("missing curve point {id}")))
        })
        .collect::<Result<_, _>>()?;
    let edges = strip::chain(&vertices, closed).map_err(input)?;
    row::validate(&plan, &edges).map_err(input)?;
    if binding.stations.len() == vertices.len() {
        return Ok((mesh.clone(), vertices, json!([])));
    }
    let samples = binding
        .stations
        .iter()
        .map(|s| {
            if s.fraction() == 0. {
                return vertices[s.edge()];
            }
            let vertex = plan.split(edges[s.edge()], s.fraction() as f32, 0);
            plan.ids[vertex as usize] = s.id;
            vertex
        })
        .collect();
    row::rebuild(&mut plan, edges, samples, closed, None).map_err(input)?;
    let (mesh, mut details) = plan.finish().map_err(input)?;
    Ok((
        mesh,
        typed("row", &details["row"])?,
        details["omitted_attributes"].take(),
    ))
}

pub(super) fn replay(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let binding = Binding::read(step)?;
    let (mut mesh, vertices, dropped) = refine(&tree.parts[path], &binding)?;
    let mut notes = binding.report(&vertices);
    notes["fit"] = binding.guide()?.fit(&mut mesh).map_err(input)?;
    notes["omitted_attributes"] = dropped;
    Ok(Ran {
        mesh,
        notes,
        params: Some(json!(binding.rules)),
    })
}

pub(super) fn parameters(step: &Step, support: &[(u64, f64)], _: &[&str]) -> Result<Vec<Parameter>, Error> {
    let binding = Binding::read(step)?;
    let curve = &binding.rules.curve;
    let path = curve.path().map_err(input)?;
    let strongest = support
        .iter()
        .filter_map(|&(id, w)| binding.stations.iter().find(|s| s.id == id).map(|s| (s.t, w.abs())))
        .max_by(|a, b| a.1.total_cmp(&b.1));
    let mut params = Vec::new();
    if let Some((t, _)) = strongest {
        for (i, w) in path.row(t) {
            if w != 0. {
                let name = curve.order[i].replace('~', "~0").replace('/', "~1");
                for axis in 0..3 {
                    params.push(Parameter {
                        pointer: format!("/curve/controls/{name}/{axis}"),
                        unit: "m",
                    });
                }
            }
        }
    }
    Ok(params)
}
