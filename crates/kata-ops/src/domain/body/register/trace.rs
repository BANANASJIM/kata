//! Transport one declaration of anatomical sites through the rest of its registration chain.
use super::{Fit, Map, Point, Site, follow};
use crate::recipe::replay;
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, parse, part};
use kata_model::{JSON_TY, OpSpec, PartTree, Ty};
use serde_json::json;
use std::collections::BTreeMap;

pub const SPEC: OpSpec = op(
    "anatomy_trace",
    "Read paths_m and anchors_m declared in one anatomy_register or anatomy_warp step after applying its map and all \
     later registrations and followers on that part, including their fields. Later declarations \
     with the same names do not replace these sites. Vertex anchors use final point IDs. \
     Inspect steps, frozen and unmapped. Frozen maps use their declared parameters and unrelated \
     edits have no map for interior points, so free sites can differ from the saved geometry. \
     Pure query, in metres.",
    &[
        CHARACTER,
        PATH,
        param(
            "step",
            "Name of the anatomy_register or anatomy_warp step containing the paths and anchors.",
        )
        .of(Ty::Str),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part", "unknown_name", "bundled_data"]);

type Named<T> = BTreeMap<String, T>;

pub(super) fn points(fit: &Fit) -> impl Iterator<Item = Point> {
    let anchors = fit.anchors.values().filter_map(|site| match site {
        Site::World(p) => Some(p),
        Site::Vertex { .. } => None,
    });
    anchors.chain(fit.paths.values().flatten()).copied()
}

pub(super) fn collect(
    fit: &Fit,
    ids: &[u64],
    vertices: &[Point],
    mut mapped: &[Point],
) -> Result<(Named<Point>, Named<Vec<Point>>), Error> {
    let mut anchors = Named::new();
    for (name, site) in &fit.anchors {
        let point = match site {
            Site::World(_) => *mapped.split_off_first().expect("one sample per free anchor"),
            Site::Vertex { point_id } => {
                let i = ids
                    .iter()
                    .position(|v| v == point_id)
                    .ok_or_else(|| input(format!("missing anchor point ID {point_id}")))?;
                vertices[i]
            }
        };
        anchors.insert(name.clone(), point);
    }
    let mut paths = Named::new();
    for (name, row) in &fit.paths {
        let (head, tail) = mapped.split_at(row.len());
        paths.insert(name.clone(), head.to_vec());
        mapped = tail;
    }
    Ok((anchors, paths))
}

pub fn run_trace(args: &Args<'_>) -> Result<Out, Error> {
    Ok(Out::json(&read(
        args.character("character")?,
        args.str("path")?,
        args.str("step")?,
    )?))
}

pub(in crate::domain::body) fn read(tree: &PartTree, path: &str, name: &str) -> Result<serde_json::Value, Error> {
    let mesh = part(tree, path)?;
    let start = replay::find(mesh, path, name)?;
    let source = &mesh.recipe[start];
    if !super::declares_fit(&source.op) {
        return Err(input("select an anatomy_register or anatomy_warp step"));
    }
    let fit = super::fit_of(source)?;
    let mut sites: Vec<_> = points(&fit).collect();
    let mut steps = Vec::new();
    let mut frozen = Vec::new();
    let mut unmapped = Vec::new();
    for (index, step) in mesh.recipe.iter().enumerate().skip(start) {
        let name = step.name(index);
        if !step.freeze.is_off() {
            frozen.push(name.clone());
        }
        let registration = if super::declares_fit(&step.op) {
            Map::read(step)?
        } else if step.op == follow::SPEC.name {
            follow::resolve(tree, &parse(path)?, step)?
        } else {
            unmapped.push(name);
            continue;
        };
        steps.push(name);
        if !sites.is_empty() {
            registration.sample(&mut sites)?;
        }
    }
    let (anchors, paths) = collect(&fit, &mesh.point_keys(), &mesh.positions, &sites)?;
    Ok(json!({
        "steps": steps, "frozen": frozen, "unmapped": unmapped, "anchors_m": anchors, "paths_m": paths
    }))
}
