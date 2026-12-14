//! Resolve named design curves for construction and trace the same links back for review.
use std::collections::BTreeMap;

use kata_lib::subd::patch::{Patch, lining, station};
use kata_model::{Mesh, PartTree, SemanticPath, Step};
use serde::Deserialize;
use serde_json::Value;

use crate::{Error, input, parse, part, recipe::replay, typed};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Link {
    path: String,
    step: String,
    curve: Option<String>,
}

pub struct Source {
    pub path: SemanticPath,
    pub index: usize,
    pub prefix: String,
}

pub fn prefix(name: &str) -> String {
    format!("/patch/curves/{}", replay::escape(name))
}

pub fn resolve(tree: &PartTree, target: &SemanticPath, raw: &mut Value) -> Result<BTreeMap<String, Source>, Error> {
    let mut sources = BTreeMap::new();
    if let Some(curves) = raw.get_mut("curves").and_then(Value::as_object_mut) {
        for (key, curve) in curves.iter_mut().filter(|(_, c)| c.get("path").is_some()) {
            let link: Link = typed("curve reference", curve)?;
            let path = parse(&link.path)?;
            if path == *target {
                return Err(input("a patch cannot read itself"));
            }
            let mesh = part(tree, &link.path)?;
            let index = replay::find(mesh, &link.path, &link.step)?;
            let source = &mesh.recipe[index];
            let pointer = match link.curve {
                Some(name) => prefix(&name),
                None if source.op == super::structure::BIND => "/curve".into(),
                None => return Err(input("name a curve_bind step or a patch step and its local curve")),
            };
            *curve = source
                .params
                .pointer(&pointer)
                .filter(|c| c["controls"].is_object())
                .ok_or_else(|| input(format!("missing local curve at {}:{}{pointer}", path, link.step)))?
                .clone();
            sources.insert(
                prefix(key),
                Source {
                    path,
                    index,
                    prefix: pointer,
                },
            );
        }
    }
    Ok(sources)
}

pub fn material(patch: &Value, support: &[(u64, f64)]) -> Option<[f64; 2]> {
    let weight: BTreeMap<_, _> = support.iter().copied().collect();
    let mut found = None;
    for v in patch["rows"].as_array()? {
        for u in patch["columns"].as_array()? {
            let uv = [u.as_f64()?, v.as_f64()?];
            let id = station(uv[0], uv[1]);
            for key in [id, lining(id)] {
                if let Some(w) = weight.get(&key)
                    && found.is_none_or(|(_, best)| w.abs() > best)
                {
                    found = Some((uv, w.abs()));
                }
            }
        }
    }
    found.map(|(uv, _)| uv)
}

pub fn generator(cage: &Mesh) -> Result<&Step, Error> {
    cage.recipe
        .iter()
        .find(|s| s.params["patch"]["curves"].is_object())
        .map(AsRef::as_ref)
        .ok_or_else(|| input("expected a curve-built patch"))
}

pub fn axes(cage: &Mesh) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let grid = &generator(cage)?.params["patch"];
    Ok((typed("columns", &grid["columns"])?, typed("rows", &grid["rows"])?))
}

pub fn decode(op: &str, mut patch: Value) -> Result<Patch, Error> {
    let fields = patch.as_object_mut().ok_or_else(|| input("give a patch object"))?;
    fields.insert(
        "kind".into(),
        Value::from(
            op.strip_prefix("surface_")
                .ok_or_else(|| input("expected a surface generator"))?,
        ),
    );
    typed("patch", &patch)
}

pub fn design(tree: &PartTree, target: &SemanticPath, op: &str, raw: &Value) -> Result<Patch, Error> {
    let mut patch = raw.clone();
    resolve(tree, target, &mut patch)?;
    decode(op, patch)
}

pub const OFFSET: &str = "surface_offset";
pub const SHELL: &str = "surface_shell";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Offset {
    distance_m: Option<f64>,
    thickness_m: Option<f64>,
    pub scale: Option<String>,
    pub rim: Option<Vec<[u64; 2]>>,
}

pub fn offset(step: &Step) -> Result<(Offset, f64), Error> {
    let settings: Offset = typed("offset parameters", &step.params)?;
    let solid = step.op == SHELL;
    let distance = match (solid, settings.thickness_m, settings.distance_m) {
        (true, Some(d), None) if d > 0. => -d,
        (false, None, Some(d)) if settings.rim.is_none() => d,
        _ => return Err(input("give distance_m for offsets or positive thickness_m for shells")),
    };
    Ok((settings, distance))
}
