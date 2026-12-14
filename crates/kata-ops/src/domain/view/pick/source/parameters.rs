//! Probe the actual recipe, including local frames, downstream steps and freezes.
//! The sampled location stays fixed in material space, not at the same screen pixel.
use std::collections::BTreeMap;

use glam::DVec3;
use kata_model::{Column, Mesh, PartTree, SemanticPath};
use serde_json::{Value, json};

use crate::recipe::replay::{self, Parameter};
use crate::{Error, Frame, input};

struct Trial {
    positions: Column<[f32; 3]>,
    violations: Vec<String>,
}

type Outcome = Result<Trial, String>;
type ProbeKey = (SemanticPath, SemanticPath, usize, String);

pub(super) struct Probes {
    original: PartTree,
    steps: BTreeMap<String, f64>,
    cache: BTreeMap<ProbeKey, [Outcome; 2]>,
}

fn oriented(mesh: &Mesh, after: &Mesh) -> bool {
    let normal = |m: &Mesh, face: [u32; 3]| {
        let [a, b, c] = face.map(|v| glam::Vec3::from(m.positions[v as usize]).as_dvec3());
        (b - a).cross(c - a)
    };
    mesh.indices.iter().all(|&f| normal(mesh, f).dot(normal(after, f)) > 0.)
}

fn trial(tree: &PartTree, key: &ProbeKey, value: f64) -> Result<Trial, Error> {
    let (path, source, index, pointer) = key;
    let mesh = &tree.parts[path];
    let step = &tree.parts[source].recipe[*index];
    let mut changes = step.params.clone();
    *changes.pointer_mut(pointer).expect("resolved parameter") = json!(value);
    let (after, report, _) = replay::revise(tree, &source.to_string(), &step.name(*index), &changes, None)?;
    let updated = &after.parts[path];
    if mesh.indices != updated.indices
        || mesh.face_keys() != updated.face_keys()
        || mesh.point_keys() != updated.point_keys()
    {
        return Err(input("topology or stable IDs changed"));
    }
    let mut violations = Vec::new();
    if report
        .kept
        .iter()
        .any(|name| name.starts_with(&format!("{path}:")) || name.starts_with(&format!("{source}:")))
    {
        violations.push("kept output masks this parameter".into());
    }
    if report.orphans() > 0 {
        violations.push("orphaned edits".into());
    }
    if !oriented(mesh, updated) {
        violations.push("cage triangle collapsed or turned at least 90 degrees".into());
    }
    for rule in &mesh.recipe {
        if let Some(current) = crate::core::subdivision::check(mesh, rule)?
            && current["satisfied"] != true
        {
            violations.push("current constraints violated or unknown".into());
            break;
        }
    }
    for (name, check) in report.constraints {
        if check["satisfied"] != true {
            violations.push(format!("{name} constraints"));
        }
    }
    Ok(Trial {
        positions: updated.positions.clone(),
        violations,
    })
}

impl Probes {
    pub(super) fn new(frame: &Frame) -> Result<Self, Error> {
        let mut original = frame.tree.clone();
        for (path, source) in &frame.sources {
            original.parts.insert(path.clone(), source.cage.clone());
        }
        let defaults: crate::review::Bundle = crate::bundled("bundled review", crate::review::REVIEW)?;
        Ok(Self {
            original,
            steps: defaults.probe,
            cache: BTreeMap::new(),
        })
    }

    pub(super) fn describe(&mut self, path: &SemanticPath, regions: &[&str], support: &[(usize, f64)]) -> Vec<Value> {
        let mesh = &self.original.parts[path];
        let ids = mesh.point_keys();
        let keys: Vec<_> = support.iter().map(|&(v, w)| (ids[v], w)).collect();
        let mut result = Vec::new();
        for (index, step) in mesh.recipe.iter().enumerate() {
            let Some(select) = replay::of(&step.op).and_then(|r| r.parameters) else {
                continue;
            };
            let name = step.name(index);
            let selection = || {
                if !step.params["patch"]["curves"].is_object() {
                    return Ok((select(step, &keys, regions)?, BTreeMap::new()));
                }
                let mut resolved = (**step).clone();
                let links = crate::core::patch::resolve(&self.original, path, &mut resolved.params["patch"])?;
                Ok::<_, Error>((select(&resolved, &keys, regions)?, links))
            };
            let (params, links) = match selection() {
                Ok(value) => value,
                Err(e) => {
                    result.push(json!({"step":name,"unknown":e.to_string()}));
                    continue;
                }
            };
            for Parameter { pointer, unit } in params {
                let (source, at, pointer) = links
                    .iter()
                    .find_map(|(prefix, link)| {
                        let tail = pointer.strip_prefix(prefix)?.strip_prefix('/')?;
                        Some((&link.path, link.index, format!("{}/{tail}", link.prefix)))
                    })
                    .unwrap_or((path, index, pointer));
                let owner = &self.original.parts[source].recipe[at];
                let Some(x) = owner.params.pointer(&pointer).and_then(Value::as_f64) else {
                    continue;
                };
                let h = self.steps[unit];
                let values = [x - h, x + h];
                let key = (path.clone(), source.clone(), at, pointer.clone());
                let trials = self
                    .cache
                    .entry(key)
                    .or_insert_with_key(|key| values.map(|v| trial(&self.original, key, v).map_err(|e| e.to_string())));
                let mut row = response(mesh, support, x, values, trials);
                row["step"] = json!(owner.name(at));
                if source != path {
                    row["path"] = json!(source);
                    row["via"] = json!(name);
                }
                row["pointer"] = json!(pointer);
                row["unit"] = json!(unit);
                result.push(row);
            }
        }
        result
    }
}

fn response(mesh: &Mesh, support: &[(usize, f64)], x: f64, values: [f64; 2], trials: &[Outcome; 2]) -> Value {
    let mut safe = [x; 2];
    let mut probes = Vec::new();
    let mut deltas = [DVec3::ZERO; 2];
    let mut used = [x; 2];
    for (i, trial) in trials.iter().enumerate() {
        let v = values[i];
        match trial {
            Ok(outcome) => {
                let delta: DVec3 = support
                    .iter()
                    .map(|&(j, w)| {
                        let before = glam::Vec3::from(mesh.positions[j]).as_dvec3();
                        let after = glam::Vec3::from(outcome.positions[j]).as_dvec3();
                        (after - before) * w
                    })
                    .sum();
                deltas[i] = delta;
                used[i] = v;
                if outcome.violations.is_empty() {
                    safe[i] = v;
                }
                probes.push(json!({"value":v,"bind_delta_m":delta.to_array(),"violations":outcome.violations}));
            }
            Err(reason) => probes.push(json!({"value":v,"unknown":reason})),
        }
    }
    let sensitivity = (used[1] > used[0]).then(|| ((deltas[1] - deltas[0]) / (used[1] - used[0])).to_array());
    json!({"value":x,"method":"replay_difference","d_bind_m":sensitivity,"probes":probes,
        "safe_range":(safe[0] < safe[1]).then_some(safe)})
}
