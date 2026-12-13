mod eyes;
mod fit;

use std::collections::BTreeMap;

use glam::{DVec3, Vec3};
use kata_kernel::field::displace_mesh;
use kata_kernel::spec::{Measure, point};
use kata_model::{Anchor, Column, Mesh, PartTree, SemanticPath};
use serde::{Deserialize, Serialize};

pub use eyes::{EyeCheck, check_layers};
pub use fit::Fit;

pub type Transfer = BTreeMap<SemanticPath, Vec<Anchor>>;
pub type Params = BTreeMap<String, f64>;
type Points = Column<[f32; 3]>;

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Head,
    Body,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Control {
    pub unit: String,
    pub region: String,
    pub kind: String,
    pub default: f64,
    pub range: [f64; 2],
    pub penalty_m: f64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Definition {
    pub kind: Kind,
    pub controls: BTreeMap<String, Control>,
    pub steps: usize,
    pub radius_m: f64,
    #[serde(default)]
    pub measures: BTreeMap<String, Measure>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub joint_anchors: BTreeMap<String, kata_kernel::spec::Point>,
    #[serde(default)]
    pub eye_layers: BTreeMap<SemanticPath, String>,
}

#[derive(Default)]
struct Basis {
    columns: BTreeMap<String, Points>,
    detail: Option<Points>,
}

pub struct Template {
    pub driver: SemanticPath,
    pub definition: Definition,
    pub rest: PartTree,
    bases: BTreeMap<SemanticPath, Basis>,
}

impl Template {
    pub fn new(mut rest: PartTree) -> Result<Self, String> {
        let sources: Vec<_> = rest
            .parts
            .iter()
            .filter_map(|(path, mesh)| {
                let source = mesh.source.as_ref()?;
                (source.op == "param_template").then_some((path.clone(), &source.params))
            })
            .collect();
        let [(driver, params)] = sources.as_slice() else {
            return Err("expected one driver part with source.op = param_template".into());
        };
        let definition: Definition = serde_json::from_value((*params).clone()).map_err(|e| format!("{driver}: {e}"))?;
        let driver = driver.clone();
        if definition.steps == 0 || definition.radius_m <= 0.0 || definition.controls.is_empty() {
            return Err("give a nonempty basis, positive registration steps and radius_m".into());
        }
        if rest.parts[&driver].indices.is_empty() {
            return Err(format!("{driver} needs triangles to fit"));
        }
        for path in definition.eye_layers.keys() {
            if !rest.parts.contains_key(path) || path == &driver {
                return Err(format!("eye layer {path} must name a part distinct from {driver}"));
            }
        }
        let mut parts = BTreeMap::new();
        for (path, mesh) in &mut rest.parts {
            mesh.validate().map_err(|e| format!("{path}: {e}"))?;
            let mut basis = Basis::default();
            for (name, morph) in std::mem::take(&mut mesh.morphs) {
                let Some(key) = name.strip_prefix("param.") else {
                    mesh.morphs.push((name, morph));
                    continue;
                };
                let previous = if key == "D" {
                    basis.detail.replace(morph.positions)
                } else if definition.controls.contains_key(key) {
                    basis.columns.insert(key.to_owned(), morph.positions)
                } else {
                    return Err(format!("{path}: no control for {name}"));
                };
                if previous.is_some() {
                    return Err(format!("{path}: duplicate morph {name}"));
                }
            }
            if !basis.columns.is_empty() || basis.detail.is_some() {
                parts.insert(path.clone(), basis);
            }
        }
        for (key, control) in &definition.controls {
            if !parts.get(&driver).is_some_and(|basis| basis.columns.contains_key(key)) {
                return Err(format!("{driver}: missing morph param.{key}"));
            }
            if control.unit.is_empty() || control.kind.is_empty() || control.region.is_empty() {
                return Err(format!("{key}: give unit, kind and region"));
            }
            if control.range[0] > control.range[1] || control.penalty_m <= 0.0 {
                return Err(format!("{key}: give an ordered range and positive penalty_m"));
            }
        }
        Ok(Self {
            driver,
            definition,
            rest,
            bases: parts,
        })
    }

    #[must_use]
    pub fn defaults(&self) -> Params {
        self.definition
            .controls
            .iter()
            .map(|(k, c)| (k.clone(), c.default))
            .collect()
    }

    #[must_use]
    pub fn has_detail(&self) -> bool {
        self.bases.values().any(|b| b.detail.is_some())
    }

    pub fn paths(&self) -> impl Iterator<Item = &SemanticPath> {
        self.bases.keys()
    }

    #[must_use]
    pub fn affected(&self, control: &str) -> Vec<&SemanticPath> {
        self.bases
            .iter()
            .filter_map(|(path, basis)| basis.columns.contains_key(control).then_some(path))
            .collect()
    }

    fn offsets(&self, path: &SemanticPath, from: &Params, to: &Params, detail: bool) -> Vec<[f32; 3]> {
        let basis = &self.bases[path];
        let mut offsets = vec![DVec3::ZERO; self.rest.parts[path].positions.len()];
        for (name, rows) in &basis.columns {
            let default = &self.definition.controls[name].default;
            let delta = to.get(name).unwrap_or(default) - from.get(name).unwrap_or(default);
            if delta != 0.0 {
                for (v, &row) in offsets.iter_mut().zip(rows.iter()) {
                    *v += Vec3::from(row).as_dvec3() * delta;
                }
            }
        }
        if detail && let Some(rows) = &basis.detail {
            for (v, &row) in offsets.iter_mut().zip(rows.iter()) {
                *v += Vec3::from(row).as_dvec3();
            }
        }
        offsets.into_iter().map(|v| v.as_vec3().to_array()).collect()
    }

    pub fn generate(&self, params: &Params, detail: bool) -> Result<PartTree, String> {
        let mut tree = self.rest.clone();
        let defaults = self.defaults();
        for path in self.paths() {
            let offsets = self.offsets(path, &defaults, params, detail);
            shift(tree.parts.get_mut(path).expect("template part"), &offsets)?;
        }
        Ok(tree)
    }

    /// D is already in the character. Only apply the change of P at the
    /// original material coordinates, including on a transferred surface.
    pub fn tune(&self, tree: &PartTree, from: &Params, to: &Params, transfer: &Transfer) -> Result<PartTree, String> {
        let mut edited = tree.clone();
        for path in self.paths() {
            let Some(mesh) = edited.parts.get_mut(path) else {
                continue;
            };
            let template = &self.rest.parts[path];
            let mut offsets = self.offsets(path, from, to, false);
            if let Some(anchors) = transfer.get(path) {
                if anchors.len() != mesh.positions.len()
                    || anchors.iter().any(|a| a.face as usize >= template.indices.len())
                {
                    return Err(format!("{path}: invalid surface anchors, run param_fit again"));
                }
                offsets = anchors
                    .iter()
                    .map(|&a| point(template, &offsets, a).to_array())
                    .collect();
            } else if !corresponds(mesh, template) {
                return Err(format!("{path}: changed topology, fit a matching template"));
            }
            shift(mesh, &offsets)?;
        }
        Ok(edited)
    }
}

fn corresponds(a: &Mesh, b: &Mesh) -> bool {
    a.positions.len() == b.positions.len() && a.indices == b.indices
}

fn shift(mesh: &mut Mesh, offsets: &[[f32; 3]]) -> Result<(), String> {
    if let Some(moved) = displace_mesh(mesh, &|i, _| offsets[i].into()) {
        if !moved.positions.as_flattened().iter().all(|x| x.is_finite()) {
            return Err("non-finite geometry, reduce the parameter change".into());
        }
        *mesh = moved;
    }
    Ok(())
}
