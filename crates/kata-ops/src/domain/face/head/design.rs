use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::{Error, input};

pub(super) const DATA: &str = include_str!("../../../../../../assets/head.json");
pub(super) type Controls = BTreeMap<String, f64>;

#[derive(Deserialize)]
pub(super) struct Head {
    pub version: String,
    pub skull: Option<super::skull::Skull>,
    pub form: Controls,
    pub volumes: BTreeMap<String, [f64; 4]>,
    pub layout: Layout,
    pub prior: Prior,
    pub fields: BTreeMap<String, Grid>,
    pub curves: BTreeMap<String, Curve>,
}

#[derive(Deserialize)]
pub(super) struct Grid {
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub support: Option<[f64; 6]>,
}

#[derive(Deserialize)]
pub(super) struct Prior {
    #[serde(flatten)]
    pub grid: Grid,
    pub radii: Vec<Vec<f64>>,
    pub ridge: Vec<[f64; 5]>,
}

#[derive(Deserialize)]
pub(super) struct Curve {
    pub outline: usize,
    pub depth: usize,
    pub rows: Vec<f64>,
}

#[derive(Deserialize)]
pub(super) struct Layout {
    pub axis: f64,
    pub arc: f64,
    pub pivot: f64,
    pub throat: [f64; 3],
    pub blend: f64,
    pub corner_span: usize,
    pub slope: f64,
    pub lift: [f64; 3],
    pub fade: [f64; 4],
    pub occiput: [f64; 3],
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub eye: [f64; 4],
    pub mouth: [f64; 4],
    pub rings: Vec<f64>,
    pub relax: Vec<f64>,
    pub passes: usize,
    pub inverse_steps: usize,
    pub dome: [f64; 2],
    pub redistribute: [f64; 2],
    pub nose: [f64; 3],
    pub chin: [f64; 2],
    pub tip: [f64; 2],
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub(super) struct Design {
    pub ears: Option<super::pinna::Ears>,
    pub version: Option<String>,
    #[serde(default)]
    controls: Controls,
    #[serde(default)]
    layers: Vec<Controls>,
}

impl Grid {
    pub fn names(&self, name: &str) -> impl Iterator<Item = String> {
        let width = self.u.len();
        (0..width * self.v.len()).map(move |i| format!("{name}.{}.{}", i / width, i % width))
    }
}

impl Curve {
    pub fn depths(&self, name: &str) -> impl Iterator<Item = String> {
        (1..self.rows.len()).flat_map(move |i| (0..self.depth).map(move |j| format!("{name}.r.{i}.{j}")))
    }
}

impl Head {
    pub fn defaults(&self) -> Controls {
        let mut values = self.form.clone();
        if let Some(skull) = &self.skull {
            values.extend(skull.lid_controls());
            values.extend(skull.shifts.keys().map(|key| (key.clone(), 0.)));
        }
        values.extend(self.volumes.keys().map(|name| (name.clone(), 0.)));
        for (name, grid) in &self.fields {
            values.extend(grid.names(name).map(|key| (key, 0.)));
        }
        for (name, curve) in &self.curves {
            for axis in if name == "eye" { &["u", "v"][..] } else { &["v"][..] } {
                for i in 0..curve.outline {
                    values.insert(format!("{name}.{axis}.{i}"), 0.);
                }
            }
            values.extend(curve.depths(name).map(|key| (key, 0.)));
        }
        values
    }

    pub fn resolve(&self, design: Design) -> Result<(Controls, Value), Error> {
        if let Some(v) = design.version
            && v != self.version
        {
            return Err(input(format!("head design {v} needs refitting for {}", self.version)));
        }
        let mut values = self.defaults();
        let mut writers = BTreeMap::<String, Vec<usize>>::new();
        for (i, layer) in std::iter::once(design.controls).chain(design.layers).enumerate() {
            for (key, value) in layer {
                *values.get_mut(&key).ok_or_else(|| {
                    input(format!("unknown control {key}, see head_surface_spec")).suggest("kata.head_surface_spec()")
                })? = value;
                writers.entry(key).or_default().push(i);
            }
        }
        for name in ["scale", "skull.height", "eye.width", "eye.height", "mouth.width"] {
            if values[name] <= 0. {
                return Err(input(format!("{name} must be positive")));
            }
        }
        writers.retain(|_, w| w.len() > 1);
        Ok((values, json!(writers)))
    }
}
