//! A structure curve keeps the directed material coordinates it bound, even after refitting.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_lib::subd::{
    self,
    curve::{self, Curve},
    guide::{Guide, Plane},
};
use kata_model::{Mesh, Step, element_id};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Error, input, recipe::edit, typed};

pub const BIND: &str = "curve_bind";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Rules {
    pub curve: Curve,
    #[serde(default = "one")]
    divisions: u32,
    #[serde(default = "one")]
    level: u32,
    #[serde(default = "tolerance")]
    tolerance_m: f64,
    plane: Option<Plane>,
    #[serde(default)]
    pins: Vec<String>,
}

const fn one() -> u32 {
    1
}
fn tolerance() -> f64 {
    subd::Settings::default().feature_m
}

#[derive(Serialize, Deserialize)]
struct Mark {
    index: usize,
    position: [f32; 3],
}

#[derive(Serialize, Deserialize)]
pub struct Source {
    pub ids: Vec<u64>,
    t: Vec<f64>,
    marks: BTreeMap<String, Mark>,
    retained: Vec<Split>,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
struct Split {
    edge: usize,
    fraction: [u32; 2],
}

impl Split {
    const fn new(edge: usize, n: u32, d: u32) -> Self {
        let (mut a, mut b) = (n, d);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Self {
            edge,
            fraction: [n / a, d / a],
        }
    }

    fn station(self, source: &Source) -> Station {
        let Self { edge, fraction: [n, d] } = self;
        let a = source.ids[edge];
        let b = source.ids[(edge + 1) % source.ids.len()];
        let num = if a < b { n } else { d - n };
        let id = if n == 0 {
            a
        } else {
            element_id(&[
                u64::from_le_bytes(*b"curvept_"),
                a.min(b),
                a.max(b),
                u64::from(num),
                u64::from(d),
            ])
        };
        let t0 = source.t[edge];
        let t1 = source.t.get(edge + 1).copied().unwrap_or(1.);
        Station {
            split: self,
            id,
            t: (t1 - t0).mul_add(f64::from(n) / f64::from(d), t0),
        }
    }
}

pub struct Station {
    split: Split,
    pub id: u64,
    pub t: f64,
}

impl Station {
    pub const fn edge(&self) -> usize {
        self.split.edge
    }
    pub fn fraction(&self) -> f64 {
        let [n, d] = self.split.fraction;
        f64::from(n) / f64::from(d)
    }
}

pub struct Binding {
    pub rules: Rules,
    pub source: Source,
    pub stations: Vec<Station>,
}

pub fn bind(mesh: &Mesh, name: &str, vertices: &[usize], curve: &Curve, mut settings: Value) -> Result<Step, Error> {
    if name.is_empty()
        || name == edit::BASE
        || name.contains([':', '#'])
        || mesh.recipe.iter().any(|s| s.id.as_deref() == Some(name))
    {
        return Err(input("choose a unique curve name without : or #"));
    }
    let options = settings
        .as_object_mut()
        .ok_or_else(|| input("give curve settings as an object"))?;
    let marks: BTreeMap<String, usize> = typed("marks", &options.remove("marks").unwrap_or_else(|| json!({})))?;
    let keys = mesh.point_keys();
    let ids: Vec<_> = vertices
        .iter()
        .map(|&i| keys.get(i).copied().ok_or_else(|| input(format!("no vertex {i}"))))
        .collect::<Result<_, _>>()?;
    if ids.len() < 2 + usize::from(curve.closed) || ids.iter().collect::<BTreeSet<_>>().len() != ids.len() {
        return Err(input(
            "give distinct curve points in order, omitting the closing duplicate",
        ));
    }
    let t: Vec<f64> = if let Some(t) = options.remove("t") {
        typed("t", &t)?
    } else {
        let points: Vec<_> = vertices.iter().map(|&i| mesh.positions[i].map(f64::from)).collect();
        curve::chord(&points, curve.closed).map_err(input)?
    };
    let mut source = Source {
        ids,
        t,
        marks: BTreeMap::new(),
        retained: Vec::new(),
    };
    for (label, index) in marks {
        if label.is_empty() || index >= vertices.len() {
            return Err(input(format!("invalid curve mark {label} at {index}")));
        }
        source.marks.insert(
            label,
            Mark {
                index,
                position: mesh.positions[vertices[index]],
            },
        );
    }
    options.insert("curve".into(), json!(curve));
    let rules: Rules = typed("curve settings", &settings)?;
    let mut step = Step::new(BIND, json!(rules));
    step.id = Some(name.into());
    step.stash = json!(source);
    Ok(step)
}

impl Binding {
    pub(crate) fn inputs(step: &Step) -> Result<(Source, Rules), Error> {
        if step.op != BIND {
            return Err(input("expected a bound structure curve"));
        }
        let source: Source = typed("curve binding", &step.stash)?;
        let rules: Rules = typed("curve parameters", &step.params)?;
        let closed = rules.curve.closed;
        let t = &source.t;
        if t.len() != source.ids.len()
            || t.len() < 2 + usize::from(closed)
            || t[0] != 0.
            || t.windows(2).any(|v| v[0] >= v[1])
            || t[t.len() - 1] > 1.
            || (t[t.len() - 1] < 1.) != closed
        {
            return Err(input(
                "give increasing t per vertex from 0 to 1, omitting 1 only for a closed curve",
            ));
        }
        if rules.divisions == 0 || rules.tolerance_m <= 0. {
            return Err(input("divisions and tolerance_m must be positive"));
        }
        Ok((source, rules))
    }

    pub fn read(step: &Step) -> Result<Self, Error> {
        let (source, rules) = Self::inputs(step)?;
        let closed = rules.curve.closed;
        let t = &source.t;
        let mut stations: Vec<_> = (0..t.len() - usize::from(!closed))
            .flat_map(|i| (0..rules.divisions).map(move |j| Split::new(i, j, rules.divisions)))
            .chain(source.retained.iter().copied())
            .map(|s| s.station(&source))
            .collect();
        if !closed {
            stations.push(Split::new(t.len() - 1, 0, 1).station(&source));
        }
        stations.sort_by(|a, b| a.t.total_cmp(&b.t));
        stations.dedup_by_key(|s| s.id);
        Ok(Self {
            rules,
            source,
            stations,
        })
    }

    pub fn guide(&self) -> Result<Guide<'_>, Error> {
        let pins = self
            .rules
            .pins
            .iter()
            .map(|name| {
                let mark = self
                    .source
                    .marks
                    .get(name)
                    .ok_or_else(|| input(format!("no mark {name} to pin")))?;
                Ok((self.source.ids[mark.index], mark.position))
            })
            .collect::<Result<_, Error>>()?;
        Ok(Guide {
            curve: &self.rules.curve,
            chain: self.stations.iter().map(|s| (s.id, s.t)).collect(),
            pins,
            plane: self.rules.plane.as_ref(),
            level: self.rules.level,
            tolerance_m: self.rules.tolerance_m,
        })
    }

    pub fn mark(&self, name: &str) -> Result<f64, Error> {
        let mark = self
            .source
            .marks
            .get(name)
            .ok_or_else(|| input(format!("no curve mark {name}")))?;
        Ok(self.source.t[mark.index])
    }

    pub fn report(&self, vertices: &[u32]) -> Value {
        let stations: Vec<_> = self
            .stations
            .iter()
            .zip(vertices)
            .map(|(s, &v)| json!({"vertex":v,"point_id":s.id,"t":s.t,"edge":s.edge(),"fraction":s.split.fraction}))
            .collect();
        let marks: BTreeMap<_, _> = self
            .source
            .marks
            .iter()
            .map(|(name, m)| (name, self.source.t[m.index]))
            .collect();
        json!({"stations":stations,"marks":marks,"retained":self.source.retained})
    }
}

// Extra rational stations are needed only when the requested partition misses a protected point.
pub fn reserve(step: &mut Step, prior: &[Arc<Step>]) -> Result<(), Error> {
    let mut old = Binding::read(&prior[0])?;
    let rules: Rules = typed("curve parameters", &step.params)?;
    let mut kept = BTreeSet::new();
    for layer in std::iter::once(&*step).chain(prior[1..].iter().map(AsRef::as_ref)) {
        if layer.op == edit::EDIT {
            kept.extend(typed::<Vec<u64>>("edited points", &layer.stash["ids"])?);
        }
        if let Some(output) = &layer.output {
            kept.extend(edit::frozen_ids(output, &layer.freeze)?);
        }
    }
    old.source.retained = old
        .stations
        .iter()
        .filter(|s| !rules.divisions.is_multiple_of(s.split.fraction[1]) && kept.contains(&s.id))
        .map(|s| s.split)
        .collect();
    step.stash = json!(old.source);
    Ok(())
}
