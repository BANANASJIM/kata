use std::collections::BTreeMap;

use kata_model::element_id;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Cage, Stencil, inspect, plan::Plan, row, strip};
use crate::subd::curve;

const fn one() -> u32 {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurveBindSpec {
    pub vertices: Vec<u64>,
    #[serde(default)]
    pub closed: bool,
    pub t: Option<Vec<f64>>,
    #[serde(default)]
    pub marks: BTreeMap<String, u64>,
    #[serde(default)]
    pub pins: Vec<u64>,
    #[serde(default = "one")]
    pub divisions: u32,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct StationSpec {
    pub point_id: u64,
    pub t: f64,
    pub edge: usize,
    pub fraction: [u32; 2],
}

#[derive(Serialize)]
pub struct CurveBindRefined {
    pub stations: Vec<StationSpec>,
    pub marks: BTreeMap<String, f64>,
    pub pins: Vec<(u64, [f32; 3])>,
    pub before: Value,
}

const fn reduce(n: u32, d: u32) -> [u32; 2] {
    let (mut a, mut b) = (n, d);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    [n / a, d / a]
}

fn station(ids: &[u64], t: &[f64], edge: usize, n: u32, d: u32) -> StationSpec {
    let fraction @ [nr, dr] = reduce(n, d);
    let a = ids[edge];
    let b = ids[(edge + 1) % ids.len()];
    let num = if a < b { nr } else { dr - nr };
    let point_id = if nr == 0 {
        a
    } else {
        element_id(&[
            u64::from_le_bytes(*b"curvept_"),
            a.min(b),
            a.max(b),
            u64::from(num),
            u64::from(dr),
        ])
    };
    let t0 = t[edge];
    let t1 = t.get(edge + 1).copied().unwrap_or(1.);
    StationSpec {
        point_id,
        t: (t1 - t0).mul_add(f64::from(nr) / f64::from(dr), t0),
        edge,
        fraction,
    }
}

fn resolve_t(
    positions: &[[f32; 3]],
    vertices: &[u32],
    closed: bool,
    given: Option<&[f64]>,
) -> Result<Vec<f64>, String> {
    if let Some(t) = given {
        if t.len() != vertices.len()
            || t.len() < 2 + usize::from(closed)
            || !t.iter().all(|v| v.is_finite())
            || t[0] != 0.
            || t.windows(2).any(|w| w[0] >= w[1])
            || t[t.len() - 1] > 1.
            || (t[t.len() - 1] < 1.) != closed
        {
            return Err("give increasing t per vertex from 0 to 1, omitting 1 only for a closed curve".into());
        }
        Ok(t.to_vec())
    } else {
        let points: Vec<_> = vertices.iter().map(|&i| positions[i as usize].map(f64::from)).collect();
        curve::chord(&points, closed)
    }
}

pub fn refine(cage: &Cage, spec: &CurveBindSpec) -> Result<(Option<Stencil>, CurveBindRefined), String> {
    let faces = cage.validated()?;
    if cage.corner_groups.len() != cage.corner_points.len() {
        return Err("need one group per corner".into());
    }
    if spec.divisions == 0 {
        return Err("divisions must be positive".into());
    }
    let mut plan = Plan::new(cage, faces, "curve_bind");
    let before = inspect::metrics(&plan);
    let indices: BTreeMap<_, _> = plan.ids.iter().copied().zip(0u32..).collect();
    let vertices: Vec<_> = spec
        .vertices
        .iter()
        .map(|id| indices.get(id).copied().ok_or_else(|| format!("unknown point ID {id}")))
        .collect::<Result<_, _>>()?;
    let edges = strip::chain(&vertices, spec.closed)?;
    row::validate(&mut plan, &edges)?;
    let t = resolve_t(&plan.positions, &vertices, spec.closed, spec.t.as_deref())?;
    let chain_index: BTreeMap<_, _> = spec
        .vertices
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let mut marks = BTreeMap::new();
    for (label, &id) in &spec.marks {
        if label.is_empty() {
            return Err("curve mark names must be nonempty".into());
        }
        let &idx = chain_index
            .get(&id)
            .ok_or_else(|| format!("curve mark {label} references point ID {id} not in vertices"))?;
        marks.insert(label.clone(), t[idx]);
    }
    let mut pinned = BTreeMap::new();
    for &id in &spec.pins {
        let &idx = chain_index
            .get(&id)
            .ok_or_else(|| format!("pinned point ID {id} is not in vertices"))?;
        pinned.insert(id, plan.positions[vertices[idx] as usize]);
    }
    let mut stations: Vec<_> = (0..t.len() - usize::from(!spec.closed))
        .flat_map(|edge| (0..spec.divisions).map(move |j| (edge, j)))
        .map(|(edge, j)| station(&spec.vertices, &t, edge, j, spec.divisions))
        .collect();
    if !spec.closed {
        stations.push(station(&spec.vertices, &t, t.len() - 1, 0, 1));
    }
    let refined = CurveBindRefined {
        stations,
        marks,
        pins: pinned.into_iter().collect(),
        before,
    };
    if spec.divisions == 1 {
        return Ok((None, refined));
    }
    let samples = refined
        .stations
        .iter()
        .map(|s| {
            let [n, d] = s.fraction;
            if n == 0 {
                return vertices[s.edge];
            }
            let vertex = plan.split(edges[s.edge], (f64::from(n) / f64::from(d)) as f32, 0);
            plan.ids[vertex as usize] = s.point_id;
            vertex
        })
        .collect();
    row::rebuild(&mut plan, edges, samples, spec.closed, None, false)?;
    let (stencil, _) = plan.finish()?;
    stencil.cage.validate()?;
    Ok((Some(stencil), refined))
}
