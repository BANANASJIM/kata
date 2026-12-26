use super::{Cage, Edge, Ring, Row, Surface, blend, edge_key};
use kata_model::{Attribute, Carry, Level, Mesh, Values, insert_column};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::LazyLock;

#[derive(Deserialize)]
pub struct Policy {
    pub max_sharpness: u32,
    pub fan_valence: usize,
}

pub static POLICY: LazyLock<Policy> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../assets/topology.json")).expect("bundled topology policy")
});

pub const EDGE_KEY: &str = "crease";
pub const CORNER_KEY: &str = "corner_sharpness";

#[derive(Default, Clone, PartialEq)]
pub(super) struct Sharpness {
    pub(super) edges: BTreeMap<Edge, f64>,
    points: BTreeMap<usize, f64>,
}

pub(crate) fn check(value: f64) -> Result<(), String> {
    if !(0.0..=f64::from(POLICY.max_sharpness)).contains(&value) {
        return Err(format!("sharpness must be in 0..={}", POLICY.max_sharpness));
    }
    Ok(())
}

impl Sharpness {
    pub(super) fn read(mesh: &Mesh, columns: &[usize]) -> Result<Self, String> {
        let mut out = Self::default();
        let keys = mesh.point_keys();
        let lookup: BTreeMap<_, _> = keys.iter().copied().zip(columns.iter().copied()).collect();
        for (key, level, carry) in [
            (EDGE_KEY, Level::Edge, Carry::EdgeSplit),
            (CORNER_KEY, Level::Point, Carry::Majority),
        ] {
            // A column that only another level has is an error below.
            let Some(attr) = mesh.column(level, key).or_else(|| mesh.attributes.get(key)) else {
                continue;
            };
            let Some(values) = attr
                .as_floats()
                .filter(|_| attr.level == level && attr.width == 1 && attr.carry == carry)
            else {
                return Err(format!("{key} needs one {level:?} float with {carry:?} carry"));
            };
            for (i, &v) in values.iter().enumerate() {
                check(f64::from(v))?;
                if v == 0. {
                    continue;
                }
                if let Some(edges) = &attr.edges {
                    let [a, b] = edges[i];
                    let column = |id| {
                        lookup
                            .get(&id)
                            .copied()
                            .ok_or_else(|| format!("crease on missing point ID {id}"))
                    };
                    out.edges.insert(edge_key(column(a)?, column(b)?), f64::from(v));
                } else {
                    out.points.insert(columns[i], f64::from(v));
                }
            }
        }
        Ok(out)
    }

    pub(super) fn levels(&self) -> u32 {
        (0..POLICY.max_sharpness)
            .find(|&i| {
                self.points
                    .values()
                    .chain(self.edges.values())
                    .all(|&s| s <= f64::from(i))
            })
            .unwrap_or(POLICY.max_sharpness)
    }

    pub(super) fn edge(&self, e: Edge) -> f64 {
        self.edges.get(&e).copied().unwrap_or_default().min(1.)
    }

    pub(super) fn point(&self, i: usize) -> f64 {
        self.points.get(&i).copied().unwrap_or_default()
    }

    pub(super) fn decay(&mut self, mids: &BTreeMap<Edge, usize>) {
        self.points.retain(|_, s| {
            *s -= 1.;
            *s > 0.
        });
        for (e, s) in std::mem::take(&mut self.edges) {
            if s > 1. {
                for i in <[usize; 2]>::from(e) {
                    self.edges.insert(edge_key(i, mids[&e]), s - 1.);
                }
            }
        }
    }
}

impl Ring {
    pub(super) fn sharpen(&self, s: &Surface, i: usize, smooth: Row) -> Row {
        if s.sharp.edges.is_empty() && s.sharp.points.is_empty() {
            return smooth;
        }
        let mut incident: Vec<_> = self
            .neighbors
            .iter()
            .filter_map(|&j| {
                let w = if self.boundary.contains(&j) {
                    1.
                } else {
                    s.sharp.edge(edge_key(i, j))
                };
                (w > 0.).then_some((w, j))
            })
            .collect();
        incident.sort_by(|a, b| b.0.total_cmp(&a.0));
        // Integrate the smooth, two-edge and corner masks over the fractional step.
        let corner = s
            .sharp
            .points
            .get(&i)
            .copied()
            .unwrap_or_default()
            .min(1.)
            .max(incident.get(2).map_or(0., |p| p.0));
        let crease = (incident.get(1).map_or(0., |p| p.0) - corner).max(0.);
        if crease + corner == 0. {
            return smooth;
        }
        let mut masks = vec![
            (1. - crease - corner, &smooth),
            (0.75f64.mul_add(crease, corner), &s.rows[i]),
        ];
        for &(_, j) in incident.iter().take(2) {
            masks.push((crease * 0.125, &s.rows[j]));
        }
        blend(masks)
    }
}

pub fn set_crease(mesh: &Mesh, edges: &[[usize; 2]], points: &[usize], value: f32) -> Result<Mesh, String> {
    check(f64::from(value))?;
    let cage = Cage::new(mesh)?;
    let mut out = mesh.clone();
    let vertices = cage.controls(points)?;
    if !edges.is_empty() {
        let mut sharp = BTreeMap::new();
        let key = |a, b| <[u64; 2]>::from(edge_key(cage.point_ids[a], cage.point_ids[b]));
        #[allow(clippy::cast_possible_truncation)]
        for (&(a, b), &w) in &cage.sharp.edges {
            sharp.insert(key(a, b), w as f32);
        }
        for edge in edges {
            let v = cage.controls(edge)?;
            let id = key(v[0], v[1]);
            if value == 0. {
                sharp.remove(&id);
            } else {
                sharp.insert(id, value);
            }
        }
        if sharp.is_empty() {
            out.remove_column(Level::Edge, EDGE_KEY);
        } else {
            insert_column(
                &mut out.attributes,
                EDGE_KEY,
                Attribute {
                    level: Level::Edge,
                    carry: Carry::EdgeSplit,
                    width: 1,
                    edges: Some(sharp.keys().copied().collect()),
                    values: Values::F32(sharp.values().copied().collect()),
                },
            );
        }
    }
    if !vertices.is_empty() {
        let mut values = vec![0.; cage.first.len()];
        #[allow(clippy::cast_possible_truncation)]
        for (&i, &w) in &cage.sharp.points {
            values[i] = w as f32;
        }
        for i in vertices {
            values[i] = value;
        }
        if values.iter().all(|&v| v == 0.) {
            out.remove_column(Level::Point, CORNER_KEY);
        } else {
            insert_column(
                &mut out.attributes,
                CORNER_KEY,
                Attribute {
                    carry: Carry::Majority,
                    ..Attribute::floats(1, cage.column.iter().map(|&i| values[i]).collect::<Vec<_>>())
                },
            );
        }
    }
    out.validate()?;
    Ok(out)
}
