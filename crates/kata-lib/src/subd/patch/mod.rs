//! Material stations define a surface independently of its tessellation.
mod address;
mod forms;
mod measure;
mod sweep;

pub use address::{anchor, lining, locate};

use super::curve::{Curve, Path};
use glam::DVec3;
use kata_model::{Mesh, element_id};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Alignment {
    reverse: bool,
    phase: f64,
    marks: BTreeMap<String, [f64; 2]>,
}

struct Wire<'a> {
    path: Path<'a>,
    closed: bool,
    reverse: bool,
    phase: f64,
    marks: Vec<[f64; 2]>,
}

impl<'a> Wire<'a> {
    fn new(curve: &'a Curve, map: Option<&Alignment>) -> Result<Self, String> {
        let mut marks = vec![[0., 0.], [1., 1.]];
        let phase = map.map_or(0., |m| m.phase);
        if !curve.closed && phase != 0. {
            return Err("only periodic curves accept a seam phase".into());
        }
        if let Some(m) = map {
            marks.extend(m.marks.values());
        }
        marks.sort_by(|a, b| a[0].total_cmp(&b[0]));
        if marks[0] != [0., 0.]
            || marks.last() != Some(&[1., 1.])
            || marks.windows(2).any(|ab| ab[0][0] >= ab[1][0] || ab[0][1] >= ab[1][1])
        {
            return Err("marks need strictly increasing pairs inside (0,1)".into());
        }
        Ok(Self {
            path: curve.path()?,
            closed: curve.closed,
            reverse: map.is_some_and(|m| m.reverse),
            phase,
            marks,
        })
    }

    fn native(&self, s: f64) -> f64 {
        let i = self.marks.partition_point(|p| p[0] < s).max(1);
        let [x, a] = self.marks[i - 1];
        let [y, b] = self.marks[i];
        let t = (b - a).mul_add((s - x) / (y - x), a);
        let t = if self.reverse { 1. - t } else { t };
        if self.closed {
            (t + self.phase).rem_euclid(1.)
        } else {
            t
        }
    }

    fn at(&self, s: f64) -> DVec3 {
        self.path.point(self.native(s))
    }
}

type Wires<'a> = BTreeMap<String, Wire<'a>>;
type Stations = BTreeMap<String, f64>;

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Form {
    Loft {
        sections: Stations,
        #[serde(default)]
        guides: Stations,
    },
    Coons {
        bottom: String,
        top: String,
        left: String,
        right: String,
    },
    Blend {
        start: String,
        end: String,
        before: String,
        after: String,
        scales: [f64; 2],
    },
    Sweep {
        rail: String,
        profile: String,
        across: [f64; 3],
        #[serde(default)]
        law: Vec<[f64; 4]>,
    },
}

#[derive(Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Space {
    #[default]
    Cage,
    Limit,
}

#[derive(Deserialize)]
pub struct Patch {
    pub curves: BTreeMap<String, Curve>,
    #[serde(default)]
    pub alignment: BTreeMap<String, Alignment>,
    pub columns: Vec<f64>,
    pub rows: Vec<f64>,
    #[serde(default)]
    space: Space,
    #[serde(flatten)]
    pub form: Form,
}

fn check_axis(values: &[f64], closed: bool) -> Result<(), String> {
    if values.len() < 2 + usize::from(closed)
        || values[0] != 0.
        || values.windows(2).any(|w| w[0] >= w[1])
        || values[values.len() - 1] > 1.
        || (values[values.len() - 1] < 1.) != closed
    {
        return Err("use increasing stations from 0 to 1, omitting 1 only on a closed axis".into());
    }
    Ok(())
}

fn refined(axis: &[f64], closed: bool) -> Vec<f64> {
    let mut out = Vec::new();
    for (i, &t) in axis.iter().enumerate() {
        out.push(t);
        if i + 1 < axis.len() || closed {
            out.push(t.midpoint(axis.get(i + 1).copied().unwrap_or(1.)));
        }
    }
    out
}

#[must_use]
pub fn station(u: f64, v: f64) -> u64 {
    element_id(&[u.to_bits(), v.to_bits()])
}

pub fn identify(mesh: &mut Mesh, columns: &[f64], rows: &[f64]) {
    let ids: Vec<_> = rows
        .iter()
        .flat_map(|&v| columns.iter().map(move |&u| station(u, v)))
        .collect();
    let faces = mesh
        .indices
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let [a, b, c] = pair[0];
            element_id(&[a, b, c, pair[1][2]].map(|i| ids[i as usize]))
        })
        .collect::<Vec<_>>();
    mesh.point_ids = Some(ids.into());
    mesh.face_ids = Some(faces.into());
}

impl Patch {
    fn wires(&self) -> Result<Wires<'_>, String> {
        if self.alignment.keys().any(|key| !self.curves.contains_key(key)) {
            return Err("alignment refers to an unknown curve".into());
        }
        self.curves
            .iter()
            .map(|(name, c)| Ok((name.clone(), Wire::new(c, self.alignment.get(name))?)))
            .collect()
    }

    pub fn build(&self, current: Option<&Mesh>) -> Result<(Mesh, Value), String> {
        let curves = self.wires()?;
        let closed = self.form.validate(&curves)?;
        check_axis(&self.columns, closed[0])?;
        check_axis(&self.rows, closed[1])?;
        let u = refined(&self.columns, closed[0]);
        let v = refined(&self.rows, closed[1]);
        let mut report = json!({"shape":[self.rows.len(),self.columns.len()],"periodic":closed,
            "space":if self.space==Space::Limit {"limit"}else{"cage"},"curves":self.curves.keys().collect::<Vec<_>>()});
        let target = self.form.sample(&curves, &u, &v, &mut report)?;
        let points = target
            .chunks_exact(u.len())
            .step_by(2)
            .flat_map(|row| row.iter().step_by(2).copied().map(super::float))
            .collect::<Vec<_>>();
        let mut mesh = super::grid(&points, self.columns.len(), closed[0], closed[1])?;
        identify(&mut mesh, &self.columns, &self.rows);
        if let Some(current) = current {
            if current.point_keys() != mesh.point_keys()
                || current.indices != mesh.indices
                || current.polygon_sizes != mesh.polygon_sizes
            {
                return Err("patch topology changed; compare the edited mesh with review".into());
            }
            mesh = current.clone();
        } else if self.space == Space::Limit {
            let (cage, error) = super::interpolate(&mut mesh, super::Settings::default().cg_iterations, points.len())?;
            mesh.positions = cage.into();
            report["inverse_max_mm"] = json!(error * f64::from(kata_model::MM_PER_M));
        }
        mesh.normals = Some(crate::mesh::vertex_normals(&mesh.positions, &mesh.indices));
        let sampled = measure::limit(&mesh, u.len(), v.len())?;
        measure::audit(&sampled, &target, &u, &v, closed, &mut report);
        if let Form::Blend { before, after, .. } = &self.form {
            report["join"] = measure::join(&sampled, &target, &u, &v, closed[0], [&curves[before], &curves[after]]);
        }
        report["cage_crossings"] = crossings(&mesh)?;
        Ok((mesh, report))
    }
}

pub fn dominant<'a>(curve: &'a Curve, alignment: Option<&Alignment>, t: f64) -> Result<&'a str, String> {
    let wire = Wire::new(curve, alignment)?;
    let (i, _) = wire
        .path
        .row(wire.native(t))
        .into_iter()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .expect("curve basis");
    Ok(&curve.order[i])
}

pub fn crossings(mesh: &Mesh) -> Result<Value, String> {
    let source = crate::intersect::surface(&mesh.positions, &mesh.indices).ok_or("invalid surface")?;
    let pairs = crate::intersect::self_intersecting_faces(&source, 0.).crossing;
    Ok(json!({"count":pairs.len(),"first":pairs.first()}))
}
