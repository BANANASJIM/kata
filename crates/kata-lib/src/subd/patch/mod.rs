//! Material stations define a surface independently of its tessellation.
mod address;
mod fair;
mod forms;
mod measure;
mod sweep;

pub use address::{anchor, lining, locate};

use super::curve::{Curve, Path};
use glam::DVec3;
use kata_model::{Attribute, Carry, Level, Mesh, Values, element_id, insert_column};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};
use std::f64::consts::{PI, TAU};

const STATION_MATCH_TOL: f64 = 1e-12;
/// Refinements when a cage is worked out from its limit.
const INVERSE_STEPS: usize = 60;
/// Point column with every point's place on the surface it was built as.
///
/// It holds the cosine and sine of the angle across, and the share of the way along. The angle runs once round a closed
/// surface and halfway round over an open one. Unlike a share, it stays right where a later step averages two points on
/// both sides of a seam.
pub const SURFACE_PLACE: &str = "surface_place";

#[derive(Serialize, Deserialize, Default)]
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

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Form {
    Loft {
        sections: Stations,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        guides: Stations,
        #[serde(default)]
        ruled: bool,
    },
    Sweep {
        rail: String,
        profile: String,
        across: [f64; 3],
        #[serde(default)]
        law: Vec<[f64; 4]>,
    },
}

#[derive(Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Space {
    #[default]
    Cage,
    Limit,
}

#[derive(Serialize, Deserialize)]
pub struct Patch {
    pub curves: BTreeMap<String, Curve>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub alignment: BTreeMap<String, Alignment>,
    pub columns: Vec<f64>,
    pub rows: Vec<f64>,
    #[serde(default)]
    space: Space,
    #[serde(skip_serializing_if = "Option::is_none")]
    fairness: Option<fair::Request>,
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

fn normalize_curve_region_name(name: &str) -> Result<&str, String> {
    let clean = name.strip_prefix("region/").unwrap_or(name);
    if clean.is_empty() {
        return Err(format!("curve name {name:?} normalizes to an empty edge region name"));
    }
    Ok(clean)
}

fn validate_curve_region_names(form: &Form) -> Result<(), String> {
    let mut seen: BTreeMap<&str, &str> = BTreeMap::new();
    let names: Vec<&str> = match form {
        Form::Loft { sections, guides, .. } => sections.keys().chain(guides.keys()).map(String::as_str).collect(),
        Form::Sweep { profile, .. } => vec![profile.as_str()],
    };
    for name in names {
        let clean = normalize_curve_region_name(name)?;
        if let Some(prev) = seen.insert(clean, name) {
            return Err(format!(
                "curves {prev:?} and {name:?} collide on edge region {clean:?}; use distinct names"
            ));
        }
    }
    Ok(())
}

fn tag_curve_regions(
    mesh: &mut Mesh,
    form: &Form,
    columns: &[f64],
    rows: &[f64],
    closed: [bool; 2],
) -> Result<(), String> {
    let ids = mesh.point_keys();
    let n_cols = columns.len();
    let n_rows = rows.len();
    let row_edges = |r: usize| -> BTreeSet<[u64; 2]> {
        let count = n_cols - usize::from(!closed[0]);
        (0..count)
            .map(|c| {
                let a = ids[r * n_cols + c];
                let b = ids[r * n_cols + (c + 1) % n_cols];
                [a.min(b), a.max(b)]
            })
            .collect()
    };
    let col_edges = |c: usize| -> BTreeSet<[u64; 2]> {
        let count = n_rows - usize::from(!closed[1]);
        (0..count)
            .map(|r| {
                let a = ids[r * n_cols + c];
                let b = ids[((r + 1) % n_rows) * n_cols + c];
                [a.min(b), a.max(b)]
            })
            .collect()
    };

    let mut regions: BTreeMap<String, (String, BTreeSet<[u64; 2]>)> = BTreeMap::new();
    let mut add_region = |raw: &str, edges: BTreeSet<[u64; 2]>| -> Result<(), String> {
        let clean = normalize_curve_region_name(raw)?.to_owned();
        match regions.entry(clean) {
            Entry::Vacant(slot) => {
                slot.insert((raw.to_owned(), edges));
                Ok(())
            }
            Entry::Occupied(slot) => Err(format!(
                "curves {:?} and {raw:?} collide on edge region {:?}; use distinct names",
                slot.get().0,
                slot.key()
            )),
        }
    };
    match form {
        Form::Loft { sections, guides, .. } => {
            for (name, &v_station) in sections {
                if let Some(r) = rows.iter().position(|&v| (v - v_station).abs() <= STATION_MATCH_TOL) {
                    add_region(name, row_edges(r))?;
                }
            }
            for (name, &u_station) in guides {
                if let Some(c) = columns.iter().position(|&u| (u - u_station).abs() <= STATION_MATCH_TOL) {
                    add_region(name, col_edges(c))?;
                }
            }
        }
        Form::Sweep { profile, .. } => {
            add_region(profile, row_edges(0))?;
        }
    }

    for (name, (_, edge_set)) in regions {
        if edge_set.is_empty() {
            continue;
        }
        let edges: Vec<[u64; 2]> = edge_set.into_iter().collect();
        let count = edges.len();
        insert_column(
            &mut mesh.attributes,
            &format!("region/{name}"),
            Attribute {
                level: Level::Edge,
                carry: Carry::EdgeSplit,
                width: 1,
                values: Values::I32(vec![1_i32; count].into()),
                edges: Some(edges.into()),
            },
        );
    }
    Ok(())
}

/// Writes [`SURFACE_PLACE`]. Along runs with the open sections of a loft, across its closed ones, and with the rail of a
/// sweep.
fn mark_places(mesh: &mut Mesh, form: &Form, columns: &[f64], rows: &[f64], closed: [bool; 2]) {
    let along_columns = matches!(form, Form::Loft { .. }) && !closed[0];
    let turn = if closed[usize::from(along_columns)] { TAU } else { PI };
    let places: Vec<f32> = rows
        .iter()
        .flat_map(|&v| {
            columns
                .iter()
                .map(move |&u| if along_columns { [v, u] } else { [u, v] })
        })
        .flat_map(|[across, along]| {
            let (sin, cos) = (turn * across).sin_cos();
            [cos, sin, along]
        })
        .map(crate::curve::to_f32)
        .collect();
    insert_column(
        &mut mesh.attributes,
        SURFACE_PLACE,
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 3,
            values: Values::F32(places.into()),
            edges: None,
        },
    );
}

/// Named lines that lie beside the grid, so that nothing marks them on the surface.
fn unmarked(form: &Form, columns: &[f64], rows: &[f64]) -> Vec<String> {
    let Form::Loft { sections, guides, .. } = form else {
        return Vec::new();
    };
    let beside = |lines: &Stations, grid: &[f64], kind: &str, axis: &str| {
        lines
            .iter()
            .filter(|&(_, &at)| grid.iter().all(|x| (x - at).abs() > STATION_MATCH_TOL))
            .map(|(name, at)| {
                format!(
                    "{kind} {name} at {at} is not one of the {axis}, so nothing marks its line on the surface; add it to \
                     `{axis}` or give an integer"
                )
            })
            .collect::<Vec<_>>()
    };
    [
        beside(sections, rows, "section", "rows"),
        beside(guides, columns, "guide", "columns"),
    ]
    .concat()
}

/// Open sections that run against the others. Of two neighbors, the start of one is then nearer to the end of the other.
fn backward(form: &Form, wires: &Wires<'_>) -> Vec<String> {
    let Form::Loft { sections, .. } = form else {
        return Vec::new();
    };
    let mut names: Vec<(&f64, &String)> = sections.iter().map(|(name, at)| (at, name)).collect();
    names.sort_by(|a, b| a.0.total_cmp(b.0));
    let mut forward = true;
    let runs: Vec<(&String, bool)> = names
        .iter()
        .enumerate()
        .map(|(k, &(_, name))| {
            if k > 0 {
                let ends = |name: &String| [0.0, 1.0].map(|t| wires[name].at(t));
                let ([a, b], [c, d]) = (ends(names[k - 1].1), ends(name));
                forward ^= a.distance(c) + b.distance(d) > a.distance(d) + b.distance(c);
            }
            (name, forward)
        })
        .collect();
    let count = runs.iter().filter(|(_, forward)| *forward).count();
    let most = 2 * count >= runs.len();
    runs.into_iter()
        .filter(|&(_, forward)| forward != most)
        .map(|(name, _)| {
            format!("section {name} runs the other way than its neighbors, so the surface crosses itself; reverse its points")
        })
        .collect()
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

    fn checked(&self) -> Result<(Wires<'_>, [bool; 2]), String> {
        let curves = self.wires()?;
        let closed = self.form.validate(&curves)?;
        validate_curve_region_names(&self.form)?;
        check_axis(&self.columns, closed[0])?;
        check_axis(&self.rows, closed[1])?;
        if let Some(request) = &self.fairness {
            request.validate(closed)?;
        }
        Ok((curves, closed))
    }

    /// Check the authored curves and their intersections without tessellating the patch.
    pub fn validate(&self) -> Result<(), String> {
        let (curves, _) = self.checked()?;
        match &self.form {
            Form::Sweep { rail, across, law, .. } => {
                sweep::start(&curves[rail], *across, law)?;
            }
            Form::Loft { .. } => {
                self.form.sample(&curves, &[], &[], &mut Value::Null)?;
            }
        }
        Ok(())
    }

    pub fn coarse(mut self, stride: usize) -> Result<Value, String> {
        if stride < 2 {
            return Err("coarse stride must be at least two".into());
        }
        let (_, closed) = self.checked()?;
        for (axis, periodic) in [(&mut self.columns, closed[0]), (&mut self.rows, closed[1])] {
            let last = axis[axis.len() - 1];
            let mut subset: Vec<_> = axis.iter().step_by(stride).copied().collect();
            if periodic && subset.len() < 3 {
                subset = (0..3).map(|k| axis[k * axis.len() / 3]).collect();
            }
            if !periodic && subset.last() != Some(&last) {
                subset.push(last);
            }
            *axis = subset;
        }
        // The squared third difference scales with the sixth power of the sample spacing.
        if let Some(request) = &mut self.fairness {
            request.strength /= (stride as f64).powi(6);
        }
        let (mesh, report) = self.evaluate(false)?;
        Ok(
            json!({"columns":self.columns,"rows":self.rows,"positions":mesh.positions,"indices":mesh.indices,
            "budget_enforced":false, "patch":report}),
        )
    }

    pub fn build(&self) -> Result<(Mesh, Value), String> {
        self.evaluate(true)
    }

    fn evaluate(&self, enforce: bool) -> Result<(Mesh, Value), String> {
        let (curves, closed) = self.checked()?;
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
        tag_curve_regions(&mut mesh, &self.form, &self.columns, &self.rows, closed)?;
        mark_places(&mut mesh, &self.form, &self.columns, &self.rows, closed);
        if self.space == Space::Limit {
            let (cage, error) = super::interpolate(&mut mesh, INVERSE_STEPS)?;
            mesh.positions = cage.into();
            report["inverse_max_mm"] = json!(error * f64::from(kata_model::MM_PER_M));
        }
        let cage = super::Cage::new(&mesh)?;
        let surface = cage.surface(1, vec![], false)?;
        let layout = measure::layout(&cage, &surface, u.len(), v.len());
        let points = |x: &[DVec3]| {
            layout
                .iter()
                .map(|&i| super::apply(&surface.rows[i], x))
                .collect::<Vec<_>>()
        };
        let mut sampled = points(&cage.positions);
        if let Some(request) = &self.fairness {
            let mut before = json!({});
            measure::audit(&sampled, &target, &u, &v, closed, &mut before);
            let grid = fair::Grid {
                cage: &cage,
                surface: &surface,
                layout: &layout,
                width: u.len(),
                sweep: matches!(self.form, Form::Sweep { .. }),
                target: &target,
            };
            let (out, mut audit) = grid.solve(request, enforce)?;
            sampled = points(&out);
            mesh.positions = out.into_iter().map(super::float).collect();
            audit["before"] = before["limit"].take();
            report["fairness"] = audit;
        }
        mesh.normals = Some(crate::mesh::vertex_normals(&mesh.positions, &mesh.indices));
        measure::audit(&sampled, &target, &u, &v, closed, &mut report);
        let mut warnings = unmarked(&self.form, &self.columns, &self.rows);
        if !closed[0] {
            warnings.extend(backward(&self.form, &curves));
        }
        report["warnings"] = json!(warnings);
        if let Some(request) = &self.fairness {
            measure::budget(&mut report, request.max_error_m);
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
