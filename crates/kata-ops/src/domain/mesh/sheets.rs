//! Connect corresponding samples without choosing how the surface is sampled.
use std::collections::{BTreeMap, BTreeSet, HashMap};

use glam::Vec3;
use kata_lib::panels::{append_rows, face_range, sheet_normals, station};
use kata_lib::strip::Strip;
use kata_model::{Mesh, Morph, OpSpec, SemanticPath, Ty};
use serde::Deserialize;

use crate::spec::{op, param};
use crate::{Args, Error, Out, input};

pub const SPEC: OpSpec = op(
    crate::recipe::SHEETS,
    "Connect named sample grids into one Part. Down cross across faces out. Points are row-major in sorted name order. \
     Each name gives a face region and a chart {start, rows, columns} in the recipe. Stable IDs follow normalized row and column fractions, independent of UVs. \
     Exact copies within a sheet share a point only when coincident in every state. Use freeform to install the result.",
    &[param("grids", "{name: {rows: [R,C,3], states: {expression: absolute [R,C,3]}, uvs: [R,C,2], closed, flip, mirror}}. \
       Only rows is required. Missing states hold rest. UV defaults to column and row fractions, V down. closed repeats \
       the first column at the end for a seam (supply C+1 UVs per row). flip reverses winding. mirror reflects X in \
       every state and corrects winding.").of(Ty::Object("Grids")).unit("m")],
    &[],
).returns(Ty::Value("Part")).errors(&["invalid_input"])
.examples(&["part = kata.sheets({'fold': {'rows': rest, 'states': {'lift': raised}}})"]);

type Point = [f32; 3];
type Rows = Vec<Vec<Point>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sheet {
    rows: Rows,
    #[serde(default)]
    states: BTreeMap<String, Rows>,
    uvs: Option<Vec<Vec<[f32; 2]>>>,
    #[serde(default)]
    closed: bool,
    #[serde(default)]
    mirror: bool,
    #[serde(default)]
    flip: bool,
}

impl Sheet {
    fn prepare(&mut self) -> Result<(), String> {
        let n = self.rows.len();
        let m = self.rows.first().map_or(0, Vec::len);
        if n < 2 || m < 2 + usize::from(self.closed) {
            return Err("give at least two rows and two columns (three around a closed ring)".into());
        }
        for (name, rows) in
            std::iter::once(("rows", &mut self.rows)).chain(self.states.iter_mut().map(|(k, v)| (k.as_str(), v)))
        {
            if rows.len() != n || rows.iter().any(|r| r.len() != m) {
                return Err(format!("{name}: expected {n} rows of {m} points"));
            }
            for row in rows {
                if self.closed {
                    row.push(row[0]);
                }
                if self.mirror {
                    for p in row {
                        p[0] = -p[0];
                    }
                }
            }
        }
        let columns = self.rows[0].len();
        if self
            .uvs
            .as_ref()
            .is_some_and(|uv| uv.len() != n || uv.iter().any(|r| r.len() != columns))
        {
            return Err(format!("uvs: expected {n} rows of {columns} pairs"));
        }
        Ok(())
    }

    fn ids(&self, name: SemanticPath) -> Result<Vec<u64>, String> {
        let grid = station::Grid {
            name,
            wall: station::Wall::Outer,
            segments: None,
            steps: u16::try_from(self.rows.len() - 1).map_err(|_| "too many rows")?,
            columns: u16::try_from(self.rows[0].len()).map_err(|_| "too many columns")?,
        };
        let mut seen = HashMap::new();
        Ok(grid
            .samples()
            .enumerate()
            .map(|(i, s)| {
                let point = |rows: &Rows| {
                    rows[i / usize::from(grid.columns)][i % usize::from(grid.columns)]
                        .map(|x| if x == 0.0 { 0 } else { x.to_bits() })
                };
                let key = std::iter::once(&self.rows)
                    .chain(self.states.values())
                    .map(point)
                    .collect::<Vec<_>>();
                *seen.entry(key).or_insert_with(|| s.id())
            })
            .collect())
    }
}

fn delta(target: &[Point], rest: &[Point]) -> kata_model::Column<Point> {
    target
        .iter()
        .zip(rest)
        .map(|(&a, &b)| (Vec3::from(a) - Vec3::from(b)).to_array())
        .collect()
}

fn build(grids: BTreeMap<SemanticPath, Sheet>) -> Result<Mesh, String> {
    if grids.is_empty() {
        return Err("give at least one named grid".into());
    }
    let names: BTreeSet<_> = grids.values().flat_map(|s| s.states.keys().cloned()).collect();
    let mut states: BTreeMap<_, Vec<Point>> = names.into_iter().map(|k| (k, Vec::new())).collect();
    let mut strip = Strip::default();
    let mut ids = Vec::new();
    let mut regions = BTreeMap::new();
    let mut charts = kata_lib::panels::Layout::new();
    for (name, mut sheet) in grids {
        sheet.prepare().map_err(|e| format!("{name}: {e}"))?;
        let first = strip.indices.len();
        let chart = append_rows(&mut strip, &sheet.rows)?;
        ids.extend(sheet.ids(name.clone())?);
        if let Some(uvs) = sheet.uvs {
            strip.uvs.truncate(chart.start);
            strip.uvs.extend(uvs.into_iter().flatten());
        }
        for (key, target) in &mut states {
            target.extend(sheet.states.get(key).unwrap_or(&sheet.rows).iter().flatten());
        }
        let faces = strip.indices.split_off(first);
        for mut face in faces {
            let [a, b, c] = face.map(|i| ids[i as usize]);
            if a != b && b != c && c != a {
                if sheet.mirror != sheet.flip {
                    face.swap(1, 2);
                }
                strip.indices.push(face);
            }
        }
        if first == strip.indices.len() {
            return Err(format!("{name}: all faces collapsed"));
        }
        regions.insert(name.to_string(), face_range(first, strip.indices.len())?);
        charts.insert(name, chart);
    }
    // Separate grids can meet in one pose with opposite normals.
    let normals_at = |points: &[Point]| {
        let mut result = Vec::with_capacity(points.len());
        for (name, chart) in &charts {
            let faces: Vec<_> = regions[name.as_str()]
                .iter()
                .map(|&f| strip.indices[f as usize].map(|v| v - u32::try_from(chart.start).expect("strip index")))
                .collect();
            let sample = &points[chart.start..][..chart.rows * chart.columns];
            result.extend(sheet_normals(sample, &faces).0);
        }
        result
    };
    let normals = normals_at(&strip.positions);
    let mut morphs = Vec::new();
    for (name, target) in states {
        let mut moved = normals_at(&target);
        for (normal, rest) in moved.iter_mut().zip(&normals) {
            if Vec3::from(*normal) == Vec3::ZERO {
                *normal = *rest;
            }
        }
        morphs.push((
            name,
            Morph {
                positions: delta(&target, &strip.positions),
                normals: Some(delta(&moved, &normals)),
            },
        ));
    }
    let mut mesh = Mesh {
        positions: strip.positions.into(),
        indices: strip.indices.into(),
        uvs: Some(strip.uvs.into()),
        normals: Some(normals.into()),
        regions,
        morphs,
        ..Mesh::default()
    };
    station::identify(&mut mesh, ids);
    crate::recipe::stamp(&mut mesh, SPEC.name, serde_json::json!({"charts":charts}));
    mesh.validate()?;
    Ok(mesh)
}

pub(super) fn run(args: &Args<'_>) -> Result<Out, Error> {
    Ok(Out::Part(Box::new(build(args.json("grids")?).map_err(input)?)))
}
