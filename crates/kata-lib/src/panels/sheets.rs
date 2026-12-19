//! Build triangulated grids with station-based stable IDs, morph deltas and chart metadata.
use std::collections::{BTreeMap, BTreeSet, HashMap};

use kata_model::element_id;
use serde::Deserialize;

use super::station::{Wall, station_id};
use super::{Chart, append_rows, face_range, sheet_normals};
use crate::strip::Strip;

type Point = [f32; 3];
type Rows = Vec<Vec<Point>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sheet {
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

    fn ids(&self, name: &str, chart: &Chart) -> Result<Vec<u64>, String> {
        let steps = u16::try_from(chart.rows - 1).map_err(|_| "too many rows")?;
        let columns = u16::try_from(chart.columns).map_err(|_| "too many columns")?;
        let cols = usize::from(columns);
        let mut seen = HashMap::new();
        Ok((0..=usize::from(steps))
            .flat_map(|row| (0..cols).map(move |col| (row, col)))
            .map(|(row, col)| {
                let point = |rows: &Rows| rows[row][col].map(|x| if x == 0.0 { 0 } else { x.to_bits() });
                let key = std::iter::once(&self.rows)
                    .chain(self.states.values())
                    .map(point)
                    .collect::<Vec<_>>();
                *seen.entry(key).or_insert_with(|| {
                    let u = f32::from(u16::try_from(col).expect("column")) / f32::from(columns - 1);
                    let v = f32::from(u16::try_from(row).expect("row")) / f32::from(steps);
                    station_id(name, Wall::Outer, None, u, v)
                })
            })
            .collect())
    }
}

fn delta(target: &[Point], rest: &[Point]) -> Vec<Point> {
    target
        .iter()
        .zip(rest)
        .map(|(a, b)| [a[0] - b[0], a[1] - b[1], a[2] - b[2]])
        .collect()
}

pub struct BuiltSheets {
    pub positions: Vec<Point>,
    pub indices: Vec<[u32; 3]>,
    pub point_ids: Vec<u64>,
    pub face_ids: Vec<u64>,
    pub uvs: Vec<[f32; 2]>,
    pub normals: Vec<Point>,
    pub regions: BTreeMap<String, Vec<u32>>,
    pub morphs: Vec<(String, Vec<Point>, Vec<Point>)>,
    pub charts: BTreeMap<String, Chart>,
}

pub fn build_sheets(grids: BTreeMap<String, Sheet>) -> Result<BuiltSheets, String> {
    if grids.is_empty() {
        return Err("give at least one named grid".into());
    }
    let names: BTreeSet<_> = grids.values().flat_map(|s| s.states.keys().cloned()).collect();
    let mut states: BTreeMap<_, Vec<Point>> = names.into_iter().map(|k| (k, Vec::new())).collect();
    let mut strip = Strip::default();
    let mut point_ids = Vec::new();
    let mut regions = BTreeMap::new();
    let mut charts = BTreeMap::new();
    for (name, mut sheet) in grids {
        if name.is_empty() {
            return Err("grid name must not be empty".into());
        }
        sheet.prepare().map_err(|e| format!("{name}: {e}"))?;
        let first = strip.indices.len();
        let chart = append_rows(&mut strip, &sheet.rows)?;
        point_ids.extend(sheet.ids(&name, &chart)?);
        if let Some(uvs) = sheet.uvs {
            strip.uvs.truncate(chart.start);
            strip.uvs.extend(uvs.into_iter().flatten());
        }
        for (key, target) in &mut states {
            target.extend(sheet.states.get(key).unwrap_or(&sheet.rows).iter().flatten());
        }
        let faces = strip.indices.split_off(first);
        for mut face in faces {
            let [a, b, c] = face.map(|i| point_ids[i as usize]);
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
        regions.insert(name.clone(), face_range(first, strip.indices.len())?.to_vec());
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
            if *normal == [0.0, 0.0, 0.0] {
                *normal = *rest;
            }
        }
        morphs.push((name, delta(&target, &strip.positions), delta(&moved, &normals)));
    }
    let face_ids: Vec<u64> = strip
        .indices
        .iter()
        .map(|f| element_id(&f.map(|i| point_ids[i as usize])))
        .collect();
    Ok(BuiltSheets {
        positions: strip.positions,
        indices: strip.indices,
        point_ids,
        face_ids,
        uvs: strip.uvs,
        normals,
        regions,
        morphs,
        charts,
    })
}
