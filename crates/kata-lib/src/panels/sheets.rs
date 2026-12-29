//! Build triangulated grids with station-based stable IDs, morph deltas and chart metadata.
use std::collections::{BTreeMap, BTreeSet, HashMap};

use glam::Vec3;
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
    normals: Option<Rows>,
    #[serde(default)]
    state_normals: BTreeMap<String, Rows>,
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
        if let Some(name) = self.state_normals.keys().find(|k| !self.states.contains_key(*k)) {
            return Err(format!("state_normals: no state {name}"));
        }
        let (closed, mirror) = (self.closed, self.mirror);
        let prepare_rows = |name: &str, rows: &mut Rows, normalize: bool| -> Result<(), String> {
            if rows.len() != n || rows.iter().any(|r| r.len() != m) {
                return Err(format!("{name}: expected {n} rows of {m} points"));
            }
            for (r, row) in rows.iter_mut().enumerate() {
                if normalize {
                    for (c, p) in row.iter_mut().enumerate() {
                        *p = Vec3::from(*p)
                            .try_normalize()
                            .ok_or_else(|| format!("{name}: normal at ({r}, {c}) must be finite and non-zero"))?
                            .to_array();
                    }
                }
                if closed {
                    row.push(row[0]);
                }
                if mirror {
                    for p in row {
                        p[0] = -p[0];
                    }
                }
            }
            Ok(())
        };
        prepare_rows("rows", &mut self.rows, false)?;
        if let Some(normals) = &mut self.normals {
            prepare_rows("normals", normals, true)?;
        }
        for (name, rows) in &mut self.states {
            prepare_rows(name, rows, false)?;
        }
        for (name, rows) in &mut self.state_normals {
            prepare_rows(&format!("state_normals.{name}"), rows, true)?;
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

pub fn build_sheets(mut grids: BTreeMap<String, Sheet>) -> Result<BuiltSheets, String> {
    if grids.is_empty() {
        return Err("give at least one named grid".into());
    }
    let names: BTreeSet<_> = grids.values().flat_map(|s| s.states.keys().cloned()).collect();
    let mut states: BTreeMap<_, Vec<Point>> = names.into_iter().map(|k| (k, Vec::new())).collect();
    let mut strip = Strip::default();
    let mut point_ids = Vec::new();
    let mut regions = BTreeMap::new();
    let mut charts = BTreeMap::new();
    for (name, sheet) in &mut grids {
        if name.is_empty() {
            return Err("grid name must not be empty".into());
        }
        sheet.prepare().map_err(|e| format!("{name}: {e}"))?;
        let first = strip.indices.len();
        let chart = append_rows(&mut strip, &sheet.rows)?;
        point_ids.extend(sheet.ids(name, &chart)?);
        if let Some(uvs) = sheet.uvs.take() {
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
        charts.insert(name.clone(), chart);
    }
    // Separate grids can meet in one pose with opposite normals.
    let normals_at = |points: &[Point], state: Option<&str>| {
        let mut result = Vec::with_capacity(points.len());
        for (name, chart) in &charts {
            let sheet = &grids[name];
            if let Some(rows) = state
                .and_then(|key| sheet.state_normals.get(key))
                .or(sheet.normals.as_ref())
            {
                result.extend(rows.iter().flatten().copied());
                continue;
            }
            let faces: Vec<_> = regions[name.as_str()]
                .iter()
                .map(|&f| strip.indices[f as usize].map(|v| v - u32::try_from(chart.start).expect("strip index")))
                .collect();
            let sample = &points[chart.start..][..chart.rows * chart.columns];
            result.extend(sheet_normals(sample, &faces).0);
        }
        result
    };
    let normals = normals_at(&strip.positions, None);
    let mut morphs = Vec::new();
    for (name, target) in states {
        let mut moved = normals_at(&target, Some(&name));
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

#[cfg(test)]
mod tests {
    use super::*;

    fn open_rows() -> Rows {
        vec![
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            vec![[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        ]
    }

    fn closed_rows() -> Rows {
        vec![
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]],
            vec![[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]],
        ]
    }

    fn sheet(rows: Rows) -> Sheet {
        Sheet {
            rows,
            states: BTreeMap::new(),
            normals: None,
            state_normals: BTreeMap::new(),
            uvs: None,
            closed: false,
            mirror: false,
            flip: false,
        }
    }

    fn build_one(s: Sheet) -> Result<BuiltSheets, String> {
        build_sheets(BTreeMap::from([("card".to_string(), s)]))
    }

    fn assert_vec_close(actual: Point, expected: Point) {
        for (a, b) in actual.into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-6, "expected {expected:?}, got {actual:?}");
        }
    }

    #[test]
    fn renormalizes_non_unit_normals_and_state_normals() {
        let mut s = sheet(open_rows());
        s.normals = Some(vec![vec![[3.0, 4.0, 0.0]; 2]; 2]);
        s.states.insert(
            "blink".into(),
            vec![
                vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
                vec![[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
            ],
        );
        s.state_normals
            .insert("blink".into(), vec![vec![[0.0, 0.0, 5.0]; 2]; 2]);
        let built = build_one(s).expect("valid non-unit normals");
        for &n in &built.normals {
            assert_vec_close(n, [0.6, 0.8, 0.0]);
        }
        assert_eq!(built.morphs.len(), 1);
        assert_eq!(built.morphs[0].0, "blink");
        for &dn in &built.morphs[0].2 {
            assert_vec_close(dn, [-0.6, -0.8, 1.0]);
        }
    }

    #[test]
    fn rejects_zero_and_non_finite_normals() {
        for bad in [
            [0.0, 0.0, 0.0],
            [f32::NAN, 0.0, 1.0],
            [f32::INFINITY, 0.0, 0.0],
            [0.0, f32::NEG_INFINITY, 1.0],
        ] {
            let mut s = sheet(open_rows());
            s.normals = Some(vec![vec![[0.0, 0.0, 1.0], bad], vec![[0.0, 0.0, 1.0]; 2]]);
            let err = build_one(s).err().expect("reject bad rest normal");
            assert!(err.contains("normals: normal at (0, 1)"), "got: {err}");

            let mut s = sheet(open_rows());
            s.states.insert("smile".into(), open_rows());
            s.state_normals.insert(
                "smile".into(),
                vec![vec![[0.0, 0.0, 1.0]; 2], vec![bad, [0.0, 0.0, 1.0]]],
            );
            let err = build_one(s).err().expect("reject bad state normal");
            assert!(err.contains("state_normals.smile: normal at (1, 0)"), "got: {err}");
        }
    }

    #[test]
    fn closed_and_mirror_normalize_wrap_and_flip_normals_and_winding() {
        let mut s = sheet(closed_rows());
        s.closed = true;
        s.mirror = true;
        s.normals = Some(vec![vec![[3.0, 4.0, 0.0]; 3]; 2]);
        s.states.insert(
            "blink".into(),
            vec![
                vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 2.0]],
                vec![[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 2.0]],
            ],
        );
        s.state_normals
            .insert("blink".into(), vec![vec![[0.0, 2.0, 0.0]; 3]; 2]);
        let built = build_one(s).expect("valid closed mirrored sheet");
        let mut plain = sheet(closed_rows());
        plain.closed = true;
        let unmirrored = build_one(plain).expect("valid closed sheet");
        assert_eq!(built.positions.len(), 8);
        assert_eq!(built.charts["card"].columns, 4);
        assert!(built.positions.iter().all(|p| p[0] <= 0.0));
        for (mirrored_face, plain_face) in built.indices.iter().zip(&unmirrored.indices) {
            assert_eq!(*mirrored_face, [plain_face[0], plain_face[2], plain_face[1]]);
        }
        for &n in &built.normals {
            assert_vec_close(n, [-0.6, 0.8, 0.0]);
        }
        for &dn in &built.morphs[0].2 {
            assert_vec_close(dn, [0.6, 0.2, 0.0]);
        }
        assert_eq!(built.point_ids[0], built.point_ids[3]);
        assert_eq!(built.point_ids[4], built.point_ids[7]);
    }

    #[test]
    fn rejects_shape_and_missing_state_errors_with_state_name() {
        let mut missing = sheet(open_rows());
        missing
            .state_normals
            .insert("ghost".into(), vec![vec![[0.0, 0.0, 1.0]; 2]; 2]);
        let err = build_one(missing).err().expect("reject missing state");
        assert!(err.contains("state_normals: no state ghost"), "got: {err}");

        let mut bad_shape = sheet(open_rows());
        bad_shape.states.insert("blink".into(), open_rows());
        bad_shape
            .state_normals
            .insert("blink".into(), vec![vec![[0.0, 0.0, 1.0]; 2]]);
        let err = build_one(bad_shape).err().expect("reject state_normals row count");
        assert!(
            err.contains("state_normals.blink: expected 2 rows of 2 points"),
            "got: {err}"
        );

        let mut bad_normals = sheet(open_rows());
        bad_normals.normals = Some(vec![vec![[0.0, 0.0, 1.0]], vec![[0.0, 0.0, 1.0]; 2]]);
        let err = build_one(bad_normals).err().expect("reject normals column count");
        assert!(err.contains("normals: expected 2 rows of 2 points"), "got: {err}");

        let mut too_narrow_closed = sheet(open_rows());
        too_narrow_closed.closed = true;
        let err = build_one(too_narrow_closed).err().expect("reject 2-column closed ring");
        assert!(err.contains("closed ring"), "got: {err}");

        let mut bad_uvs = sheet(open_rows());
        bad_uvs.uvs = Some(vec![vec![[0.0, 0.0]; 3]; 2]);
        let err = build_one(bad_uvs).err().expect("reject uvs shape");
        assert!(err.contains("uvs: expected 2 rows of 2 pairs"), "got: {err}");
    }
}
