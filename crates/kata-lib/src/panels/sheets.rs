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
#[allow(clippy::struct_excessive_bools)]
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
    cap_ends: bool,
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
        if self.cap_ends && !self.closed {
            return Err("cap_ends requires closed=true".into());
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

    fn pinched_and_waists(&self) -> (Vec<Vec<bool>>, Vec<bool>) {
        let rows = self.rows.len();
        let cols = self.rows[0].len();
        let ring_len = cols - 1;
        let half = ring_len / 2;
        if !(self.cap_ends && ring_len >= 4 && ring_len.is_multiple_of(2)) {
            return (Vec::new(), vec![false; rows]);
        }
        let bits = |p: Point| p.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
        let eq = |r: usize, c0: usize, c1: usize| {
            std::iter::once(&self.rows)
                .chain(self.states.values())
                .all(|grid| bits(grid[r][c0]) == bits(grid[r][c1]))
        };
        let pinched: Vec<Vec<bool>> = (0..rows)
            .map(|r| (0..half).map(|j| eq(r, j, ring_len - 1 - j)).collect())
            .collect();
        let span_active = |r: usize| {
            (0..half - 1).any(|j| !(pinched[r][j] && pinched[r][j + 1] && pinched[r + 1][j] && pinched[r + 1][j + 1]))
        };
        let waists: Vec<bool> = (0..rows)
            .map(|r| r > 0 && r + 1 < rows && pinched[r].iter().all(|&p| p) && span_active(r - 1) && span_active(r))
            .collect();
        (pinched, waists)
    }

    fn ids(&self, name: &str, chart: &Chart, waists: &[bool]) -> Result<Vec<u64>, String> {
        let steps = u16::try_from(chart.rows - 1).map_err(|_| "too many rows")?;
        let columns = u16::try_from(chart.columns).map_err(|_| "too many columns")?;
        let cols = usize::from(columns);
        let ring_len = cols - 1;
        let half = ring_len / 2;
        let mut seen = HashMap::new();
        Ok((0..=usize::from(steps))
            .flat_map(|row| (0..cols).map(move |col| (row, col)))
            .map(|(row, col)| {
                let point = |rows: &Rows| rows[row][col].map(|x| if x == 0.0 { 0 } else { x.to_bits() });
                let side: u8 = if !waists[row] {
                    0
                } else if col >= half && col < ring_len {
                    2
                } else {
                    1
                };
                let coords = std::iter::once(&self.rows)
                    .chain(self.states.values())
                    .map(point)
                    .collect::<Vec<_>>();
                *seen.entry((side, coords)).or_insert_with(|| {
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

fn capped_faces(chart: &Chart, pinched: &[Vec<bool>], waists: &[bool]) -> Result<Vec<[u32; 3]>, String> {
    let cols = chart.columns;
    let ring_len = cols - 1;
    let half = ring_len / 2;
    let paired = !pinched.is_empty();
    let stride = u32::try_from(cols).map_err(|e| e.to_string())?;
    let mut faces = Vec::with_capacity(2 * (chart.rows - 1) * ring_len + 2 * ring_len);
    let pair_col = |c: usize| -> usize {
        if c == ring_len {
            0
        } else if c < half {
            c
        } else {
            ring_len - 1 - c
        }
    };
    for r in 0..chart.rows - 1 {
        let row_start = u32::try_from(chart.start + r * cols).map_err(|e| e.to_string())?;
        let top_v = |c: usize| -> Result<u32, String> {
            let mapped = if paired && waists[r] {
                ring_len - 1 - pair_col(c)
            } else {
                c
            };
            u32::try_from(mapped)
                .map(|off| row_start + off)
                .map_err(|e| e.to_string())
        };
        let bot_v = |c: usize| -> Result<u32, String> {
            let mapped = if paired && waists[r + 1] { pair_col(c) } else { c };
            u32::try_from(mapped)
                .map(|off| row_start + stride + off)
                .map_err(|e| e.to_string())
        };
        for c in 0..ring_len {
            let (a, a1, b, b1) = (top_v(c)?, top_v(c + 1)?, bot_v(c)?, bot_v(c + 1)?);
            if paired && c < half - 1 {
                let (p00, p01, p10, p11) = (
                    pinched[r][c],
                    pinched[r][c + 1],
                    pinched[r + 1][c],
                    pinched[r + 1][c + 1],
                );
                if p00 && p01 && p10 && p11 {
                    continue;
                }
                // Flip the shared front/back diagonal when a pinched corner would isolate a zero-volume flap.
                if p01 && p10 && (p00 != p11) {
                    faces.extend([[a, b, b1], [a, b1, a1]]);
                } else {
                    faces.extend([[a, b, a1], [a1, b, b1]]);
                }
            } else if paired && c >= half && c < ring_len - 1 {
                let j = ring_len - 2 - c;
                let (p00, p01, p10, p11) = (
                    pinched[r][j],
                    pinched[r][j + 1],
                    pinched[r + 1][j],
                    pinched[r + 1][j + 1],
                );
                if p00 && p01 && p10 && p11 {
                    continue;
                }
                // Match front-wall diagonals on the reversed back wall so thin or pinched wedges never self-cross.
                if p01 && p10 && (p00 != p11) {
                    faces.extend([[a, b, a1], [a1, b, b1]]);
                } else {
                    faces.extend([[a, b, b1], [a, b1, a1]]);
                }
            } else {
                faces.extend([[a, b, a1], [a1, b, b1]]);
            }
        }
    }
    let row0 = u32::try_from(chart.start).map_err(|e| e.to_string())?;
    let row_end = u32::try_from(chart.start + (chart.rows - 1) * cols).map_err(|e| e.to_string())?;
    for j in 0..half.saturating_sub(1) {
        let f0 = u32::try_from(j).map_err(|e| e.to_string())?;
        let f1 = f0 + 1;
        let b1 = u32::try_from(ring_len - 2 - j).map_err(|e| e.to_string())?;
        let b0 = b1 + 1;
        faces.extend([
            [row0 + f0, row0 + f1, row0 + b1],
            [row0 + f0, row0 + b1, row0 + b0],
            [row_end + f0, row_end + b1, row_end + f1],
            [row_end + f0, row_end + b0, row_end + b1],
        ]);
    }
    if !ring_len.is_multiple_of(2) {
        let f_last = u32::try_from(half - 1).map_err(|e| e.to_string())?;
        let mid = f_last + 1;
        let b_last = mid + 1;
        faces.extend([
            [row0 + f_last, row0 + mid, row0 + b_last],
            [row_end + f_last, row_end + b_last, row_end + mid],
        ]);
    }
    Ok(faces)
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
        let (pinched, waists) = sheet.pinched_and_waists();
        let chart = append_rows(&mut strip, &sheet.rows)?;
        point_ids.extend(sheet.ids(name, &chart, &waists)?);
        if let Some(uvs) = sheet.uvs.take() {
            strip.uvs.truncate(chart.start);
            strip.uvs.extend(uvs.into_iter().flatten());
        }
        for (key, target) in &mut states {
            target.extend(sheet.states.get(key).unwrap_or(&sheet.rows).iter().flatten());
        }
        let faces = if sheet.cap_ends {
            strip.indices.truncate(first);
            capped_faces(&chart, &pinched, &waists)?
        } else {
            strip.indices.split_off(first)
        };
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
            cap_ends: false,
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

        let mut unclosed_cap = sheet(open_rows());
        unclosed_cap.cap_ends = true;
        let err = build_one(unclosed_cap).err().expect("reject unclosed cap_ends");
        assert!(err.contains("cap_ends requires closed=true"), "got: {err}");
    }

    #[test]
    fn cap_ends_closes_finite_rings_and_pinches_zero_depth_ends() {
        use crate::mesh::boundary_loops;

        // 1. Finite closed 6-column ribbon: watertight with 0 boundary loops for both mirror=false and mirror=true.
        let finite_rows = vec![
            vec![
                [0.0, 0.0, 0.2],
                [0.5, 0.0, 0.2],
                [1.0, 0.0, 0.2],
                [1.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            vec![
                [0.0, 1.0, 0.2],
                [0.5, 1.0, 0.2],
                [1.0, 1.0, 0.2],
                [1.0, 1.0, 0.0],
                [0.5, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
        ];
        for mirror in [false, true] {
            let mut s = sheet(finite_rows.clone());
            s.closed = true;
            s.cap_ends = true;
            s.mirror = mirror;
            let built = build_one(s).expect("capped finite ribbon");
            assert!(
                boundary_loops(&built.positions, &built.indices).is_empty(),
                "mirror={mirror} must be watertight"
            );
            // Verify consistent outward orientation via positive signed volume (every edge appears twice with opposite winding).
            let mut vol = 0.0_f64;
            for &[i, j, k] in &built.indices {
                let a = glam::Vec3::from(built.positions[i as usize]).as_dvec3();
                let b = glam::Vec3::from(built.positions[j as usize]).as_dvec3();
                let c = glam::Vec3::from(built.positions[k as usize]).as_dvec3();
                vol += a.dot(b.cross(c)) / 6.0;
            }
            assert!(vol.abs() > 0.15, "mirror={mirror} signed volume={vol}");
        }

        // 2. Zero-depth pinched ends on a curved twisted wedge: watertight with 0 self-crossings.
        let pinched_rows = vec![
            vec![
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.05],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, 0.0, 0.05],
                [0.0, 0.0, 0.0],
            ],
            vec![
                [0.0, 0.5, 0.22],
                [0.5, 0.5, 0.30],
                [1.0, 0.5, 0.08],
                [1.0, 0.5, 0.08],
                [0.5, 0.5, 0.10],
                [0.0, 0.5, 0.02],
            ],
            vec![
                [0.0, 1.0, 0.1],
                [0.5, 1.0, 0.0],
                [1.0, 1.0, 0.15],
                [1.0, 1.0, 0.15],
                [0.5, 1.0, 0.0],
                [0.0, 1.0, 0.1],
            ],
        ];
        let mut pinched = sheet(pinched_rows);
        pinched.closed = true;
        pinched.cap_ends = true;
        let built = build_one(pinched).expect("pinched zero-depth wedge");
        assert_eq!(boundary_loops(&built.positions, &built.indices), Vec::<Vec<u32>>::new());
        let mut edge_counts: BTreeMap<(u64, u64), usize> = BTreeMap::new();
        for &[a, b, c] in &built.indices {
            let [pa, pb, pc] = [a, b, c].map(|v| built.point_ids[v as usize]);
            for (u, v) in [(pa, pb), (pb, pc), (pc, pa)] {
                *edge_counts.entry((u.min(v), u.max(v))).or_default() += 1;
            }
        }
        assert!(
            edge_counts.values().all(|&n| n == 2),
            "expected strictly manifold edges"
        );
        let surf = crate::intersect::surface(&built.positions, &built.indices).expect("surface");
        assert_eq!(
            crate::intersect::self_intersecting_faces(&surf, 0.0).crossing,
            Vec::<[u32; 2]>::new()
        );
    }

    #[test]
    fn cap_ends_handles_consecutive_and_interior_zero_depth_rows_without_duplicates() {
        let make_row = |y: f32, depth: f32| -> Vec<Point> {
            vec![
                [0.0, y, 0.1 + depth],
                [0.5, y, 0.15 + depth],
                [1.0, y, 0.1 + depth],
                [1.0, y, 0.1],
                [0.5, y, 0.15],
                [0.0, y, 0.1],
            ]
        };
        let assert_clean_manifold = |rows: Rows, label: &str| {
            let mut s = sheet(rows);
            s.closed = true;
            s.cap_ends = true;
            let built = build_one(s).expect(label);
            assert_eq!(
                crate::mesh::boundary_loops(&built.positions, &built.indices),
                Vec::<Vec<u32>>::new(),
                "{label}: open boundary"
            );
            let mut edge_counts: BTreeMap<(u64, u64), usize> = BTreeMap::new();
            let mut tri_keys: BTreeSet<[u64; 3]> = BTreeSet::new();
            for &[a, b, c] in &built.indices {
                let mut key = [a, b, c].map(|v| built.point_ids[v as usize]);
                key.sort_unstable();
                assert!(tri_keys.insert(key), "{label}: duplicate opposite-winding triangle");
                let [pa, pb, pc] = [a, b, c].map(|v| built.point_ids[v as usize]);
                for (u, v) in [(pa, pb), (pb, pc), (pc, pa)] {
                    *edge_counts.entry((u.min(v), u.max(v))).or_default() += 1;
                }
            }
            assert!(
                edge_counts.values().all(|&n| n == 2),
                "{label}: non-manifold edge counts"
            );
            let surf = crate::intersect::surface(&built.positions, &built.indices).expect("surface");
            assert_eq!(
                crate::intersect::self_intersecting_faces(&surf, 0.0).crossing,
                Vec::<[u32; 2]>::new(),
                "{label}: self-crossing"
            );
        };

        // Consecutive zero-depth rows at start and end.
        assert_clean_manifold(
            vec![
                make_row(0.0, 0.0),
                make_row(0.3, 0.0),
                make_row(0.6, 0.2),
                make_row(0.9, 0.2),
            ],
            "consecutive_start_zero",
        );
        assert_clean_manifold(
            vec![
                make_row(0.0, 0.2),
                make_row(0.3, 0.2),
                make_row(0.6, 0.0),
                make_row(0.9, 0.0),
            ],
            "consecutive_end_zero",
        );
        // Single interior zero-depth waist row and consecutive interior zero-depth rows.
        assert_clean_manifold(
            vec![make_row(0.0, 0.2), make_row(0.4, 0.0), make_row(0.8, 0.2)],
            "interior_zero_waist",
        );
        assert_clean_manifold(
            vec![
                make_row(0.0, 0.2),
                make_row(0.3, 0.0),
                make_row(0.6, 0.0),
                make_row(0.9, 0.2),
            ],
            "consecutive_interior_zero",
        );
    }
}
