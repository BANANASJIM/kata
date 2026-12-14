//! Linearized tension over a skin with local elastic support.
mod sites;

use crate::cuda::{doubles, floats, ids, response, run};
use glam::DVec3;
use kata_lib::subd::{Sampling, sampling};
use kata_model::Mesh;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Write;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Band {
    #[serde(rename = "path_m")]
    path: Vec<sites::Site>,
    fade_m: [f64; 2],
    radius_m: f64,
    lift_m: f64,
    lift_weights: Option<Vec<f64>>,
    #[serde(default)]
    anchor: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Drape {
    length_m: f64,
    #[serde(default)]
    fiber_m: [f64; 3],
    iterations: usize,
    relative_tolerance: f64,
    bands: BTreeMap<String, Band>,
}

pub struct Solution {
    pub positions: Vec<[f32; 3]>,
    pub derivatives: Vec<Vec<[f32; 3]>>,
    pub report: Value,
}

impl Drape {
    fn validate(&self) -> Result<(), String> {
        if self.length_m < 0. || self.iterations == 0 || !(0. < self.relative_tolerance && self.relative_tolerance < 1.)
        {
            return Err("give a nonnegative length_m, positive iterations and relative_tolerance in (0,1)".into());
        }
        if self.bands.is_empty() {
            return Err("provide at least one support band".into());
        }
        for (name, band) in &self.bands {
            let [start, end] = band.fade_m;
            if band.anchor && (band.radius_m != 0. || band.lift_m != 0.) {
                return Err(format!("{name} is an anchor and needs zero radius_m and lift_m"));
            }
            if let Some(weights) = &band.lift_weights
                && (band.anchor || weights.len() != band.path.len())
            {
                return Err(format!(
                    "{name} needs one lift weight per path site on a non-anchor band"
                ));
            }
            if band.path.is_empty() || start < 0. || end <= start || band.radius_m < 0. {
                return Err(format!(
                    "{name} needs a nonempty path_m, 0 <= fade start < end and nonnegative radius_m"
                ));
            }
        }
        Ok(())
    }

    fn send(
        &self,
        map: &Sampling,
        paths: &sites::Paths,
        controls: &[usize],
        out: &mut impl Write,
    ) -> std::io::Result<()> {
        ids(
            out,
            [
                map.controls.len(),
                map.triangles.len() * 3,
                self.bands.len(),
                paths.values().map(Vec::len).sum(),
                self.iterations,
            ],
        )?;
        floats(out, [self.length_m, self.relative_tolerance])?;
        floats(out, self.fiber_m)?;
        ids(out, [controls.len()])?;
        ids(out, controls.iter().copied())?;
        let mut offset = 0;
        for band in self.bands.values() {
            offset += band.path.len();
            ids(out, [offset, usize::from(band.anchor)])?;
            floats(out, band.fade_m)?;
            floats(out, [band.radius_m, band.lift_m])?;
        }
        for (name, path) in paths {
            let weights = &self.bands[*name].lift_weights;
            for (i, &point) in path.iter().enumerate() {
                floats(out, point)?;
                floats(out, [weights.as_ref().map_or(1., |w| w[i])])?;
            }
        }
        floats(out, map.controls.iter().flat_map(DVec3::to_array))?;
        ids(out, map.triangles.iter().flatten().copied())?;
        out.flush()
    }

    pub fn solve(&self, mesh: &Mesh, names: &[String]) -> Result<Solution, String> {
        self.validate()?;
        let controls = names
            .iter()
            .map(|name| {
                self.bands
                    .iter()
                    .position(|(k, b)| k == name && !b.anchor)
                    .ok_or_else(|| format!("expected a support band with lift, got {name}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let map = sampling(mesh, 0)?;
        let paths = sites::resolve(&self.bands, mesh, &map)?;
        let data = run("drape", |out| self.send(&map, &paths, &controls, out))?;
        let (device, buffer) = response(&data)?;
        let count = map.controls.len();
        let bytes = (2 + count * 3) * 8;
        let (columns, flags) = buffer
            .split_at_checked((1 + names.len()) * bytes)
            .ok_or("incomplete drape solution")?;
        if flags.len() != map.triangles.len() {
            return Err("missing drape orientation data".into());
        }
        let mut rows = columns.chunks_exact(bytes);
        let (positions, mut report) = self.column(rows.next().expect("base column"), &map, true)?;
        report["device"] = json!(device);
        report["paths_m"] = json!(paths);
        let (reversed, degenerate) = face_flags(mesh, flags);
        report["reversed_face_ids"] = json!(reversed);
        report["degenerate_input_face_ids"] = json!(degenerate);
        let mut derivatives = Vec::with_capacity(names.len());
        let mut responses = Vec::with_capacity(names.len());
        for (name, row) in names.iter().zip(rows) {
            let (points, mut stats) = self.column(row, &map, false)?;
            stats["band"] = json!(name);
            derivatives.push(points);
            responses.push(stats);
        }
        if !responses.is_empty() {
            report["responses"] = Value::Array(responses);
        }
        Ok(Solution {
            positions,
            derivatives,
            report,
        })
    }

    fn column(&self, data: &[u8], map: &Sampling, base: bool) -> Result<(Vec<[f32; 3]>, Value), String> {
        let (count, body) = data.split_first_chunk::<8>().ok_or("missing drape iteration count")?;
        let iterations = u64::from_le_bytes(*count);
        let result = doubles(body, 1 + map.controls.len() * 3)?;
        let mut moved = 0;
        let mut peak = 0_f64;
        let points: Vec<_> = result[1..]
            .as_chunks::<3>()
            .0
            .iter()
            .zip(&map.controls)
            .map(|(&d, &p)| {
                let delta = DVec3::from(d);
                if !base {
                    return delta.as_vec3().to_array();
                }
                let value = (p + delta).as_vec3();
                moved += usize::from(value != p.as_vec3());
                peak = peak.max(delta.length());
                value.to_array()
            })
            .collect();
        let mut report = json!({
            "iterations":iterations, "relative_residual":result[0],
            "converged":result[0] <= self.relative_tolerance
        });
        if base {
            report["peak_m"] = json!(peak);
            report["moved_points"] = json!(moved);
        }
        Ok((map.columns.iter().map(|&i| points[i]).collect(), report))
    }
}

fn face_flags(mesh: &Mesh, flags: &[u8]) -> (Vec<u64>, Vec<u64>) {
    let faces = mesh.face_keys();
    let polygons = mesh.triangle_polygons();
    let mut reversed = Vec::new();
    let mut degenerate = Vec::new();
    for (&flag, id) in flags.iter().zip(polygons) {
        match flag {
            1 => reversed.push(faces[id as usize]),
            2 => degenerate.push(faces[id as usize]),
            _ => (),
        }
    }
    reversed.dedup();
    degenerate.dedup();
    (reversed, degenerate)
}
