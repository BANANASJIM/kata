//! Linearized tension over a skin with local elastic support.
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
    path: Vec<[f64; 3]>,
    fade_m: [f64; 2],
    radius_m: f64,
    lift_m: f64,
    #[serde(default)]
    anchor: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Drape {
    length_m: f64,
    iterations: usize,
    relative_tolerance: f64,
    bands: BTreeMap<String, Band>,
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
            if band.path.is_empty() || start < 0. || end <= start || band.radius_m < 0. {
                return Err(format!(
                    "{name} needs a nonempty path_m, 0 <= fade start < end and nonnegative radius_m"
                ));
            }
        }
        Ok(())
    }

    fn send(&self, map: &Sampling, out: &mut impl Write) -> std::io::Result<()> {
        let count = self.bands.values().map(|b| b.path.len()).sum();
        ids(
            out,
            [
                map.controls.len(),
                map.triangles.len() * 3,
                self.bands.len(),
                count,
                self.iterations,
            ],
        )?;
        floats(out, [self.length_m, self.relative_tolerance])?;
        let mut offset = 0;
        for band in self.bands.values() {
            offset += band.path.len();
            ids(out, [offset, usize::from(band.anchor)])?;
            floats(out, band.fade_m)?;
            floats(out, [band.radius_m, band.lift_m])?;
        }
        floats(out, self.bands.values().flat_map(|b| b.path.iter().flatten().copied()))?;
        floats(out, map.controls.iter().flat_map(DVec3::to_array))?;
        ids(out, map.triangles.iter().flatten().copied())?;
        out.flush()
    }

    pub fn solve(&self, mesh: &Mesh) -> Result<(Vec<[f32; 3]>, Value), String> {
        self.validate()?;
        let map = sampling(mesh, 0)?;
        let data = run("drape", |out| self.send(&map, out))?;
        let (device, buffer) = response(&data)?;
        let (count, body) = buffer.split_first_chunk::<8>().ok_or("missing drape iteration count")?;
        let iterations = u64::from_le_bytes(*count);
        let (solution, flags) = body
            .split_at_checked((1 + map.controls.len() * 3) * 8)
            .ok_or("incomplete drape solution")?;
        if flags.len() != map.triangles.len() {
            return Err("missing drape orientation data".into());
        }
        let result = doubles(solution, 1 + map.controls.len() * 3)?;
        let delta = result[1..].as_chunks::<3>().0;
        let (mut moved, mut peak) = (0, 0_f64);
        let points: Vec<_> = map
            .controls
            .iter()
            .zip(delta)
            .map(|(&p, &d)| {
                let q = DVec3::from(d);
                let new = (p + q).as_vec3();
                moved += usize::from(new != p.as_vec3());
                peak = peak.max(q.length());
                new
            })
            .collect();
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
        let positions = map.columns.iter().map(|&i| points[i].to_array()).collect();
        Ok((
            positions,
            json!({
                "device": device, "iterations":iterations,
                "relative_residual":result[0], "converged":result[0] <= self.relative_tolerance,
                "peak_m":peak, "moved_points":moved, "reversed_face_ids":reversed, "degenerate_input_face_ids":degenerate
            }),
        ))
    }
}
