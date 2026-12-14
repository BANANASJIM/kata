//! Optional native CUDA worker. The executable comes only from the host environment.
//! Counts and indices are little-endian u64, coefficients are binary64.
use super::solve::{Problem, Progress};
use glam::DVec3;
use serde_json::{Value, json};
use std::{
    ffi::OsStr,
    io::{self, BufWriter, Write},
    process::{Command, Stdio},
};

fn ids(out: &mut impl Write, values: impl IntoIterator<Item = usize>) -> io::Result<()> {
    for i in values {
        out.write_all(&(i as u64).to_le_bytes())?;
    }
    Ok(())
}

fn floats(out: &mut impl Write, values: impl IntoIterator<Item = f64>) -> io::Result<()> {
    for x in values {
        out.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

impl Problem<'_> {
    fn write(&self, out: &mut impl Write, state: &[DVec3]) -> io::Result<()> {
        let s = self.settings;
        let skin = self.shell.skin;
        let n = self.mass.len();
        ids(out, [s.iterations, s.history])?;
        floats(out, [s.tolerance_n, s.armijo])?;
        ids(out, [state.len(), self.shell.map.rows.len()])?;
        floats(
            out,
            [
                s.barrier,
                skin.bond.compression,
                skin.bond.separation,
                skin.bond.tangent,
                skin.rest_scale.unwrap_or(1.).powi(2),
                skin.area_modulus,
            ],
        )?;
        let rows = self
            .shell
            .anchors
            .iter()
            .map(|r| (0, r))
            .chain(self.shell.map.rows.iter().map(|r| (n, r)));
        let mut start = 0;
        ids(out, [start])?;
        for (_, row) in rows.clone() {
            start += row.len();
            ids(out, [start])?;
        }
        for (shift, row) in rows {
            for &(id, w) in row {
                ids(out, [id + shift])?;
                floats(out, [w])?;
            }
        }
        floats(out, self.rest.iter().flat_map(DVec3::to_array))?;
        for i in 0..state.len() {
            floats(out, (self.gravity * self.mass.get(i).copied().unwrap_or(0.)).to_array())?;
        }
        floats(
            out,
            self.scale
                .iter()
                .zip(self.fixed)
                .map(|(v, pin)| if *pin { 0. } else { v.recip() }),
        )?;
        ids(out, [self.cells.len()])?;
        for t in self.cells {
            ids(out, t.ids)?;
            floats(out, t.inverse.to_cols_array())?;
            floats(out, [t.volume, t.mu, t.kappa])?;
        }
        ids(out, [self.shell.areas.len()])?;
        for (&tri, &area) in self.shell.map.triangles.iter().zip(&self.shell.areas) {
            ids(out, tri)?;
            floats(out, [area])?;
        }
        ids(out, [self.shell.edges.len()])?;
        for edge in &self.shell.edges {
            ids(out, edge.ends)?;
            floats(out, [edge.length, edge.stiffness])?;
        }
        ids(out, [self.shell.hinges.len()])?;
        for hinge in &self.shell.hinges {
            ids(out, hinge.ids)?;
            floats(out, hinge.angle)?;
            floats(out, [hinge.stiffness])?;
        }
        floats(out, state.iter().flat_map(DVec3::to_array))?;
        out.flush()
    }

    pub(super) fn solve(&self, path: &OsStr, state: &mut [DVec3]) -> Result<(Progress, Value), String> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("KATA_TISSUE_CUDA: {e}"))?;
        let sent = self.write(&mut BufWriter::new(child.stdin.take().expect("piped input")), state);
        let output = child.wait_with_output().map_err(|e| e.to_string())?;
        if !output.status.success() {
            return Err(format!(
                "CUDA worker {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        sent.map_err(|e| e.to_string())?;
        let mut rows = output.stdout.splitn(3, |b| *b == b'\n');
        let name = String::from_utf8_lossy(rows.next().expect("first split"));
        let header = String::from_utf8_lossy(rows.next().ok_or("missing CUDA progress")?);
        let mut numbers = header.split_whitespace();
        let iterations = numbers
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or("invalid CUDA iterations")?;
        let mut number = || {
            numbers
                .next()
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|x| x.is_finite())
                .ok_or("invalid CUDA progress")
        };
        let residual_n = number()?;
        let progress = Progress {
            iterations,
            converged: residual_n <= self.settings.tolerance_n,
            residual_n,
            increment_m: number()?,
            energy_j: number()?,
            decrease_j: number()?,
        };
        let report = json!({"device":name,"seconds":number()?,"residual_n":residual_n,"energy_j":progress.energy_j});
        let data = rows
            .next()
            .filter(|d| d.len() == state.len() * 24)
            .ok_or("invalid CUDA state length")?;
        for ((p, &fixed), xyz) in state.iter_mut().zip(self.fixed).zip(data.as_chunks::<24>().0) {
            let v = DVec3::from_array(std::array::from_fn(|i| f64::from_le_bytes(xyz.as_chunks::<8>().0[i])));
            if !v.is_finite() || fixed && v != *p {
                return Err("invalid CUDA state or displaced pin".into());
            }
            *p = v;
        }
        Ok((progress, report))
    }
}
