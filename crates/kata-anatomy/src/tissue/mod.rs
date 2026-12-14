#![allow(clippy::many_single_char_names)]
//! Quasi-static soft tissue and a single material skin in SI units.
mod audit;
mod contact;
mod cuda;
pub mod section;
mod shell;
mod slide;
mod solve;
#[cfg(test)]
mod tests;
mod volume;

use glam::DVec3;
use kata_lib::subd::sampling;
use kata_model::Mesh;
use serde::Deserialize;
use serde_json::{Value, json};
use shell::{Shell, Skin};
use slide::{Patch, normal};
use solve::Settings;
use std::collections::BTreeMap;
use volume::{Block, Tet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct System {
    nodes: Vec<[f64; 3]>,
    blocks: BTreeMap<String, Block>,
    patches: BTreeMap<String, Patch>,
    #[serde(default)]
    rigid_faces: BTreeMap<String, Vec<[usize; 3]>>,
    skin: Skin,
    solver: Settings,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Load {
    gravity: [f64; 3],
    pins: BTreeMap<String, Vec<(usize, [f64; 3])>>,
    start: Option<Vec<[f64; 3]>>,
    #[serde(default)]
    fixed_controls: Vec<usize>,
}

pub struct Solution {
    pub positions: Vec<[f32; 3]>,
    pub report: Value,
    pub converged: bool,
}

impl System {
    pub fn solve(&self, mesh: &Mesh, load: &Load) -> Result<Solution, String> {
        let map = sampling(mesh, self.skin.level)?;
        let n = self.nodes.len();
        let mut rest: Vec<_> = self.nodes.iter().copied().map(DVec3::from).collect();
        rest.extend(&map.controls);
        let mut scale = vec![0.; rest.len()];
        let mut mass = vec![0.; n];
        let mut cells = vec![];
        let mut ranges = BTreeMap::new();
        for (name, block) in &self.blocks {
            let first = cells.len();
            cells.extend(
                block
                    .build(&rest[..n], &mut mass, &mut scale)
                    .map_err(|e| format!("{name}: {e}"))?,
            );
            ranges.insert(name, first..cells.len());
        }
        let shell = Shell::new(&map, &self.skin, n, &mut scale[n..])?;
        let (mut x, fixed) = load.initialize(&rest, n)?;
        self.validate_start(&x, &fixed, &scale, &cells)?;
        let (faces, wedges) = self.interfaces(&rest[..n])?;
        let outer = audit::boundary(cells.iter().map(|t| t.ids))?;
        let gravity = DVec3::from(load.gravity);
        let potential = |state: &[DVec3], g: &mut [DVec3]| {
            let mut energy = 0.;
            for (i, &m) in mass.iter().enumerate() {
                g[i] -= gravity * m;
                energy = f64::mul_add(m, -gravity.dot(state[i] - rest[i]), energy);
            }
            for tet in &cells {
                energy += tet.energy(state, g, self.solver.barrier);
            }
            for face in &faces {
                energy += face.energy(state, g);
            }
            for wedge in &wedges {
                energy += wedge.energy(state, g);
            }
            let (gx, gq) = g.split_at_mut(n);
            energy += shell.energy(&state[..n], &state[n..], gx, gq);
            energy
        };
        solve::validate(&self.solver)?;
        let problem = solve::Problem {
            settings: &self.solver,
            rest: &rest,
            fixed: &fixed,
            mass: &mass,
            gravity,
            scale: &scale,
            cells: &cells,
            shell: &shell,
        };
        let (mut progress, device) = problem.minimize(&mut x, faces.is_empty() && wedges.is_empty(), potential)?;
        if !device.is_null() && cells.iter().any(|t| t.elastic(&x).determinant() <= 0.) {
            return Err("CUDA worker returned an inverted cell".into());
        }
        let blocks: BTreeMap<_, _> = ranges
            .into_iter()
            .map(|(name, range)| (name, measure(&cells[range], &x)))
            .collect();
        let (base, p) = shell.points(&x[..n], &x[n..]);
        let patches: BTreeMap<_, _> = self.patches.iter().map(|(k, v)| (k, v.offsets(&x))).collect();
        let gaps: Vec<_> = self
            .skin
            .contacts
            .iter()
            .map(|&([a, b], gap, _)| p[a].distance(p[b]) - gap)
            .collect();
        let positions = map.columns.iter().map(|i| x[n + i].as_vec3().to_array()).collect();
        let geometry = audit::geometry(&x[..n], &outer, &wedges, &p, &map.triangles, &self.rigid_faces)?;
        let (reactions, skin_reaction) = load.verify(&mut progress, &x, &problem, potential);
        let report = json!({
            "reactions_n": reactions, "skin_reaction_n": skin_reaction.to_array(),
            "pin_spans": audit::pin_spans(self, load),
            "geometry": geometry, "cuda":device,
            "progress": progress, "blocks": blocks, "state": vectors(x),
            "skin_m": vectors(p), "anchors_m": vectors(base),
            "contact_gaps_m": gaps, "patch_offsets_m": patches, "mass_kg": mass.iter().sum::<f64>()
        });
        Ok(Solution {
            positions,
            report,
            converged: progress.converged,
        })
    }

    fn validate_start(&self, x: &[DVec3], fixed: &[bool], scale: &[f64], cells: &[Tet]) -> Result<(), String> {
        if let Some(i) = scale.iter().position(|&s| s <= 0.) {
            return Err(format!("unsupported node or control {i}"));
        }
        if let Some(t) = cells.iter().find(|t| t.elastic(x).determinant() <= 0.) {
            return Err(format!("inverted initial cell {:?}, reduce load step", t.ids));
        }
        for (name, triangles) in &self.rigid_faces {
            if triangles.iter().flatten().any(|&i| i >= self.nodes.len() || !fixed[i]) {
                return Err(format!("rigid surface {name} needs pinned node indices"));
            }
        }
        Ok(())
    }

    fn interfaces(&self, rest: &[DVec3]) -> Result<(Vec<slide::Interface>, Vec<contact::Wedge>), String> {
        let n = rest.len();
        let mut faces = vec![];
        let mut wedges = vec![];
        for (name, patch) in &self.patches {
            patch.bond.check()?;
            for &[a, b] in &patch.faces {
                if a.into_iter().chain(b).any(|i| i >= n) || a.map(|i| rest[i]) != b.map(|i| rest[i]) {
                    return Err(format!("patch {name} needs coincident reference triangles"));
                }
                let area = normal(a, rest).length() * 0.5;
                if area == 0. {
                    return Err(format!("degenerate master face {a:?} in {name}"));
                }
                let mut bond = patch.bond;
                if let Some(clearance) = patch.clearance_m {
                    if clearance <= 0. {
                        return Err(format!("patch {name} needs positive clearance"));
                    }
                    wedges.extend(contact::wedges(a, b, area, clearance, bond.compression));
                    bond.compression = bond.separation;
                }
                faces.push(slide::Interface { a, b, bond, area });
            }
        }
        Ok((faces, wedges))
    }
}

impl Load {
    fn verify(
        &self,
        progress: &mut solve::Progress,
        x: &[DVec3],
        problem: &solve::Problem<'_>,
        potential: impl Fn(&[DVec3], &mut [DVec3]) -> f64,
    ) -> (BTreeMap<&String, [f64; 3]>, DVec3) {
        let mut gradient = vec![DVec3::ZERO; x.len()];
        progress.energy_j = potential(x, &mut gradient);
        progress.residual_n = gradient
            .iter()
            .zip(problem.fixed)
            .filter(|(_, pin)| !**pin)
            .map(|(v, _)| v.length())
            .fold(0., f64::max);
        progress.converged = progress.energy_j.is_finite()
            && gradient.iter().all(|v| v.is_finite())
            && progress.residual_n <= problem.settings.tolerance_n;
        let reactions: BTreeMap<_, _> = self
            .pins
            .iter()
            .map(|(name, pins)| (name, pins.iter().map(|&(i, _)| gradient[i]).sum::<DVec3>().to_array()))
            .collect();
        let skin_reaction = self
            .fixed_controls
            .iter()
            .map(|&i| gradient[problem.mass.len() + i])
            .sum::<DVec3>();
        (reactions, skin_reaction)
    }

    fn initialize(&self, rest: &[DVec3], n: usize) -> Result<(Vec<DVec3>, Vec<bool>), String> {
        let mut x = self
            .start
            .as_ref()
            .map_or_else(|| rest.to_vec(), |v| v.iter().copied().map(DVec3::from).collect());
        if x.len() != rest.len() {
            return Err(format!("start needs {n} nodes then {} controls", rest.len() - n));
        }
        let mut fixed = vec![false; rest.len()];
        for (name, pins) in &self.pins {
            for &(i, p) in pins {
                if i >= n || fixed[i] {
                    return Err(format!("invalid or repeated pin {i} in {name}"));
                }
                fixed[i] = true;
                x[i] = DVec3::from(p);
            }
        }
        for &i in &self.fixed_controls {
            if i >= rest.len() - n || fixed[n + i] {
                return Err(format!("invalid or repeated fixed control {i}"));
            }
            fixed[n + i] = true;
            x[n + i] = rest[n + i];
        }
        Ok((x, fixed))
    }
}

fn vectors(x: Vec<DVec3>) -> Vec<[f64; 3]> {
    x.into_iter().map(|v| v.to_array()).collect()
}

fn measure(cells: &[Tet], x: &[DVec3]) -> Value {
    let strain: Vec<_> = cells.iter().map(|t| t.strain(x)).collect();
    let rest: f64 = cells.iter().map(|t| t.volume).sum();
    let volume: f64 = cells.iter().zip(&strain).map(|(t, s)| t.volume * s[0]).sum();
    json!({"rest_m3":rest,"volume_m3":volume,"ratio":volume/rest,"strain":strain})
}
