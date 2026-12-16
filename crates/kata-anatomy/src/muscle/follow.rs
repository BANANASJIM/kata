//! Follow independent support patches without inventing a second muscle endpoint.
mod anchors;

use super::{Profile, attachment::corners, check_rest, field::Field, profile::components, spread};
pub(super) use anchors::Sample;
use glam::{DMat3, DVec3, Vec3};
use kata_kernel::field::{Similarity, displace_mesh, referenced};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Clone, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Patch {
    pub support: String,
    pub(super) point_ids: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) support_ids: Option<Vec<[u64; 3]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) bary: Option<Vec<[f32; 3]>>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub patches: Vec<Patch>,
    #[serde(default)]
    pub(super) fixed: Vec<u64>,
}

#[derive(Deserialize, Serialize)]
pub struct Link {
    pub(super) patch: Patch,
    pub(super) samples: Vec<Sample>,
}

type Rows = HashMap<u64, Vec<usize>>;

pub(super) fn selected_rows(used: &[bool], lookup: &Rows, point_ids: &[u64]) -> Result<Vec<usize>, String> {
    point_ids
        .iter()
        .map(|p| {
            lookup
                .get(p)
                .and_then(|rows| rows.iter().copied().find(|&i| used[i]))
                .ok_or_else(|| format!("missing or unused muscle point ID {p}"))
        })
        .collect()
}

impl Settings {
    pub fn bind(&self, mesh: &Mesh, supports: &[&Mesh], lookup: &Rows) -> Result<Vec<Link>, String> {
        if self.patches.is_empty() || self.patches.len() != supports.len() {
            return Err("supply one or more muscle attachment patches".into());
        }
        let used = referenced(mesh);
        self.patches
            .iter()
            .zip(supports)
            .map(|(patch, support)| {
                if patch.point_ids.is_empty() {
                    return Err(format!("select point IDs on the muscle for {}", patch.support));
                }
                let points = selected_rows(&used, lookup, &patch.point_ids)?
                    .into_iter()
                    .map(|row| mesh.positions[row])
                    .collect::<Vec<_>>();
                let samples = patch
                    .samples(support, &points)
                    .map_err(|e| format!("{}: {e}", patch.support))?;
                Ok(Link {
                    patch: patch.clone(),
                    samples,
                })
            })
            .collect()
    }

    pub fn edit(
        &self,
        mesh: &Mesh,
        supports: &[&Mesh],
        links: &[Link],
        lookup: &Rows,
    ) -> Result<(Mesh, Value), String> {
        check_rest(mesh, 1., 1.)?;
        if self.patches.len() != supports.len() || links.len() != self.patches.len() || links.is_empty() {
            return Err(crate::muscle::REBIND.into());
        }
        let mut motion = Motion::new(mesh, lookup, &self.fixed)?;
        let mut patches = Vec::new();
        for ((patch, support), link) in self.patches.iter().zip(supports).zip(links) {
            if *patch != link.patch || link.samples.len() != patch.point_ids.len() {
                return Err(crate::muscle::REBIND.into());
            }
            motion
                .add(link, support)
                .map_err(|e| format!("{}: {e}", patch.support))?;
            patches.push(json!({
                "support":patch.support, "count":patch.point_ids.len(), "explicit":patch.bary.is_some(),
                "offset_m": spread(link.samples.iter().map(Sample::distance).collect())
            }));
        }
        let bound = self.patches.iter().map(|p| p.point_ids.len()).sum::<usize>();
        motion.finish(json!({"bound":bound,"fixed":self.fixed,"patches":patches}))
    }
}

pub(super) struct Motion<'a> {
    mesh: &'a Mesh,
    lookup: &'a Rows,
    active: Vec<bool>,
    twins: Vec<u32>,
    shells: Vec<Vec<usize>>,
    shell_of: Vec<Option<usize>>,
    pinned: Vec<Option<(DVec3, DMat3)>>,
    samples: Vec<Vec<(Vec3, Vec3)>>,
    bounds: Vec<[[f32; 3]; 2]>,
    neighbors: Vec<Vec<usize>>,
}

impl<'a> Motion<'a> {
    pub(super) fn new(mesh: &'a Mesh, lookup: &'a Rows, fixed: &[u64]) -> Result<Self, String> {
        let (twins, fixed_rows) = Profile::labels(fixed, mesh, lookup)?;
        let shells = components(mesh, &twins);
        let mut shell_of = vec![None; twins.len()];
        for (s, rows) in shells.iter().enumerate() {
            for &i in rows {
                shell_of[i] = Some(s);
            }
        }
        let pinned = fixed_rows
            .into_iter()
            .map(|f| f.then_some((DVec3::ZERO, DMat3::ZERO)))
            .collect();
        Ok(Self {
            mesh,
            lookup,
            active: vec![false; shells.len()],
            samples: vec![vec![]; shells.len()],
            bounds: shells
                .iter()
                .map(|rows| kata_model::bounds(rows.iter().map(|&i| mesh.positions[i])))
                .collect(),
            neighbors: (0..shells.len()).map(|i| vec![i]).collect(),
            shells,
            shell_of,
            pinned,
            twins,
        })
    }

    fn add(&mut self, link: &Link, support: &Mesh) -> Result<(), String> {
        let keys = support.point_keys();
        let mut shared = HashMap::<u32, Vec<usize>>::new();
        for (&id, sample) in link.patch.point_ids.iter().zip(&link.samples) {
            self.add_sample(id, sample, sample.position(support, &keys)?, true, &mut shared)?;
        }
        Ok(())
    }

    pub(super) fn add_sample(
        &mut self,
        id: u64,
        sample: &Sample,
        position: [[f32; 3]; 3],
        active: bool,
        shared: &mut HashMap<u32, Vec<usize>>,
    ) -> Result<(), String> {
        let missing = || format!("missing or unused attached muscle point ID {id}");
        let i = self.twins[self.lookup.get(&id).ok_or_else(missing)?[0]] as usize;
        let shell = self.shell_of[i].ok_or_else(missing)?;
        if self.pinned[i].is_some() {
            return Err(format!("repeated or overlapping muscle point ID {id}"));
        }
        let corners = sample.shifts(position);
        let (motion, gradient) = sample.pin(&corners, self.mesh.positions[i].into())?;
        self.pinned[i] = Some((motion.as_dvec3(), gradient));
        self.samples[shell].extend(corners);
        self.active[shell] |= active;
        if self.shells.len() > 1 {
            let others = shared.entry(sample.face()).or_default();
            if !others.contains(&shell) {
                for &other in others.iter() {
                    self.connect(shell, other);
                }
                others.push(shell);
            }
        }
        Ok(())
    }

    // Overlapping sheets on the same captured support face can be closer
    // than their own edge lengths. Keep their displacement field continuous.
    fn connect(&mut self, a: usize, b: usize) {
        let [lo, hi] = self.bounds[a];
        let [low, high] = self.bounds[b];
        if !self.neighbors[a].contains(&b) && (0..3).all(|k| lo[k] < high[k] && low[k] < hi[k]) {
            self.neighbors[a].push(b);
            self.neighbors[b].push(a);
        }
    }

    pub(super) fn finish(self, mut notes: Value) -> Result<(Mesh, Value), String> {
        let mut shifts = vec![Vec3::ZERO; self.twins.len()];
        let mut unbound = Vec::new();
        let ids = self.mesh.point_keys();
        let mut peak = 0_f32;
        let mut moved = 0;
        for (shell, rows) in self.shells.iter().enumerate() {
            if !self.active[shell] {
                unbound.push(ids[rows[0]]);
            }
            if self.samples[shell].is_empty() {
                continue;
            }
            let fit = Similarity::fit(&self.samples[shell]).map_err(|e| e.to_string())?;
            let bound = self.neighbors[shell]
                .iter()
                .flat_map(|&s| &self.shells[s])
                .filter_map(|&i| self.pinned[i].map(|(d, gradient)| (self.mesh.positions[i], d, gradient)))
                .collect::<Vec<_>>();
            let sites = bound.iter().map(|&(p, d, _)| (Vec3::from(p).as_dvec3(), d));
            let field = Field::new(sites, fit.matrix() - DMat3::IDENTITY);
            let [lo, hi] = kata_model::bounds(bound.iter().map(|x| x.0)).map(Vec3::from);
            for &i in rows {
                let point = Vec3::from(self.mesh.positions[i]);
                shifts[i] = if let Some((delta, _)) = self.pinned[i] {
                    delta
                } else {
                    let affine = field.shift(point.as_dvec3());
                    let outside = (point - point.clamp(lo, hi)).as_dvec3().length_squared();
                    if outside > 0. {
                        exterior(point.as_dvec3(), &bound, outside, affine)
                    } else {
                        affine
                    }
                }
                .as_vec3();
                let target = point + shifts[i];
                if !target.is_finite() {
                    return Err(format!("non-finite attachment motion at point ID {}", ids[i]));
                }
                if target != point {
                    moved += 1;
                    peak = peak.max(target.distance(point));
                }
            }
        }
        let out = displace_mesh(self.mesh, &|i, _| shifts[self.twins[i] as usize]).unwrap_or_else(|| self.mesh.clone());
        notes["components"] = json!(self.shells.len());
        notes["unbound_component_ids"] = json!(unbound);
        notes["moved"] = json!(moved);
        notes["peak_move_m"] = json!(peak);
        Ok((out, notes))
    }
}

// Where a sheet extends beyond its attachments, an affine fit can amplify
// tiny strains into large excursions. Blend towards the captured similarities
// as the unsupported fraction of the distance to the nearest pin increases.
fn exterior(point: DVec3, pins: &[([f32; 3], DVec3, DMat3)], outside: f64, affine: DVec3) -> DVec3 {
    let mut weight = 0.;
    let mut sum = DVec3::ZERO;
    let mut nearest = f64::INFINITY;
    for &(p, delta, gradient) in pins {
        let span = point - Vec3::from(p).as_dvec3();
        let r2 = span.length_squared();
        nearest = nearest.min(r2);
        let w = r2.recip().powi(2);
        sum += (delta + gradient * span) * w;
        weight += w;
    }
    let u = (outside / nearest).min(1.);
    affine.lerp(sum / weight, crate::registration::kernel((1. - u).powi(2), true))
}
