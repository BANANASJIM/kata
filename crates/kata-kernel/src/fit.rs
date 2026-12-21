//! Fit the four packed influences directly. Every trial support and its
//! boundary are evaluated on device before the winning row is committed.
mod buffers;
pub mod strain;
mod topology;
use crate::weights::{self, INFLUENCES};
use glam::Mat4;
use kata_gpu::compute as gpu;
use kata_model::Mesh;
use std::collections::{BTreeSet, HashMap};
use strain::Strain;

pub const SURFACE_GRADIENT: &str = include_str!("fit/gradient.wgsl");

pub struct Sample<'a> {
    pub transforms: &'a [Mat4],
    pub positions: &'a [[f32; 3]],
    pub importance: Option<&'a [f32]>,
}

pub struct Training<'a> {
    pub samples: Vec<Sample<'a>>,
    pub candidates: &'a [u16],
    pub seed: Option<&'a [u16]>,
    pub prior_m: f32,
    pub limit: usize,
}

pub struct Fit {
    pub mesh: Mesh,
    pub errors: Vec<Vec<f32>>,
    pub device: String,
    pub sweeps: usize,
    pub movement: Option<[f32; 2]>,
}

impl Training<'_> {
    pub fn fit_mesh(
        &self,
        mesh: &Mesh,
        selection: Option<&BTreeSet<u64>>,
        strain: Option<&Strain>,
    ) -> Result<Fit, String> {
        Layout::new(mesh, selection).weights(mesh, self, strain)
    }

    fn check(&self, mesh: &Mesh, spec: Option<&Strain>) -> Result<(), String> {
        if !(1..=INFLUENCES).contains(&self.limit) || self.candidates.is_empty() || self.prior_m < 0. {
            return Err(format!(
                "supply candidate joints, nonnegative prior_m and a limit in 1..={INFLUENCES}"
            ));
        }
        if mesh.joints.as_ref().is_some_and(|j| j.width > INFLUENCES) {
            return Err(
                "skin_fit uses a packed prior. Run skin_compress to measure and reduce the source first".into(),
            );
        }
        if let Some(spec) = spec {
            spec.validate()?;
        }
        if self
            .seed
            .is_some_and(|ids| ids.is_empty() || ids.iter().any(|i| !self.candidates.contains(i)))
        {
            return Err("seed must be a subset of candidate joints".into());
        }
        if mesh.positions.is_empty()
            || self.samples.is_empty()
            || self.samples.iter().any(|s| s.positions.len() != mesh.positions.len())
        {
            return Err("provide at least one pose with one position per vertex".into());
        }
        if self.samples.iter().any(|s| {
            s.importance
                .is_some_and(|v| v.len() != mesh.positions.len() || v.iter().any(|&w| w <= 0.))
        }) {
            return Err("supply positive importance per sample vertex".into());
        }
        Ok(())
    }

    pub fn fit(&self, mesh: &Mesh, leaders: &[usize], ids: &[usize], spec: Option<&Strain>) -> Result<Fit, String> {
        self.check(mesh, spec)?;
        if ids.is_empty() {
            return Err("select at least one material point".into());
        }
        let topology = topology::Topology::new(mesh, leaders, ids, spec);
        let mut scene = buffers::Scene::new(self, &topology, spec, ids.len())?;
        let ctx = gpu::context()?;
        let total = mesh.positions.len() * self.samples.len();
        let mut start = scene.sweep(self, &[ids.to_vec()], true)?;
        start.push(scene.bind("residual", total, &[0, 1, 2, 3, 4, 9, 11]));
        ctx.run(&start, 1);
        scene.check()?;
        let mut sweeps = 0;
        let mut movement = None;
        if let Some(s) = spec {
            let sweep = scene.sweep(self, &topology.groups, false)?;
            let adapt = scene.bind("adapt", mesh.indices.len() * self.samples.len(), &[0, 3, 7, 8, 11]);
            let measure = scene.movement(ids, self.samples.len())?;
            scene.motion(&measure)?;
            for &passes in &s.passes {
                if sweeps > 0 {
                    ctx.run(std::slice::from_ref(&adapt), 1);
                }
                ctx.run(&sweep, passes);
                scene.check()?;
                sweeps += passes;
                let delta = scene.motion(&measure)?;
                movement = Some(delta);
                if s.settle_m.is_some_and(|tol| delta[0] <= tol) {
                    break;
                }
            }
        }
        let rows = scene.read::<[u32; 8]>(2)?;
        let mut joints = mesh.joints.as_ref().map_or_else(
            || vec![[0; 4]; leaders.len()],
            |j| (0..j.len()).map(|i| j.quartet(i, 0)).collect(),
        );
        let mut weights = mesh.weights.as_ref().map_or_else(
            || vec![[0.; 4]; leaders.len()],
            |w| (0..w.len()).map(|i| w.quartet(i, 0)).collect(),
        );
        for &i in ids {
            let row = rows[i];
            let pairs = row[..4]
                .iter()
                .zip(&row[4..])
                .map(|(&j, &w)| (u16::try_from(j).expect("skeleton index"), f32::from_bits(w)));
            let packed = weights::pack_row(pairs, self.limit).map_err(|e| e.to_string())?;
            joints[i] = packed.joints;
            weights[i] = packed.weights;
        }
        for (i, &source) in leaders.iter().enumerate() {
            joints[i] = joints[source];
            weights[i] = weights[source];
        }
        let errors = scene
            .read::<[f32; 4]>(11)?
            .chunks(leaders.len())
            .map(|frame| leaders.iter().map(|&i| frame[i][3]).collect())
            .collect();
        let mesh = Mesh {
            joints: Some(joints.into()),
            weights: Some(weights.into()),
            ..mesh.clone()
        };
        Ok(Fit {
            mesh,
            errors,
            device: ctx.name.to_owned(),
            sweeps,
            movement,
        })
    }
}

#[must_use]
pub fn rows_by_id(mesh: &Mesh) -> HashMap<u64, Vec<usize>> {
    let mut groups = HashMap::<_, Vec<_>>::new();
    for (i, &key) in mesh.point_keys().iter().enumerate() {
        groups.entry(key).or_default().push(i);
    }
    groups
}

struct Layout {
    leaders: Vec<usize>,
    selected: Vec<Vec<usize>>,
}

impl Layout {
    fn new(mesh: &Mesh, selection: Option<&BTreeSet<u64>>) -> Self {
        let n = mesh.positions.len();
        let mut rows = rows_by_id(mesh);
        if let Some(region) = selection {
            rows.retain(|key, _| region.contains(key));
        }
        let mut selected: Vec<_> = rows.into_values().collect();
        selected.sort_unstable_by_key(|copies| copies[0]);
        let mut leaders: Vec<_> = (0..n).collect();
        for copies in &selected {
            for &i in copies {
                leaders[i] = copies[0];
            }
        }
        Self { leaders, selected }
    }

    fn weights(&self, mesh: &Mesh, data: &Training<'_>, strain: Option<&Strain>) -> Result<Fit, String> {
        if mesh.joints.is_none() && self.selected.iter().map(Vec::len).sum::<usize>() < mesh.positions.len() {
            return Err("partial fitting needs weights for the other vertices".into());
        }
        let keys = mesh.point_keys();
        let mut ids = Vec::new();
        for copies in &self.selected {
            let i = copies[0];
            for &copy in &copies[1..] {
                if data.samples.iter().any(|s| {
                    s.positions[i].map(f32::to_bits) != s.positions[copy].map(f32::to_bits)
                        || s.importance
                            .is_some_and(|v| v.len() == mesh.positions.len() && v[i].to_bits() != v[copy].to_bits())
                }) {
                    return Err(format!("sample seam copies disagree at point {}", keys[i]));
                }
            }
            ids.push(i);
        }
        data.fit(mesh, &self.leaders, &ids, strain)
    }
}
