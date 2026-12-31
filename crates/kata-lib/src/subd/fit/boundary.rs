//! Project open boundary controls in the bind frame before testing each proposed step for folds.
use super::{Cage, DMat3, DVec3, Goal, Topology, Twins, outer, polar_rotation};
use crate::topology::edge_key;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Mode {
    Fixed,
    Rigid,
    Planar,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spec {
    pub(super) mode: Mode,
    chain: Option<Vec<usize>>,
    faces: Option<BTreeSet<usize>>,
}

impl Spec {
    pub(super) fn controls(&self, cage: &Cage, topology: &Topology) -> Result<Vec<usize>, String> {
        let mut selected = BTreeSet::new();
        if let Some(vertices) = &self.chain {
            let chain = cage.controls(vertices)?;
            for pair in chain.windows(2) {
                let key = edge_key(pair[0], pair[1]);
                if topology.edges.get(&key).is_none_or(|faces| faces.len() != 1) {
                    return Err(format!(
                        "edge {}-{} is not an open boundary edge",
                        cage.point_ids[pair[0]], cage.point_ids[pair[1]]
                    ));
                }
                selected.extend(pair.iter().copied());
            }
        } else if let Some(faces) = &self.faces {
            for (&edge, incident) in &topology.edges {
                if incident.len() == 1 && faces.contains(&incident[0]) {
                    selected.extend(<[usize; 2]>::from(edge));
                }
            }
        }
        if selected.is_empty() {
            return Err("select a nonempty line or face region along an open boundary".into());
        }
        Ok(selected.into_iter().collect())
    }
}

struct Lock {
    mode: Mode,
    controls: Vec<usize>,
    center: DVec3,
    normal: DVec3,
}

pub(super) fn center(x: &[DVec3], controls: &[usize]) -> DVec3 {
    controls.iter().map(|&i| x[i]).sum::<DVec3>() / controls.len() as f64
}

pub(super) fn plane(x: &[DVec3], controls: &[usize], origin: DVec3) -> Result<DVec3, String> {
    let covariance = controls.iter().fold(DMat3::ZERO, |m, &i| m + outer(x[i] - origin));
    let matrix = faer::Mat::from_fn(3, 3, |i, j| covariance.col(j)[i]);
    let eig = matrix
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|_| "cannot fit a boundary plane")?;
    if eig.S()[1] <= f64::EPSILON * eig.S()[2] {
        return Err("planar needs at least three noncollinear boundary points".into());
    }
    Ok(DVec3::from_array(std::array::from_fn(|i| eig.U()[(i, 0)])))
}

impl Lock {
    fn new(mode: Mode, controls: Vec<usize>, rest: &[DVec3], free: &mut [DMat3]) -> Result<Self, String> {
        let center = center(rest, &controls);
        let normal = if mode == Mode::Planar {
            plane(rest, &controls, center)?
        } else {
            DVec3::ZERO
        };
        for &i in &controls {
            if mode != Mode::Fixed && free[i] != DMat3::IDENTITY {
                return Err("remove overlapping pins or slides, or use a fixed lock".into());
            }
            free[i] = match mode {
                Mode::Fixed => DMat3::ZERO,
                Mode::Planar => DMat3::IDENTITY - outer(normal),
                Mode::Rigid => DMat3::IDENTITY,
            };
        }
        Ok(Self {
            mode,
            controls,
            center,
            normal,
        })
    }

    fn project(&self, rest: &[DVec3], x: &mut [DVec3]) {
        match self.mode {
            Mode::Fixed => {
                for &i in &self.controls {
                    x[i] = rest[i];
                }
            }
            Mode::Planar => {
                for &i in &self.controls {
                    x[i] -= (x[i] - self.center).project_onto_normalized(self.normal);
                }
            }
            Mode::Rigid => {
                let to = center(x, &self.controls);
                let across = self.controls.iter().fold(DMat3::ZERO, |m, &i| {
                    let q = x[i] - to;
                    let p = rest[i] - self.center;
                    m + DMat3::from_cols(q * p.x, q * p.y, q * p.z)
                });
                let turn = polar_rotation(across);
                for &i in &self.controls {
                    x[i] = to + turn * (rest[i] - self.center);
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Locks(BTreeMap<String, Lock>);

impl Locks {
    pub(super) fn resolve(
        specs: &BTreeMap<String, Spec>,
        cage: &Cage,
        twins: Option<&Twins>,
        free: &mut [DMat3],
    ) -> Result<Self, String> {
        let mut locks = Self::default();
        if specs.is_empty() {
            return Ok(locks);
        }
        let topology = Topology::new(&cage.base(Vec::new(), false))?;
        let mut used = BTreeSet::new();
        for (name, spec) in specs {
            let fail = |why: String| format!("boundary_locks[{name:?}]: {why}");
            let controls = spec.controls(cage, &topology).map_err(fail)?;
            if controls.iter().any(|&i| !used.insert(i)) {
                return Err(fail("boundary locks must not overlap".into()));
            }
            let lock = Lock::new(spec.mode, controls, &cage.positions, free).map_err(fail)?;
            locks.0.insert(name.clone(), lock);
        }
        if let Some(twins) = twins {
            for (name, lock) in &locks.0 {
                let mut other: Vec<_> = lock.controls.iter().map(|&i| twins.of(i)).collect();
                other.sort_unstable();
                if !locks.0.values().any(|l| l.controls == other && l.mode == lock.mode) {
                    return Err(format!(
                        "boundary_locks[{name:?}]: mirror needs the same lock on the opposite boundary"
                    ));
                }
            }
        }
        Ok(locks)
    }

    pub(super) fn controls(&self) -> impl Iterator<Item = &Vec<usize>> {
        self.0.values().map(|lock| &lock.controls)
    }

    pub(super) fn limit(&self, part: &mut [f64]) {
        for lock in self.0.values().filter(|l| l.mode == Mode::Rigid) {
            let min = lock.controls.iter().map(|&i| part[i]).fold(1., f64::min);
            for &i in &lock.controls {
                part[i] = min;
            }
        }
    }

    pub(super) fn project(&self, rest: &[DVec3], x: &mut [DVec3]) {
        for lock in self.0.values() {
            lock.project(rest, x);
        }
    }
}

impl Goal<'_> {
    /// Initial placement and stiffness interpolation have no preceding projected step to shorten.
    pub(super) fn project_from_start(&self, x: &mut [DVec3]) -> Result<(), String> {
        let start = &self.cage.positions;
        self.locks.project(start, x);
        let Some(twins) = &self.twins else { return Ok(()) };
        for (name, lock) in &self.locks.0 {
            for &i in &lock.controls {
                if !twins.swaps(i, start[i], x[i]) {
                    continue;
                }
                if lock.mode == Mode::Rigid {
                    // Interpolating two rigid poses and fitting a rotation can swing the rim past the plane.
                    for &j in &lock.controls {
                        x[j] = start[j];
                    }
                    break;
                }
                // Stay on the fitted plane and recover the starting X along its tangent.
                let across = self.free[i].x_axis;
                if across.x <= f64::EPSILON {
                    return Err(format!(
                        "boundary_locks[{name:?}]: the plane cannot keep mirrored controls on their sides"
                    ));
                }
                x[i] += across * ((start[i].x - x[i].x) / across.x);
            }
        }
        Ok(())
    }

    pub(super) fn report_locks(&self, x: &[DVec3], report: &mut Value) {
        if self.locks.0.is_empty() {
            return;
        }
        let mut projected = x.to_vec();
        self.locks.project(&self.cage.positions, &mut projected);
        for (name, lock) in &self.locks.0 {
            let max = lock
                .controls
                .iter()
                .map(|&i| x[i].distance(projected[i]))
                .fold(0., f64::max);
            report["boundary_locks"][name] =
                json!({"mode":lock.mode,"points":lock.controls.len(),"max_residual_m":max});
        }
    }
}
