//! Shape an existing skin relative to a sampled chest wall. All vectors are in rest space.

mod normals;

use glam::{DVec3, Vec3};
use kata_kernel::{curves::reversals, field::referenced};
use kata_model::{Column, Mesh};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const ML_PER_M3: f64 = 1_000_000.;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    left: Option<Side>,
    right: Option<Side>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Side {
    point_ids: Vec<u64>,
    offset_m: Vec<[f64; 3]>,
    #[serde(default)]
    basis_m: BTreeMap<String, Vec<[f64; 3]>>,
    #[serde(default)]
    weights: BTreeMap<String, f64>,
    #[serde(default = "one")]
    volume_scale: f64,
}

const fn one() -> f64 {
    1.
}

#[derive(Serialize)]
pub struct Report {
    pub base_ml: f64,
    pub target_ml: f64,
    pub actual_ml: f64,
    pub met: bool,
    multiplier: f64,
    selected: usize,
    volume_scale: f64,
    weights: BTreeMap<String, f64>,
    moved: usize,
    peak_m: f64,
    pub conflicts: Vec<u64>,
}

// Integrate each triangle's oriented area dotted with its mean velocity. Along a
// linear blend the area vector is quadratic, so the signed sweep is a cubic.
// This also measures an open patch without closing it against an arbitrary origin.
fn sweep(faces: &[[usize; 3]], wall: &[DVec3], offsets: &[DVec3]) -> DVec3 {
    let mut terms = DVec3::ZERO;
    for face in faces {
        let [a, b, c] = face.map(|i| wall[i]);
        let [da, db, dc] = face.map(|i| offsets[i]);
        let velocity_sum = da + db + dc;
        let (ab, ac, dx, dy) = (b - a, c - a, db - da, dc - da);
        terms.x += velocity_sum.dot(ab.cross(ac));
        terms.y += velocity_sum.dot(dx.cross(ac) + ab.cross(dy)) / 2.;
        terms.z += velocity_sum.dot(dx.cross(dy)) / 3.;
    }
    terms * (ML_PER_M3 / 6.)
}

// Follow the increasing branch from the wall. Stop at its first maximum
// instead of jumping through a volume reversal to a distant cubic root.
fn multiplier(terms: DVec3, target: f64) -> f64 {
    if target == 0. {
        return 0.;
    }
    let [a, b, c] = terms.to_array();
    // A purely inward or stationary start has no increasing branch from the wall.
    if [a, b, c].into_iter().find(|&v| v != 0.).is_none_or(|v| v < 0.) {
        return 1.;
    }
    let volume = |x: f64| c.mul_add(x, b).mul_add(x, a) * x;
    let d = b.mul_add(b, -3. * a * c);
    let limit = if d > 0. && b < 0. {
        a / (d.sqrt() - b)
    } else if c < 0. {
        -(b + d.sqrt()) / (3. * c)
    } else {
        f64::MAX
    };
    let mut lo = 0.;
    let mut hi = limit.min(1.);
    loop {
        if volume(hi) >= target {
            break;
        }
        if hi >= limit {
            return limit;
        }
        lo = hi;
        hi = limit.min(hi * 2.);
    }
    loop {
        let mid = lo.midpoint(hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if volume(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

struct Input<'a> {
    mesh: &'a Mesh,
    lookup: &'a HashMap<u64, Vec<usize>>,
    used: Vec<bool>,
}

struct Patch<'a> {
    side: &'a Side,
    faces: Vec<[usize; 3]>,
    rows: Vec<usize>,
    wall: Vec<DVec3>,
    base_ml: f64,
    target_ml: f64,
    multiplier: f64,
}

pub struct Draft<'a> {
    pub mesh: Mesh,
    source: &'a Mesh,
    proposed: Column<[f32; 3]>,
    patches: BTreeMap<&'static str, Patch<'a>>,
}

impl Side {
    fn blend(&self) -> Result<Vec<DVec3>, String> {
        if self.point_ids.is_empty() || self.offset_m.len() != self.point_ids.len() {
            return Err("give one offset_m vector per selected point ID and select at least one point".into());
        }
        if self.volume_scale < 0. {
            return Err("volume_scale must be non-negative".into());
        }
        if let Some(name) = self.weights.keys().find(|name| !self.basis_m.contains_key(*name)) {
            return Err(format!("unknown weight {name}. Use names from basis_m"));
        }
        let mut blend: Vec<_> = self.offset_m.iter().copied().map(DVec3::from).collect();
        for (name, basis) in &self.basis_m {
            if name.is_empty() || basis.len() != blend.len() {
                return Err(format!("give basis_m.{name} a name and one vector per point ID"));
            }
            let weight = self.weights.get(name).copied().unwrap_or_default();
            for (delta, &direction) in blend.iter_mut().zip(basis) {
                *delta += weight * DVec3::from(direction);
            }
        }
        if blend.iter().any(|d| !d.as_vec3().is_finite()) {
            return Err("non-finite chest offsets. Reduce the basis vectors or weights".into());
        }
        Ok(blend)
    }

    fn solve(&self, input: &Input<'_>, claimed: &mut [bool], positions: &mut [[f32; 3]]) -> Result<Patch<'_>, String> {
        let mesh = input.mesh;
        let blend = self.blend()?;
        let mut wall: Vec<_> = mesh.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
        let mut base = vec![DVec3::ZERO; wall.len()];
        let mut shape = base.clone();
        let mut rows = Vec::new();
        let mut selected = vec![false; wall.len()];
        for (k, &id) in self.point_ids.iter().enumerate() {
            let copies = input
                .lookup
                .get(&id)
                .ok_or_else(|| format!("missing skin point ID {id}"))?;
            let mut active = copies.iter().copied().filter(|&i| input.used[i]).peekable();
            let &first = active.peek().ok_or_else(|| format!("unused skin point ID {id}"))?;
            if selected[first] {
                return Err(format!("repeated skin point ID {id}. Select distinct points"));
            }
            for i in active {
                if Vec3::from(mesh.positions[first]) != Vec3::from(mesh.positions[i]) {
                    return Err(format!("separated seam rows for skin point ID {id}"));
                }
                selected[i] = true;
                base[i] = self.offset_m[k].into();
                wall[i] -= base[i];
                shape[i] = blend[k];
                rows.push(i);
            }
        }
        let mut faces = Vec::new();
        for (face, taken) in mesh.indices.iter().zip(claimed) {
            let rows = face.map(|r| r as usize);
            if rows.iter().any(|&i| selected[i]) {
                if *taken {
                    return Err("sides share a triangle. Leave a row of unselected points between them".into());
                }
                *taken = true;
                faces.push(rows);
            }
        }
        let base_ml = sweep(&faces, &wall, &base).element_sum();
        let target_ml = base_ml * self.volume_scale;
        if base_ml <= 0. || !target_ml.is_finite() {
            return Err("need positive finite base volume. Check offset_m, face winding and volume_scale".into());
        }
        let scale = if self.weights.values().all(|&w| w == 0.) && self.volume_scale - 1. == 0. {
            1.
        } else {
            multiplier(sweep(&faces, &wall, &shape), target_ml)
        };
        for &i in &rows {
            let position = Vec3::from(mesh.positions[i]);
            let target = position + (shape[i] * scale - base[i]).as_vec3();
            if !target.is_finite() {
                return Err("non-finite chest displacement. Reduce volume_scale or adjust the weights".into());
            }
            if target != position {
                positions[i] = target.to_array();
            }
        }
        Ok(Patch {
            side: self,
            faces,
            rows,
            wall,
            base_ml,
            target_ml,
            multiplier: scale,
        })
    }
}

impl Profile {
    pub fn prepare<'a>(&'a self, mesh: &'a Mesh, lookup: &HashMap<u64, Vec<usize>>) -> Result<Draft<'a>, String> {
        let input = Input {
            mesh,
            lookup,
            used: referenced(mesh),
        };
        let mut positions = mesh.positions.to_vec();
        let mut claimed = vec![false; mesh.indices.len()];
        let mut patches = BTreeMap::new();
        for (name, side) in [("left", &self.left), ("right", &self.right)] {
            if let Some(side) = side {
                let patch = side
                    .solve(&input, &mut claimed, &mut positions)
                    .map_err(|why| format!("{name}: {why}"))?;
                patches.insert(name, patch);
            }
        }
        if patches.is_empty() {
            return Err("give a left or right chest profile".into());
        }
        let mut out = mesh.clone();
        out.positions = positions.into();
        Ok(Draft {
            proposed: out.positions.clone(),
            source: mesh,
            mesh: out,
            patches,
        })
    }
}

impl Draft<'_> {
    /// Finish after any partial freeze so the sweep and turns include held neighbors.
    #[must_use]
    pub fn finish(mut self) -> (Mesh, BTreeMap<&'static str, Report>) {
        normals::transport(self.source, &mut self.mesh);
        let ids = self.source.point_keys();
        let reversed: HashSet<_> = reversals(self.source, &self.mesh)
            .into_iter()
            .flat_map(|(f, _)| self.source.indices[f].map(|i| ids[i as usize]))
            .collect();
        let reports = self
            .patches
            .iter()
            .map(|(&name, patch)| (name, patch.measure(&self, &ids, &reversed)))
            .collect();
        (self.mesh, reports)
    }
}

impl Patch<'_> {
    fn measure(&self, draft: &Draft<'_>, ids: &[u64], reversed: &HashSet<u64>) -> Report {
        let actual = &draft.mesh.positions;
        let mut conflicts = BTreeSet::new();
        let mut offsets = vec![DVec3::ZERO; actual.len()];
        for &i in self.faces.as_flattened() {
            let point = Vec3::from(actual[i]);
            if point != Vec3::from(draft.proposed[i]) {
                conflicts.insert(ids[i]);
            }
            offsets[i] = point.as_dvec3() - self.wall[i];
        }
        let actual_ml = sweep(&self.faces, &self.wall, &offsets).element_sum();
        let mut peak_m = 0_f64;
        let mut moved = HashSet::new();
        for &i in &self.rows {
            let p = Vec3::from(draft.source.positions[i]);
            let q = Vec3::from(actual[i]);
            if reversed.contains(&ids[i]) {
                conflicts.insert(ids[i]);
            }
            if p != q {
                moved.insert(ids[i]);
                peak_m = peak_m.max(q.as_dvec3().distance(p.as_dvec3()));
            }
        }
        Report {
            base_ml: self.base_ml,
            target_ml: self.target_ml,
            actual_ml,
            met: (actual_ml - self.target_ml).abs()
                <= self.base_ml.max(self.target_ml) * f64::from(f32::EPSILON).sqrt(),
            multiplier: self.multiplier,
            selected: self.side.point_ids.len(),
            volume_scale: self.side.volume_scale,
            weights: self
                .side
                .basis_m
                .keys()
                .map(|k| (k.clone(), self.side.weights.get(k).copied().unwrap_or_default()))
                .collect(),
            moved: moved.len(),
            peak_m,
            conflicts: conflicts.into_iter().collect(),
        }
    }
}
