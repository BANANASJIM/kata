//! Persistent surface attachments and additive fat edits on an existing skin.
mod bind;

use std::collections::{BTreeMap, BTreeSet, HashMap};

pub use bind::Site;
use bind::Surface;
use glam::Vec3;
use kata_kernel::field::geodesic;
use kata_model::{Mesh, element_id};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub supports: Vec<String>,
    reach_m: f32,
    #[serde(default)]
    fat_m: f32,
    #[serde(default)]
    point_ids: Option<BTreeSet<u64>>,
    #[serde(default)]
    fixed: BTreeSet<u64>,
    #[serde(default)]
    patches: BTreeMap<String, Patch>,
    #[serde(default)]
    smooth: usize,
    #[serde(default)]
    details: bool,
}

/// Only the solve parameters can change without capturing the binding again.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Overrides {
    #[serde(default, deserialize_with = "provided")]
    fat_m: Option<f32>,
    #[serde(default, deserialize_with = "provided")]
    fixed: Option<BTreeSet<u64>>,
    #[serde(default, deserialize_with = "provided")]
    patches: Option<BTreeMap<String, Patch>>,
    #[serde(default, deserialize_with = "provided")]
    smooth: Option<usize>,
    #[serde(default, deserialize_with = "provided")]
    details: Option<bool>,
}

fn provided<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(de: D) -> Result<Option<T>, D::Error> {
    T::deserialize(de).map(Some)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    supports: Vec<String>,
    reach_m: f32,
    selection: Option<u64>,
    fat_m: f32,
    sites: Vec<Site>,
    /// Offset from the shared placement input to this cover's capture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<BTreeMap<u64, [f32; 3]>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub held: BTreeMap<String, BTreeMap<u64, [f32; 3]>>,
}

impl Binding {
    #[must_use]
    pub fn point_ids(&self) -> BTreeSet<u64> {
        self.sites.iter().map(|site| site.point_id).collect()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Patch {
    point_id: u64,
    fade_m: [f32; 2],
    delta_m: f32,
}

struct Skin<'a> {
    mesh: &'a Mesh,
    rows: HashMap<u64, usize>,
    twins: Vec<u32>,
}

impl<'a> Skin<'a> {
    fn new(mesh: &'a Mesh) -> Result<Self, String> {
        let mut rows = HashMap::new();
        let mut twins = Vec::new();
        for (i, &key) in mesh.point_keys().iter().enumerate() {
            let row = *rows.entry(key).or_insert(i);
            twins.push(u32::try_from(row).map_err(|e| e.to_string())?);
        }
        Ok(Self { mesh, rows, twins })
    }

    fn row(&self, key: u64) -> Result<usize, String> {
        self.rows
            .get(&key)
            .copied()
            .ok_or_else(|| format!("skin point ID {key} not found"))
    }

    fn patch(&self, p: &Patch, values: &mut [f32]) -> Result<(), String> {
        let [a, b] = p.fade_m;
        if !(a >= 0. && a < b && b.is_finite() && p.delta_m.is_finite()) {
            return Err("give ordered nonnegative fade_m distances and a finite delta_m".into());
        }
        let center = self.row(p.point_id)?;
        if p.delta_m == 0. {
            return Ok(());
        }
        let dist = geodesic::distances(self.mesh, &self.twins, [(center, 0.)]);
        for (value, d) in values.iter_mut().zip(dist) {
            let t = ((b - d) / (b - a)).clamp(0., 1.);
            *value = p.delta_m.mul_add(t * t * 2.0_f32.mul_add(-t, 3.), *value);
        }
        Ok(())
    }

    fn smooth(&self, delta: &mut Vec<Vec3>, free: &[bool], passes: usize) {
        let mut neighbors = vec![Vec::new(); delta.len()];
        for face in self.mesh.indices.iter() {
            let rows = face.map(|i| self.twins[i as usize] as usize);
            for i in rows {
                if free[i] {
                    neighbors[i].extend(rows);
                }
            }
        }
        for list in &mut neighbors {
            list.sort_unstable();
            list.dedup();
        }
        for _ in 0..passes {
            let mut next = delta.clone();
            for (i, list) in neighbors.iter().enumerate() {
                if !list.is_empty() {
                    let (sum, n) = list
                        .iter()
                        .fold((Vec3::ZERO, 0.), |(sum, n), &j| (sum + delta[j], n + 1.));
                    next[i] = sum / n;
                }
            }
            *delta = next;
        }
    }
}

impl Binding {
    /// For each support how many sites stand on a face that was cut, and on how many. Refuses a mirrored support.
    fn stands(&self, surfaces: &[Option<Surface<'_>>]) -> Result<BTreeMap<String, [usize; 2]>, String> {
        let mut cut = BTreeMap::new();
        for (row, (name, surface)) in self.supports.iter().zip(surfaces).enumerate() {
            let Some(surface) = surface else { continue };
            let sites = self.sites.iter().filter(|site| site.support == row);
            let found: Vec<_> = sites.filter_map(|site| site.stands(surface)).collect();
            if found.iter().map(|(_, agrees)| agrees).sum::<f32>() < 0. {
                return Err(kata_connections::mirrored("cover", name));
            }
            let gone = found.iter().filter(|(whole, _)| !whole).count();
            if gone > 0 {
                cut.insert(name.clone(), [gone, found.len()]);
            }
        }
        Ok(cut)
    }
}

impl Settings {
    pub fn apply(&mut self, changes: Overrides) {
        if let Some(value) = changes.fat_m {
            self.fat_m = value;
        }
        if let Some(value) = changes.fixed {
            self.fixed = value;
        }
        if let Some(value) = changes.patches {
            self.patches = value;
        }
        if let Some(value) = changes.smooth {
            self.smooth = value;
        }
        if let Some(value) = changes.details {
            self.details = value;
        }
    }

    fn selection(&self) -> Option<u64> {
        self.point_ids
            .as_ref()
            .map(|ids| element_id(&ids.iter().copied().collect::<Vec<_>>()))
    }

    pub fn bind(&self, mesh: &Mesh, parts: &[&Mesh]) -> Result<Binding, String> {
        let skin = Skin::new(mesh)?;
        let surfaces: Vec<_> = parts.iter().map(|m| Surface::new(m)).collect();
        for surface in &surfaces {
            surface.project()?;
        }
        if self.supports.is_empty()
            || self.supports.len() != surfaces.len()
            || self.supports.iter().collect::<BTreeSet<_>>().len() != surfaces.len()
            || !(self.reach_m > 0. && self.reach_m.is_finite() && self.fat_m >= 0. && self.fat_m.is_finite())
        {
            return Err("give distinct supports, positive reach_m and nonnegative fat_m".into());
        }
        for &id in self.point_ids.iter().flatten() {
            skin.row(id)?;
        }
        let mesh = skin.mesh;
        let normals = kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices);
        let mut sites = Vec::new();
        for (i, &id) in mesh.point_keys().iter().enumerate() {
            if skin.rows[&id] != i || self.point_ids.as_ref().is_some_and(|ids| !ids.contains(&id)) {
                continue;
            }
            if let Some(site) = bind::bind(&surfaces, id, mesh.positions[i].into(), normals[i].into(), self.reach_m) {
                sites.push(site);
            }
        }
        Ok(Binding {
            supports: self.supports.clone(),
            reach_m: self.reach_m,
            selection: self.selection(),
            fat_m: self.fat_m,
            sites,
            held: BTreeMap::new(),
            origin: Some(BTreeMap::new()),
        })
    }

    pub fn solve(&self, mesh: &Mesh, parts: &[&Mesh], binding: &Binding) -> Result<(Vec<[f32; 3]>, Value), String> {
        self.solve_active(
            mesh,
            &parts.iter().copied().map(Some).collect::<Vec<_>>(),
            binding,
            true,
        )
    }

    fn validate_binding(&self, binding: &Binding) -> Result<(), String> {
        if binding.supports != self.supports
            || binding.reach_m.to_bits() != self.reach_m.to_bits()
            || binding.selection != self.selection()
        {
            return Err(
                "binding selection changed. Use bind(..., cover=...) to change supports, reach_m or point_ids".into(),
            );
        }
        if !(self.fat_m >= 0. && self.fat_m.is_finite()) {
            return Err("give nonnegative finite fat_m".into());
        }
        Ok(())
    }

    pub fn solve_active(
        &self,
        mesh: &Mesh,
        parts: &[Option<&Mesh>],
        binding: &Binding,
        measure: bool,
    ) -> Result<(Vec<[f32; 3]>, Value), String> {
        self.validate_binding(binding)?;
        let skin = Skin::new(mesh)?;
        let surfaces = parts.iter().map(|m| m.map(Surface::new)).collect::<Vec<_>>();
        let mut fat = vec![self.fat_m; mesh.positions.len()];
        for patch in self.patches.values() {
            skin.patch(patch, &mut fat)?;
        }
        for &id in &self.fixed {
            skin.row(id)?;
        }
        let mut delta = vec![Vec3::ZERO; fat.len()];
        let mut free = vec![false; fat.len()];
        let mut lost = Vec::new();
        let mut tracked = Vec::new();
        let cut = binding.stands(&surfaces)?;
        for site in &binding.sites {
            let Some(s) = surfaces.get(site.support) else {
                return Err("unknown support index in binding".into());
            };
            let Some(&i) = skin.rows.get(&site.point_id) else {
                lost.push(site.point_id);
                continue;
            };
            let Some(s) = s else {
                if let Some(d) = binding
                    .held
                    .get(&binding.supports[site.support])
                    .and_then(|m| m.get(&site.point_id))
                {
                    delta[i] = Vec3::from(*d);
                }
                continue;
            };
            let Some(motion) = site.motion(s, fat[i].max(0.) - binding.fat_m) else {
                lost.push(site.point_id);
                continue;
            };
            if !self.fixed.contains(&site.point_id) {
                delta[i] = motion;
                free[i] = true;
            }
            tracked.push((site, i, motion));
        }
        if self.smooth > 0 {
            skin.smooth(&mut delta, &free, self.smooth);
        }
        // Smoothing applies to support motion only. The gap already existed
        // when the cover was bound and must be preserved exactly.
        if let Some(origin) = &binding.origin {
            for (site, i, motion) in &mut tracked {
                if let Some(shift) = origin.get(&site.point_id) {
                    delta[*i] += Vec3::from(*shift);
                    *motion += Vec3::from(*shift);
                }
            }
        }
        let positions: Vec<[f32; 3]> = skin
            .twins
            .iter()
            .zip(mesh.positions.iter())
            .map(|(&row, &p)| (Vec3::from(p) + delta[row as usize]).into())
            .collect();
        let mut samples = Vec::new();
        let mut conflicts = lost.clone();
        let peak = delta.iter().map(|d| d.length()).fold(0_f32, f32::max);
        let moved = delta.iter().filter(|&&d| d != Vec3::ZERO).count();
        let mut min_gap: Option<f32> = None;
        let bound = tracked.len();
        if !measure {
            return Ok((positions, json!({"moved":moved})));
        }
        for (site, i, motion) in tracked {
            let gap = surfaces[site.support]
                .as_ref()
                .expect("active site")
                .gap(positions[i].into())?;
            let fixed = !free[i];
            let missed = (motion - delta[i]).length();
            if fat[i] < 0. || gap < fat[i] || (fixed && missed > 0.) {
                conflicts.push(site.point_id);
            }
            min_gap = Some(min_gap.map_or(gap, |old| old.min(gap)));
            if self.details {
                samples.push(json!({"point_id":site.point_id,"support":self.supports[site.support],
                "gap_m":gap,"fat_m":fat[i].max(0.),"fixed":fixed,"miss_m":missed}));
            }
        }
        Ok((
            positions,
            json!({"bound":bound,"paused":binding.held.keys().collect::<Vec<_>>(),"min_gap_m":min_gap,"moved":moved,"peak_m":peak,"samples":samples,"conflicts":conflicts,"lost":lost,"cut":cut}),
        ))
    }
}
