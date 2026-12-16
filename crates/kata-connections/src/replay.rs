use super::{
    Capture, Connections, Contour, Placement, Pose, Rows, State, Transfer, components, follow::Motion, labels,
};
use glam::Vec3;
use kata_kernel::field::{displace_mesh, spread};
use kata_model::Mesh;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

impl Connections {
    /// Measure subsequent motion from the supplied surface. Explicit placement offsets still apply.
    pub fn rebase_support(&mut self, name: &str, support: &Mesh) -> Result<(), String> {
        let keys = support.point_keys();
        for group in self
            .groups
            .iter()
            .filter(|g| g.support == name && g.state != State::Detached)
        {
            for id in &group.point_ids {
                let site = self.sites.get_mut(id).expect("captured site");
                if let Capture::Sample(sample) = &mut site.capture {
                    sample.rest = match site.held {
                        Some(Pose::Triangle(held)) => held,
                        _ => sample.position(support, &keys)?,
                    };
                }
            }
        }
        Ok(())
    }

    /// Carry the reference by the delta already delivered through another input.
    pub fn advance_support(&mut self, name: &str, before: &Mesh, after: &Mesh) -> Result<(), String> {
        let from = before.point_keys();
        let to = after.point_keys();
        for group in self
            .groups
            .iter()
            .filter(|g| g.support == name && g.state != State::Detached)
        {
            for id in &group.point_ids {
                let site = self.sites.get_mut(id).expect("captured site");
                if let Capture::Sample(sample) = &mut site.capture {
                    let poses = sample
                        .position(before, &from)
                        .and_then(|old| Ok((old, sample.position(after, &to)?)));
                    let (old, new) = match poses {
                        Err(_) if group.state == State::Paused => continue,
                        pair => pair?,
                    };
                    for (i, rest) in sample.rest.iter_mut().enumerate() {
                        let independent = Vec3::from(old[i]) - Vec3::from(*rest);
                        if let Some(Pose::Triangle(held)) = &mut site.held {
                            let paused = Vec3::from(old[i]) - Vec3::from(held[i]);
                            held[i] = (Vec3::from(new[i]) - paused).to_array();
                        }
                        *rest = (Vec3::from(new[i]) - independent).to_array();
                    }
                }
            }
        }
        Ok(())
    }

    fn poses<'a>(&self, resolve: impl Fn(&str) -> Result<&'a Mesh, String>) -> Result<HashMap<u64, Pose>, String> {
        let mut poses: HashMap<_, _> = self
            .sites
            .iter()
            .filter_map(|(&id, site)| site.held.map(|p| (id, p)))
            .collect();
        for g in self.groups.iter().filter(|g| g.state == State::Active) {
            let support = resolve(&g.support)?;
            let keys = support.point_keys();
            for &id in &g.point_ids {
                let pose = self.sites[&id]
                    .capture
                    .pose(support, &keys)
                    .map_err(|e| format!("connection {} on {}: {e}", g.id, g.support))?;
                if poses.insert(id, pose).is_some() {
                    return Err(format!("overlapping point ID {id}"));
                }
            }
        }
        Ok(poses)
    }

    pub fn placements<'a>(
        &self,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<HashMap<u64, Placement>, String> {
        let poses = self.poses(resolve)?;
        let mut placements = HashMap::new();
        for (id, pose) in poses {
            let Pose::Pin(placement) = pose else {
                return Err(format!("expected a frame pin at driven point {id}"));
            };
            placements.insert(id, placement);
        }
        Ok(placements)
    }

    pub fn follow<'a>(
        &self,
        mesh: &Mesh,
        lookup: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<(Mesh, Value), String> {
        self.follow_fixed(mesh, lookup, &[], resolve, self.contour())
    }

    pub fn follow_fixed<'a>(
        &self,
        mesh: &Mesh,
        lookup: &Rows,
        fixed: &[u64],
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
        contour: Contour<'_>,
    ) -> Result<(Mesh, Value), String> {
        let rest = if self.baseline.is_empty() {
            None
        } else {
            let keys = mesh.point_keys();
            let anchors: HashSet<_> = fixed.iter().copied().collect();
            displace_mesh(mesh, &|i, _| {
                if anchors.contains(&keys[i]) {
                    Vec3::ZERO
                } else {
                    self.baseline(keys[i])
                }
            })
        };
        let mut motion = Motion::new(rest.as_ref().unwrap_or(mesh), lookup, fixed)?;
        let mut poses = self.poses(resolve)?;
        let mut supports = HashMap::new();
        let mut patches = Vec::new();
        let mut bound = 0;
        for group in &self.groups {
            let mut offsets = Vec::new();
            for &id in &group.point_ids {
                supports.insert(id, group);
                if group.state != State::Detached
                    && let Capture::Sample(sample) = &self.sites[&id].capture
                {
                    offsets.push(sample.distance());
                }
            }
            if group.state != State::Detached {
                if group.state == State::Active {
                    bound += group.point_ids.len();
                }
                patches.push(
                    json!({"id":group.id, "support":group.support,"count":group.point_ids.len(),
                    "paused":group.state == State::Paused, "offset_m": spread(offsets)}),
                );
            }
        }
        // Preserve the original fit order and sharing across split patches.
        for group in self.template.iter().map(|p| &p.point_ids).chain(&self.added) {
            let mut faces = HashMap::new();
            for &id in group {
                let connection = supports.get(&id);
                if connection.is_none_or(|g| g.state == State::Detached) {
                    continue;
                }
                let pose = poses
                    .remove(&id)
                    .ok_or_else(|| format!("missing captured driven point {id}"))?;
                let shared = faces.entry(connection.map(|g| g.support.as_str())).or_default();
                let active = connection.is_some_and(|g| g.state == State::Active);
                let (Capture::Sample(sample), Pose::Triangle(now)) = (&self.sites[&id].capture, pose) else {
                    return Err(format!("expected a triangle at driven point {id}"));
                };
                motion.add_sample(id, sample, now, active, shared)?;
            }
        }
        motion.finish(mesh, json!({"bound":bound, "fixed":fixed,"patches":patches}), contour)
    }

    pub fn release<'a>(
        &mut self,
        input: &Mesh,
        output: &Mesh,
        lookup: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<(), String> {
        self.keep_shape(input, output, lookup, |saved, contour| {
            saved.follow_fixed(input, lookup, &[], resolve, contour)
        })
    }

    pub(super) fn pinned(&self, excluding: Option<&str>) -> HashSet<u64> {
        self.groups
            .iter()
            .filter(|g| g.state != State::Detached && Some(g.id.as_str()) != excluding)
            .flat_map(|g| g.point_ids.iter().copied())
            .collect()
    }

    // Triangle fits are independent on disconnected sheets. A custom frame
    // deformer owns its own topology, so only reset its complete reference.
    pub(super) fn free_ids(&self, mesh: &Mesh, lookup: &Rows, pinned: &HashSet<u64>) -> Result<HashSet<u64>, String> {
        if pinned.is_empty() {
            return Ok(lookup.keys().copied().collect());
        }
        if matches!(self.transfer, Transfer::LocalFrame) {
            return Ok(HashSet::new());
        }
        let (twins, _) = labels(&[], mesh, lookup)?;
        let ids = mesh.point_keys();
        Ok(components(mesh, &twins)
            .into_iter()
            .filter(|shell| !shell.iter().any(|&i| pinned.contains(&ids[i])))
            .flatten()
            .map(|i| ids[i])
            .collect())
    }

    #[must_use]
    pub fn baseline(&self, id: u64) -> Vec3 {
        self.baseline.get(&id).copied().unwrap_or_default().into()
    }
}
