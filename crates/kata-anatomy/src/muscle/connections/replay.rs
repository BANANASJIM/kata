use super::{Capture, Connections, Layout, Pose, Rows, State};
use crate::muscle::{
    Shape, check_rest,
    follow::{Motion, Settings},
    spread,
};
use kata_model::Mesh;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

impl Connections {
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
                    return Err(format!("overlapping muscle point ID {id}"));
                }
            }
        }
        Ok(poses)
    }

    pub fn shape<'a>(
        &self,
        shape: &Shape,
        mesh: &Mesh,
        lookup: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<(Mesh, Value), String> {
        if !matches!(&self.layout, Layout::Ends([a,b]) if a == &shape.origin && b == &shape.insertion) {
            return Err(crate::muscle::REBIND.into());
        }
        let poses = self.poses(resolve)?;
        let mut placements = HashMap::new();
        for (id, pose) in poses {
            let Pose::Pin(placement) = pose else {
                return Err(format!("expected an end pin at muscle point {id}"));
            };
            placements.insert(id, placement);
        }
        let (out, mut notes) = shape.deform(mesh, lookup, placements)?;
        // Ends describe the taper, which may now span multiple supports.
        for key in ["origin", "insertion"] {
            notes[key]["template_bone"] = notes[key]["bone"].take();
        }
        notes["connections"] = json!(self.list(false));
        Ok((out, notes))
    }

    pub fn attach<'a>(
        &self,
        settings: &Settings,
        mesh: &Mesh,
        lookup: &Rows,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<(Mesh, Value), String> {
        let Layout::Sheets {
            patches: original,
            added,
        } = &self.layout
        else {
            return Err(crate::muscle::REBIND.into());
        };
        if original != &settings.patches {
            return Err(crate::muscle::REBIND.into());
        }
        check_rest(mesh, 1., 1.)?;
        let mut motion = Motion::new(mesh, lookup, &settings.fixed)?;
        let mut poses = self.poses(resolve)?;
        let mut supports = HashMap::new();
        let fixed: HashSet<_> = settings.fixed.iter().copied().collect();
        let mut patches = Vec::new();
        let mut bound = 0;
        for group in &self.groups {
            let mut offsets = Vec::new();
            for &id in &group.point_ids {
                supports.insert(id, group);
                if let Capture::Sample(sample) = &self.sites[&id].capture {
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
        for group in original.iter().map(|p| &p.point_ids).chain(added) {
            let mut faces = HashMap::new();
            for &id in group {
                let connection = supports.get(&id);
                if fixed.contains(&id) && connection.is_none_or(|g| g.state == State::Detached) {
                    continue;
                }
                let pose = poses
                    .remove(&id)
                    .ok_or_else(|| format!("missing captured muscle point {id}"))?;
                let shared = faces.entry(connection.map(|g| g.support.as_str())).or_default();
                let active = connection.is_some_and(|g| g.state == State::Active);
                let (Capture::Sample(sample), Pose::Triangle(now)) = (&self.sites[&id].capture, pose) else {
                    return Err(format!("expected a triangle at muscle point {id}"));
                };
                motion.add_sample(id, sample, now, active, shared)?;
            }
        }
        motion.finish(json!({"bound":bound, "fixed":settings.fixed,"patches":patches}))
    }
}
