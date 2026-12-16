use super::{Capture, Connections, Group, Layout, Patch, Pin, Pose, Rows, Site, Source, State};
use crate::muscle::{Shape, follow::selected_rows};
use glam::Vec3;
use kata_kernel::{field::referenced, surface};
use kata_model::Mesh;
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashSet;

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Change {
    Split {
        id: String,
        split: String,
        point_ids: Vec<u64>,
    },
    Pause {
        id: String,
        paused: bool,
    },
    Detach {
        id: Option<String>,
        detach: bool,
    },
    Restore {
        id: String,
        restore: bool,
    },
    Bind(Target),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    id: String,
    point_ids: Option<Vec<u64>>,
    support: String,
    support_ids: Option<Vec<[u64; 3]>>,
    bary: Option<Vec<[f32; 3]>>,
    positions_m: Option<Vec<[f32; 3]>>,
    #[serde(default)]
    keep_offset: bool,
}

impl Target {
    fn locations(&mut self, rows: &[usize], output: &Mesh) -> Result<(Vec<[f32; 3]>, bool), String> {
        let keep = self.bary.is_none() || self.keep_offset;
        let use_offset = keep || self.positions_m.is_some();
        let positions = if let Some(positions) = self.positions_m.take() {
            if keep
                || self.support_ids.is_none()
                || positions.len() != rows.len()
                || !positions.iter().flatten().all(|p| p.is_finite())
            {
                return Err(
                    "positions_m needs support_ids, bary and one finite XYZ per point. Omit keep_offset".into(),
                );
            }
            positions
        } else {
            rows.iter().map(|&i| output.positions[i]).collect()
        };
        Ok((positions, use_offset))
    }
}

fn selection(ids: &[u64]) -> Result<HashSet<u64>, String> {
    let set: HashSet<_> = ids.iter().copied().collect();
    if ids.is_empty() || set.len() != ids.len() {
        return Err("select one or more distinct muscle point IDs".into());
    }
    Ok(set)
}

impl Connections {
    pub fn change<'a>(
        &mut self,
        change: &Value,
        input: &Mesh,
        output: &Mesh,
        lookup: &Rows,
        shape: &Value,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<(), String> {
        if change
            .as_object()
            .is_some_and(|fields| fields.values().any(Value::is_null))
        {
            return Err("omit unused connection fields instead of supplying null".into());
        }
        let edit = Change::deserialize(change).map_err(|_| {
            "unknown or conflicting muscle connection fields. Supply id and one of split, paused, restore, support or detach. Use detach alone to disconnect all"
        })?;
        match edit {
            Change::Split { id, split, point_ids } => self.split(&id, split, point_ids),
            Change::Pause { id, paused } => {
                let i = self.group(&id)?;
                if self.groups[i].state == State::Detached {
                    return Err(format!("{id} is detached. Restore or reconnect it first"));
                }
                if paused {
                    self.stop(i, State::Paused, &resolve)
                } else {
                    for id in &self.groups[i].point_ids {
                        self.sites.get_mut(id).expect("captured site").held = None;
                    }
                    self.groups[i].state = State::Active;
                    Ok(())
                }
            }
            Change::Detach { id, detach: true } => {
                if let Some(id) = id {
                    let i = self.group(&id)?;
                    self.stop(i, State::Detached, &resolve)?;
                } else {
                    for i in 0..self.groups.len() {
                        self.stop(i, State::Detached, &resolve)?;
                    }
                }
                Ok(())
            }
            Change::Restore { id, restore: true } => self.restore(&id),
            Change::Detach { .. } | Change::Restore { .. } => Err("use detach: true or restore: true".into()),
            Change::Bind(target) => self.bind(target, input, output, lookup, &resolve),
        }?;
        self.release_belly(shape, input, lookup)
    }

    // A released interior point keeps its last displacement relative to the belly.
    // Later changes to width, depth and guide can still move the point.
    fn release_belly(&mut self, shape: &Value, input: &Mesh, lookup: &Rows) -> Result<(), String> {
        let Layout::Ends(ends) = &self.layout else {
            return Ok(());
        };
        let linked: HashSet<_> = self
            .groups
            .iter()
            .filter(|g| g.state != State::Detached)
            .flat_map(|g| &g.point_ids)
            .chain(ends.iter().flat_map(|e| &e.point_ids))
            .collect();
        let mut local = None;
        for (id, site) in &mut self.sites {
            if let Some(Pose::Pin(pin)) = &mut site.held
                && pin.released.is_none()
                && !linked.contains(id)
            {
                if local.is_none() {
                    local = Some(
                        Shape::deserialize(shape)
                            .map_err(|e| e.to_string())?
                            .taper(input, lookup)?
                            .local,
                    );
                }
                let row = lookup.get(id).ok_or_else(|| format!("missing muscle point {id}"))?[0];
                pin.released = Some(local.as_ref().expect("computed profile")[row].to_array());
            }
        }
        Ok(())
    }

    fn group(&self, id: &str) -> Result<usize, String> {
        self.groups
            .iter()
            .position(|g| g.id == id)
            .ok_or_else(|| format!("unknown muscle connection {id}"))
    }

    fn split(&mut self, id: &str, split: String, point_ids: Vec<u64>) -> Result<(), String> {
        if split.trim().is_empty() || self.groups.iter().any(|g| g.id == split) {
            return Err("give the split a new, nonempty connection id".into());
        }
        let i = self.group(id)?;
        let group = &mut self.groups[i];
        let selected = selection(&point_ids)?;
        if group.state == State::Detached
            || selected.len() >= group.point_ids.len()
            || group.point_ids.iter().filter(|p| selected.contains(p)).count() != selected.len()
        {
            return Err(format!("split a proper subset of connected point IDs in {id}"));
        }
        group.point_ids.retain(|p| !selected.contains(p));
        let new = Group {
            id: split,
            point_ids,
            ..group.clone()
        };
        self.groups.push(new);
        Ok(())
    }

    fn stop<'a>(
        &mut self,
        i: usize,
        state: State,
        resolve: &impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<(), String> {
        let group = &mut self.groups[i];
        if group.state == State::Active {
            let support = resolve(&group.support)?;
            let keys = support.point_keys();
            for key in &group.point_ids {
                let site = self.sites.get_mut(key).expect("captured site");
                site.held = Some(site.capture.pose(support, &keys)?);
            }
        }
        group.state = state;
        Ok(())
    }

    fn restore(&mut self, id: &str) -> Result<(), String> {
        let i = self.group(id)?;
        let group = &mut self.groups[i];
        let selected = selection(&group.point_ids)?;
        let covers = |ids: &[u64]| ids.iter().filter(|p| selected.contains(p)).count() == selected.len();
        let support = match &self.layout {
            Layout::Ends(ends) => ends.iter().find(|e| covers(&e.point_ids)).map(|e| &e.bone),
            Layout::Sheets { patches, .. } => patches.iter().find(|p| covers(&p.point_ids)).map(|p| &p.support),
        }
        .ok_or_else(|| format!("no unique template for {id}. Specify its support and points"))?;
        for key in &group.point_ids {
            let site = self.sites.get_mut(key).expect("captured site");
            if let Some(original) = site.original.take() {
                site.capture = original;
            }
            site.held = None;
        }
        group.support.clone_from(support);
        group.source = Source::Template;
        group.state = State::Active;
        Ok(())
    }

    fn bind<'a>(
        &mut self,
        mut target: Target,
        input: &Mesh,
        output: &Mesh,
        lookup: &Rows,
        resolve: &impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<(), String> {
        if target.id.trim().is_empty() {
            return Err("give a nonempty connection id".into());
        }
        let index = self.groups.iter().position(|g| g.id == target.id);
        let point_ids = target
            .point_ids
            .take()
            .or_else(|| index.map(|i| self.groups[i].point_ids.clone()))
            .ok_or("give point_ids for a new connection")?;
        let selected = selection(&point_ids)?;
        for g in &self.groups {
            if g.id != target.id
                && g.state != State::Detached
                && let Some(id) = g.point_ids.iter().find(|id| selected.contains(id))
            {
                return Err(format!("overlapping point ID {id} on connection {}", g.id));
            }
        }
        let rows = selected_rows(&referenced(input), lookup, &point_ids)?;
        let (positions, use_offset) = target.locations(&rows, output)?;
        let patch = Patch {
            support: target.support,
            point_ids,
            support_ids: target.support_ids,
            bary: target.bary,
        };
        let support = resolve(&patch.support)?;
        let keys = support.point_keys();
        let samples = patch.samples(support, &positions)?;
        let explicit = patch.bary.is_some();
        if let Some(i) = index
            && self.groups[i].point_ids.iter().any(|p| !selected.contains(p))
        {
            self.stop(i, State::Detached, resolve)?;
        }
        if let Layout::Sheets { added, .. } = &mut self.layout {
            let new: Vec<_> = patch
                .point_ids
                .iter()
                .copied()
                .filter(|id| !self.sites.contains_key(id))
                .collect();
            if !new.is_empty() {
                added.push(new);
            }
        }
        for (((&id, mut sample), row), position) in patch.point_ids.iter().zip(samples).zip(rows).zip(positions) {
            let base = input.positions[row];
            let point = Vec3::from(position);
            let capture = match self.layout {
                Layout::Ends(_) => {
                    let offset = if use_offset {
                        surface::offset(support, sample.anchor, point)?
                    } else {
                        Vec3::ZERO
                    };
                    Capture::Pin(Pin::capture(id, support, &keys, sample.anchor, offset, Some(base))?)
                }
                Layout::Sheets { .. } => {
                    let target = if use_offset {
                        point
                    } else {
                        sample.distance = 0.;
                        surface::frame(support, sample.anchor)?.0
                    };
                    sample.shift = Some((target - Vec3::from(base)).to_array());
                    Capture::Sample(sample)
                }
            };
            if let Some(site) = self.sites.get_mut(&id) {
                let old = std::mem::replace(&mut site.capture, capture);
                site.original.get_or_insert(old);
                site.held = None;
            } else {
                self.sites.insert(id, Site::new(capture));
            }
        }
        let group = Group {
            id: target.id,
            support: patch.support,
            point_ids: patch.point_ids,
            source: if explicit { Source::Explicit } else { Source::Nearest },
            state: State::Active,
        };
        self.replace(index, group, &selected);
        Ok(())
    }

    fn replace(&mut self, index: Option<usize>, group: Group, selected: &HashSet<u64>) {
        for g in &mut self.groups {
            if g.state == State::Detached {
                g.point_ids.retain(|p| !selected.contains(p));
            }
        }
        if let Some(i) = index {
            self.groups[i] = group;
        } else {
            self.groups.push(group);
        }
        self.groups.retain(|g| !g.point_ids.is_empty());
    }
}
