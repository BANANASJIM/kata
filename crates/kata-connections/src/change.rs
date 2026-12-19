use super::{
    Amount, Capture, Connections, Group, Inherit, Kind, Patch, Pin, Pose, Rows, Site, Source, State, Transfer,
};
use crate::follow::selected_rows;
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
    Tune(Shares),
    Bind(Target),
}

/// How much of the support's motion to follow, at rest and per inherited morph.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Shares {
    #[serde(default)]
    id: String,
    weight: Option<Value>,
    morphs: Option<Value>,
    kind: Option<Kind>,
}

impl Shares {
    fn apply(self, group: &mut Group) -> Result<(), String> {
        let ids = &group.point_ids;
        if let Some(weight) = self.weight {
            group.weight = Some(Amount::parse(&weight, ids)?).filter(|w| *w != Amount::One(1.));
        }
        if let Some(kind) = self.kind {
            group.kind = kind;
        }
        if let Some(morphs) = self.morphs {
            group.morphs = match morphs {
                Value::Bool(false) => None,
                value => Some(Inherit::parse(&value, ids)?),
            };
        }
        if group.kind == Kind::Slide && group.morphs.is_some() {
            return Err(format!(
                "connection {} slides, and a sliding point does not inherit its support's morphs: set morphs to false, or use kind stick or pivot",
                group.id
            ));
        }
        Ok(())
    }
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
    weight: Option<Value>,
    morphs: Option<Value>,
    kind: Option<Kind>,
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
        return Err("select one or more distinct driven point IDs".into());
    }
    Ok(set)
}

impl Connections {
    /// Release the last patch on a shell before redirecting it, so its
    /// entire current shape becomes the reference for the new support.
    pub fn prepare_rebind(&mut self, change: &Value, input: &Mesh, lookup: &Rows) -> Result<bool, String> {
        let Some(id) = change.get("id").and_then(Value::as_str) else {
            return Ok(false);
        };
        if change.get("support").is_none() {
            return Ok(false);
        }
        let Some(i) = self
            .groups
            .iter()
            .position(|g| g.id == id && g.state != State::Detached)
        else {
            return Ok(false);
        };
        let pinned = self.pinned(Some(id));
        let free = self.free_ids(input, lookup, &pinned)?;
        if !self.groups[i].point_ids.iter().any(|key| free.contains(key)) {
            return Ok(false);
        }
        self.stop(
            i,
            State::Detached,
            &|_| unreachable!("detaching never reads a support"),
            None,
        )?;
        self.offsets.clear();
        Ok(true)
    }

    /// Returns whether to retain the current shape when evaluating the new selection.
    pub fn change<'a>(
        &mut self,
        change: &Value,
        input: &Mesh,
        output: &Mesh,
        lookup: &Rows,
        visible: Option<&Mesh>,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<bool, String> {
        if change
            .as_object()
            .is_some_and(|fields| fields.values().any(Value::is_null))
        {
            return Err("omit unused connection fields instead of supplying null".into());
        }
        let edit = Change::deserialize(change).map_err(|_| {
            "unknown or conflicting connection fields. Supply id and one of split, paused, restore, support, weight, morphs, kind or detach. Use detach alone to disconnect all"
        })?;
        let retain = match &edit {
            Change::Detach { .. } => true,
            Change::Bind(target) => target.bary.is_none() || target.keep_offset,
            _ => false,
        };
        match edit {
            Change::Split { id, split, point_ids } => self.split(&id, split, point_ids),
            Change::Pause { id, paused } => {
                let i = self.group(&id)?;
                if self.groups[i].state == State::Detached {
                    return Err(format!("{id} is detached. Restore or reconnect it first"));
                }
                if paused {
                    self.stop(i, State::Paused, &resolve, Some((output, lookup)))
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
                    self.stop(i, State::Detached, &resolve, None)?;
                } else {
                    for i in 0..self.groups.len() {
                        self.stop(i, State::Detached, &resolve, None)?;
                    }
                }
                Ok(())
            }
            Change::Restore { id, restore: true } => self.restore(&id),
            Change::Tune(shares) => {
                if shares.weight.is_none() && shares.morphs.is_none() && shares.kind.is_none() {
                    return Err("give weight, morphs or kind to change how a connection follows".into());
                }
                let i = self.group(&shares.id)?;
                let starts = shares.kind == Some(Kind::Slide) && self.groups[i].kind != Kind::Slide;
                shares.apply(&mut self.groups[i])?;
                if starts {
                    self.land_where_they_are(i, (input, output), lookup, &resolve)?;
                }
                Ok(())
            }
            Change::Detach { .. } | Change::Restore { .. } => Err("use detach: true or restore: true".into()),
            Change::Bind(target) => {
                let support = resolve(&target.support)?;
                self.bind(target, input, output, lookup, (support, visible))
            }
        }?;
        if retain {
            self.offsets.clear();
        }
        Ok(retain)
    }

    /// Pauses every active connection on the named support. A sliding point stays where `current`
    /// (the driven part as it stands, with its rows) has it.
    pub fn pause_support(&mut self, name: &str, mesh: &Mesh, current: Option<(&Mesh, &Rows)>) -> Result<(), String> {
        for i in 0..self.groups.len() {
            if self.groups[i].support == name && self.groups[i].state == State::Active {
                self.stop(i, State::Paused, &|_| Ok(mesh), current)?;
            }
        }
        Ok(())
    }

    fn group(&self, id: &str) -> Result<usize, String> {
        self.groups
            .iter()
            .position(|g| g.id == id)
            .ok_or_else(|| format!("unknown connection {id}"))
    }

    fn split(&mut self, id: &str, split: String, point_ids: Vec<u64>) -> Result<(), String> {
        if split.trim().is_empty() || self.groups.iter().any(|g| g.id == split && g.state != State::Detached) {
            return Err("give the split a new, nonempty connection id".into());
        }
        self.name_free(&split, false)?;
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
        let mut new = Group {
            id: split,
            point_ids,
            ..group.clone()
        };
        group.keep();
        new.keep();
        self.groups.retain(|g| g.id != new.id);
        self.groups.push(new);
        Ok(())
    }

    fn stop<'a>(
        &mut self,
        i: usize,
        state: State,
        resolve: &impl Fn(&str) -> Result<&'a Mesh, String>,
        current: Option<(&Mesh, &Rows)>,
    ) -> Result<(), String> {
        let group = &mut self.groups[i];
        if state == State::Detached {
            let original: HashSet<_> = self.template.iter().flat_map(|p| &p.point_ids).collect();
            for key in &group.point_ids {
                if original.contains(key) {
                    self.sites.get_mut(key).expect("template capture").held = None;
                } else {
                    self.sites.remove(key);
                }
            }
            for batch in &mut self.added {
                batch.retain(|key| self.sites.contains_key(key));
            }
            self.added.retain(|batch| !batch.is_empty());
        } else if group.state == State::Active {
            let support = resolve(&group.support)?;
            let keys = support.point_keys();
            for key in &group.point_ids {
                let site = self.sites.get_mut(key).expect("captured site");
                let at = current
                    .filter(|_| group.kind == Kind::Slide)
                    .and_then(|(mesh, rows)| Some(mesh.positions[*rows.get(key)?.first()?]));
                site.held = Some(match at {
                    Some(point) => Pose::Point(point),
                    None => site.capture.pose(support, &keys)?,
                });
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
        let support = self
            .template
            .iter()
            .find(|p| covers(&p.point_ids))
            .map(|p| &p.support)
            .ok_or_else(|| format!("no unique template for {id}. Specify its support and points"))?;
        for key in &group.point_ids {
            self.baseline.remove(key);
            self.offsets.remove(key);
            let site = self.sites.get_mut(key).expect("template capture");
            if let Some(original) = site.original.take() {
                site.capture = original;
            }
            site.held = None;
        }
        group.support.clone_from(support);
        group.source = Source::Template;
        group.state = State::Active;
        group.weight = None;
        group.morphs = None;
        group.kind = Kind::Stick;
        if self
            .groups
            .iter()
            .all(|g| g.state == State::Active && g.source == Source::Template)
            && self.groups.iter().map(|g| g.point_ids.len()).sum::<usize>()
                == self.template.iter().map(|p| p.point_ids.len()).sum::<usize>()
        {
            self.baseline.clear();
            self.offsets.clear();
        }
        Ok(())
    }

    fn bind(
        &mut self,
        mut target: Target,
        input: &Mesh,
        output: &Mesh,
        lookup: &Rows,
        (support, visible): (&Mesh, Option<&Mesh>),
    ) -> Result<(), String> {
        if target.id.trim().is_empty() {
            return Err("give a nonempty connection id".into());
        }
        self.name_free(&target.id, false)?;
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
        let keys = support.point_keys();
        // Pick the triangle on the visible surface. Only motion relative to a
        // shared upstream transform should influence the captured point again.
        let surface = visible.unwrap_or(support);
        let samples = patch.samples(surface, &positions)?;
        let explicit = patch.bary.is_some();
        if let Some(i) = index
            && self.groups[i].point_ids.iter().any(|p| !selected.contains(p))
        {
            self.stop(i, State::Detached, &|_| Ok(support), None)?;
        }
        if matches!(self.transfer, Transfer::Similarity) {
            let new: Vec<_> = patch
                .point_ids
                .iter()
                .copied()
                .filter(|id| !self.sites.contains_key(id))
                .collect();
            if !new.is_empty() {
                self.added.push(new);
            }
        }
        for (((&id, mut sample), row), position) in patch.point_ids.iter().zip(samples).zip(rows).zip(positions) {
            self.offsets.remove(&id);
            let base = input.positions[row];
            if visible.is_some() {
                sample.rest = sample.position(support, &keys)?;
            }
            let point = if use_offset {
                Vec3::from(position)
            } else {
                sample.distance = 0.;
                surface::frame(surface, sample.anchor)?.0
            };
            let capture = match self.transfer {
                Transfer::LocalFrame => {
                    let offset = if use_offset || visible.is_some() {
                        surface::offset(support, sample.anchor, point)?
                    } else {
                        Vec3::ZERO
                    };
                    Capture::Pin(Pin::capture(id, support, &keys, sample.anchor, offset, Some(base))?)
                }
                Transfer::Similarity => {
                    let rest = Vec3::from(base) + self.baseline(id);
                    sample.shift = Some((point - rest).to_array());
                    Capture::Sample(sample)
                }
            };
            if let Some(site) = self.sites.get_mut(&id) {
                let old = std::mem::replace(&mut site.capture, capture);
                if !self.template.is_empty() {
                    site.original.get_or_insert(old);
                }
                site.held = None;
            } else {
                self.sites.insert(id, Site::new(capture));
            }
        }
        let source = if explicit { Source::Explicit } else { Source::Nearest };
        let mut group = Group::new(target.id, patch.support, patch.point_ids, source);
        let shares = Shares {
            weight: target.weight,
            morphs: target.morphs,
            kind: target.kind,
            ..Shares::default()
        };
        self.carry(index, &mut group, shares)?;
        self.install(index, group, &selected, (input, lookup))
    }

    /// A rebind of the same points, in any order, keeps how the connection followed unless the change says otherwise.
    fn carry(&self, index: Option<usize>, group: &mut Group, shares: Shares) -> Result<(), String> {
        if let Some(old) = index
            .map(|i| &self.groups[i])
            .filter(|g| same_points(&g.point_ids, &group.point_ids))
        {
            group.weight.clone_from(&old.weight);
            group.morphs.clone_from(&old.morphs);
            group.kind = old.kind;
        }
        shares.apply(group)
    }

    fn install(
        &mut self,
        index: Option<usize>,
        group: Group,
        selected: &HashSet<u64>,
        (input, lookup): (&Mesh, &Rows),
    ) -> Result<(), String> {
        let slides = group.kind == Kind::Slide;
        let name = group.id.clone();
        self.replace(index, group, selected);
        if slides {
            let i = self.group(&name)?;
            self.land_captured(i, input, lookup);
        }
        Ok(())
    }

    /// A connection bound to slide starts from its capture.
    fn land_captured(&mut self, i: usize, input: &Mesh, lookup: &Rows) {
        for &id in &self.groups[i].point_ids {
            let Some(&row) = lookup.get(&id).and_then(|rows| rows.first()) else {
                continue;
            };
            let base = Vec3::from(input.positions[row]) + self.baseline(id);
            if let Some(Site {
                capture: Capture::Sample(sample),
                ..
            }) = self.sites.get_mut(&id)
            {
                let point = base + Vec3::from(sample.shift.unwrap_or_default());
                let rest = sample.rest;
                crate::slide::record(sample, rest, point, (base, base));
            }
        }
    }

    /// A connection switched to slide starts from where its points are now on the support as it
    /// stands. Its free position is where the part's other connections put it now, as replay
    /// will compute it, so only later moves of the support count toward its share.
    fn land_where_they_are<'a>(
        &mut self,
        i: usize,
        (input, output): (&Mesh, &Mesh),
        lookup: &Rows,
        resolve: &impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<(), String> {
        let support = resolve(&self.groups[i].support)?;
        let free = self.free_placement(input, lookup, resolve)?;
        let keys = support.point_keys();
        for id in self.groups[i].point_ids.clone() {
            let Some(&row) = lookup.get(&id).and_then(|rows| rows.first()) else {
                continue;
            };
            let base = Vec3::from(free.positions[row]);
            let input = Vec3::from(input.positions[row]) + self.baseline(id);
            if let Some(Site {
                capture: Capture::Sample(sample),
                ..
            }) = self.sites.get_mut(&id)
            {
                let now = sample.position(support, &keys)?;
                crate::slide::record(sample, now, output.positions[row].into(), (base, input));
            }
        }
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

fn same_points(a: &[u64], b: &[u64]) -> bool {
    let set: HashSet<_> = a.iter().collect();
    a.len() == b.len() && b.iter().all(|id| set.contains(id))
}

impl Connections {
    pub(super) fn capture<'a>(
        mesh: &Mesh,
        rows: &Rows,
        targets: Vec<Value>,
        resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
    ) -> Result<Self, String> {
        let mut links = Self::default();
        for value in targets {
            let target = Target::deserialize(value).map_err(|e| e.to_string())?;
            if links.groups.iter().any(|g| g.id == target.id) {
                return Err(format!("duplicate connection {}", target.id));
            }
            let support = resolve(&target.support)?;
            links.bind(target, mesh, mesh, rows, (support, None))?;
        }
        Ok(links)
    }
}
