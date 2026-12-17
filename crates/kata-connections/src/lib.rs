//! Editable connections between named patches of a mesh and other surfaces.
mod anchors;
mod change;
mod contour;
mod field;
mod follow;
mod pin;
mod replay;
pub use replay::End;
mod shells;

use anchors::Sample;
pub use contour::Contour;
pub use field::Field;
pub use follow::{Link, Patch, bind_patches, follow_patches, selected_rows};
use kata_model::{Anchor, Mesh};
pub use pin::{Pin, Placement};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
pub use shells::{components, labels};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub type Resolve<'a> = dyn Fn(&str) -> Result<&'a Mesh, String> + 'a;
pub type Rows = HashMap<u64, Vec<usize>>;

#[derive(Default, Serialize, Deserialize)]
enum Transfer {
    #[default]
    Similarity,
    LocalFrame,
}

#[derive(Serialize, Deserialize)]
enum Capture {
    Pin(Pin),
    Sample(Sample),
}

#[derive(Clone, Copy, Serialize, Deserialize)]
enum Pose {
    Pin(Placement),
    Triangle([[f32; 3]; 3]),
}

#[derive(Serialize, Deserialize)]
struct Site {
    capture: Capture,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    original: Option<Capture>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    held: Option<Pose>,
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Source {
    Template,
    Explicit,
    Nearest,
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
enum State {
    Active,
    Paused,
    Detached,
}

#[derive(Clone, Serialize, Deserialize)]
struct Group {
    id: String,
    support: String,
    point_ids: Vec<u64>,
    source: Source,
    state: State,
}

#[derive(Default, Serialize, Deserialize)]
pub struct Connections {
    transfer: Transfer,
    template: Vec<Patch>,
    added: Vec<Vec<u64>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    baseline: BTreeMap<u64, [f32; 3]>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    offsets: BTreeMap<u64, [f32; 3]>,
    #[serde(default)]
    local_offsets: bool,
    groups: Vec<Group>,
    sites: BTreeMap<u64, Site>,
}

impl Site {
    const fn new(capture: Capture) -> Self {
        Self {
            capture,
            original: None,
            held: None,
        }
    }
}

impl Capture {
    const fn location(&self) -> (Anchor, [u64; 3]) {
        match self {
            Self::Pin(pin) => (pin.anchor, pin.corners),
            Self::Sample(sample) => (sample.anchor, sample.keys),
        }
    }

    fn pose(&self, support: &Mesh, keys: &[u64]) -> Result<Pose, String> {
        match self {
            Self::Pin(pin) => pin.place(support, keys).map(Pose::Pin),
            Self::Sample(sample) => sample.position(support, keys).map(Pose::Triangle),
        }
    }
}

impl Connections {
    pub fn load(stash: &Value) -> Result<Self, String> {
        let state = Self::deserialize(stash).map_err(|e| e.to_string())?;
        for group in &state.groups {
            if group.state != State::Detached && group.point_ids.iter().any(|id| !state.sites.contains_key(id)) {
                return Err(format!("missing capture for connection {}", group.id));
            }
        }
        Ok(state)
    }

    #[must_use]
    pub fn template(&self) -> &[Patch] {
        &self.template
    }

    pub fn from_links(links: Vec<Link>) -> Result<Self, String> {
        let mut state = Self::default();
        for (i, link) in links.into_iter().enumerate() {
            state.add(
                format!("patch{i}"),
                link.patch,
                link.samples.into_iter().map(Capture::Sample),
            )?;
        }
        Ok(state)
    }

    pub fn from_pins(groups: impl IntoIterator<Item = (String, Patch, Vec<Pin>)>) -> Result<Self, String> {
        let mut state = Self {
            transfer: Transfer::LocalFrame,
            ..Self::default()
        };
        for (id, patch, pins) in groups {
            if pins.iter().map(|p| p.id).ne(patch.point_ids.iter().copied()) {
                return Err("inconsistent point IDs in captured patch".into());
            }
            state.add(id, patch, pins.into_iter().map(Capture::Pin))?;
        }
        Ok(state)
    }

    fn add(
        &mut self,
        id: String,
        patch: Patch,
        captures: impl ExactSizeIterator<Item = Capture>,
    ) -> Result<(), String> {
        if patch.point_ids.is_empty() || captures.len() != patch.point_ids.len() {
            return Err("incomplete connection binding".into());
        }
        for (&key, capture) in patch.point_ids.iter().zip(captures) {
            if self.sites.insert(key, Site::new(capture)).is_some() {
                return Err(format!("repeated point ID {key}"));
            }
        }
        self.groups.push(Group {
            id,
            support: patch.support.clone(),
            point_ids: patch.point_ids.clone(),
            source: Source::Template,
            state: State::Active,
        });
        self.template.push(patch);
        Ok(())
    }

    /// Explicit contacts whose captured point should coincide with its support.
    pub fn contacts(&self) -> impl Iterator<Item = (&str, &str, u64, glam::DVec3)> {
        self.groups
            .iter()
            .filter(|g| g.state == State::Active && g.source == Source::Explicit)
            .flat_map(move |g| {
                g.point_ids.iter().filter_map(move |&id| {
                    let Capture::Sample(sample) = &self.sites[&id].capture else {
                        return None;
                    };
                    if sample.distance != 0. {
                        return None;
                    }
                    let point = sample
                        .rest
                        .iter()
                        .zip(sample.anchor.barycentric)
                        .map(|(&p, w)| glam::Vec3::from(p).as_dvec3() * f64::from(w))
                        .sum();
                    Some((g.id.as_str(), g.support.as_str(), id, point))
                })
            })
    }

    #[must_use]
    pub fn active_ids(&self) -> BTreeSet<u64> {
        self.groups
            .iter()
            .filter(|g| g.state == State::Active)
            .flat_map(|g| g.point_ids.iter().copied())
            .collect()
    }

    #[must_use]
    pub fn detached(&self) -> Vec<String> {
        self.groups
            .iter()
            .filter(|g| g.state == State::Detached)
            .map(|g| g.id.clone())
            .collect()
    }

    #[must_use]
    pub fn list(&self, details: bool) -> Vec<Value> {
        self.selected(None)
            .map(|(mut row, ids)| {
                if details {
                    Location::describe(&mut row, &self.locations(&ids));
                }
                row
            })
            .collect()
    }

    pub fn selected(&self, selection: Option<&BTreeSet<u64>>) -> impl Iterator<Item = (Value, Cow<'_, [u64]>)> {
        self.groups
            .iter()
            .filter(|g| g.state != State::Detached)
            .filter_map(move |g| {
                let ids = match selection {
                    Some(set) => {
                        let ids: Vec<_> = g.point_ids.iter().copied().filter(|id| set.contains(id)).collect();
                        if ids.is_empty() {
                            return None;
                        }
                        Cow::Owned(ids)
                    }
                    None => Cow::Borrowed(g.point_ids.as_slice()),
                };
                let row = json!({
                    "id": g.id, "support": g.support, "count": ids.len(),
                    "source": g.source, "paused": g.state == State::Paused
                });
                Some((row, ids))
            })
    }

    #[must_use]
    pub fn locations(&self, ids: &[u64]) -> Vec<Location> {
        ids.iter()
            .map(|&id| {
                let (anchor, keys) = self.sites[&id].capture.location();
                Location {
                    id,
                    anchor,
                    corners: Some(keys),
                }
            })
            .collect()
    }
}

/// A cover stores only a hash of its corners. Report them only if verified.
pub struct Location {
    pub id: u64,
    pub anchor: Anchor,
    pub corners: Option<[u64; 3]>,
}

impl Location {
    pub fn target(&self, mesh: &Mesh, keys: &[u64]) -> Result<Option<[f32; 3]>, String> {
        let Some(ids) = self.corners else {
            return Ok(None);
        };
        let (point, _) = pin::captured_frame(mesh, keys, self.anchor, ids)?;
        Ok(Some(point.to_array()))
    }

    pub fn describe(row: &mut Value, sites: &[Self]) {
        row["point_ids"] = sites.iter().map(|s| json!(s.id)).collect();
        row["faces"] = sites.iter().map(|s| json!(s.anchor.face)).collect();
        row["bary"] = sites.iter().map(|s| json!(s.anchor.barycentric)).collect();
        row["support_ids"] = sites.iter().map(|s| json!(s.corners)).collect();
    }
}

#[cfg(test)]
mod tests;
