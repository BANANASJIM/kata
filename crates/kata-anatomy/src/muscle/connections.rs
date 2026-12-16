//! Partition the captures while retaining the original taper and fit order.
mod change;
mod replay;

use super::{
    Binding, Region,
    attachment::{Pin, Placement},
    follow::{Link, Patch, Sample},
};
use kata_model::{Anchor, Mesh};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

type Rows = HashMap<u64, Vec<usize>>;

#[derive(Serialize, Deserialize)]
enum Layout {
    Ends([Region; 2]),
    Sheets { patches: Vec<Patch>, added: Vec<Vec<u64>> },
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

#[derive(Serialize, Deserialize)]
pub struct Connections {
    layout: Layout,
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
        if stash.is_object() {
            let state = Self::deserialize(stash).map_err(|e| e.to_string())?;
            if state
                .groups
                .iter()
                .flat_map(|g| &g.point_ids)
                .any(|id| !state.sites.contains_key(id))
            {
                return Err("missing muscle connection capture".into());
            }
            return Ok(state);
        }
        let mut groups = Vec::new();
        let mut sites = BTreeMap::new();
        let mut add = |id, support: &str, point_ids: &[u64], captures: Vec<Capture>| {
            if point_ids.is_empty() || captures.len() != point_ids.len() {
                return Err("incomplete muscle binding".to_owned());
            }
            for (&key, capture) in point_ids.iter().zip(captures) {
                if sites.insert(key, Site::new(capture)).is_some() {
                    return Err(format!("repeated muscle point ID {key}"));
                }
            }
            groups.push(Group {
                id,
                support: support.to_owned(),
                point_ids: point_ids.to_vec(),
                source: Source::Template,
                state: State::Active,
            });
            Ok(())
        };
        let layout = if stash[0].get("region").is_some() {
            let ends = <[Binding; 2]>::deserialize(stash).map_err(|e| e.to_string())?;
            let regions = ends.each_ref().map(|end| end.region.clone());
            for (id, end) in ["origin", "insertion"].into_iter().zip(ends) {
                if end.pins.iter().map(|p| p.id).ne(end.region.point_ids.iter().copied()) {
                    return Err("inconsistent muscle binding".into());
                }
                add(
                    id.to_owned(),
                    &end.region.bone,
                    &end.region.point_ids,
                    end.pins.into_iter().map(Capture::Pin).collect(),
                )?;
            }
            Layout::Ends(regions)
        } else {
            let links = Vec::<Link>::deserialize(stash).map_err(|e| e.to_string())?;
            let mut patches = Vec::new();
            for (i, link) in links.into_iter().enumerate() {
                add(
                    format!("patch{i}"),
                    &link.patch.support,
                    &link.patch.point_ids,
                    link.samples.into_iter().map(Capture::Sample).collect(),
                )?;
                patches.push(link.patch);
            }
            Layout::Sheets {
                patches,
                added: Vec::new(),
            }
        };
        Ok(Self { layout, groups, sites })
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
        self.groups
            .iter()
            .filter(|g| g.state != State::Detached)
            .map(|g| {
                let mut item = json!({
                    "id": g.id, "support": g.support, "count": g.point_ids.len(),
                    "source": g.source, "paused": g.state == State::Paused
                });
                if details {
                    let mut faces = Vec::new();
                    let mut corners = Vec::new();
                    let mut bary = Vec::new();
                    for id in &g.point_ids {
                        let (anchor, keys) = self.sites[id].capture.location();
                        faces.push(anchor.face);
                        corners.push(keys);
                        bary.push(anchor.barycentric);
                    }
                    item["point_ids"] = json!(g.point_ids);
                    item["faces"] = json!(faces);
                    item["support_ids"] = json!(corners);
                    item["bary"] = json!(bary);
                }
                item
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
