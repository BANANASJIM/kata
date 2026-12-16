//! One item per finding over all states and views, and which of them are intended.
use std::collections::{BTreeMap, BTreeSet, HashMap};

use kata_lib::pierce::Groups;
use serde::Deserialize;
use serde_json::{Value, json};

use super::scan::{Kind, Sighting};
use super::stage::Stage;
use crate::{Error, input};

pub struct Item {
    pub kind: Kind,
    pub worst: Sighting,
    pub parts: BTreeSet<usize>,
    pub states: BTreeSet<usize>,
    pub views: BTreeSet<usize>,
    faces: BTreeSet<(usize, u32)>,
}

impl Item {
    fn new(mut sightings: Vec<Sighting>) -> Self {
        let order = |s: &Sighting| (s.kind == Kind::Pierce && s.pixels > 0, s.size);
        let worst = (0..sightings.len())
            .max_by(|&a, &b| {
                let (a, b) = (order(&sightings[a]), order(&sightings[b]));
                a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
            })
            .expect("a group has sightings");
        let faces: BTreeSet<_> = sightings.iter().flat_map(|s| s.faces.iter().copied()).collect();
        let between = sightings.iter().flat_map(|s| s.between.iter().copied());
        Self {
            kind: sightings[0].kind,
            parts: between.chain(faces.iter().map(|(part, _)| *part)).collect(),
            states: sightings.iter().map(|s| s.state).collect(),
            views: sightings.iter().map(|s| s.view).collect(),
            faces,
            worst: sightings.swap_remove(worst),
        }
    }

    /// An `intended` entry that leaves out this item alone.
    pub fn mark(&self, stage: &Stage) -> Value {
        let mut nearest = BTreeMap::new();
        for (part, face) in &self.worst.faces {
            nearest.entry(stage.paths[*part]).or_insert(face);
        }
        if nearest.is_empty() {
            let parts: Vec<_> = self.parts.iter().map(|&part| stage.paths[part]).collect();
            return json!({"kind": self.kind, "parts": parts});
        }
        json!({"kind": self.kind, "faces": nearest})
    }
}

/// Sightings of one kind that share a face of a part join, whatever their state and view.
/// Holes order by how much of their edge ends. The back of a face that an engine culls goes before one it draws, and a crossing that shows before one that does not.
pub fn items(stage: &Stage, sightings: Vec<Sighting>) -> Vec<Item> {
    let mut groups = Groups::new(sightings.len());
    let mut known = HashMap::new();
    for (at, sighting) in sightings.iter().enumerate() {
        let alone = sighting.faces.is_empty().then_some(None);
        for face in sighting.faces.iter().copied().map(Some).chain(alone) {
            let key = (sighting.kind, sighting.between.clone(), face);
            groups.join(at, *known.entry(key).or_insert(at));
        }
    }
    let mut sightings: Vec<_> = sightings.into_iter().map(Some).collect();
    let mut items: Vec<_> = groups
        .members()
        .into_iter()
        .map(|group| Item::new(group.into_iter().filter_map(|at| sightings[at].take()).collect()))
        .collect();
    items.sort_by(|a, b| {
        let last = |item: &Item| match item.kind {
            Kind::Inside => item.parts.iter().all(|&part| stage.double_sided(part)),
            Kind::Pierce => item.worst.pixels == 0,
            _ => false,
        };
        (a.kind, last(a))
            .cmp(&(b.kind, last(b)))
            .then(b.worst.ends.total_cmp(&a.worst.ends))
            .then(b.worst.size.total_cmp(&a.worst.size))
    });
    items
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Intended {
    kind: Option<Kind>,
    parts: Option<Vec<String>>,
    faces: Option<BTreeMap<String, u32>>,
}

impl Intended {
    pub fn covers(&self, stage: &Stage, item: &Item) -> Result<bool, Error> {
        if self.parts.is_none() && self.faces.is_none() {
            return Err(input("an intended entry needs parts or faces"));
        }
        let matches = |pattern: &String, part: &usize| kata_view::selects(pattern, stage.paths[*part]);
        let parts = self.parts.as_ref().is_none_or(|patterns| {
            patterns
                .iter()
                .all(|pattern| item.parts.iter().any(|part| matches(pattern, part)))
                && item
                    .parts
                    .iter()
                    .all(|part| patterns.iter().any(|pattern| matches(pattern, part)))
        });
        let faces = self.faces.as_ref().is_none_or(|faces| {
            item.faces
                .iter()
                .any(|(part, face)| faces.get(stage.paths[*part].as_str()) == Some(face))
        });
        Ok(self.kind.is_none_or(|kind| kind == item.kind) && parts && faces)
    }
}
