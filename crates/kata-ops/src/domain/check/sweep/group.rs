//! One item per finding over all states and views, and which of them are intended.
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use glam::Vec3;
use kata_model::MM_PER_M;
use serde::{Deserialize, Serialize};

use super::report::{placed, rounded};
use super::scan::{Kind, Sighting};
use super::stage::Stage;
use crate::{Error, input};

pub struct Item {
    /// Every other sighting of the item shares its place with this one directly, so none hides behind it.
    pub worst: Sighting,
    pub parts: BTreeSet<usize>,
    pub states: BTreeSet<usize>,
    pub views: BTreeSet<usize>,
    /// The largest size of any sighting, which the worst need not have when others show better.
    pub most: f32,
    pictures: BTreeSet<(usize, usize)>,
    /// Faces of the worst sighting by part, and where they lie.
    faces: BTreeMap<usize, usize>,
    spot: (Vec3, f32),
}

fn by_part(faces: &[(usize, u32)]) -> BTreeMap<usize, usize> {
    let mut counts = BTreeMap::new();
    for (part, _) in faces {
        *counts.entry(*part).or_default() += 1;
    }
    counts
}

/// Holes order by how much of their edge ends. The back of a face that an engine culls goes before one it draws, and a
/// crossing that shows before one that does not.
fn rank(stage: &Stage, a: &Sighting, b: &Sighting) -> Ordering {
    let last = |sighting: &Sighting| match sighting.kind {
        Kind::Inside => sighting.between.iter().all(|&part| stage.double_sided(part)),
        Kind::Pierce => sighting.pixels == 0,
        _ => false,
    };
    (a.kind, last(a))
        .cmp(&(b.kind, last(b)))
        .then(b.ends.total_cmp(&a.ends))
        .then(b.size.total_cmp(&a.size))
}

impl Item {
    fn new(worst: Sighting, spot: (Vec3, f32)) -> Self {
        let faces = by_part(&worst.faces);
        Self {
            parts: worst.between.iter().chain(faces.keys()).copied().collect(),
            states: BTreeSet::from([worst.state]),
            views: BTreeSet::from([worst.view]),
            most: worst.size,
            pictures: BTreeSet::from([(worst.state, worst.view)]),
            faces,
            spot,
            worst,
        }
    }

    fn add(&mut self, other: &Sighting) {
        self.parts.extend(other.faces.iter().map(|(part, _)| *part));
        self.states.insert(other.state);
        self.views.insert(other.view);
        self.most = self.most.max(other.size);
        self.pictures.insert((other.state, other.view));
    }

    /// Whether a patch or crossing with `shared` faces in common is this item elsewhere: on every part they touch, and
    /// on one of them most of either is shared. So the worst one shows what it stands for.
    fn holds(&self, other: &Sighting, shared: &BTreeMap<usize, usize>) -> bool {
        let mine = by_part(&other.faces);
        shared.len() == mine.len()
            && shared
                .iter()
                .any(|(part, count)| 2 * count >= self.faces[part].min(mine[part]))
    }

    /// Whether a hole that has an edge face in common is this one in another picture: in the same place on the character
    /// and of the same scale. The face alone does not tell, as a tear can lie on the edge of a wide gap.
    fn opens(&self, other: &Sighting, (middle, reach): (Vec3, f32)) -> bool {
        let (small, large) = (reach.min(self.spot.1), reach.max(self.spot.1));
        !self.pictures.contains(&(other.state, other.view))
            && large <= 2.0 * small
            && middle.distance(self.spot.0) <= small
    }

    /// An `intended` entry for this item as it was found, and nothing else.
    pub fn mark(&self, stage: &Stage) -> Intended {
        let place = (!self.worst.faces.is_empty()).then_some(self.spot);
        let parts = self.worst.between.iter().map(|&part| stage.paths[part].to_string());
        Intended {
            kind: Some(self.worst.kind),
            parts: (!self.worst.between.is_empty()).then(|| parts.collect()),
            at: place.map(|(middle, _)| middle.to_array().map(placed)),
            reach_mm: place.map(|(_, reach)| rounded(reach * MM_PER_M)),
            up_to: Some(rounded(self.most)),
            ends_px: (self.worst.kind == Kind::Hole).then_some(self.worst.ends_px),
        }
    }
}

/// Items by the faces of their worst sighting. None stands for a sighting without faces.
type Known = HashMap<Option<(usize, u32)>, Vec<usize>>;

pub fn items(stage: &Stage, mut sightings: Vec<Sighting>) -> Vec<Item> {
    sightings.sort_by(|a, b| rank(stage, a, b));
    let mut items: Vec<Item> = Vec::new();
    let mut known: HashMap<_, Known> = HashMap::new();
    for sighting in sightings {
        let known = known.entry((sighting.kind, sighting.between.clone())).or_default();
        let mut shared: BTreeMap<usize, BTreeMap<usize, usize>> = BTreeMap::new();
        for face in &sighting.faces {
            for &item in known.get(&Some(*face)).into_iter().flatten() {
                *shared.entry(item).or_default().entry(face.0).or_default() += 1;
            }
        }
        let spot = stage.spot(&sighting.faces);
        let here = |item: &Item, shared| match sighting.kind {
            Kind::Hole => item.opens(&sighting, spot),
            _ => item.holds(&sighting, shared),
        };
        let home = if sighting.faces.is_empty() {
            known.get(&None).map(|items| items[0])
        } else {
            let mut near = shared.iter();
            near.find(|(item, shared)| here(&items[**item], shared))
                .map(|(item, _)| *item)
        };
        if let Some(home) = home {
            items[home].add(&sighting);
            continue;
        }
        let alone = sighting.faces.is_empty().then_some(None);
        for face in sighting.faces.iter().copied().map(Some).chain(alone) {
            known.entry(face).or_default().push(items.len());
        }
        items.push(Item::new(sighting, spot));
    }
    items
}

/// What the caller accepts: pairs of parts at large, or one finding by its place and size.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Intended {
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<Kind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parts: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    at: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reach_mm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    up_to: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ends_px: Option<usize>,
}

impl Intended {
    pub fn check(&self) -> Result<(), Error> {
        if self.parts.as_ref().is_none_or(Vec::is_empty) && self.at.is_none() {
            return Err(input("an intended entry needs parts, or the mark of an item"));
        }
        if self.at.is_some() != self.reach_mm.is_some() {
            return Err(input("give at and reach_mm of an intended entry together"));
        }
        Ok(())
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn covers(&self, stage: &Stage, item: &Item) -> bool {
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
        let slack = stage.bundle.mark_slack;
        let place = self.at.zip(self.reach_mm).is_none_or(|(at, reach)| {
            let (middle, found) = item.spot;
            let found = rounded(found * MM_PER_M);
            let near = reach.mul_add(slack, stage.bundle.mark_slack_mm);
            let away = f64::from(middle.distance(Vec3::from(at.map(|value| value as f32))) * MM_PER_M);
            !item.worst.faces.is_empty() && away <= near && (found - reach).abs() <= near
        });
        self.kind.is_none_or(|kind| kind == item.worst.kind)
            && parts
            && place
            && self.up_to.is_none_or(|most| rounded(item.most) <= most * (1.0 + slack))
            && self
                .ends_px
                .is_none_or(|ends| item.worst.ends_px as f64 <= ends as f64 * (1.0 + slack))
    }
}
