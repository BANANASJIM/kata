//! What one picture shows: background closed in by surface, backs of faces, and parts against expectations.
use std::collections::{BTreeMap, BTreeSet};

use kata_lib::pierce::Topology;
use kata_model::MM_PER_M;
use kata_view::{Render, beside, patches};
use serde::{Deserialize, Serialize};

use super::stage::{Layer, Posed, Stage};
use crate::{Error, input};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Hole,
    Exposed,
    Hidden,
    Inside,
    Pierce,
}

impl Kind {
    pub const ALL: [Self; 5] = [Self::Hole, Self::Exposed, Self::Hidden, Self::Inside, Self::Pierce];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Hole => "hole",
            Self::Exposed => "exposed",
            Self::Hidden => "hidden",
            Self::Inside => "inside",
            Self::Pierce => "pierce",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Show {
    Covered,
    Seen,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expectation {
    part: String,
    show: Show,
    #[serde(default)]
    when: Vec<String>,
}

/// One finding in one state, seen from one view.
pub struct Sighting {
    pub kind: Kind,
    pub state: usize,
    pub view: usize,
    /// The parts that tell findings of a kind apart, beyond the faces they share.
    pub between: Vec<usize>,
    pub faces: Vec<(usize, u32)>,
    /// The surface on the edge of a hole, per part, nearest first.
    pub rim: Vec<Layer>,
    /// The share of a hole's edge where a surface ends instead of turning away from the viewer.
    pub ends: f32,
    /// The same as a number of steps from a surface pixel to an empty one.
    pub ends_px: usize,
    /// What ranks it: square millimetres, the hidden share of a part, or millimetres deep.
    pub size: f32,
    /// Pixels it covers, for a crossing the pixels of its faces.
    pub pixels: usize,
    pub pixel: [u32; 2],
    pub bounds: [[u32; 2]; 2],
    pub at: [f32; 3],
}

pub struct Picture<'a> {
    pub stage: &'a Stage<'a>,
    pub posed: &'a Posed,
    pub topology: &'a [Option<Topology>],
    pub render: &'a Render,
    pub drawn: &'a [usize],
    pub width: usize,
    pub state: usize,
    pub view: usize,
}

pub struct Expected {
    show: Show,
    when: Vec<String>,
    /// Per part, the faces it speaks of.
    faces: Vec<Vec<bool>>,
}

/// Expectations with their patterns resolved.
pub fn expected(stage: &Stage, given: &[Expectation]) -> Result<Vec<Expected>, Error> {
    given
        .iter()
        .map(|one| {
            for name in &one.when {
                match stage.knows(name) {
                    0 => {
                        return Err(input(format!(
                            "expect names the pose {name}, which states does not have"
                        )));
                    }
                    1 => {}
                    _ => {
                        return Err(input(format!(
                            "expect names the pose {name}, which is on several axes; give them different names"
                        )));
                    }
                }
            }
            Ok(Expected {
                show: one.show,
                when: one.when.clone(),
                faces: stage.select(std::slice::from_ref(&one.part))?,
            })
        })
        .collect()
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
impl Picture<'_> {
    fn part(&self, at: usize) -> Option<usize> {
        Some(self.drawn[usize::try_from(self.render.id[at][0]).ok()?])
    }

    /// The pixel of a patch nearest its middle, and the patch's bounds.
    fn middle(&self, patch: &[usize]) -> (usize, [[u32; 2]; 2]) {
        let pixels = || patch.iter().map(|&at| self.render.pixel(at));
        let sum = pixels().fold([0.0_f32; 2], |sum, p| [0, 1].map(|k| sum[k] + p[k] as f32));
        let center = sum.map(|sum| sum / patch.len() as f32);
        let miss = |at: &usize| {
            let p = self.render.pixel(*at);
            (p[0] as f32 - center[0]).hypot(p[1] as f32 - center[1])
        };
        let nearest = patch.iter().min_by(|a, b| miss(a).total_cmp(&miss(b)));
        let bounds = pixels().fold([[u32::MAX; 2], [0; 2]], |[low, high], p| {
            [[0, 1].map(|k| low[k].min(p[k])), [0, 1].map(|k| high[k].max(p[k]))]
        });
        (*nearest.expect("a patch has pixels"), bounds)
    }

    fn area(&self, depths: impl Iterator<Item = f32>) -> f32 {
        depths
            .map(|depth| (self.render.camera.pixel(depth) * MM_PER_M).powi(2))
            .sum()
    }

    fn sighting(&self, kind: Kind, between: Vec<usize>, patch: &[usize]) -> Sighting {
        let (middle, bounds) = self.middle(patch);
        let faces: BTreeSet<_> = patch
            .iter()
            .filter_map(|&at| Some((self.part(at)?, self.render.id[at][1].cast_unsigned())))
            .collect();
        Sighting {
            kind,
            state: self.state,
            view: self.view,
            between,
            faces: faces.into_iter().collect(),
            rim: Vec::new(),
            ends: 0.0,
            ends_px: 0,
            size: self.area(patch.iter().map(|&at| self.render.depth[at])),
            pixels: patch.len(),
            pixel: self.render.pixel(middle),
            bounds,
            at: self.render.pixel_point(middle),
        }
    }

    /// Whether the surface drawn at one pixel ends before the empty one beside it.
    fn ends(&self, step: [usize; 2]) -> bool {
        let Some(part) = self.part(step[0]) else { return false };
        let points = &self.posed.positions[part];
        let flat = |vertex: u32| {
            let [x, y, _] = self.render.project(&[points[vertex as usize]])[0];
            [x, y]
        };
        let line = step.map(|at| self.render.pixel(at).map(|side| side as f32 + 0.5));
        let face = self.render.id[step[0]][1].cast_unsigned();
        self.topology[part]
            .as_ref()
            .is_some_and(|topology| topology.ends(face, line, flat))
    }

    /// Background that surface closes in on every side.
    fn holes(&self) -> Vec<Sighting> {
        let count = self.render.id.len();
        let background: Vec<_> = self.render.id.iter().map(|id| (id[0] < 0).then_some(())).collect();
        let edge = |&at: &usize| beside(at, self.width, count).count() < 4;
        let mut closed = patches(&background, self.width);
        closed.retain(|patch| !patch.iter().any(edge));
        let middles: Vec<_> = closed.iter().map(|patch| self.middle(patch)).collect();
        let offsets: Vec<_> = middles.iter().map(|(middle, _)| *middle).collect();
        let solid = self.stage.solid(self.render, &offsets);
        closed
            .iter()
            .zip(middles)
            .zip(solid)
            .filter(|(_, solid)| !solid)
            .map(|((patch, (middle, bounds)), _)| {
                let steps: Vec<[usize; 2]> = patch
                    .iter()
                    .flat_map(|&at| beside(at, self.width, count).map(move |rim| [rim, at]))
                    .filter(|step| self.render.id[step[0]][0] >= 0)
                    .collect();
                let ends_px = steps.iter().filter(|step| self.ends(**step)).count();
                let mut rim: Vec<_> = steps.iter().map(|step| step[0]).collect();
                rim.sort_by(|&a, &b| self.render.depth[a].total_cmp(&self.render.depth[b]));
                let depth = self.render.depth[rim[0]];
                let layer = |&at: &usize| Layer::drawn(self.render, self.drawn, at);
                let mut rim: Vec<_> = rim.iter().filter_map(layer).collect();
                let mut seen = BTreeSet::new();
                rim.retain(|layer| seen.insert((layer.part, layer.face)));
                let faces = rim.iter().map(|layer| (layer.part, layer.face)).collect();
                let mut parts = BTreeSet::new();
                rim.retain(|layer| parts.insert(layer.part));
                let [x, y] = self.render.pixel(middle);
                Sighting {
                    kind: Kind::Hole,
                    state: self.state,
                    view: self.view,
                    between: Vec::new(),
                    faces,
                    rim,
                    ends: ends_px as f32 / steps.len() as f32,
                    ends_px,
                    size: self.area(patch.iter().map(|_| depth)),
                    pixels: patch.len(),
                    pixel: [x, y],
                    bounds,
                    at: self.render.camera.unproject([x as f32 + 0.5, y as f32 + 0.5], depth),
                }
            })
            .collect()
    }

    fn each(&self, kind: Kind, shows: impl Fn(usize, usize) -> bool) -> Vec<Sighting> {
        let labels: Vec<_> = (0..self.render.id.len())
            .map(|at| self.part(at).filter(|&part| shows(at, part)))
            .collect();
        patches(&labels, self.width)
            .iter()
            .map(|patch| self.sighting(kind, labels[patch[0]].into_iter().collect(), patch))
            .collect()
    }

    /// Parts in front of one that should be seen, by the share of it they take.
    fn blockers(&self, wanted: &[Vec<bool>]) -> Result<Vec<Sighting>, Error> {
        let alone = self.stage.draw(self.posed, self.view, Some(wanted))?;
        let names = self.stage.drawn(&alone);
        let mut whole: BTreeMap<usize, usize> = BTreeMap::new();
        let mut taken: BTreeMap<[usize; 2], Vec<usize>> = BTreeMap::new();
        for (at, id) in alone.id.iter().enumerate() {
            let Ok(part) = usize::try_from(id[0]) else { continue };
            let part = names[part];
            if !wanted[part][id[1].cast_unsigned() as usize] {
                continue;
            }
            *whole.entry(part).or_default() += 1;
            if let Some(front) = self.part(at).filter(|&front| !wanted[front].contains(&true)) {
                taken.entry([part, front]).or_default().push(at);
            }
        }
        Ok(taken
            .into_iter()
            .map(|(between, pixels)| Sighting {
                size: pixels.len() as f32 / whole[&between[0]] as f32,
                faces: Vec::new(),
                ..self.sighting(Kind::Hidden, between.to_vec(), &pixels)
            })
            .collect())
    }

    pub fn sightings(&self, expected: &[Expected]) -> Result<Vec<Sighting>, Error> {
        let facing = self.stage.bundle.facing_min;
        let mut found = self.holes();
        found.extend(self.each(Kind::Inside, |at, _| {
            self.render.away(at).is_some_and(|away| away > facing)
        }));
        let names = self.stage.state(self.state);
        for one in expected {
            if !one.when.iter().all(|name| names.contains(&name.as_str())) {
                continue;
            }
            match one.show {
                Show::Covered => found.extend(self.each(Kind::Exposed, |at, part| {
                    one.faces[part][self.render.id[at][1].cast_unsigned() as usize]
                })),
                Show::Seen => found.extend(self.blockers(&one.faces)?),
            }
        }
        Ok(found)
    }

    /// The part and face each covered pixel shows.
    pub fn faces(&self) -> impl Iterator<Item = (usize, u32)> {
        (0..self.render.id.len()).filter_map(|at| Some((self.part(at)?, self.render.id[at][1].cast_unsigned())))
    }

    /// The pixel a point projects to, kept inside the picture.
    #[allow(clippy::cast_sign_loss)]
    pub fn project(&self, point: [f32; 3]) -> [u32; 2] {
        let [x, y, _] = self.render.project(&[point])[0];
        let size = self.render.size;
        [
            x.clamp(0.0, (size[0] - 1) as f32) as u32,
            y.clamp(0.0, (size[1] - 1) as f32) as u32,
        ]
    }
}
