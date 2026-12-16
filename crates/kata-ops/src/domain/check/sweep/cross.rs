//! Parts that pass through each other in one state.
use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_lib::intersect::{Surface, intersecting_faces, self_intersecting_faces, surface};
use kata_lib::pierce::{Place, Posed, Topology, places};
use kata_model::PartTree;
use rayon::prelude::*;

use super::scan::{Kind, Picture, Sighting};
use super::stage::{self, Stage};

/// Pairs of parts that may cross, with the topology all states share.
pub struct Pairs {
    pub topology: Vec<Option<Topology>>,
    between: Vec<[usize; 2]>,
    touch: f32,
}

/// One crossing, before any view has been tried for it.
pub struct Crossing {
    between: [usize; 2],
    place: Place,
    faces: BTreeSet<(usize, u32)>,
    best: Option<Sighting>,
}

impl Pairs {
    pub fn new(tree: &PartTree, wanted: impl Fn(usize, usize) -> bool, touch: f32) -> Self {
        let topology: Vec<_> = tree
            .parts
            .values()
            .map(|mesh| (!mesh.indices.is_empty()).then(|| Topology::new(&mesh.positions, &mesh.indices)))
            .collect();
        let count = topology.len();
        let between = (0..count)
            .flat_map(|a| (a..count).map(move |b| [a, b]))
            .filter(|&[a, b]| topology[a].is_some() && topology[b].is_some() && wanted(a, b))
            .collect();
        Self {
            topology,
            between,
            touch,
        }
    }

    pub fn crossings(&self, stage: &Stage, posed: &stage::Posed) -> Vec<Crossing> {
        let surfaces: Vec<Option<Surface>> = posed
            .positions
            .iter()
            .zip(posed.tree.parts.values())
            .map(|(points, mesh)| surface(points, &mesh.indices))
            .collect();
        let part = |at: usize| Posed {
            surface: surfaces[at].as_ref().expect("a paired part has faces"),
            topology: self.topology[at].as_ref().expect("a paired part has faces"),
            positions: &posed.positions[at],
        };
        let within = |at: [f32; 3]| {
            stage
                .region
                .is_none_or(|(center, radius)| center.distance(Vec3::from(at)) <= radius)
        };
        self.between
            .par_iter()
            .flat_map_iter(|&[a, b]| {
                let (first, second) = (part(a), (a != b).then(|| part(b)));
                let hits = second.map_or_else(
                    || self_intersecting_faces(first.surface, self.touch),
                    |second| intersecting_faces(first.surface, second.surface, self.touch),
                );
                places(first, second, &hits.crossing)
                    .into_iter()
                    .filter(|place| place.depth > self.touch && within(place.at))
                    .map(move |place| {
                        let on =
                            |part, faces: &BTreeSet<u32>| faces.iter().map(|&face| (part, face)).collect::<Vec<_>>();
                        Crossing {
                            between: [a, b],
                            faces: [on(a, &place.faces[0]), on(b, &place.faces[1])]
                                .concat()
                                .into_iter()
                                .collect(),
                            place,
                            best: None,
                        }
                    })
            })
            .collect()
    }
}

impl Crossing {
    /// Keep the view that shows most of the crossing faces.
    fn look(&mut self, picture: &Picture, pixels: usize) {
        if self.best.as_ref().is_some_and(|best| best.pixels >= pixels) {
            return;
        }
        let pixel = picture.project(self.place.at);
        self.best = Some(Sighting {
            kind: Kind::Pierce,
            state: picture.state,
            view: picture.view,
            between: self.between.to_vec(),
            faces: self.faces.iter().copied().collect(),
            rim: Vec::new(),
            ends: 0.0,
            ends_px: 0,
            size: self.place.depth * kata_model::MM_PER_M,
            pixels,
            pixel,
            bounds: [pixel; 2],
            at: self.place.at,
        });
    }

    pub fn seen(self) -> Sighting {
        self.best.expect("a sweep has views")
    }
}

/// Tries one picture for every crossing.
pub fn look(picture: &Picture, crossings: &mut [Crossing]) {
    let mut owners: BTreeMap<(usize, u32), Vec<usize>> = BTreeMap::new();
    for (at, crossing) in crossings.iter().enumerate() {
        for &face in &crossing.faces {
            owners.entry(face).or_default().push(at);
        }
    }
    let mut pixels = vec![0; crossings.len()];
    for face in picture.faces() {
        for &owner in owners.get(&face).into_iter().flatten() {
            pixels[owner] += 1;
        }
    }
    for (crossing, pixels) in crossings.iter_mut().zip(pixels) {
        crossing.look(picture, pixels);
    }
}
