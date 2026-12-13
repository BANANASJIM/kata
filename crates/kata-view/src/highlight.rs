use std::collections::{BTreeMap, BTreeSet};

use kata_model::SemanticPath;
use serde::Serialize;

use crate::image::byte;
use crate::{Canvas, Error, Options, Recipe};

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Tally {
    pub kind: String,
    pub findings: usize,
    pub faces: usize,
    pub pixels: usize,
}

#[derive(Default)]
struct Seen {
    findings: usize,
    faces: BTreeSet<[u32; 2]>,
}

pub fn apply(
    color: &mut [[u8; 4]],
    id: &[[u32; 2]],
    size: [u32; 2],
    parts: &[SemanticPath],
    recipe: &Recipe,
    options: &Options,
) -> Result<Vec<Tally>, Error> {
    let settings = &options.highlight;
    let mut kinds: BTreeMap<&str, Seen> = BTreeMap::new();
    for mark in &recipe.highlight {
        if !settings.colors.contains_key(&mark.kind) {
            return Err(Error::Highlight {
                kind: mark.kind.clone(),
                known: settings.colors.keys().cloned().collect::<Vec<_>>().join(", "),
            });
        }
        let seen = kinds.entry(&mark.kind).or_default();
        seen.findings += 1;
        for site in [&mark.a, &mark.b] {
            let Some(part) = parts.iter().position(|path| path.as_str() == site.path) else {
                continue;
            };
            let part = u32::try_from(part).expect("parts fit");
            seen.faces.extend(
                site.faces
                    .iter()
                    .flat_map(|&[first, last]| first..=last)
                    .map(|face| [part, face]),
            );
        }
    }
    let mut tallies: Vec<Tally> = kinds
        .iter()
        .map(|(kind, seen)| Tally {
            kind: (*kind).to_owned(),
            findings: seen.findings,
            faces: seen.faces.len(),
            pixels: 0,
        })
        .collect();
    let sets: Vec<&BTreeSet<[u32; 2]>> = kinds.values().map(|seen| &seen.faces).collect();
    let paint: Vec<[u8; 3]> = tallies
        .iter()
        .map(|tally| settings.colors[&tally.kind].map(byte))
        .collect();
    let width = size[0] as usize;
    let mut cover: Vec<Option<usize>> = id
        .iter()
        .map(|hit| sets.iter().position(|faces| faces.contains(hit)))
        .collect();
    let hits = cover.clone();
    for (index, kind) in hits
        .iter()
        .enumerate()
        .filter_map(|(index, kind)| kind.map(|kind| (index, kind)))
    {
        tallies[kind].pixels += 1;
        let (x, y) = (index % width, index / width);
        for (dx, dy) in (0..settings.min_width).flat_map(|dx| (0..settings.min_width).map(move |dy| (dx, dy))) {
            let (x, y) = (x + dx as usize, y + dy as usize);
            if x < width && y < size[1] as usize {
                cover[y * width + x].get_or_insert(kind);
            }
        }
    }
    for (pixel, kind) in color.iter_mut().zip(&cover) {
        let Some(kind) = *kind else {
            continue;
        };
        for (channel, target) in pixel.iter_mut().zip(paint[kind]) {
            let mixed = f32::from(*channel).mul_add(1.0 - settings.strength, f32::from(target) * settings.strength);
            *channel = byte(mixed / f32::from(u8::MAX));
        }
    }
    if !tallies.is_empty() {
        let rows: Vec<(String, [u8; 3])> = tallies
            .iter()
            .zip(&paint)
            .map(|(tally, &paint)| {
                let seen = if tally.pixels == 0 {
                    "not visible here".to_owned()
                } else {
                    format!("{} px", tally.pixels)
                };
                (format!("{}: {} findings, {seen}", tally.kind, tally.findings), paint)
            })
            .collect();
        let legend = Canvas::legend(&rows, &settings.legend);
        legend.blit_into(color, size, [settings.legend.margin; 2]);
    }
    Ok(tallies)
}
