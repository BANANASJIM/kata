//! Runs a sweep and puts what it found into words and pictures.
use std::collections::{BTreeMap, BTreeSet};

use kata_model::MM_PER_M;
use kata_view::{Canvas, Render, Tile};
use serde::Serialize;
use serde_json::{Map, Value, json};

use super::cross::{Pairs, look};
use super::group::{Intended, Item, items};
use super::scan::{Expectation, Kind, Picture, expected};
use super::stage::{Layer, Stage};
use crate::{Error, thresholds};

pub struct Ask {
    pub expect: Vec<Expectation>,
    pub intended: Vec<Intended>,
    pub parts: Option<Vec<String>>,
    pub touch: Option<f32>,
    pub top: Option<usize>,
}

/// Three decimals are a micrometre in millimetres.
pub fn rounded(value: f32) -> f64 {
    (f64::from(value) * 1e3).round() / 1e3
}

/// Meters to a hundredth of a millimetre.
pub fn placed(value: f32) -> f64 {
    (f64::from(value) * 1e5).round() / 1e5
}

pub fn sweep(stage: &Stage, ask: &Ask) -> Result<(Vec<u8>, Value), Error> {
    let expected = expected(stage, &ask.expect)?;
    ask.intended.iter().try_for_each(Intended::check)?;
    let wanted = ask.parts.as_deref().map(|parts| stage.select(parts)).transpose()?;
    let wants = |part: usize| wanted.as_ref().is_none_or(|wanted| wanted[part].contains(&true));
    let pairs = Pairs::new(
        stage.tree,
        |a, b| wants(a) || wants(b),
        ask.touch.map_or_else(|| thresholds().map(|t| t.touch), Ok)?,
    );
    let mut found = Vec::new();
    for state in 0..stage.count() {
        let posed = stage.posed(state)?;
        let mut crossings = pairs.crossings(stage, &posed);
        for view in 0..stage.views.len() {
            crate::proceed()?;
            let render = stage.draw(&posed, view, None)?;
            let drawn = stage.drawn(&render);
            let picture = Picture {
                stage,
                posed: &posed,
                topology: &pairs.topology,
                render: &render,
                drawn: &drawn,
                width: render.size[0] as usize,
                state,
                view,
            };
            found.extend(picture.sightings(&expected)?);
            look(&picture, &mut crossings);
        }
        found.extend(crossings.into_iter().map(super::cross::Crossing::seen));
    }
    let mut kinds: BTreeMap<Kind, Vec<Item>> = BTreeMap::new();
    let mut intended: BTreeMap<Kind, usize> = BTreeMap::new();
    for item in items(stage, found) {
        if !item.parts.iter().any(|&part| wants(part)) {
            continue;
        }
        let kind = item.worst.kind;
        let silent = (kind == Kind::Pierce && stage.allowed(&item.parts))
            || ask.intended.iter().any(|entry| entry.covers(stage, &item));
        if silent {
            *intended.entry(kind).or_default() += 1;
        } else {
            kinds.entry(kind).or_default().push(item);
        }
    }
    let top = match ask.top.unwrap_or(stage.bundle.top) {
        0 => usize::MAX,
        top => top,
    };
    let mut report = Map::new();
    let (mut tiles, mut omitted) = (Vec::new(), BTreeMap::new());
    for kind in Kind::ALL {
        let items = kinds.remove(&kind).unwrap_or_default();
        if items.len() > top {
            omitted.insert(kind, items.len() - top);
        }
        let told = items
            .iter()
            .take(top)
            .enumerate()
            .map(|(at, item)| {
                let (tile, mut told) = tell(stage, item, &format!("{} {at}", kind.name()))?;
                told["tile"] = json!(tiles.len());
                tiles.push(tile);
                Ok(told)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        report.insert(kind.name().to_owned(), json!(told));
    }
    report.insert("omitted".into(), json!(omitted));
    report.insert("intended".into(), json!(intended));
    report.insert("states".into(), json!(stage.count()));
    report.insert("pictures".into(), json!(stage.count() * stage.views.len()));
    report.insert("not_seen_from".into(), json!(stage.unseen()));
    report.insert("unchecked".into(), json!(stage.bundle.unchecked));
    report.insert(
        "views".into(),
        stage
            .views
            .iter()
            .map(|view| (view.name.clone(), json!(view.recipe)))
            .collect(),
    );
    if tiles.is_empty() {
        tiles.push(Tile::filled([stage.bundle.tile; 2], [u8::MAX; 3]));
    }
    Ok((
        kata_view::sheet(&tiles, stage.bundle.columns, stage.bundle.marker)?,
        Value::Object(report),
    ))
}

/// A layer as an agent reads it, `behind` the first one by a distance or a range.
pub fn layer(stage: &Stage, layer: &Layer, behind: impl Serialize) -> Value {
    let mut told = json!({
        "part": stage.paths[layer.part], "face": layer.face, "side": layer.side(), "behind_mm": behind,
    });
    if layer.cut {
        told["cut"] = json!(true);
    }
    told
}

fn layered(stage: &Stage, layers: &[Layer]) -> Vec<Value> {
    let behind = |one: &Layer| rounded((one.depth - layers[0].depth) * MM_PER_M);
    layers.iter().map(|one| layer(stage, one, behind(one))).collect()
}

fn tell(stage: &Stage, item: &Item, label: &str) -> Result<(Tile, Value), Error> {
    let worst = &item.worst;
    let posed = stage.posed(worst.state)?;
    let render = stage.draw(&posed, worst.view, None)?;
    let offset = worst.pixel[1] as usize * render.size[0] as usize + worst.pixel[0] as usize;
    let mut layers = Vec::new();
    stage.layers(&render, &[offset], stage.bundle.layers, |_, stack| {
        layers = layered(stage, stack);
    });
    let cut = layers.iter().any(|layer| layer["cut"] == true);
    if worst.kind == Kind::Hole {
        layers.extend(layered(stage, &worst.rim));
    }
    let names = |parts: &BTreeSet<usize>| parts.iter().map(|&part| stage.paths[part]).collect::<Vec<_>>();
    let mut told = json!({
        "parts": names(&item.parts),
        "from": if cut && worst.kind != Kind::Pierce { "texture" } else { "geometry" },
        "poses": stage.span(&item.states),
        "in": item.states.len(),
        "views": item.views.iter().map(|&view| &stage.views[view].name).collect::<Vec<_>>(),
        "worst": {
            "state": stage.state(worst.state), "view": stage.views[worst.view].name, "pixel": worst.pixel,
            "pixels": worst.pixels, "at": worst.at.map(placed), "layers": layers,
        },
        "mark": item.mark(stage),
    });
    let size = match worst.kind {
        Kind::Hidden => "share",
        Kind::Pierce => "depth_mm",
        _ => "area_mm2",
    };
    told[size] = json!(rounded(worst.size));
    if worst.kind == Kind::Hole {
        told["ends"] = json!(rounded(worst.ends));
        told["ends_px"] = json!(worst.ends_px);
    }
    if worst.kind == Kind::Inside {
        told["double_sided"] = json!(item.parts.iter().all(|&part| stage.double_sided(part)));
    }
    if worst.kind == Kind::Hidden {
        told["parts"] = json!(worst.between.iter().map(|&part| stage.paths[part]).collect::<Vec<_>>());
    }
    Ok((picture(stage, item, &render, label), told))
}

/// The worst sighting up close, plain beside marked.
#[allow(clippy::cast_precision_loss)]
fn picture(stage: &Stage, item: &Item, render: &Render, label: &str) -> Tile {
    let worst = &item.worst;
    let faces: BTreeSet<_> = worst.faces.iter().collect();
    let [width, height] = render.size.map(|side| side as usize);
    let drawn = stage.drawn(render);
    let within = |[x, y]: [u32; 2]| {
        (worst.bounds[0][0]..=worst.bounds[1][0]).contains(&x) && (worst.bounds[0][1]..=worst.bounds[1][1]).contains(&y)
    };
    let background: Vec<_> = render.id.iter().map(|id| (id[0] < 0).then_some(())).collect();
    let middle = worst.pixel[1] as usize * width + worst.pixel[0] as usize;
    let hole: BTreeSet<usize> = (worst.kind == Kind::Hole)
        .then(|| {
            kata_view::patches(&background, width)
                .into_iter()
                .find(|patch| patch.contains(&middle))
        })
        .flatten()
        .into_iter()
        .flatten()
        .collect();
    let marked = |at: usize| {
        let Ok(part) = usize::try_from(render.id[at][0]) else {
            return hole.contains(&at);
        };
        match worst.kind {
            Kind::Hole => false,
            Kind::Hidden => drawn[part] == worst.between[1] && within(render.pixel(at)),
            _ => faces.contains(&(drawn[part], render.id[at][1].cast_unsigned())),
        }
    };
    let pixels: Vec<_> = (0..width * height)
        .filter(|&at| marked(at))
        .map(|at| render.pixel(at))
        .collect();
    let spread = |k: usize| {
        let along = || pixels.iter().map(|p| p[k]).chain([worst.pixel[k]]);
        (along().min().unwrap_or_default(), along().max().unwrap_or_default())
    };
    let (across, down) = (spread(0), spread(1));
    let tile = stage.bundle.tile;
    let side = (2 * (across.1 - across.0).max(down.1 - down.0))
        .max(stage.bundle.tile_min_px)
        .min(render.size[0].min(render.size[1]));
    let corner = |(low, high): (u32, u32), size: u32| low.midpoint(high).saturating_sub(side / 2).min(size - side);
    let (left, top) = (corner(across, render.size[0]), corner(down, render.size[1]));
    let source = |x: u32, y: u32| (top + y * side / tile) as usize * width + (left + x * side / tile) as usize;
    let [r, g, b] = stage.bundle.mark;
    let mut color = Vec::with_capacity((2 * tile * tile) as usize);
    for y in 0..tile {
        color.extend((0..tile).map(|x| render.color[source(x, y)]));
        color.extend((0..tile).map(|x| {
            let at = source(x, y);
            if marked(at) {
                [r, g, b, u8::MAX]
            } else {
                render.color[at]
            }
        }));
    }
    let legend = &render.options.highlight.legend;
    Canvas::legend(&[(label.to_owned(), stage.bundle.mark)], legend).blit_into(&mut color, [2 * tile, tile], [0; 2]);
    let mut picture = Tile::new([2 * tile, tile], &color);
    if worst.kind == Kind::Pierce {
        let place = |pixel: u32, corner: u32| ((pixel - corner) * tile / side) as f32;
        let at = [place(worst.pixel[0], left) + tile as f32, place(worst.pixel[1], top)];
        picture.marks.push((at, [0, 0, 0, u8::MAX]));
    }
    picture
}
