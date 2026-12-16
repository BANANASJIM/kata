//! What lies under one place of a view, over all states.
use std::collections::BTreeMap;

use kata_model::MM_PER_M;
use serde_json::{Value, json};

use super::report::rounded;
use super::stage::{Layer, Stage};
use crate::{Error, input};

/// A run of surfaces along the ray, wherever it turned up.
struct Stack {
    first: Vec<Layer>,
    behind: Vec<[f32; 2]>,
    states: BTreeMap<usize, usize>,
}

pub fn at(stage: &Stage, rect: [u32; 4], limit: Option<usize>, top: Option<usize>) -> Result<Value, Error> {
    let limit = limit.unwrap_or(stage.bundle.layers);
    let [x, y, width, height] = rect;
    let mut stacks: BTreeMap<Vec<(usize, bool, bool)>, Stack> = BTreeMap::new();
    for state in 0..stage.count() {
        let render = stage.draw(&stage.posed(state)?, 0, None)?;
        let [across, down] = render.size;
        let fits =
            |start: u32, length: u32, size: u32| length > 0 && start.checked_add(length).is_some_and(|end| end <= size);
        if !fits(x, width, across) || !fits(y, height, down) {
            return Err(input(format!("give a nonempty rect inside the {across} x {down} view")));
        }
        let offsets: Vec<_> = (y..y + height)
            .flat_map(|row| (x..x + width).map(move |column| (row * across + column) as usize))
            .collect();
        stage.layers(&render, &offsets, limit, |_, layers| {
            let key = layers.iter().map(|layer| (layer.part, layer.back, layer.cut)).collect();
            let behind = layers.iter().map(|layer| (layer.depth - layers[0].depth) * MM_PER_M);
            let stack = stacks.entry(key).or_insert_with(|| Stack {
                first: layers.to_vec(),
                behind: vec![[f32::INFINITY, f32::NEG_INFINITY]; layers.len()],
                states: BTreeMap::new(),
            });
            for (range, behind) in stack.behind.iter_mut().zip(behind) {
                *range = [range[0].min(behind), range[1].max(behind)];
            }
            *stack.states.entry(state).or_default() += 1;
        });
    }
    let mut stacks: Vec<_> = stacks.into_values().collect();
    stacks.sort_by_key(|stack| std::cmp::Reverse(stack.states.values().sum::<usize>()));
    let top = match top.unwrap_or(stage.bundle.stacks) {
        0 => usize::MAX,
        top => top,
    };
    let area = width as usize * height as usize;
    let told: Vec<_> = stacks
        .iter()
        .take(top)
        .map(|stack| {
            let layers = stack.first.iter().zip(&stack.behind).map(|(layer, behind)| {
                let mut told = json!({
                    "part": stage.paths[layer.part], "face": layer.face, "side": layer.side(),
                    "behind_mm": behind.map(rounded),
                });
                if layer.cut {
                    told["cut"] = json!(true);
                }
                told
            });
            #[allow(clippy::cast_precision_loss)]
            let share = |pixels: Option<&usize>| rounded(pixels.copied().unwrap_or_default() as f32 / area as f32);
            json!({
                "layers": layers.collect::<Vec<_>>(),
                "states": stack.states.keys().map(|&state| stage.state(state).join(" + ")).collect::<Vec<_>>(),
                "share": [share(stack.states.values().min()), share(stack.states.values().max())],
            })
        })
        .collect();
    Ok(json!({"stacks": told, "omitted": stacks.len().saturating_sub(top), "view": stage.views[0].recipe}))
}
