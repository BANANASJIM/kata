//! Re-render an ordinary character value without refitting the camera.
use std::collections::BTreeMap;

use kata_model::{OpSpec, PartTree, Ty};
use serde_json::{Value, json};

use super::{Area, Frame, Index, MASK, RECT, RENDER};
use crate::Error;
use crate::review::unseen;
use crate::spec::{CHARACTER, op};

pub const PREVIEW: OpSpec = op(
    "preview",
    "Render a candidate character through the original camera, pose, shader and lighting. Returns (Render, report). \
     inside and outside count changed color pixels, depth changes over 1 micron, and ID transitions by part and region \
     (null for background). Each bbox encloses all three kinds of change as [x,y,width,height]. Without a selection \
     inside is the entire window. Compare png('color') and use explain on either render",
    &[
        RENDER,
        CHARACTER.with_help("edited character or Edit in the same rest frame"),
        RECT,
        MASK,
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Value("Render"), Ty::Object("ViewChanges")]))
.errors(&["invalid_input", "render"])
.examples(&["after, changes = kata.preview(image, edit, rect=(x, y, w, h))"]);

#[derive(Default)]
struct Changes {
    pixels: usize,
    color: usize,
    depth: usize,
    ownership: usize,
    bounds: Option<[usize; 4]>,
}

impl Changes {
    fn include(&mut self, x: usize, y: usize) {
        let [left, top, right, bottom] = self.bounds.get_or_insert([x, y, x, y]);
        *left = x.min(*left);
        *top = y.min(*top);
        *right = x.max(*right);
        *bottom = y.max(*bottom);
    }
}

pub fn preview(frame: &Frame, candidate: &PartTree, area: Area) -> Result<(Frame, Value), Error> {
    let mut tree = candidate.clone();
    let levels = frame
        .sources
        .iter()
        .map(|(path, source)| (path.clone(), source.basis.level))
        .collect();
    let sources = crate::core::subdivision::apply(&mut tree, &levels)?;

    let before = &frame.render;
    let selected = area.selection(before, &[])?;
    let after = crate::render(
        &tree,
        &before.camera.into(),
        before.recipe.clone(),
        &frame.overrides,
        frame.pose.as_ref(),
    )?;
    let old = Index::new(before, &frame.tree);
    let new = Index::new(&after, &tree);
    let width = before.size[0] as usize;
    let mut counts = [Changes::default(), Changes::default()];
    let mut transitions = [BTreeMap::new(), BTreeMap::new()];
    for (i, inside) in selected.into_iter().enumerate() {
        let k = usize::from(inside);
        let tally = &mut counts[k];
        tally.pixels += 1;
        let a = old.visible(before.id[i]);
        let b = new.visible(after.id[i]);
        let color = before.color[i] != after.color[i];
        let depth = (before.depth[i] - after.depth[i]).abs() > 1e-6;
        tally.color += usize::from(color);
        tally.depth += usize::from(depth);
        if a != b {
            tally.ownership += 1;
            *transitions[k].entry((a, b)).or_insert(0usize) += 1;
        }
        if color || depth || a != b {
            tally.include(i % width, i / width);
        }
    }
    let report = |k: usize| {
        let t = &counts[k];
        let mut rows: Vec<_> = transitions[k].iter().collect();
        rows.sort_by_key(|row| std::cmp::Reverse(row.1));
        let changes: Vec<_> = rows
            .into_iter()
            .map(|((a, b), pixels)| json!({"from":a,"to":b,"pixels":pixels}))
            .collect();
        json!({
            "pixels": t.pixels, "color_changed": t.color, "depth_changed":t.depth,
            "ownership_changed": t.ownership,
            "bbox": t.bounds.map(|[l,t,r,b]| [l,t,r-l+1,b-t+1]),
            "transitions": changes
        })
    };
    let (inside, outside) = (report(1), report(0));
    let warnings = unseen([("before".to_owned(), before), ("after".to_owned(), &after)]);
    let after = crate::Frame {
        render: after,
        tree,
        sources,
        overrides: frame.overrides.clone(),
        pose: frame.pose.clone(),
        channels: frame.channels.clone(),
    };
    Ok((after, json!({"inside":inside,"outside":outside,"warnings":warnings})))
}
