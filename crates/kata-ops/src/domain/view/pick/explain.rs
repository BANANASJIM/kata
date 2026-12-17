//! Aggregate exact ID coverage. Trace the posed triangles only when requested.
use kata_model::{OpSpec, Ty};
use kata_view::Crossing;
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use super::super::address::Address;
use super::{Area, Element, Frame, Index, MASK, RECT, RENDER, source::Inspector};
use crate::spec::{op, param};
use crate::{Error, input};

pub const EXPLAIN: OpSpec = op(
    "explain",
    "Resolve pixels to editable steps. hits follows explicit pixels as {visible, behind}. groups ranks visible \
     (path, regions) by unique pixels, with faces for sculpt and a central sample. occluded ranks elements behind \
     them with blocked_by counts (each element once per ray). Coverage uses the union of points and area, full window \
     if omitted. ID measures geometry. Hidden intersections ignore alpha, shading, outlines and hidden parts. \
     Samples include posed point, bind anchor, UV, material, recipe ops, handles, nearby landmarks and local deform \
     responses before constraints. All samples include the polygon index and the same stable face_id and point_ids as pick. \
     Subdivision adds level and cage {polygon, face_id, controls: [vertex, point_id, weight]}. parameters lists local \
     recipe probes for ring fractions, loft poles and head dimensions. pointer addresses step params. d_bind_m is the \
     fixed-anchor XYZ change per unit by replay difference. safe_range bounds tested endpoints with stable IDs, \
     oriented cage triangles, no orphans and satisfied stored constraints. Null if neither endpoint passes. \
     Intermediate values, collisions and external fit are unchecked. Use preview to measure a real edit",
    &[
        RENDER,
        param("pixels", "[x,y] samples, ordered, top left of the returned image")
            .of(Ty::List(&Ty::Tuple(&[Ty::Int, Ty::Int])))
            .unit("px")
            .optional(),
        param(
            "sample",
            "A sample from compare worst.fit or worst.reference, pick or address. Use separately from pixels, rect and mask. \
             Returns sample even if occluded, after checking face_id and point_ids. Steps name revise targets.",
        )
        .of(Ty::Object("SurfaceAddress"))
        .keyword()
        .optional(),
        RECT,
        MASK,
        param(
            "behind",
            "maximum geometric crossings behind the drawn surface per selected pixel. 0 reads ID only",
        )
        .of(Ty::Int)
        .unit("crossings")
        .keyword()
        .or("3"),
        param(
            "delta",
            "optional [dx,dy] right/down. Propose sculpt keyword arguments at the sample depth using inverse blended \
             skinning, and the generator's own edit while only hand edits follow it. Such an edit comes with a \
             response that measures bind motion after replaying local edits. Approximate for flexible surfaces and morphs. Point sculpt moves one \
             triangle and can spike. Group sculpt moves all selected faces. Use selection={} to move a whole part",
        )
        .of(Ty::Tuple(&[Ty::Float, Ty::Float]))
        .keyword()
        .optional()
        .unit("px"),
    ],
    &[],
)
.returns(Ty::Object("SurfaceExplanation"))
.errors(&["invalid_input", "bundled_data"])
.examples(&["q = kata.explain(image, [(x, y)], behind=4, delta=(0, -6))\n\
     hit = q['hits'][0]['visible']\n\
     args = hit['sculpt'] | {'selection': {}}  # whole part, including both sides of paired layers\n\
     edit = kata.sculpt(character, name='lift', **args)\n\
     after, changes = kata.preview(image, edit)"]);

pub struct Query<'a> {
    pub sample: Option<Address>,
    pub pixels: &'a [[u32; 2]],
    pub area: Area<'a>,
    pub behind: usize,
    pub delta: Option<[f32; 2]>,
}

#[derive(Default)]
struct Group<'a> {
    count: usize,
    faces: BTreeSet<u32>,
    blockers: BTreeMap<Element<'a>, usize>,
    nearest: Option<(u64, [u32; 2], Option<Crossing>)>,
}

impl Group<'_> {
    fn add(&mut self, pixel: [u32; 2], distance: u64, face: u32, crossing: Option<Crossing>) {
        self.count += 1;
        self.faces.insert(face);
        if self.nearest.is_none_or(|(d, ..)| distance < d) {
            self.nearest = Some((distance, pixel, crossing));
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn ranked(groups: BTreeMap<Element, Group>, inspector: &mut Inspector, total: usize) -> Vec<Value> {
    let mut rows: Vec<_> = groups.into_iter().collect();
    rows.sort_by_key(|(_, g)| Reverse(g.count));
    rows.into_iter()
        .map(|(element, group)| {
            let (_, pixel, hit) = group.nearest.expect("nonempty group");
            let mut blockers: Vec<_> = group.blockers.into_iter().collect();
            blockers.sort_by_key(|row| Reverse(row.1));
            let blocked_by: Vec<_> = blockers
                .into_iter()
                .map(|(by, n)| json!({"path":by.path, "regions":by.regions, "pixels":n}))
                .collect();
            let sample = inspector.sample(pixel, hit);
            let mut row = json!({
                "path":element.path, "regions":element.regions, "pixels":group.count,
                "fraction":group.count as f64 / total as f64, "faces":group.faces,
                "blocked_by":blocked_by
            });
            if let Some(mut edit) = sample.get("sculpt").cloned() {
                edit["selection"]["faces"] = json!(group.faces);
                row["sculpt"] = edit;
            }
            if let Some(span) = inspector.control_span(element, &group.faces) {
                row["control_span"] = json!(span);
            }
            row["sample"] = sample;
            row
        })
        .collect()
}

pub fn explain(frame: &Frame, q: &Query) -> Result<Value, Error> {
    if q.delta.is_some_and(|d| !d.into_iter().all(f32::is_finite)) {
        return Err(input("give finite delta [dx, dy] in pixels"));
    }
    if let Some(sample) = &q.sample {
        return address(frame, q, sample);
    }
    let image = &frame.render;
    let selected = q.area.selection(image, q.pixels)?;
    let offsets: Vec<_> = selected
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| v.then_some(i))
        .collect();
    let pixel = |i: usize| image.pixel(i);
    let bounds = offsets
        .iter()
        .map(|&i| pixel(i))
        .fold(([u32::MAX; 2], [0; 2]), |([x, y], [r, b]), [u, v]| {
            ([x.min(u), y.min(v)], [r.max(u), b.max(v)])
        });
    let center = std::array::from_fn::<_, 2, _>(|k| bounds.0[k].midpoint(bounds.1[k]));
    let labels = Index::new(image, &frame.tree);
    let mut visible = BTreeMap::<_, Group>::new();
    let mut hidden = BTreeMap::<_, Group>::new();
    let mut samples: BTreeMap<_, _> = q.pixels.iter().map(|&p| (p, Vec::new())).collect();
    let mut background = 0usize;
    image.behind(&offsets, q.behind, |i, crossings| {
        let Some(top) = labels.visible(image.id[i]) else {
            background += 1;
            return;
        };
        let p = pixel(i);
        let distance = (0..2).map(|k| u64::from(p[k].abs_diff(center[k])).pow(2)).sum();
        visible
            .entry(top)
            .or_default()
            .add(p, distance, image.id[i][1].cast_unsigned(), None);
        if let Some(list) = samples.get_mut(&p) {
            list.extend_from_slice(crossings);
        }
        for (j, hit) in crossings.iter().enumerate() {
            let element = labels.element(hit.part, hit.anchor.face as usize);
            if crossings[..j]
                .iter()
                .any(|h| labels.element(h.part, h.anchor.face as usize) == element)
            {
                continue;
            }
            let group = hidden.entry(element).or_default();
            group.add(p, distance, hit.anchor.face, Some(*hit));
            *group.blockers.entry(top).or_default() += 1;
        }
    });
    let mut inspector = Inspector::new(frame, &labels, q.delta)?;
    let hits: Vec<_> = q
        .pixels
        .iter()
        .map(|&p| {
            let behind: Vec<_> = samples[&p].iter().map(|&h| inspector.sample(p, Some(h))).collect();
            json!({"pixel":p, "visible": inspector.sample(p,None),"behind":behind})
        })
        .collect();
    Ok(
        json!({"pixels":offsets.len(),"background":background,"hits":hits,"camera":image.camera,"pose":frame.pose,
        "groups":ranked(visible,&mut inspector,offsets.len()),"occluded":ranked(hidden,&mut inspector,offsets.len())}),
    )
}

fn address(frame: &Frame, q: &Query, address: &Address) -> Result<Value, Error> {
    if !q.pixels.is_empty() || q.area.rect.is_some() || q.area.mask.is_some() {
        return Err(input("use sample separately from pixels, rect and mask"));
    }
    let image = &frame.render;
    let part = image
        .parts
        .iter()
        .position(|path| *path == address.path)
        .ok_or_else(|| input(format!("{} is absent from this render", address.path)))?;
    let anchor = address.anchor;
    if address
        .level
        .is_some_and(|level| frame.sources.get(&address.path).is_none_or(|s| s.basis.level != level))
        || !image
            .element_ids(part, anchor.face)
            .is_some_and(|(_, face, points)| face == address.face_id && points == address.point_ids)
    {
        return Err(input(
            "stale surface sample: subdivision level or triangle IDs changed, compare again on this topology",
        ));
    }
    address.validate()?;
    let labels = Index::new(image, &frame.tree);
    let mut inspector = Inspector::new(frame, &labels, q.delta)?;
    let xyz = image.anchor_point(part, anchor);
    let [x, y, depth] = image.project(&[xyz])[0];
    let mut hit = inspector.describe(part, anchor, xyz, depth);
    hit["projected_px"] = json!([x, y]);
    Ok(json!({"sample":hit,"camera":image.camera,"pose":frame.pose}))
}
