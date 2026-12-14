use std::collections::{BTreeMap, BTreeSet};

use kata_model::{OpSpec, Ty};
use kata_view::Render;
use serde_json::{Value, json};

use crate::spec::{op, param};
use crate::{Error, input};

pub const PICK: OpSpec = op(
    "pick",
    "Read the visible surface of an existing render. hits follows pixels in order, each null on background or \
     {path, anchor: {face, barycentric}, face_id, point_ids, point, normal}. face_id is the stable ID of the polygon \
     holding the anchor's triangle and point_ids those of its three corners' points. Point (m) and normal are in the \
     rendered pose. Use anchor on the rest mesh. faces maps each part to the sorted visible triangles under the pixels and rectangle together. \
     Window coordinates start at the top left of the returned image, including after crop",
    &[
        param("render", "a render, even if only color was requested").of(Ty::Value("Render")),
        param("pixels", "integer [x, y] samples in window coordinates")
            .of(Ty::List(&Ty::Tuple(&[Ty::Int, Ty::Int])))
            .unit("px")
            .optional(),
        param("rect", "[x, y, width, height] in the window, contributes to faces only")
            .of(Ty::Tuple(&[Ty::Int, Ty::Int, Ty::Int, Ty::Int]))
            .unit("px")
            .keyword()
            .optional(),
    ],
    &[],
)
.returns(Ty::Object("SurfaceSelection"))
.errors(&["invalid_input"])
.examples(&["hit = kata.pick(render, [(x, y)])['hits'][0]"]);

pub fn pick(render: &Render, pixels: &[[u32; 2]], rect: Option<[u32; 4]>) -> Result<Value, Error> {
    let [width, height] = render.size;
    let mut faces = BTreeMap::<_, BTreeSet<_>>::new();
    let mut hits = Vec::with_capacity(pixels.len());
    for &[x, y] in pixels {
        if x >= width || y >= height {
            return Err(input(format!("pixel [{x}, {y}] outside {width} x {height} window")));
        }
        let hit = render.surface_hit([x, y]);
        if let Some(hit) = &hit {
            faces.entry(hit.path).or_default().insert(hit.anchor.face);
        }
        hits.push(hit);
    }
    if let Some([x, y, w, h]) = rect {
        if w == 0 || h == 0 || w > width || h > height || x > width - w || y > height - h {
            return Err(input(format!(
                "give a nonempty rect inside the {width} x {height} window"
            )));
        }
        for row in y..y + h {
            let start = row as usize * width as usize + x as usize;
            for &[part, face] in &render.id[start..start + w as usize] {
                if let (Ok(part), Ok(face)) = (usize::try_from(part), u32::try_from(face)) {
                    faces.entry(&render.parts[part]).or_default().insert(face);
                }
            }
        }
    }
    Ok(json!({"hits":hits, "faces":faces}))
}
