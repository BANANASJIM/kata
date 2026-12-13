mod explain;
mod preview;
mod source;

pub use explain::{EXPLAIN, Query, explain};
pub use preview::{PREVIEW, preview};

use std::collections::{BTreeMap, BTreeSet};

use kata_model::{Mesh, OpSpec, Param, PartTree, SemanticPath, Ty};
use kata_view::Render;
use serde::Serialize;
use serde_json::{Value, json};

use crate::spec::{op, param};
use crate::{Error, Frame, input};

pub const PICK: OpSpec = op(
    "pick",
    "Read the visible surface of an existing render. hits follows pixels in order, each null on background or \
     {path, anchor: {face, barycentric}, face_id, point_ids, point, normal}. face_id is the stable ID of the polygon \
     holding the anchor's triangle and point_ids those of its three corners' points. Point (m) and normal are in the \
     rendered pose. Use anchor on the rest mesh. faces maps each part to the sorted visible triangles under the pixels and rectangle together. \
     Window coordinates start at the top left of the returned image, including after crop. See explain for sources and occlusion",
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

const RENDER: Param = param("render", "a render, including color-only or cropped renders").of(Ty::Value("Render"));
const RECT: Param = param(
    "rect",
    "[x,y,width,height] in returned image coordinates, top left origin",
)
.of(Ty::Tuple(&[Ty::Int, Ty::Int, Ty::Int, Ty::Int]))
.unit("px")
.keyword()
.optional();
const MASK: Param = param(
    "mask",
    "window-sized [height,width] array. Nonzero pixels inside rect, or the full mask without rect",
)
.of(Ty::Array("bool", &["H", "W"]))
.unit("boolean")
.keyword()
.optional();

#[derive(Default, Clone, Copy)]
pub struct Area<'a> {
    pub rect: Option<[u32; 4]>,
    pub mask: Option<&'a [bool]>,
}

impl Area<'_> {
    fn selection(self, render: &Render, pixels: &[[u32; 2]]) -> Result<Vec<bool>, Error> {
        let [width, height] = render.size;
        let [x, y, w, h] = self.rect.unwrap_or([0, 0, width, height]);
        if w == 0 || h == 0 || w > width || h > height || x > width - w || y > height - h {
            return Err(input(format!(
                "give a nonempty rect inside the {width} x {height} window"
            )));
        }
        if self.mask.is_some_and(|mask| mask.len() != render.id.len()) {
            return Err(input(format!("give mask shape [{height},{width}]")));
        }
        let mut selected = vec![false; render.id.len()];
        if self.rect.is_some() || self.mask.is_some() || pixels.is_empty() {
            for row in y..y + h {
                let first = row as usize * width as usize + x as usize;
                let range = first..first + w as usize;
                if let Some(mask) = self.mask {
                    selected[range.clone()].copy_from_slice(&mask[range]);
                } else {
                    selected[range].fill(true);
                }
            }
        }
        for &[x, y] in pixels {
            if x >= width || y >= height {
                return Err(input(format!("pixel [{x}, {y}] outside {width} x {height} window")));
            }
            selected[y as usize * width as usize + x as usize] = true;
        }
        Ok(selected)
    }
}

/// Numeric part and face IDs are local to a render. Use names for all comparisons.
/// Preserve overlapping regions as a set so counts always sum to the window area.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
struct Element<'a> {
    path: &'a SemanticPath,
    regions: &'a [&'a str],
}

struct Index<'a> {
    parts: &'a [SemanticPath],
    regions: Vec<Vec<Vec<&'a str>>>,
}

impl<'a> Index<'a> {
    fn new(render: &'a Render, tree: &'a PartTree) -> Self {
        let regions = render
            .parts
            .iter()
            .map(|path| {
                let mesh = &tree.parts[path];
                let mut names = vec![Vec::new(); mesh.indices.len()];
                for (name, faces) in &mesh.regions {
                    for &face in faces.iter() {
                        let slot = &mut names[face as usize];
                        if slot.last() != Some(&name.as_str()) {
                            slot.push(name.as_str());
                        }
                    }
                }
                name_shell_faces(mesh, &mut names);
                names
            })
            .collect();
        Self {
            parts: &render.parts,
            regions,
        }
    }

    fn element(&self, part: usize, face: usize) -> Element<'_> {
        Element {
            path: &self.parts[part],
            regions: &self.regions[part][face],
        }
    }

    fn visible(&self, [part, face]: [i32; 2]) -> Option<Element<'_>> {
        Some(self.element(usize::try_from(part).ok()?, usize::try_from(face).ok()?))
    }
}

// The lining keeps a second copy of every chart vertex, the rim joins the two copies.
// Label those faces with their exterior panel as well as the generated region. Sewn UV
// islands have distinct vertex indices even when their positions coincide.
fn name_shell_faces<'a>(mesh: &'a Mesh, names: &mut [Vec<&'a str>]) {
    let (Some(lining), Some(rim)) = (mesh.regions.get("lining"), mesh.regions.get("rim")) else {
        return;
    };
    let mut source = mesh.source.as_ref().map(|s| (s.op.as_str(), &s.params));
    while let Some((op, params)) = source {
        if matches!(op, "surface_panels" | "garment_drape")
            && params["pattern"]["thickness"].as_f64().is_some_and(|d| d > 0.)
        {
            let stride = mesh.positions.len() / 2;
            if stride == 0 {
                return;
            }
            let mut panel = vec![None; stride];
            for (id, faces) in &mesh.regions {
                if params["pattern"]["panels"].get(id).is_none() {
                    continue;
                }
                for &f in faces.iter() {
                    for v in mesh.indices[f as usize] {
                        if let Some(owner) = panel.get_mut(v as usize) {
                            *owner = Some(id.as_str());
                        }
                    }
                }
            }
            for &f in lining.iter().chain(rim.iter()) {
                let i = f as usize;
                if let Some(id) = panel[mesh.indices[i][0] as usize % stride] {
                    names[i].insert(0, id);
                }
            }
            return;
        }
        let on = &params["on"];
        source = on["op"].as_str().map(|op| (op, &on["params"]));
    }
}
