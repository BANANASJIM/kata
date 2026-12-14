//! Exposure review: what an outside viewer sees that should be covered, from a ring of views.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
use std::collections::BTreeMap;

use glam::Vec3;
use kata_model::{JSON_TY, OpSpec, PartTree, SemanticPath, Ty};
use kata_view::{Lens, Render, Tile};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::review::{BACKEND, SIZE, VIEWS};
use crate::spec::{CHARACTER, op, param};
use crate::{Error, Overrides, Pose, bundled, input, recipe_arg, render_recipe};

pub const EXPOSURE: &str = include_str!("../../../../../assets/exposure.json");

const MM: f32 = 1000.0;
const DIRECTIONS: [[i32; 2]; 8] = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];

pub const SPEC: OpSpec = op(
    "review_exposure",
    "What an outside viewer sees that should be covered, from a ring of views (front, three-quarter, side, \
     three-quarter back, back by default). Each rule names the parts that should be hidden (covered), optionally \
     the parts that cover them, and counts their visible pixels, optionally only where they are enclosed by the \
     cover (a gap, not an opening) or show a back face (the inside of an open garment). Also flags mixed-ID \
     speckle along part boundaries where two surfaces are nearly coplanar, the look of z-fighting. Returns an \
     overlay sheet and, per view and rule, areas by part, the worst clusters (world point, part, face) and the \
     faces to go back to. Measured on the geometry pass, never the shading; it reports and never blocks",
    &[
        CHARACTER,
        VIEWS,
        SIZE,
        BACKEND,
        param(
            "rules",
            "{rule: {covered: [part or region patterns], cover: [patterns], enclosed: {reach, directions, behind_mm}, \
             back_faces, color}}; patterns with * as in render's hide. cover limits the count to covered pixels \
             inside it, enclosed to pixels with cover within reach (fraction of the view) in at least that many \
             of 8 directions and not farther behind than behind_mm, back_faces to pixels showing the back of a face. None is the bundled rules: skin \
             under garments, scalp under hair, the inside of garments. Inline JSON in the CLI",
        )
        .of(Ty::Map(&Ty::Object("ExposureRule")))
        .keyword()
        .optional(),
        param(
            "poses",
            "poses to repeat every view in, as pose; None is the rest pose. Inline JSON in the CLI",
        )
        .of(Ty::List(&Ty::Object("Pose")))
        .keyword()
        .optional(),
        param("hide", "part path patterns to leave out, as render's hide, e.g. a tail that blocks the back")
            .of(Ty::List(&Ty::Str))
            .keyword()
            .optional(),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Bytes, JSON_TY]))
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"])
.examples(&["png, report = kata.review_exposure(dressed, views=['back', 'yaw_p135'])"]);

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Enclosed {
    pub reach: f32,
    pub directions: usize,
    /// How far behind the covered pixel cover may lie and still count; what lies farther is a surface seen past it.
    pub behind_mm: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub covered: Vec<String>,
    #[serde(default)]
    pub cover: Vec<String>,
    #[serde(default)]
    pub enclosed: Option<Enclosed>,
    #[serde(default)]
    pub back_faces: bool,
    #[serde(default = "red")]
    pub color: [u8; 3],
}

const fn red() -> [u8; 3] {
    [255, 40, 40]
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Speckle {
    tolerance_mm: f32,
    neighbors: usize,
    color: [u8; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    size: [u32; 2],
    shading: String,
    views: Vec<String>,
    dim: f32,
    expand: usize,
    worst: usize,
    faces: usize,
    facing_min: f32,
    speckle: Speckle,
    rules: BTreeMap<String, Rule>,
}

#[derive(Default)]
pub struct Request<'a> {
    pub views: Option<&'a [Value]>,
    pub size: Option<[u32; 2]>,
    pub backend: Option<kata_view::Backend>,
    pub rules: Option<&'a BTreeMap<String, Rule>>,
    pub poses: Option<&'a [Pose]>,
    pub hide: Option<&'a [String]>,
}

/// Per rule, the (part, face) pairs seen, with their pixels and area over all views.
type Seen<'a> = BTreeMap<&'a str, BTreeMap<(String, i32), (usize, f32)>>;

#[derive(Serialize)]
struct Cluster {
    pixels: usize,
    area_mm2: f32,
    bbox: [u32; 4],
    part: String,
    face: i32,
    point: [f32; 3],
    parts: BTreeMap<String, usize>,
}

#[derive(Serialize)]
struct Found {
    pixels: usize,
    area_mm2: f32,
    parts: BTreeMap<String, f32>,
    worst: Vec<Cluster>,
}

struct Shot<'a> {
    render: &'a Render,
    width: usize,
    area: Vec<f32>,
}

impl<'a> Shot<'a> {
    fn new(render: &'a Render) -> Self {
        let area = render
            .depth
            .iter()
            .map(|&depth| (render.camera.pixel(depth) * MM).powi(2))
            .collect();
        Self {
            render,
            width: render.size[0] as usize,
            area,
        }
    }

    fn part(&self, pixel: usize) -> Option<usize> {
        usize::try_from(self.render.id[pixel][0]).ok()
    }

    fn centre(&self, pixel: usize) -> [f32; 2] {
        [(pixel % self.width) as f32 + 0.5, (pixel / self.width) as f32 + 0.5]
    }

    fn point(&self, pixel: usize) -> [f32; 3] {
        self.render
            .camera
            .unproject(self.centre(pixel), self.render.depth[pixel])
    }

    /// Connected groups of marked pixels, largest first.
    fn groups(&self, marked: &[bool]) -> Vec<Vec<usize>> {
        let (width, height) = (self.width, marked.len() / self.width);
        let mut seen = vec![false; marked.len()];
        let mut groups = Vec::new();
        for start in (0..marked.len()).filter(|&pixel| marked[pixel]) {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            let (mut stack, mut group) = (vec![start], Vec::new());
            while let Some(at) = stack.pop() {
                group.push(at);
                let (x, y) = (at % width, at / width);
                let around = [
                    (x > 0).then(|| at - 1),
                    (x + 1 < width).then(|| at + 1),
                    (y > 0).then(|| at - width),
                    (y + 1 < height).then(|| at + width),
                ];
                for next in around.into_iter().flatten() {
                    if marked[next] && !seen[next] {
                        seen[next] = true;
                        stack.push(next);
                    }
                }
            }
            groups.push(group);
        }
        groups.sort_by_key(|group| std::cmp::Reverse(group.len()));
        groups
    }

    fn cluster(&self, group: &[usize]) -> Cluster {
        let mut centre = [0.0_f32; 2];
        let (mut low, mut high) = ([u32::MAX; 2], [0_u32; 2]);
        let mut parts = BTreeMap::new();
        for &pixel in group {
            let at = [(pixel % self.width) as u32, (pixel / self.width) as u32];
            for axis in 0..2 {
                centre[axis] += at[axis] as f32 / group.len() as f32;
                low[axis] = low[axis].min(at[axis]);
                high[axis] = high[axis].max(at[axis]);
            }
            if let Some(part) = self.part(pixel) {
                *parts.entry(self.render.parts[part].to_string()).or_insert(0) += 1;
            }
        }
        let nearest = group
            .iter()
            .copied()
            .min_by(|&a, &b| {
                let miss = |p: usize| (self.centre(p)[0] - centre[0] - 0.5).hypot(self.centre(p)[1] - centre[1] - 0.5);
                miss(a).total_cmp(&miss(b))
            })
            .expect("a group has pixels");
        let [part, face] = self.render.id[nearest];
        Cluster {
            pixels: group.len(),
            area_mm2: group.iter().map(|&pixel| self.area[pixel]).sum(),
            bbox: [low[0], low[1], high[0], high[1]],
            part: self.render.parts[part as usize].to_string(),
            face,
            point: self.point(nearest),
            parts,
        }
    }

    fn found(&self, marked: &[bool], worst: usize) -> Found {
        let mut parts = BTreeMap::new();
        let (mut pixels, mut area_mm2) = (0, 0.0);
        for pixel in (0..marked.len()).filter(|&pixel| marked[pixel]) {
            pixels += 1;
            area_mm2 += self.area[pixel];
            if let Some(part) = self.part(pixel) {
                *parts.entry(self.render.parts[part].to_string()).or_insert(0.0) += self.area[pixel];
            }
        }
        Found {
            pixels,
            area_mm2,
            parts,
            worst: self
                .groups(marked)
                .iter()
                .take(worst)
                .map(|group| self.cluster(group))
                .collect(),
        }
    }

    /// Whether the visible surface faces away from the viewer there.
    fn backs(
        &self,
        tree: &PartTree,
        posed: &BTreeMap<SemanticPath, kata_model::Column<[f32; 3]>>,
        min: f32,
    ) -> Vec<bool> {
        let camera = &self.render.camera;
        (0..self.render.id.len())
            .map(|pixel| {
                let [part, face] = self.render.id[pixel];
                let Ok(part) = usize::try_from(part) else {
                    return false;
                };
                let path = &self.render.parts[part];
                let (Some(mesh), Some(points)) = (tree.parts.get(path), posed.get(path)) else {
                    return false;
                };
                let [a, b, c] = mesh.indices[face.cast_unsigned() as usize].map(|i| Vec3::from(points[i as usize]));
                let normal = (b - a).cross(c - a).normalize_or_zero();
                let ray = match camera.lens {
                    Lens::Orthographic { .. } => Vec3::from(camera.forward),
                    Lens::Perspective { .. } => {
                        (Vec3::from(self.point(pixel)) - Vec3::from(camera.eye)).normalize_or_zero()
                    }
                };
                normal.dot(ray) > min
            })
            .collect()
    }

    /// Pixels with `cover` in at least `directions` of eight directions within `reach` of the view.
    fn enclosed(&self, pixel: usize, cover: &[bool], enclosed: Enclosed) -> bool {
        let height = cover.len() / self.width;
        let steps = (enclosed.reach * self.width.min(height) as f32).ceil() as i32;
        let (x, y) = ((pixel % self.width) as i32, (pixel / self.width) as i32);
        let hits = DIRECTIONS
            .iter()
            .filter(|[dx, dy]| {
                (1..=steps)
                    .map(|step| (x + dx * step, y + dy * step))
                    .take_while(|&(x, y)| (0..self.width as i32).contains(&x) && (0..height as i32).contains(&y))
                    .map(|(x, y)| y as usize * self.width + x as usize)
                    .take_while(|&at| self.part(at).is_some())
                    .any(|at| {
                        cover[at] && (self.render.depth[at] - self.render.depth[pixel]) * MM <= enclosed.behind_mm
                    })
            })
            .count();
        hits >= enclosed.directions
    }

    fn exposed(&self, rule: &Rule, backs: &[bool]) -> Vec<bool> {
        let covered = kata_view::mask(self.render, &rule.covered);
        let cover = (!rule.cover.is_empty()).then(|| kata_view::mask(self.render, &rule.cover));
        (0..covered.len())
            .map(|pixel| {
                covered[pixel]
                    && (!rule.back_faces || backs[pixel])
                    && match (&cover, rule.enclosed) {
                        (Some(cover), Some(enclosed)) => self.enclosed(pixel, cover, enclosed),
                        _ => true,
                    }
            })
            .collect()
    }

    /// Pixels whose direct neighbours show another part at nearly the same depth, on both sides or on most sides.
    fn speckle(&self, speckle: &Speckle) -> (Vec<bool>, BTreeMap<String, usize>) {
        let (width, height) = (self.width, self.render.id.len() / self.width);
        let mut marked = vec![false; self.render.id.len()];
        let mut pairs = BTreeMap::new();
        for pixel in 0..marked.len() {
            let Some(part) = self.part(pixel) else { continue };
            let (x, y) = (pixel % width, pixel / width);
            let other = |dx: i32, dy: i32| {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if !(0..width as i32).contains(&nx) || !(0..height as i32).contains(&ny) {
                    return None;
                }
                let at = ny as usize * width + nx as usize;
                let near = (self.render.depth[at] - self.render.depth[pixel]).abs() * MM < speckle.tolerance_mm;
                self.part(at).filter(|&neighbour| neighbour != part && near)
            };
            let sides = [other(1, 0), other(-1, 0), other(0, 1), other(0, -1)];
            let count = sides.iter().flatten().count();
            let thin = (sides[0].is_some() && sides[1].is_some()) || (sides[2].is_some() && sides[3].is_some());
            if thin || count >= speckle.neighbors {
                marked[pixel] = true;
                let neighbour = sides
                    .iter()
                    .flatten()
                    .next()
                    .copied()
                    .expect("a marked pixel has a neighbour");
                let (a, b) = (&self.render.parts[part], &self.render.parts[neighbour]);
                let pair = if a <= b {
                    format!("{a} / {b}")
                } else {
                    format!("{b} / {a}")
                };
                *pairs.entry(pair).or_insert(0) += 1;
            }
        }
        (marked, pairs)
    }
}

fn paint(shot: &Shot, bundle: &Bundle, marks: &[(&[bool], [u8; 3])]) -> Tile {
    let render = shot.render;
    let mut color: Vec<[u8; 4]> = render
        .color
        .iter()
        .zip(&render.id)
        .map(|(rgba, id)| {
            let keep = if id[0] < 0 { 0.25 } else { bundle.dim };
            [0, 1, 2].map(|c| f32::from(rgba[c]).mul_add(keep, 255.0 * (1.0 - keep) * 0.35) as u8)
        })
        .map(|[r, g, b]| [r, g, b, 255])
        .collect();
    let (width, height) = (shot.width, color.len() / shot.width);
    for &(marked, rgb) in marks {
        for pixel in (0..marked.len()).filter(|&pixel| marked[pixel]) {
            let (x, y) = ((pixel % width) as i32, (pixel / width) as i32);
            let reach = bundle.expand as i32;
            for (nx, ny) in (-reach..=reach).flat_map(|dy| (-reach..=reach).map(move |dx| (x + dx, y + dy))) {
                if (0..width as i32).contains(&nx) && (0..height as i32).contains(&ny) {
                    color[ny as usize * width + nx as usize] = [rgb[0], rgb[1], rgb[2], 255];
                }
            }
        }
    }
    Tile::new(render.size, &color)
}

pub fn review(tree: &PartTree, request: &Request) -> Result<(Vec<u8>, Value), Error> {
    let bundle: Bundle = bundled("bundled exposure", EXPOSURE)?;
    let rules = request.rules.unwrap_or(&bundle.rules);
    if rules.is_empty() {
        return Err(input("give at least one exposure rule"));
    }
    let values: Vec<Value> = request.views.map_or_else(
        || bundle.views.iter().map(|name| json!(name)).collect(),
        <[Value]>::to_vec,
    );
    let overrides = Overrides {
        size: Some(request.size.unwrap_or(bundle.size)),
        backend: request.backend,
        ..Overrides::default()
    };
    let rest = [None];
    let poses: Vec<Option<&Pose>> = request
        .poses
        .map_or_else(|| rest.to_vec(), |all| all.iter().map(Some).collect());
    let (mut tiles, mut data) = (Vec::new(), Vec::new());
    let mut summary: Seen = BTreeMap::new();
    for pose in poses {
        let moved = pose.map(|one| crate::pose(tree, one, None)).transpose()?;
        let tree = moved.as_ref().unwrap_or(tree);
        let positions = crate::evaluate(tree);
        for (index, value) in values.iter().enumerate() {
            let mut recipe = recipe_arg(value)?;
            recipe.shading = Some(bundle.shading.clone());
            recipe
                .hide
                .extend(request.hide.iter().flat_map(|hide| hide.iter().cloned()));
            let name = value.as_str().map_or_else(|| format!("view {index}"), str::to_owned);
            let label = pose.map_or_else(|| name.clone(), |pose| format!("{name}@{}", pose.name));
            let render = render_recipe(tree, recipe, &overrides, None)?;
            let shot = Shot::new(&render);
            let backs = shot.backs(tree, &positions, bundle.facing_min);
            let mut found = BTreeMap::new();
            let mut marks = Vec::new();
            for (rule_name, rule) in rules {
                let marked = shot.exposed(rule, &backs);
                let result = shot.found(&marked, bundle.worst);
                for pixel in (0..marked.len()).filter(|&pixel| marked[pixel]) {
                    let [part, face] = render.id[pixel];
                    let key = (render.parts[part as usize].to_string(), face);
                    let entry = summary.entry(rule_name).or_default().entry(key).or_default();
                    entry.0 += 1;
                    entry.1 += shot.area[pixel];
                }
                found.insert(rule_name.clone(), result);
                marks.push((marked, rule.color));
            }
            let (speckled, pairs) = shot.speckle(&bundle.speckle);
            let speckle = shot.found(&speckled, bundle.worst);
            marks.push((speckled, bundle.speckle.color));
            let refs: Vec<_> = marks
                .iter()
                .map(|(marked, color)| (marked.as_slice(), *color))
                .collect();
            tiles.push(paint(&shot, &bundle, &refs));
            data.push(json!({
                "view": label,
                "rules": found,
                "speckle": {"pixels": speckle.pixels, "pairs": pairs, "worst": speckle.worst},
            }));
        }
    }
    let columns = tiles.len().min(4);
    let summary: BTreeMap<_, _> = summary
        .into_iter()
        .map(|(rule, faces)| {
            let mut faces: Vec<_> = faces.into_iter().collect();
            faces.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            let faces: Vec<_> = faces
                .into_iter()
                .take(bundle.faces)
                .map(|((part, face), (pixels, area))| json!({"part": part, "face": face, "pixels": pixels, "area_mm2": area}))
                .collect();
            (rule, faces)
        })
        .collect();
    let colors: BTreeMap<_, _> = rules
        .iter()
        .map(|(name, rule)| (name.as_str(), rule.color))
        .chain([("speckle", bundle.speckle.color)])
        .collect();
    Ok((
        kata_view::sheet(&tiles, columns.max(1), 0)?,
        json!({"views": data, "faces": summary, "colors": colors}),
    ))
}

pub(super) fn run_review_exposure(args: &crate::Args<'_>) -> Result<crate::Out, crate::Error> {
    let views: Option<Vec<Value>> = args.json_opt("views")?;
    let hide: Option<Vec<String>> = args.json_opt("hide")?;
    let rules = args.json_opt("rules")?;
    let poses: Option<Vec<Pose>> = args.json_opt("poses")?;
    let request = Request {
        views: views.as_deref(),
        size: args.json_opt("size")?,
        backend: crate::args::backend(args)?,
        rules: rules.as_ref(),
        poses: poses.as_deref(),
        hide: hide.as_deref(),
    };
    review(args.character("character")?, &request).map(crate::Out::picture)
}
