//! Lock review uses the renderer's visible face IDs, including through a crop.
use std::collections::BTreeMap;

use glam::{Mat2, Vec2, Vec3};
use kata_model::{Attribute, JSON_TY, Mesh, OpSpec, PartTree, Ty};
use kata_view::{Canvas, Render, Tile};
use serde_json::{Value, json};

use crate::core::view::{cameras, named, points};
use crate::review::{BACKEND, Bundle, REFERENCE, REVIEW, Request, SIZE, VIEWS, sized, unseen};
use crate::spec::{CHARACTER, PATH, RECIPE, op, param};
use crate::{Error, Subject, View, bundled, input, part, render};

pub const SPEC: OpSpec = op(
    "hair_review",
    "Compare hair through matched cameras. One column per view, optional reference row first. \
     [yaw, pitch] frames the named part, as the default views do. Returns PNG and visible pixels by lock ID and requested feature.",
    &[
        CHARACTER,
        PATH,
        REFERENCE.optional(),
        param(
            "mode",
            "color uses the recipe, clay drops paint, ids colors visible regions and labels \
              those that fit, flow draws root-to-tip UV strokes in cyan and highlight axes in gold. \
              Give a camera from frame for detail.",
        )
        .of(Ty::Choice(&["color", "clay", "ids", "flow"]))
        .or("'color'")
        .keyword(),
        VIEWS,
        RECIPE,
        SIZE,
        BACKEND,
        param(
            "features",
            "Optional groups of part or region patterns to count, e.g. {'eyes':['eye.*.iris']}. \
             With a reference, overlap[feature][lock] counts pixels showing the feature in the reference \
             and that lock in the current view. Only positive overlaps are listed.",
        )
        .of(Ty::Map(&Ty::List(&Ty::Str)))
        .keyword()
        .optional(),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Bytes, JSON_TY]))
.errors(&[
    "invalid_input",
    "unknown_name",
    "unknown_part",
    "bundled_data",
    "render",
])
.examples(&["png, report = kata.hair_review(hair, 'hair.bob', mode='ids', views=[[0, 0]])"]);

// Stable swatches even if a lock is hidden or a new one sorts before it.
fn swatch(name: &str) -> [u8; 3] {
    let hash = name
        .bytes()
        .fold(0_u32, |h, b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193));
    let [r, g, b, _] = hash.wrapping_mul(0x9e37_79b9).to_le_bytes();
    [r, g, b].map(|v| 64 + (v >> 1) + (v >> 2))
}

fn identify(
    render: &Render,
    mesh: &Mesh,
    index: i32,
    mode: &str,
    masks: &BTreeMap<&str, Vec<bool>>,
    entry: &mut Value,
) -> Tile {
    let mut pixels = BTreeMap::new();
    let mut faces = vec![None; mesh.indices.len()];
    for (name, region) in &mesh.regions {
        pixels.insert(name, Vec::new());
        for &face in region.iter() {
            faces[face as usize] = Some(name);
        }
    }
    for (i, &[p, face]) in render.id.iter().enumerate() {
        if p == index
            && let Some(name) = faces[face.cast_unsigned() as usize]
        {
            pixels.get_mut(name).expect("region").push(i);
        }
    }
    let mut color = render.color.clone();
    let counts: BTreeMap<_, _> = pixels.iter().map(|(&name, hits)| (name, hits.len())).collect();
    entry["locks"] = json!(counts);
    for (feature, mask) in masks {
        let overlap: BTreeMap<_, _> = pixels
            .iter()
            .filter_map(|(name, hits)| {
                let count = hits.iter().filter(|&&i| mask[i]).count();
                (count > 0).then_some((name, count))
            })
            .collect();
        entry["overlap"][*feature] = json!(overlap);
    }
    if mode == "flow" {
        for (rgba, &[part, _]) in color.iter_mut().zip(&render.id) {
            if part == index {
                *rgba = [rgba[0] / 5, rgba[1] / 4, rgba[2] / 3, 255];
            }
        }
    }
    if mode == "ids" {
        let width = render.size[0] as usize;
        let mut overlay = render.options.highlight.legend.clone();
        overlay.scale = 1;
        for (&name, hits) in &pixels {
            let [r, g, b] = swatch(name);
            for &i in hits {
                color[i] = [r, g, b, 255];
            }
        }
        let mut taken = vec![false; color.len()];
        for (name, hits) in pixels {
            if hits.is_empty() {
                continue;
            }
            let label = Canvas::legend(&[(name.clone(), swatch(name))], &overlay);
            let [w, h] = label.size;
            if hits.len() < w * h {
                continue;
            }
            let at = hits[hits.len() / 2];
            let x = (at % width).saturating_sub(w / 2);
            let y = (at / width).saturating_sub(h / 2);
            if x + w > width || y + h > render.size[1] as usize {
                continue;
            }
            let rows = (y..y + h).map(|j| j * width + x..j * width + x + w);
            if rows.clone().any(|range| taken[range].contains(&true)) {
                continue;
            }
            for range in rows {
                taken[range].fill(true);
            }
            label.blit_into(&mut color, render.size, [x, y]);
        }
    }
    Tile::new(render.size, &color)
}

// Map both directions through the visible triangle, so a rotated head, a
// mirrored chart and a tilted highlight can be inspected independently.
fn strokes(tile: &mut Tile, render: &Render, mesh: &Mesh, positions: &[[f32; 3]], index: i32) -> Result<(), Error> {
    let missing = || input("flow preview needs UVs and _HAIR_FLOW, use hair_layout or hair_cards");
    let uv = mesh.uvs.as_ref().ok_or_else(missing)?;
    let flow = mesh
        .attributes
        .get(kata_model::HAIR_FLOW)
        .filter(|a| a.width == 2)
        .and_then(Attribute::as_floats)
        .ok_or_else(missing)?;
    let highlight = mesh
        .attributes
        .get(kata_model::HAIR_HIGHLIGHT)
        .filter(|a| a.width == 3)
        .and_then(Attribute::as_floats);
    let projected = render.project(positions);
    let [width, height] = render.size;
    let step = render.options.highlight.legend.height();
    for y in (step / 2..height as usize).step_by(step) {
        for x in (step / 2..width as usize).step_by(step) {
            let [part, face] = render.id[y * width as usize + x];
            if part != index {
                continue;
            }
            let tri = mesh.indices[face.cast_unsigned() as usize].map(|i| i as usize);
            let [first, second, third] = tri.map(|i| Vec3::from(projected[i]).truncate());
            let screen = Mat2::from_cols(second - first, third - first);
            #[allow(clippy::cast_precision_loss)]
            let at = Vec2::new(x as f32, y as f32);
            let mut draw = |v: Vec2, arrow: bool| {
                if let Some(dir) = (screen * v).try_normalize() {
                    if arrow {
                        let tip = at + dir * 8.;
                        let wing = |side: f32| tip - dir * 3. + dir.perp() * side;
                        let line = [at, tip, wing(2.), tip, wing(-2.)];
                        tile.lines
                            .push((line.map(|p| p.to_array()).to_vec(), [37, 232, 244, 255]));
                    } else {
                        tile.lines
                            .push((vec![at.to_array(), (at + dir * 6.).to_array()], [255, 191, 39, 255]));
                    }
                }
            };
            let [origin, right, down] = tri.map(|i| Vec2::from(uv[i]));
            let chart = Mat2::from_cols(right - origin, down - origin);
            let tangent: Vec2 = tri.iter().map(|&i| Vec2::from_slice(&flow[2 * i..])).sum();
            if chart.determinant() != 0. {
                draw(chart.inverse() * tangent, true);
            }
            if let Some(axis) = highlight {
                let vector: Vec3 = tri.iter().map(|&i| Vec3::from_slice(&axis[3 * i..])).sum();
                let [p, q, r] = tri.map(|i| Vec3::from(mesh.positions[i]));
                let normal = (q - p).cross(r - p);
                draw(
                    Vec2::new(vector.cross(r - p).dot(normal), (q - p).cross(vector).dot(normal)),
                    false,
                );
            }
        }
    }
    Ok(())
}

pub fn review(tree: &PartTree, path: &str, mode: &str, request: &Request) -> Result<(Vec<u8>, Value), Error> {
    let bundle: Bundle = bundled("bundled review", REVIEW)?;
    let options = sized(request.size, bundle.size, request.backend);
    let mesh = part(tree, path)?;
    let mut before = Vec::new();
    let mut after = Vec::new();
    let mut views = Vec::new();
    let posed = (mode == "flow").then(|| crate::evaluate(tree)).transpose()?;
    let features = |render: &Render| {
        request
            .features
            .into_iter()
            .flatten()
            .map(|(name, group)| {
                let count = kata_view::mask(render, group).into_iter().filter(|&hit| hit).count();
                (name, count)
            })
            .collect::<BTreeMap<_, _>>()
    };
    if !matches!(mode, "color" | "clay" | "ids" | "flow") {
        return Err(input("use color, clay, ids or flow"));
    }
    let mut recipe = request.recipe.clone();
    if mode != "color" {
        recipe.shading = Some(bundle.shading.clone());
    }
    let mut warnings = Vec::new();
    let bundled: Vec<View> = bundle.views.iter().copied().map(View::side).collect();
    // The reference can be a bare head without the edited part or a rig.
    let subject = || {
        let positions = kata_kernel::evaluate(tree)?;
        Subject::part(&named(tree, &positions, path)?, points(&positions, |_| true))
    };
    let size = request.size.unwrap_or(bundle.size);
    for camera in cameras(request.views.unwrap_or(&bundled), subject, size)? {
        let render = render(tree, &camera.into(), recipe.clone(), &options, None)?;
        let view = views.len();
        warnings.extend(unseen([(format!("view {view}, character"), &render)]));
        let mut entry = json!({"camera":render.camera, "features":features(&render)});
        let mut masks = BTreeMap::new();
        if let Some(reference) = request.reference {
            let target = crate::render(reference, &render.camera.into(), recipe.clone(), &options, None)?;
            warnings.extend(unseen([(format!("view {view}, reference"), &target)]));
            before.push(Tile::new(target.size, &target.color));
            let mut counts = BTreeMap::new();
            for (name, group) in request.features.into_iter().flatten() {
                let mask = kata_view::mask(&target, group);
                counts.insert(name, mask.iter().filter(|&&hit| hit).count());
                masks.insert(name.as_str(), mask);
            }
            entry["reference"] = json!(counts);
        }
        if let Some(i) = render.parts.iter().position(|p| p.as_str() == path) {
            let index = i32::try_from(i).map_err(input)?;
            let mut tile = identify(&render, mesh, index, mode, &masks, &mut entry);
            if let Some(all) = &posed {
                strokes(&mut tile, &render, mesh, &all[&render.parts[i]], index)?;
            }
            after.push(tile);
        } else {
            after.push(Tile::new(render.size, &render.color));
        }
        views.push(entry);
    }
    if views.is_empty() {
        return Err(input("give at least one hair review view"));
    }
    before.extend(after);
    let mut data = json!({"views":views, "warnings":warnings});
    if mode == "ids" {
        let colors: BTreeMap<_, _> = mesh.regions.keys().map(|name| (name, swatch(name))).collect();
        data["colors"] = json!(colors);
    }
    Ok((kata_view::sheet(&before, views.len(), 0)?, data))
}
