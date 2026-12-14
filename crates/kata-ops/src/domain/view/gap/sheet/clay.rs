//! Clay views of the shells in E under the shared review relief, front and turned.
use image::RgbaImage;
use kata_view::{Backend, Recipe, Target};

use super::super::shell::Shell;
use super::page::Page;
use super::{Ctx, Panel, row};
use crate::{Error, Overrides, render_recipe};

/// One shell seen from `yaw` degrees to character left, its normals rebuilt from the geometry or as stored.
pub(super) fn front(ctx: &Ctx, shell: &Shell, yaw: f32, stored: bool) -> Result<RgbaImage, Error> {
    let grid = ctx.gap.settings.grid;
    let (sin, cos) = yaw.to_radians().sin_cos();
    let radius = (grid.height as f64 / (2.0 * grid.pixels_per_e)) as f32;
    let top = grid.top as f32;
    let recipe = Recipe {
        direction: [sin, 0.0, cos],
        up: [0.0, 1.0, 0.0],
        margin: 0.0,
        target: Target::Point {
            at: [0.0, top - radius, 0.0],
            radius,
        },
        shading: Some(ctx.bundle.shading.clone()),
        ..crate::recipe("front")?
    };
    let overrides = Overrides {
        size: Some([grid.width, grid.height].map(|n| u32::try_from(n).expect("a grid fits"))),
        backend: Some(Backend::Cpu),
        ..Overrides::default()
    };
    let render = render_recipe(&shell.tree(stored), recipe, &overrides, None)?;
    let covered: Vec<bool> = render.id.iter().map(|id| id[0] >= 0).collect();
    Ok(kata_view::relief(&render, &covered, &ctx.bundle.settings).image)
}

pub(super) fn draw(ctx: &Ctx) -> Result<Vec<u8>, Error> {
    let style = &ctx.gap.settings.sheet;
    let mut page = Page::new(
        style,
        &format!("{} / Raking light", ctx.title),
        &[
            "Left pair: normals rebuilt from the geometry. Right pair: normals each head stores,",
            "or the rebuilt ones where it has none.",
        ],
    );
    let [reference, candidate] = [&ctx.gap.shells[0], &ctx.gap.shells[1]];
    for &yaw in &style.yaws {
        let view = |shell: &Shell, name: &str, stored: bool| -> Result<Panel, Error> {
            Ok(Panel::new(
                format!("{name} {} {yaw}", if stored { "stored" } else { "rebuilt" }),
                front(ctx, shell, yaw, stored)?,
            ))
        };
        row(
            &mut page,
            &[
                view(reference, "Reference", false)?,
                view(candidate, "Candidate", false)?,
                view(reference, "Reference", true)?,
                view(candidate, "Candidate", true)?,
            ],
        );
    }
    page.png()
}
