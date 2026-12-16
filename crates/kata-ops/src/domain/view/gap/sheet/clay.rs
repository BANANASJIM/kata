//! Clay views of the shells in E under the shared review relief, front and turned.
use glam::DVec3;
use image::RgbaImage;
use kata_view::{Backend, Camera, Lens};

use super::super::shell::Shell;
use super::page::Page;
use super::{Ctx, Panel, row};
use crate::{Error, Overrides, Recipe, render};

/// One shell seen from `yaw` degrees to character left, its normals rebuilt from the geometry or as stored.
pub(super) fn front(ctx: &Ctx, shell: &Shell, yaw: f32, stored: bool) -> Result<RgbaImage, Error> {
    let grid = ctx.gap.settings.grid;
    let [width, height] = [grid.width as f64, grid.height as f64];
    let half = height / (2.0 * grid.pixels_per_e);
    let center = DVec3::Y * (grid.top - half);
    let [toward, up] = kata_view::side([yaw.into(), 0.]);
    let camera = Camera::looking(
        center + toward * half,
        center,
        up,
        Lens::Height(half * 2.0),
        width / height,
    )?;
    let recipe = Recipe {
        shading: Some(ctx.bundle.shading.clone()),
        ..Recipe::default()
    };
    let overrides = Overrides {
        size: Some([grid.width, grid.height].map(|n| u32::try_from(n).expect("a grid fits"))),
        backend: Some(Backend::Cpu),
        ..Overrides::default()
    };
    let render = render(&shell.tree(stored), &camera.into(), recipe, &overrides, None)?;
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
