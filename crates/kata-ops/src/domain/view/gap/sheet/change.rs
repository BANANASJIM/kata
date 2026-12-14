//! What a round changed: pointwise error against the previous round on shared rays and sections.
use image::{Rgba, RgbaImage};

use super::page::Page;
use super::{Ctx, Panel, clay, heading, number, row, table, windows};
use crate::{Error, input};

const FIELDS: [(&str, usize, &str); 4] = [
    ("Depth", 0, "%E"),
    ("Normal", 1, "deg"),
    ("Ripple", 2, "deg"),
    ("Turn", 3, "deg"),
];

pub(super) fn draw(ctx: &Ctx) -> Result<Vec<u8>, Error> {
    let gap = ctx.gap;
    let [reference, candidate, baseline] = &gap.shells[..] else {
        return Err(input("the change panel needs a baseline"));
    };
    let style = &gap.settings.sheet;
    let colors = &style.colors;
    let mut page = Page::new(
        style,
        &format!("{} / Round change", ctx.title),
        &[
            "Change in absolute error on shared samples. Blue is closer to the reference,",
            "orange is farther. The table shows the change in mean absolute error.",
        ],
    );
    let panels: Vec<_> = FIELDS
        .iter()
        .map(|&(name, index, unit)| {
            let limit = ctx.limit("change", ["z", "normal", "ripple", "turn"][index]);
            let change = ctx.each(|i| {
                let error = |role: usize| (gap.fields[role][index][i] - gap.fields[0][index][i]).abs();
                error(1) - error(2)
            });
            Panel::new(name, ctx.signed(&change, limit)).keyed(
                format!("-{limit} to +{limit} {unit}"),
                &style.signed,
                [-1.0, 1.0],
            )
        })
        .collect();
    row(&mut page, &panels);
    let rows: Vec<_> = windows(ctx)
        .map(|(name, info)| {
            let mut cells = vec![(heading(name), colors.ink)];
            for key in ["z", "normal", "ripple", "turn"] {
                let text = number(&info[key], "change_mae", true);
                let color = if text.starts_with('-') {
                    colors.reference
                } else {
                    colors.candidate
                };
                let color = if text == "-" { colors.dim } else { color };
                cells.push((text, color));
            }
            for role in ["baseline", "candidate"] {
                cells.push((info["valid_pixels"][role].to_string(), colors.ink));
            }
            cells
        })
        .collect();
    table(
        &mut page,
        &[
            "Window",
            "Z %E",
            "Normal deg",
            "Ripple deg",
            "Turn deg",
            "Before rays",
            "Now rays",
        ],
        &rows,
    );
    let yaw = style.side_yaw;
    let views = [("Reference", reference), ("Before", baseline), ("Candidate", candidate)];
    let mut panels = Vec::new();
    for (name, shell) in views {
        panels.push(Panel::new(
            format!("{name} {yaw} deg"),
            clay::front(ctx, shell, yaw, false)?,
        ));
    }
    let [old, new, base] = [&baseline.valid, &candidate.valid, &reference.valid];
    let (lost, gained): (usize, usize) = (0..base.len()).filter(|&i| base[i]).fold((0, 0), |(l, g), i| {
        (l + usize::from(old[i] && !new[i]), g + usize::from(new[i] && !old[i]))
    });
    let panel = ctx.bundle.settings.panel;
    let grid = gap.settings.grid;
    let coverage = RgbaImage::from_fn(
        u32::try_from(grid.width).expect("a grid fits"),
        u32::try_from(grid.height).expect("a grid fits"),
        |x, y| {
            let i = y as usize * grid.width + x as usize;
            let [r, g, b] = match (base[i] && old[i], base[i] && new[i]) {
                (true, false) => colors.candidate,
                (false, true) => colors.reference,
                (false, false) => panel,
                (true, true) => colors.rule,
            };
            Rgba([r, g, b, u8::MAX])
        },
    );
    panels.push(Panel::new("Coverage vs reference", coverage).noted(format!("Lost {lost}  Gained {gained}")));
    row(&mut page, &panels);
    page.png()
}
