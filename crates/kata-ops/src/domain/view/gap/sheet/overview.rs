//! Matched clay, signed depth, normal mismatch, ripple and turn, with the regional statistics.
use super::page::Page;
use super::{Ctx, Panel, clay, heading, number, row, table, windows};
use crate::Error;

const NORMAL: usize = 1;
const RIPPLE: usize = 2;
const TURN: usize = 3;

pub(super) fn draw(ctx: &Ctx) -> Result<Vec<u8>, Error> {
    let gap = ctx.gap;
    let style = &gap.settings.sheet;
    let [reference, candidate] = [&gap.shells[0], &gap.shells[1]];
    let [fixed, free] = [&gap.fields[0], &gap.fields[1]];
    let mm = candidate.scale.e * 10.0;
    let mut page = Page::new(
        style,
        ctx.title,
        &[
            "Chin origin, eye line t = 1, +X to screen right (character L).",
            "Clay uses normals rebuilt from the geometry.",
            &format!("1% E = {mm:.3} candidate mm. Blank = no shared measurement."),
        ],
    );
    let limit = |key| ctx.limit("overview", key);
    let (depth, normal) = (limit("z"), limit("normal"));
    let delta = ctx.each(|i| free[0][i] - fixed[0][i]);
    let note = |shell: &super::super::shell::Shell| {
        format!("E {:.2} mm, {} triangles", shell.scale.e * 1000.0, shell.triangles())
    };
    row(
        &mut page,
        &[
            Panel::new("Reference / clay", clay::front(ctx, reference, 0.0, false)?).noted(note(reference)),
            Panel::new("Candidate / clay", clay::front(ctx, candidate, 0.0, false)?).noted(note(candidate)),
            Panel::new("Depth / cand - ref", ctx.signed(&delta, depth)).keyed(
                format!("-{depth} behind / +{depth} ahead %E"),
                &style.signed,
                [-1.0, 1.0],
            ),
            Panel::new("Normal / mismatch", ctx.heat(&free[NORMAL], normal)).keyed(
                format!("0 to {normal} deg"),
                &style.heat,
                [0.0, 1.0],
            ),
        ],
    );
    let field = |name: &str, role: usize, key: usize, limit: f64| {
        let values = &gap.fields[role][key];
        Panel::new(name, ctx.heat(values, limit)).keyed(format!("0 to {limit} deg"), &style.heat, [0.0, 1.0])
    };
    let [ripple, turn] = [limit("ripple"), limit("turn")];
    row(
        &mut page,
        &[
            field("Reference ripple", 0, RIPPLE, ripple),
            field("Candidate ripple", 1, RIPPLE, ripple),
            field("Reference turn", 0, TURN, turn),
            field("Candidate turn", 1, TURN, turn),
        ],
    );
    page.note(
        "Ripple is the short deviation of the normal. Turn is the broad swing of structure.",
        style.colors.dim,
    );
    page.note("Read each pair from reference to candidate.", style.colors.dim);
    let rows: Vec<_> = windows(ctx)
        .map(|(name, info)| {
            let pair = |key: &str| {
                let stats = &info[key]["p90"];
                format!(
                    "{}>{}",
                    number(stats, "reference", false),
                    number(stats, "candidate", false)
                )
            };
            let ink = style.colors.ink;
            vec![
                (heading(name), ink),
                (number(&info["z"], "median", true), ink),
                (number(&info["z"], "p90_abs", false), ink),
                (number(&info["normal"], "p90_abs", false), ink),
                (pair("ripple"), ink),
                (pair("turn"), ink),
                (
                    format!("{}/{}", info["z"]["samples"], info["valid_pixels"]["reference"]),
                    ink,
                ),
            ]
        })
        .collect();
    table(
        &mut page,
        &[
            "Window",
            "Z median %E",
            "|Z| P90 %E",
            "Normal P90",
            "Ripple P90",
            "Turn P90",
            "Shared rays",
        ],
        &rows,
    );
    page.png()
}
