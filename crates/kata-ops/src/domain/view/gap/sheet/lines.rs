//! Section lines of the three heads: midline and outlines, their inclination, and the eye and mouth loops.
use serde_json::Value;

use super::page::Page;
use super::{Ctx, outline};
use crate::Error;

const CURVES: [(&str, &str); 5] = [
    ("profile", "Midline Z"),
    ("contour.L", "Outline L |X|"),
    ("contour.R", "Outline R |X|"),
    ("cheek45.L", "45 deg L out"),
    ("cheek45.R", "45 deg R out"),
];
/// Plots per row: a curve and its slope, then three rim loops.
const PER_CURVE: usize = 2;
const PER_LOOP: usize = 3;

type Traces = Vec<Vec<[f64; 2]>>;
/// Vertical position of a rim point in a loop plot: height or depth.
const AXES: [(usize, &str); 2] = [(1, "t"), (2, "Z")];

const fn column(page: &Page, index: usize) -> usize {
    page.style.margin + index * page.style.plot.pitch
}

/// Plot in data coordinates with labelled ticks. Gaps in a trace stay open.
fn plot(page: &mut Page, traces: &[Vec<[f64; 2]>], [left, top]: [usize; 2], label: &str) {
    let (plot, colors) = (&page.style.plot, &page.style.colors);
    let (width, height, axis) = (plot.width, plot.height, plot.axis);
    let ink = [colors.reference, colors.candidate, colors.baseline];
    let (dim, rule, small) = (colors.dim, colors.rule, page.style.text.small);
    page.text([left, top], label, colors.ink);
    let finite = traces
        .iter()
        .flatten()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .count();
    if finite == 0 {
        page.text(
            [left, top + page.style.text.row],
            "No complete trace. See registration.",
            dim,
        );
        return;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in traces.iter().flatten().filter(|p| p.iter().all(|c| c.is_finite())) {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let span: [f64; 2] = std::array::from_fn(|k| (hi[k] - lo[k]).max(0.01));
    #[allow(clippy::cast_precision_loss)]
    let (x0, y1, w, h) = (
        (left + axis) as f64,
        (top + page.style.text.row + height) as f64,
        width as f64,
        height as f64,
    );
    let y0 = y1 - h;
    for f in [0.0, 0.25, 0.5, 0.75, 1.0] {
        page.polyline(&[[x0, y0 + h * f], [x0 + w, y0 + h * f]], rule, 1.0);
        page.write(
            [left, (y0 + h * f) as usize - 4],
            &format!("{:.2}", hi[1] - f * span[1]),
            dim,
            small,
        );
    }
    for f in [0.0, 0.5, 1.0] {
        page.polyline(&[[x0 + w * f, y0], [x0 + w * f, y1]], rule, 1.0);
        page.write(
            [(x0 + w * f) as usize - 16, y1 as usize + 8],
            &format!("{:.2}", lo[0] + f * span[0]),
            dim,
            small,
        );
    }
    for (i, trace) in traces.iter().enumerate().rev() {
        let xy: Vec<[f64; 2]> = trace
            .iter()
            .map(|p| [x0 + (p[0] - lo[0]) / span[0] * w, y1 - (p[1] - lo[1]) / span[1] * h])
            .collect();
        page.polyline(&xy, ink[i], page.style.line[usize::from(i > 0)]);
    }
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect()
}

/// Positions and slopes of a section line per head, from the report.
fn curve(ctx: &Ctx, key: &str) -> (Traces, Traces) {
    let info = &ctx.report["curves"][key];
    if info.get("t").is_none() {
        return (Vec::new(), Vec::new());
    }
    let (t, base) = (numbers(&info["t"]), numbers(&info["reference"]));
    let half = ctx.gap.settings.slope_stations / 2;
    let mut positions = Vec::new();
    let mut slopes = Vec::new();
    for (role, shift) in [
        ("reference", None),
        ("candidate", Some("delta")),
        ("baseline", Some("baseline_delta")),
    ] {
        let Some(slope) = info["slope_deg"].get(role) else {
            continue;
        };
        let shift = shift.map(|name| numbers(&info[name]));
        positions.push(
            t.iter()
                .zip(&base)
                .enumerate()
                .map(|(i, (t, b))| [(b + shift.as_ref().map_or(0.0, |s| s[i])) / 100.0, *t])
                .collect(),
        );
        slopes.push(
            numbers(slope)
                .into_iter()
                .zip(&t[half..])
                .map(|(s, t)| [s, *t])
                .collect(),
        );
    }
    (positions, slopes)
}

pub(super) fn draw(ctx: &Ctx) -> Result<Vec<u8>, Error> {
    let gap = ctx.gap;
    let style = &gap.settings.sheet;
    let mut page = Page::new(
        style,
        &format!("{} / Sections", ctx.title),
        &[
            "Axes in E. Read up for increasing t, right for more projection or width.",
            "Each plot expands its own range. Compare lines inside a panel.",
        ],
    );
    let colors = &style.colors;
    let names = ["Reference", "Candidate", "Before"];
    let shades = [colors.reference, colors.candidate, colors.baseline];
    let mut x = style.margin;
    for (name, shade) in names.iter().zip(shades).take(gap.shells.len()) {
        page.text([x, page.y], name, shade);
        x += (name.len() + 2) * 8 * style.text.body;
    }
    page.y += style.text.row;
    let plots: Vec<(String, Vec<Vec<[f64; 2]>>)> = CURVES
        .iter()
        .flat_map(|&(key, label)| {
            let (positions, slopes) = curve(ctx, key);
            [
                (format!("{label} vs t"), positions),
                (format!("{label} slope deg"), slopes),
            ]
        })
        .collect();
    let block = style.text.row + style.plot.height + 3 * style.text.row;
    for (i, (label, traces)) in plots.iter().enumerate() {
        let at = [column(&page, i % PER_CURVE), page.y + (i / PER_CURVE) * block];
        plot(&mut page, traces, at, label);
    }
    page.y += plots.len().div_ceil(PER_CURVE) * block;
    let loops: Vec<(String, Vec<Vec<[f64; 2]>>)> = AXES
        .iter()
        .flat_map(|&(axis, name)| {
            gap.settings
                .openings
                .keys()
                .map(move |key| (key, axis, name))
                .map(|(key, axis, name)| {
                    let rims: Vec<Vec<[f64; 2]>> = gap
                        .shells
                        .iter()
                        .map(|shell| {
                            let mut points: Vec<[f64; 2]> =
                                outline(shell, key).iter().map(|p| [p[0], p[axis]]).collect();
                            points.extend(points.first().copied());
                            points
                        })
                        .collect();
                    let rims = if rims.iter().all(|r| r.len() > 1) {
                        rims
                    } else {
                        Vec::new()
                    };
                    (format!("{key} rim / X, {name}"), rims)
                })
        })
        .collect();
    for (i, (label, traces)) in loops.iter().enumerate() {
        let at = [column(&page, i % PER_LOOP), page.y + (i / PER_LOOP) * block];
        plot(&mut page, traces, at, label);
    }
    page.y += loops.len().div_ceil(PER_LOOP) * block;
    page.png()
}
