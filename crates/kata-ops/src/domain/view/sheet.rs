//! Pictures side by side in one image.
use kata_model::{OpSpec, Ty};
use kata_view::{Camera, Canvas};
use serde::Serialize;

use super::picture::{CHANNEL, PICTURE_TY, PICTURE_UNIT, PICTURES_HELP, Pictures, bundled, ends_in};
use crate::spec::{op, param};
use crate::{Args, Array, Error, Out, input};

pub const SHEET: OpSpec = op(
    "sheet",
    "Lay pictures side by side, in rows, each at its own size and unchanged: renders drawn by channel, image arrays \
     as they are. A row is as tall as its tallest picture; what no picture covers is the render background. Returns \
     (image, layout): image is uint8 (height, width, 3) display RGB, which sheet and video take again; layout has \
     size, columns, rows, and per cell its index, label, rect [x, y, width, height] in the image and, for a render, \
     its camera, so a pixel of the sheet leads back to a pixel of that render for pick and explain; warnings say \
     which renders show nothing or have part of the model behind the camera; defaults lists what was not given",
    &[
        param("pictures", PICTURES_HELP).of(Ty::List(&PICTURE_TY)).unit(PICTURE_UNIT),
        param("columns", "pictures per row; None is the square root of the count, rounded up")
            .of(Ty::Int)
            .unit("pictures")
            .optional()
            .keyword(),
        param(
            "labels",
            "text written over the top left corner of each picture, one per picture in order, '' for none; None \
             writes none",
        )
        .of(Ty::List(&Ty::Str))
        .optional()
        .keyword(),
        CHANNEL,
        param("out", "a .png to write the image to as well; None writes no file")
            .of(Ty::File)
            .optional()
            .keyword(),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Array("uint8", &["H", "W", "3"]), Ty::Object("SheetLayout")]))
.errors(&["invalid_input", "bundled_data", "io"])
.examples(&[
    "cells = [kata.render(c, kata.frame(c, part=\"head.face\").replace(orbit=[30, 0])) for c in (before, after)]\nimage, \
     layout = kata.sheet(cells, labels=[\"before\", \"after\"], out=\"heads.png\")",
]);

#[derive(Serialize)]
struct Cell {
    index: usize,
    label: Option<String>,
    rect: [usize; 4],
    camera: Option<Camera>,
}

#[derive(Serialize)]
struct Layout {
    size: [usize; 2],
    columns: usize,
    rows: usize,
    cells: Vec<Cell>,
    warnings: Vec<String>,
    defaults: Vec<String>,
}

pub fn run_sheet(args: &Args<'_>) -> Result<Out, Error> {
    let bundled = bundled()?;
    let pictures = Pictures::read(args, "pictures", bundled.palette)?;
    let out = args.file_opt("out")?;
    if let Some(out) = out.filter(|out| !ends_in(out, "png")) {
        return Err(input(format!("out {}: a sheet is written as .png", out.display())));
    }
    let count = pictures.items.len();
    let labels: Option<Vec<String>> = args.json_opt("labels")?;
    if labels.as_ref().is_some_and(|labels| labels.len() != count) {
        return Err(input(format!("labels: give one per picture, {count} in all, or None")));
    }
    let mut defaults = Vec::new();
    let columns = match args.json_opt::<usize>("columns")? {
        Some(0) => return Err(input("columns must be positive")),
        Some(columns) => columns,
        None => {
            let square = (1..=count).find(|side| side * side >= count).unwrap_or(1);
            defaults.push(format!("columns: {square} (derived from {count} pictures)"));
            square
        }
    };
    let sizes = (0..count)
        .map(|index| pictures.size(index, "pictures"))
        .collect::<Result<Vec<_>, _>>()?;
    let mut rects = Vec::with_capacity(count);
    let [mut width, mut top] = [0, 0];
    for row in sizes.chunks(columns) {
        let mut left = 0;
        for &[w, h] in row {
            rects.push([left, top, w, h]);
            left += w;
        }
        width = width.max(left);
        top += row.iter().map(|size| size[1]).max().unwrap_or(0);
    }
    let size = [width, top];
    let pixels = |side: usize| u32::try_from(side).map_err(|_| input("the sheet is too large"));
    let mut canvas = Canvas::new(
        [pixels(width)?, pixels(top)?],
        crate::render::options()?.shading.background,
    );
    for (index, &[x, y, w, h]) in rects.iter().enumerate() {
        canvas.place(&pictures.rgb(index), [w, h], [x, y]);
        let label = labels.as_ref().map(|labels| labels[index].as_str());
        if let Some(text) = label.filter(|text| !text.is_empty()) {
            let overlay = &bundled.overlay;
            canvas.text(text, [x + overlay.margin, y + overlay.margin], overlay, [x, y, w, h]);
        }
    }
    if let Some(out) = out {
        std::fs::write(out, canvas.png()?).map_err(|source| Error::Io {
            file: out.display().to_string(),
            source,
        })?;
    }
    let layout = Layout {
        size,
        columns,
        rows: count.div_ceil(columns),
        cells: rects
            .iter()
            .enumerate()
            .map(|(index, &rect)| Cell {
                index,
                label: labels.as_ref().map(|labels| labels[index].clone()),
                rect,
                camera: pictures.render(index).map(|render| render.camera),
            })
            .collect(),
        warnings: pictures.unseen("picture"),
        defaults,
    };
    Ok(Out::Tuple(vec![
        Out::U8(Array {
            values: canvas.rgb,
            shape: vec![size[1], size[0], 3],
        }),
        Out::json(&layout),
    ]))
}
