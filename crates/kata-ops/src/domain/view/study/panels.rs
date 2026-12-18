use kata_model::MM_PER_M;
use kata_view::{Channel, Render, Tile};
use serde_json::{Value, json};

use super::{Study, missed, surface};
use crate::{Arg, Args, Error, input, review::Bundle};

fn channel(image: &Render, channel: Channel, palette: &[[u8; 3]]) -> Tile {
    let rgba: Vec<_> = image
        .rgb(channel, palette)
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| [c[0], c[1], c[2], u8::MAX])
        .collect();
    Tile::new(image.size, &rgba)
}

fn covered(image: &Render) -> Vec<bool> {
    image.id.iter().map(|id| id[0] >= 0).collect()
}

struct Panels<'a> {
    study: &'a Study,
    palette: Vec<[u8; 3]>,
    reference: Option<kata_lib::project::Projector>,
}

impl Panels<'_> {
    fn tile(&self, panel: &str, image: &Render, target: &Render) -> Result<Tile, Error> {
        let settings = &self.study.settings;
        let scale = self.study.plan.scale_mm;
        Ok(match panel {
            "color" | "clay" => Tile::new(image.size, &image.color),
            "ids" => channel(image, Channel::Id, &self.palette),
            "normal" => channel(image, Channel::Normal, &self.palette),
            "zebra" => kata_view::zebra(image, settings),
            "curvature" => kata_view::curvature(image, settings),
            "depth_delta" => self.study.difference(target, image)?.picture(scale, settings),
            "overlay" => kata_view::overlay(&covered(target), &covered(image), image.size, settings.expand, settings),
            "error" => {
                let surface = self.reference.as_ref().expect("error panel requests a surface");
                kata_view::heat(image, settings, scale, |point| {
                    surface.closest(point).distance * MM_PER_M
                })
            }
            _ => return Err(input(format!("unknown review panel {panel}"))),
        })
    }
}

pub(super) fn sheet(study: &Study, args: &Args<'_>, defaults: &Bundle) -> Result<(Vec<u8>, Value), Error> {
    let rows: Vec<usize> = match args.json_opt("rows")? {
        Some(rows) => rows,
        None if matches!(args.get("views"), Arg::None) => crate::typed("rows", &defaults.study["rows"])?,
        None => (0..study.plan.views.len()).collect(),
    };
    let panels: Vec<String> = args
        .json_opt("panels")?
        .map_or_else(|| crate::typed("panels", &defaults.study["panels"]), Ok)?;
    if rows.is_empty() || panels.is_empty() {
        return Err(input("give at least one review row and panel"));
    }
    let needs = |key: &str| panels.iter().any(|p| p == key);
    let draw = Panels {
        study,
        palette: super::super::picture::bundled()?.palette,
        reference: needs("error").then(|| surface::reference(study)).transpose()?,
    };
    let mut receipt = study.receipt();
    let mut warnings = missed::warnings(&study.plan, &study.inputs)?;
    let mut tiles = Vec::new();
    let mut columns = Vec::new();
    let mut views = Vec::new();
    for view in rows {
        let images = study.row(view, !needs("color"))?;
        warnings.extend(study.unseen(view, &images));
        let clay = (needs("clay") && needs("color"))
            .then(|| study.row(view, true))
            .transpose()?;
        views.push(json!({"view":view,"camera":images[0].camera}));
        for panel in &panels {
            let pair = matches!(panel.as_str(), "depth_delta" | "error" | "overlay");
            let row = if panel == "clay" {
                clay.as_ref().unwrap_or(&images)
            } else {
                &images
            };
            for (image, (role, _)) in row.iter().zip(&study.inputs).skip(usize::from(pair)) {
                if views.len() == 1 {
                    columns.push(json!({"panel":panel,"role":role}));
                }
                tiles.push(draw.tile(panel, image, &row[0])?);
            }
        }
    }
    let png = kata_view::sheet(&tiles, columns.len(), 0)?;
    receipt["views"] = Value::Array(views);
    receipt["columns"] = Value::Array(columns);
    receipt["warnings"] = json!(warnings);
    Ok((png, receipt))
}
