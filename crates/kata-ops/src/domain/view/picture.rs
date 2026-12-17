//! Pictures as sheet and video take them: a render, drawn by one channel, or an image array as given.
use std::path::Path;

use kata_model::{Param, Ty};
use kata_view::{Channel, Overlay, Render, byte, encode};
use serde::Deserialize;

use super::video::Settings;
use crate::spec::param;
use crate::{Arg, Args, Error, input};

pub const PICTURES: &str = include_str!("../../../../../assets/pictures.json");

pub const PICTURE_TY: Ty = Ty::Union(&[Ty::Value("Render"), Ty::Array("any", &["H", "W", "C"])]);
pub const PICTURE_UNIT: &str = "uint8 sRGB code values, or floats in linear light";
pub const PICTURES_HELP: &str = "renders, or image arrays of shape (height, width, 3 or 4): uint8 display values like \
                                 Render.color, or floats in linear light like Render.linear; alpha is left out";
pub const CHANNEL: Param = param(
    "channel",
    "how a render is drawn: color, present, depth, normal or id (a colour per part); None is color. Image arrays are \
     drawn as they are",
)
.of(Ty::Choice(&["color", "present", "depth", "normal", "id"]))
.optional()
.keyword();

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bundled {
    pub fps: u32,
    pub overlay: Overlay,
    pub palette: Vec<[u8; 3]>,
    pub encoder: Settings,
}

pub fn ends_in(file: &Path, extension: &str) -> bool {
    file.extension()
        .is_some_and(|given| given.eq_ignore_ascii_case(extension))
}

pub fn bundled() -> Result<Bundled, Error> {
    crate::bundled("bundled pictures", PICTURES)
}

/// The pictures an op was given, and how to draw its renders.
pub struct Pictures<'a> {
    pub items: &'a [Arg<'a>],
    pub channel: Channel,
    pub palette: Vec<[u8; 3]>,
}

impl<'a> Pictures<'a> {
    pub fn read(args: &'a Args<'a>, name: &str, palette: Vec<[u8; 3]>) -> Result<Self, Error> {
        let Arg::List(items) = args.get(name) else {
            return Err(input(format!("{name}: give a list of renders or image arrays")));
        };
        if items.is_empty() {
            return Err(input(format!("{name}: give at least one picture")));
        }
        let channel = args.str_opt("channel")?.unwrap_or("color").parse()?;
        let pictures = Self {
            items,
            channel,
            palette,
        };
        for index in 0..items.len() {
            pictures.size(index, name)?;
        }
        Ok(pictures)
    }

    /// Width and height of one picture.
    pub fn size(&self, index: usize, name: &str) -> Result<[usize; 2], Error> {
        let shaped = |shape: &[usize]| match *shape {
            [height, width, 3 | 4] if height > 0 && width > 0 => Ok([width, height]),
            _ => Err(input(format!(
                "{name}[{index}] has shape {shape:?}; give (height, width, 3) or (height, width, 4)"
            ))),
        };
        match &self.items[index] {
            Arg::Frame(_) | Arg::Render(_) => Ok(self.render(index).expect("a render").size.map(|side| side as usize)),
            Arg::U8(array) => shaped(&array.shape),
            Arg::F32(array) => shaped(&array.shape),
            _ => Err(input(format!("{name}[{index}]: give a render or an image array"))),
        }
    }

    pub const fn render(&self, index: usize) -> Option<&'a Render> {
        match &self.items[index] {
            Arg::Frame(frame) => Some(&frame.render),
            Arg::Render(render) => Some(render),
            _ => None,
        }
    }

    /// Display RGB, row by row.
    pub fn rgb(&self, index: usize) -> Vec<u8> {
        if let Some(render) = self.render(index) {
            return render.rgb(self.channel, &self.palette);
        }
        match &self.items[index] {
            Arg::U8(array) => array
                .values
                .chunks_exact(array.shape[2])
                .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
                .collect(),
            Arg::F32(array) => array
                .values
                .chunks_exact(array.shape[2])
                .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]].map(|linear| byte(encode(linear))))
                .collect(),
            _ => unreachable!("read checked every picture"),
        }
    }

    /// What the cameras of the renders leave out, by picture.
    pub fn unseen(&self, what: &str) -> Vec<String> {
        let renders = (0..self.items.len()).filter_map(|index| Some((format!("{what} {index}"), self.render(index)?)));
        crate::review::unseen(renders)
    }
}
