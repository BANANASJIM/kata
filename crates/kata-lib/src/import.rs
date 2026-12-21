use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::ImageFormat;
use kata_model::{AlphaMode, ColorSpace, Image, PartTree, PathError, Report, SemanticPath};

use crate::{fbx, gltf, pmx};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gltf(#[from] gltf::Error),
    #[error("{0}")]
    Path(#[from] PathError),
    #[error("{0}")]
    Input(String),
}

pub const MMD_UNIT_METERS: f32 = 0.08;

pub(crate) const NO_METAL: f32 = 0.0;
pub(crate) const FULL_ROUGH: f32 = 1.0;

pub(crate) fn translucent(alpha: f64) -> Option<AlphaMode> {
    (alpha < 1.0).then_some(AlphaMode::Blend)
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub mmd_unit_meters: f32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            mmd_unit_meters: MMD_UNIT_METERS,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    Gltf,
    Fbx,
    Pmx,
}

const FBX_BINARY: &[u8] = b"Kaydara FBX Binary";
const FBX_ASCII: &[u8] = b"; FBX ";
const FBX_ASCII_HEADER: &[u8] = b"FBXHeaderExtension";
const PMX_MAGIC: &[u8] = b"PMX ";
const PMD_MAGIC: &[u8] = b"Pmd";
const GLB_MAGIC: &[u8] = b"glTF";
const SNIFF_WINDOW: usize = 1024;

pub(crate) fn sniff(bytes: &[u8]) -> Result<Format, Error> {
    let head = &bytes[..bytes.len().min(SNIFF_WINDOW)];
    let trimmed = head.trim_ascii_start();
    if bytes.starts_with(PMX_MAGIC) {
        Ok(Format::Pmx)
    } else if bytes.starts_with(FBX_BINARY)
        || trimmed.starts_with(FBX_ASCII)
        || head
            .windows(FBX_ASCII_HEADER.len())
            .any(|window| window == FBX_ASCII_HEADER)
    {
        Ok(Format::Fbx)
    } else if bytes.starts_with(GLB_MAGIC) || trimmed.starts_with(b"{") {
        Ok(Format::Gltf)
    } else if bytes.starts_with(PMD_MAGIC) {
        Err(Error::Input(
            "this is a PMD file (the MMD format before PMX); convert it to PMX 2.0 first".into(),
        ))
    } else {
        Err(Error::Input(
            "unrecognized file: Kata reads glTF/GLB/VRM, FBX (binary or ASCII) and PMX 2.0/2.1".into(),
        ))
    }
}

pub fn read(bytes: &[u8], base: Option<&Path>, options: Options) -> Result<(PartTree, Report), Error> {
    match sniff(bytes)? {
        Format::Gltf => Ok(gltf::read(bytes, base)?),
        Format::Fbx => fbx::read(bytes, base),
        Format::Pmx => pmx::read(bytes, base, options),
    }
}

pub(crate) fn check_joints(format: &str, count: usize) -> Result<(), Error> {
    if count > usize::from(u16::MAX) + 1 {
        return Err(input(format, format!("{count} joints; Kata addresses at most 65536")));
    }
    Ok(())
}

pub(crate) fn input(format: &str, message: impl std::fmt::Display) -> Error {
    Error::Input(format!("{format}: {message}"))
}

pub(crate) fn unique_path(
    tree: &PartTree,
    name: &str,
    fallback: &str,
    report: &mut Report,
) -> Result<SemanticPath, Error> {
    let path = gltf::part_path(name, report).or_else(|_| {
        report.defaults.push(format!(
            "name {name:?} has no letters or digits; named the part {fallback}"
        ));
        fallback.parse()
    })?;
    Ok(uniquify(tree, &path, '_', report)?)
}

pub(crate) fn uniquify(
    tree: &PartTree,
    path: &SemanticPath,
    separator: char,
    report: &mut Report,
) -> Result<SemanticPath, PathError> {
    let mut unique = path.clone();
    for suffix in 1.. {
        if !tree.parts.contains_key(&unique) {
            break;
        }
        unique = format!("{path}{separator}{suffix}").parse()?;
    }
    if unique != *path {
        report
            .defaults
            .push(format!("part path {path} is taken; named this part {unique}"));
    }
    Ok(unique)
}

#[derive(Default)]
pub(crate) struct Names {
    taken: HashSet<String>,
    next: HashMap<String, usize>,
}

impl Names {
    pub(crate) fn unique(&mut self, name: &str, kind: &str, index: usize, report: &mut Report) -> String {
        let base = if name.is_empty() {
            let named = format!("{kind}{index}");
            report
                .defaults
                .push(format!("{kind} {index} has no name; named {named}"));
            named
        } else {
            name.to_owned()
        };
        let mut unique = base.clone();
        let counter = self.next.entry(base.clone()).or_insert(1);
        while self.taken.contains(&unique) {
            unique = format!("{base}.{counter}");
            *counter += 1;
        }
        if unique != base {
            report.defaults.push(format!(
                "two {kind}s are named {base:?}; named {kind} {index} {unique:?}"
            ));
        }
        self.taken.insert(unique.clone());
        unique
    }
}

const PNG_MAGIC: &[u8] = b"\x89PNG\r\n\x1a\n";
const JPEG_MAGIC: &[u8] = b"\xff\xd8\xff";
const BMP_MAGIC: &[u8] = b"BM";

pub(crate) fn image_from(data: &[u8]) -> Result<(Image, Option<&'static str>), String> {
    let kept = |mime_type: &str| Image {
        mime_type: mime_type.into(),
        data: data.into(),
    };
    if data.starts_with(PNG_MAGIC) {
        return Ok((kept("image/png"), None));
    }
    if data.starts_with(JPEG_MAGIC) {
        return Ok((kept("image/jpeg"), None));
    }
    let (format, name) = if data.starts_with(BMP_MAGIC) {
        (ImageFormat::Bmp, "BMP")
    } else {
        (ImageFormat::Tga, "TGA")
    };
    let decoded = image::load_from_memory_with_format(data, format)
        .map_err(|_| "not PNG, JPEG, BMP or TGA, the formats Kata reads".to_owned())?;
    let mut png = Cursor::new(Vec::new());
    decoded
        .write_to(&mut png, ImageFormat::Png)
        .map_err(|error| error.to_string())?;
    Ok((
        Image {
            mime_type: "image/png".into(),
            data: png.into_inner().into(),
        },
        Some(name),
    ))
}

#[derive(Default)]
pub(crate) struct Textures {
    failed: BTreeMap<String, String>,
    converted: BTreeMap<&'static str, usize>,
}

impl Textures {
    pub(crate) fn add(
        &mut self,
        tree: &mut PartTree,
        key: &str,
        loaded: Result<(Image, Option<&'static str>), String>,
    ) -> bool {
        match loaded {
            Ok((image, from)) => {
                if let Some(from) = from {
                    *self.converted.entry(from).or_default() += 1;
                }
                tree.images.insert(key.to_owned(), image);
                true
            }
            Err(reason) => {
                self.failed.insert(key.to_owned(), reason);
                false
            }
        }
    }

    pub(crate) fn load_bytes(&mut self, tree: &mut PartTree, key: &str, data: &[u8]) -> bool {
        self.add(tree, key, image_from(data))
    }

    pub(crate) fn load_file(
        &mut self,
        tree: &mut PartTree,
        key: &str,
        base: Option<&Path>,
        candidates: &[&str],
    ) -> bool {
        let mut reasons = Vec::new();
        let mut data = None;
        for candidate in candidates.iter().filter(|candidate| !candidate.is_empty()) {
            match read_image(base, candidate) {
                Ok(found) => {
                    data = Some(found);
                    break;
                }
                Err(reason) => reasons.push(reason),
            }
        }
        let loaded = data
            .ok_or_else(|| {
                reasons
                    .iter()
                    .find(|reason| reason.as_str() != MISSING)
                    .or_else(|| reasons.first())
                    .cloned()
                    .unwrap_or_else(|| MISSING.to_owned())
            })
            .and_then(|data| image_from(&data));
        self.add(tree, key, loaded)
    }

    pub(crate) fn report(self, report: &mut Report) {
        for (key, reason) in self.failed {
            report.losses.push(format!("dropped texture {key:?}: {reason}"));
        }
        for (from, count) in self.converted {
            report
                .defaults
                .push(format!("converted {count} {from} textures to PNG"));
        }
    }
}

const OUTSIDE: &str = "outside the model folder";
const MISSING: &str = "not found beside the file";

fn locate(base: &Path, relative: &str) -> Result<PathBuf, String> {
    let parts: Vec<&str> = relative
        .split(['/', '\\'])
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    if parts.iter().any(|part| *part == ".." || part.contains(':')) {
        return Err(OUTSIDE.into());
    }
    let root = if base.as_os_str().is_empty() {
        Path::new(".")
    } else {
        base
    };
    let root = root.canonicalize().map_err(|error| error.to_string())?;
    let mut found = root.clone();
    for part in parts {
        let exact = found.join(part);
        found = if exact.exists() {
            exact
        } else {
            std::fs::read_dir(&found)
                .map_err(|_| MISSING.to_owned())?
                .flatten()
                .find(|entry| entry.file_name().to_string_lossy().to_lowercase() == part.to_lowercase())
                .ok_or_else(|| MISSING.to_owned())?
                .path()
        };
    }
    let canonical = found.canonicalize().map_err(|_| MISSING.to_owned())?;
    if !canonical.starts_with(&root) {
        return Err(OUTSIDE.into());
    }
    if canonical.is_file() {
        Ok(canonical)
    } else {
        Err(MISSING.into())
    }
}

fn read_image(base: Option<&Path>, relative: &str) -> Result<Vec<u8>, String> {
    let base = base.ok_or("no directory to look in")?;
    std::fs::read(locate(base, relative)?).map_err(|error| error.to_string())
}

const WEIGHT_SUM_TOLERANCE: f32 = 1e-3;

#[derive(Default)]
pub(crate) struct SkinTally {
    pub unweighted: usize,
    pub renormalized: usize,
}

impl SkinTally {
    pub(crate) fn push(&mut self, mut row: Vec<(u16, f32)>) -> Vec<(u16, f32)> {
        row.retain(|x| x.1 > 0.);
        row.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total: f32 = row.iter().map(|x| x.1).sum();
        if total <= 0. {
            self.unweighted += 1;
            return vec![(0, 1.)];
        }
        self.renormalized += usize::from((total - 1.).abs() > WEIGHT_SUM_TOLERANCE);
        for (_, weight) in &mut row {
            *weight /= total;
        }
        row
    }

    pub(crate) fn report(&self, owner: &str, report: &mut Report) {
        if self.unweighted > 0 {
            report.defaults.push(format!(
                "{owner}: {} vertices have no skin weight; bound them to joint 0 with weight 1",
                self.unweighted
            ));
        }
        if self.renormalized > 0 {
            report.losses.push(format!(
                "{owner}: {} vertices had weights that did not sum to 1 (or weight on missing bones); renormalized",
                self.renormalized
            ));
        }
    }
}

pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub enum DecodedPixels {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

pub struct DecodedImageRaw {
    pub width: u32,
    pub height: u32,
    pub channels: usize,
    pub pixels: DecodedPixels,
}

pub fn decode_rgba(data: &[u8]) -> Result<DecodedImage, Error> {
    let decoded = image::load_from_memory(data)
        .map_err(|error| Error::Input(error.to_string()))?
        .into_rgba8();
    let (width, height) = decoded.dimensions();
    Ok(DecodedImage {
        width,
        height,
        rgba: decoded.into_raw(),
    })
}

pub fn decode_image(data: &[u8]) -> Result<DecodedImageRaw, Error> {
    let decoded = image::load_from_memory(data).map_err(|error| Error::Input(error.to_string()))?;
    let (width, height) = (decoded.width(), decoded.height());
    let (channels, pixels) = match decoded {
        image::DynamicImage::ImageLuma8(img) => (1, DecodedPixels::U8(img.into_raw())),
        image::DynamicImage::ImageLumaA8(img) => (2, DecodedPixels::U8(img.into_raw())),
        image::DynamicImage::ImageRgb8(img) => (3, DecodedPixels::U8(img.into_raw())),
        image::DynamicImage::ImageRgba8(img) => (4, DecodedPixels::U8(img.into_raw())),
        image::DynamicImage::ImageLuma16(img) => (1, DecodedPixels::U16(img.into_raw())),
        image::DynamicImage::ImageLumaA16(img) => (2, DecodedPixels::U16(img.into_raw())),
        image::DynamicImage::ImageRgb16(img) => (3, DecodedPixels::U16(img.into_raw())),
        image::DynamicImage::ImageRgba16(img) => (4, DecodedPixels::U16(img.into_raw())),
        image::DynamicImage::ImageRgb32F(_) => (3, DecodedPixels::U16(decoded.into_rgb16().into_raw())),
        _ => (4, DecodedPixels::U16(decoded.into_rgba16().into_raw())),
    };
    Ok(DecodedImageRaw {
        width,
        height,
        channels,
        pixels,
    })
}

pub fn encode_image(
    width: u32,
    height: u32,
    channels: usize,
    pixels: &DecodedPixels,
    format: &str,
) -> Result<Vec<u8>, Error> {
    use image::ImageEncoder;

    if width == 0 || height == 0 {
        return Err(Error::Input("image width and height must be positive".into()));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(channels))
        .ok_or_else(|| Error::Input("image dimensions overflow".into()))?;
    let mut out = Vec::new();
    match format {
        "png" => {
            let encoder = image::codecs::png::PngEncoder::new(&mut out);
            match pixels {
                DecodedPixels::U8(raw) => {
                    if raw.len() != expected {
                        return Err(Error::Input(format!(
                            "pixel buffer length {} does not match {width}x{height}x{channels}",
                            raw.len()
                        )));
                    }
                    let color = match channels {
                        1 => image::ExtendedColorType::L8,
                        2 => image::ExtendedColorType::La8,
                        3 => image::ExtendedColorType::Rgb8,
                        4 => image::ExtendedColorType::Rgba8,
                        _ => {
                            return Err(Error::Input(format!(
                                "PNG supports 1, 2, 3 or 4 channels; got {channels}"
                            )));
                        }
                    };
                    encoder
                        .write_image(raw, width, height, color)
                        .map_err(|error| Error::Input(error.to_string()))?;
                }
                DecodedPixels::U16(raw) => {
                    if raw.len() != expected {
                        return Err(Error::Input(format!(
                            "pixel buffer length {} does not match {width}x{height}x{channels}",
                            raw.len()
                        )));
                    }
                    let color = match channels {
                        1 => image::ExtendedColorType::L16,
                        2 => image::ExtendedColorType::La16,
                        3 => image::ExtendedColorType::Rgb16,
                        4 => image::ExtendedColorType::Rgba16,
                        _ => {
                            return Err(Error::Input(format!(
                                "PNG supports 1, 2, 3 or 4 channels; got {channels}"
                            )));
                        }
                    };
                    encoder
                        .write_image(bytemuck::cast_slice(raw), width, height, color)
                        .map_err(|error| Error::Input(error.to_string()))?;
                }
            }
        }
        "jpeg" | "jpg" => {
            let DecodedPixels::U8(raw) = pixels else {
                return Err(Error::Input("JPEG encoding requires 8-bit uint8 pixels".into()));
            };
            if raw.len() != expected {
                return Err(Error::Input(format!(
                    "pixel buffer length {} does not match {width}x{height}x{channels}",
                    raw.len()
                )));
            }
            let color = match channels {
                1 => image::ExtendedColorType::L8,
                3 => image::ExtendedColorType::Rgb8,
                _ => {
                    return Err(Error::Input(format!(
                        "JPEG supports 1 or 3 channels (no alpha); got {channels}"
                    )));
                }
            };
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 95)
                .write_image(raw, width, height, color)
                .map_err(|error| Error::Input(error.to_string()))?;
        }
        other => {
            return Err(Error::Input(format!(
                "unsupported image format {other:?}; expected 'png' or 'jpeg'"
            )));
        }
    }
    Ok(out)
}

pub fn image_colorspaces(tree: &PartTree, report: &mut Report) -> BTreeMap<String, &'static str> {
    let mut uses: BTreeMap<&str, BTreeSet<ColorSpace>> = BTreeMap::new();
    for material in tree.materials.values() {
        for (texture, space) in material.texture_slots() {
            uses.entry(texture.image.as_str()).or_default().insert(space);
        }
    }
    tree.images
        .keys()
        .map(|name| {
            let space = match uses.get(name.as_str()) {
                Some(spaces) if spaces.len() == 1 && spaces.contains(&ColorSpace::Linear) => "linear",
                Some(spaces) if spaces.len() > 1 => {
                    report.warnings.push(format!(
                        "image {name:?} is used in both sRGB and linear material slots; marked as srgb"
                    ));
                    "srgb"
                }
                _ => "srgb",
            };
            (name.clone(), space)
        })
        .collect()
}

pub(crate) fn count_loss(report: &mut Report, count: usize, what: &str) {
    if count > 0 {
        report.losses.push(format!("dropped {count} {what}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_model::{Material, Pbr, TextureRef};

    #[test]
    fn many_duplicates_get_distinct_deterministic_names() {
        let mut names = Names::default();
        let mut report = Report::default();
        let count = 50_000;
        let all: Vec<String> = (0..count)
            .map(|index| names.unique("a", "morph", index, &mut report))
            .collect();
        assert_eq!(all[..3], ["a", "a.1", "a.2"]);
        assert_eq!(all[count - 1], format!("a.{}", count - 1));
        assert_eq!(all.iter().collect::<HashSet<_>>().len(), count);
    }

    #[test]
    fn decode_rgba_reads_png_pixels() {
        let mut png = Cursor::new(Vec::new());
        let source = image::RgbaImage::from_pixel(2, 1, image::Rgba([10, 20, 30, 255]));
        source.write_to(&mut png, ImageFormat::Png).expect("encode test png");
        let decoded = decode_rgba(&png.into_inner()).expect("decode test png");
        assert_eq!((decoded.width, decoded.height), (2, 1));
        assert_eq!(decoded.rgba, [10, 20, 30, 255, 10, 20, 30, 255]);
    }

    #[test]
    fn encode_and_decode_image_preserve_u8_u16_png_and_jpeg() {
        let raw_u16 = vec![0x1234_u16, 0x5678, 0x9ABC, 0xFFFF, 0x0001, 0x8000];
        let png16 = encode_image(2, 1, 3, &DecodedPixels::U16(raw_u16.clone()), "png").expect("encode png16");
        let dec16 = decode_image(&png16).expect("decode png16");
        assert_eq!((dec16.width, dec16.height, dec16.channels), (2, 1, 3));
        let DecodedPixels::U16(got16) = dec16.pixels else {
            panic!("expected u16 pixels");
        };
        assert_eq!(got16, raw_u16);

        let raw_u8 = vec![10_u8, 20, 30, 255, 40, 50, 60, 128];
        let png8 = encode_image(2, 1, 4, &DecodedPixels::U8(raw_u8.clone()), "png").expect("encode png8");
        let dec8 = decode_image(&png8).expect("decode png8");
        assert_eq!((dec8.width, dec8.height, dec8.channels), (2, 1, 4));
        let DecodedPixels::U8(got8) = dec8.pixels else {
            panic!("expected u8 pixels");
        };
        assert_eq!(got8, raw_u8);

        let jpg_raw = vec![200_u8, 100, 50, 200, 100, 50];
        let jpg = encode_image(2, 1, 3, &DecodedPixels::U8(jpg_raw), "jpeg").expect("encode jpeg");
        let dec_jpg = decode_image(&jpg).expect("decode jpeg");
        assert_eq!((dec_jpg.width, dec_jpg.height, dec_jpg.channels), (2, 1, 3));
        assert!(encode_image(1, 1, 4, &DecodedPixels::U8(vec![0, 0, 0, 255]), "jpeg").is_err());
    }

    #[test]
    fn image_colorspaces_follow_material_bindings() {
        let mut tree = PartTree::default();
        for name in ["albedo", "normal", "mixed", "unused"] {
            tree.images.insert(
                name.into(),
                Image {
                    mime_type: "image/png".into(),
                    data: [].into(),
                },
            );
        }
        tree.materials.insert(
            "m".into(),
            Material {
                pbr_metallic_roughness: Some(Pbr {
                    base_color_texture: Some(TextureRef::new("albedo".into())),
                    metallic_roughness_texture: Some(TextureRef::new("mixed".into())),
                    ..Pbr::default()
                }),
                normal_texture: Some(TextureRef::new("normal".into())),
                emissive_texture: Some(TextureRef::new("mixed".into())),
                ..Material::default()
            },
        );
        let mut report = Report::default();
        let spaces = image_colorspaces(&tree, &mut report);
        assert_eq!(spaces["albedo"], "srgb");
        assert_eq!(spaces["normal"], "linear");
        assert_eq!(spaces["unused"], "srgb");
        assert_eq!(spaces["mixed"], "srgb");
        assert_eq!(report.warnings.len(), 1);
    }
}
