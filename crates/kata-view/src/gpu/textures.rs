use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::btree_map::Entry;

use kata_model::{ColorSpace, Column, Encoding, MagFilter, Material, MinFilter, Sampling, TextureRef, Wrap, registry};
use wgpu::util::{DeviceExt, TextureDataOrder};

use super::context::{Context, gpu};
use crate::Error;
use crate::bind::{base_factor, bind};
use crate::program::Program;
use crate::recipe::Options;
use crate::scene::Scene;

/// Texture input for GPU upload: encoded PNG/JPEG bytes or decoded RGBA pixels with their color space.
#[derive(Clone, Debug)]
pub enum TextureData {
    Encoded(Column<u8>),
    Rgba8 {
        size: [u32; 2],
        pixels: Vec<u8>,
        color_space: ColorSpace,
    },
    Rgba16 {
        size: [u32; 2],
        pixels: Vec<u16>,
        color_space: ColorSpace,
    },
}

pub(super) const fn texture_format(space: ColorSpace) -> wgpu::TextureFormat {
    match space {
        ColorSpace::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        ColorSpace::Linear => wgpu::TextureFormat::Rgba8Unorm,
    }
}

pub(super) fn upload(context: &Context, size: [u32; 2], format: wgpu::TextureFormat, rgba: &[u8]) -> wgpu::TextureView {
    context
        .device
        .create_texture_with_data(
            &context.queue,
            &texture_descriptor(size, format, wgpu::TextureUsages::TEXTURE_BINDING),
            TextureDataOrder::LayerMajor,
            rgba,
        )
        .create_view(&wgpu::TextureViewDescriptor::default())
}

pub(super) const fn address(wrap: Option<Wrap>) -> wgpu::AddressMode {
    match wrap {
        Some(Wrap::ClampToEdge) => wgpu::AddressMode::ClampToEdge,
        Some(Wrap::MirroredRepeat) => wgpu::AddressMode::MirrorRepeat,
        Some(Wrap::Repeat) | None => wgpu::AddressMode::Repeat,
    }
}

/// The sampler a texture asks for; a channel that must not be interpolated is nearest whatever it asks.
pub(super) fn sampler_descriptor(texture: Option<&TextureRef>, encoding: Encoding) -> wgpu::SamplerDescriptor<'static> {
    let asked = texture.and_then(|texture| texture.sampler).unwrap_or_default();
    let filter = |nearest: bool| {
        if nearest || encoding.sampling == Sampling::Nearest {
            wgpu::FilterMode::Nearest
        } else {
            wgpu::FilterMode::Linear
        }
    };
    wgpu::SamplerDescriptor {
        address_mode_u: address(asked.wrap_s),
        address_mode_v: address(asked.wrap_t),
        mag_filter: filter(asked.mag_filter == Some(MagFilter::Nearest)),
        min_filter: filter(matches!(
            asked.min_filter,
            Some(MinFilter::Nearest | MinFilter::NearestMipmapNearest | MinFilter::NearestMipmapLinear)
        )),
        ..Default::default()
    }
}

/// Every texture a part samples: its base colour, then each program input, with the encoding it decodes by.
pub(super) fn textures<'a>(
    material: Option<&'a Material>,
    program: &Program,
    options: &Options,
    active: &BTreeSet<String>,
) -> Vec<(Option<&'a TextureRef>, Encoding, String)> {
    let base = material.and_then(|material| material.pbr_metallic_roughness.as_ref()?.base_color_texture.as_ref());
    let factor = base_factor(material, options.shading.base);
    let mut textures = vec![(
        base,
        registry().encoding("base"),
        "/pbrMetallicRoughness/baseColorTexture".to_owned(),
    )];
    textures.extend(
        program
            .manifest
            .inputs
            .values()
            .filter(|i| active.contains(&i.semantic))
            .map(|input| {
                (
                    bind(input, material, factor).texture,
                    Program::encoding(input),
                    format!("/toon/channels/{}/texture", input.semantic),
                )
            }),
    );
    textures
}

pub(super) type Images = BTreeMap<(String, ColorSpace), wgpu::TextureView>;

fn validate_rgba<T>(size: [u32; 2], pixels: &[T]) -> Result<(), Error> {
    let expected = (size[0] as usize)
        .checked_mul(size[1] as usize)
        .and_then(|count| count.checked_mul(4))
        .ok_or_else(|| Error::Image(format!("texture size {size:?} overflows")))?;
    if size.contains(&0) || pixels.len() != expected {
        return Err(Error::Image(format!(
            "texture size {size:?} needs {expected} RGBA samples; got {}",
            pixels.len()
        )));
    }
    Ok(())
}

fn upload_rgba16(context: &Context, size: [u32; 2], pixels: &[u16]) -> Result<wgpu::TextureView, Error> {
    if !context
        .device
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        return Err(Error::Gpu(
            "16-bit linear maps require TEXTURE_FORMAT_16BIT_NORM".into(),
        ));
    }
    Ok(upload(
        context,
        size,
        wgpu::TextureFormat::Rgba16Unorm,
        bytemuck::cast_slice(pixels),
    ))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn upload_texture(context: &Context, data: &TextureData, space: ColorSpace) -> Result<wgpu::TextureView, Error> {
    match data {
        TextureData::Encoded(bytes) => {
            let pixels = gpu(image::load_from_memory(bytes))?;
            if space == ColorSpace::Linear
                && pixels.color().bits_per_pixel() > u16::from(pixels.color().channel_count()) * 8
            {
                let rgba = pixels.to_rgba16();
                return upload_rgba16(context, [rgba.width(), rgba.height()], rgba.as_raw());
            }
            let pixels = pixels.to_rgba8();
            Ok(upload(
                context,
                [pixels.width(), pixels.height()],
                texture_format(space),
                pixels.as_raw(),
            ))
        }
        TextureData::Rgba8 {
            size,
            pixels,
            color_space,
        } => {
            validate_rgba(*size, pixels)?;
            if *color_space == space {
                return Ok(upload(context, *size, texture_format(space), pixels));
            }
            let converted: Vec<u8> = pixels
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|&[r, g, b, a]| {
                    let convert = |c: u8| {
                        let norm = f32::from(c) / 255.0;
                        let mapped = match (*color_space, space) {
                            (ColorSpace::Linear, ColorSpace::Srgb) => crate::image::encode(norm),
                            (ColorSpace::Srgb, ColorSpace::Linear) => crate::image::decode(norm),
                            _ => norm,
                        };
                        crate::image::byte(mapped)
                    };
                    [convert(r), convert(g), convert(b), a]
                })
                .collect();
            Ok(upload(context, *size, texture_format(space), &converted))
        }
        TextureData::Rgba16 {
            size,
            pixels,
            color_space,
        } => {
            validate_rgba(*size, pixels)?;
            if space == ColorSpace::Linear {
                if *color_space == ColorSpace::Linear {
                    return upload_rgba16(context, *size, pixels);
                }
                let converted: Vec<u16> = pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|&[r, g, b, a]| {
                        let decode = |c: u16| {
                            let linear = crate::image::decode(f32::from(c) / f32::from(u16::MAX));
                            (linear * f32::from(u16::MAX)).round() as u16
                        };
                        [decode(r), decode(g), decode(b), a]
                    })
                    .collect();
                return upload_rgba16(context, *size, &converted);
            }
            let bytes: Vec<u8> = pixels
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|&[r, g, b, a]| {
                    let to_srgb = |c: u16| {
                        if *color_space == ColorSpace::Linear {
                            crate::image::byte(crate::image::encode(f32::from(c) / f32::from(u16::MAX)))
                        } else {
                            (c >> 8) as u8
                        }
                    };
                    [to_srgb(r), to_srgb(g), to_srgb(b), (a >> 8) as u8]
                })
                .collect();
            Ok(upload(context, *size, texture_format(space), &bytes))
        }
    }
}

pub(super) fn load_images(
    context: &Context,
    images: &BTreeMap<String, TextureData>,
    scene: &Scene,
    materials: &[Option<&Material>],
    program: &Program,
    options: &Options,
    active: &BTreeSet<String>,
) -> Result<Images, Error> {
    let mut views: BTreeMap<(String, ColorSpace), wgpu::TextureView> = BTreeMap::new();
    for (part, material) in scene.shown.iter().zip(materials) {
        for (texture, encoding, pointer) in textures(*material, program, options, active) {
            let Some(texture) = texture else { continue };
            let name = texture.image.as_str();
            let image = images.get(name).ok_or_else(|| {
                Error::Image(format!(
                    "material {}: {pointer}: no image {name}; images: {}",
                    part.material.unwrap_or_default(),
                    images.keys().cloned().collect::<Vec<_>>().join(", ")
                ))
            })?;
            if let Entry::Vacant(slot) = views.entry((name.to_owned(), encoding.color_space)) {
                slot.insert(upload_texture(context, image, encoding.color_space)?);
            }
        }
    }
    Ok(views)
}

pub(super) const fn extent([width, height]: [u32; 2]) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

pub(super) const fn texture_descriptor(
    size: [u32; 2],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: None,
        size: extent(size),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    }
}

impl TextureData {
    pub(crate) fn channel(&self, c: usize) -> Result<([u32; 2], Vec<u16>), Error> {
        match self {
            Self::Rgba8 { size, pixels, .. } => {
                validate_rgba(*size, pixels)?;
                Ok((
                    *size,
                    pixels
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|p| u16::from(p[c]) * 257)
                        .collect(),
                ))
            }
            Self::Rgba16 { size, pixels, .. } => {
                validate_rgba(*size, pixels)?;
                Ok((*size, pixels.as_chunks::<4>().0.iter().map(|p| p[c]).collect()))
            }
            Self::Encoded(bytes) => {
                let image = image::load_from_memory(bytes)
                    .map_err(|e| Error::Image(e.to_string()))?
                    .into_rgba16();
                Ok((image.dimensions().into(), image.pixels().map(|p| p[c]).collect()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use kata_model::{Sampler, registry};

    use super::*;

    #[test]
    fn a_texture_is_decoded_by_what_it_means() {
        let registry = registry();
        let format = |channel: &str| texture_format(registry.encoding(channel).color_space);
        assert_eq!(format("base"), wgpu::TextureFormat::Rgba8UnormSrgb);
        assert_eq!(format("shade"), wgpu::TextureFormat::Rgba8UnormSrgb);
        for linear in [
            "normal",
            "metallic_roughness",
            "shadow_bias",
            "face.threshold",
            "class_id",
            "studio.mine",
        ] {
            assert_eq!(format(linear), wgpu::TextureFormat::Rgba8Unorm, "{linear}");
        }
    }

    #[test]
    fn ids_are_never_interpolated_and_a_texture_may_ask_for_its_wrapping_and_filter() {
        let registry = registry();
        let smooth = TextureRef {
            sampler: Some(Sampler {
                mag_filter: Some(MagFilter::Linear),
                wrap_s: Some(Wrap::ClampToEdge),
                ..Sampler::default()
            }),
            ..TextureRef::new("a".into())
        };
        let id = sampler_descriptor(Some(&smooth), registry.encoding("class_id"));
        assert_eq!(
            (id.mag_filter, id.min_filter),
            (wgpu::FilterMode::Nearest, wgpu::FilterMode::Nearest)
        );
        let base = sampler_descriptor(Some(&smooth), registry.encoding("base"));
        assert_eq!(
            (base.mag_filter, base.address_mode_u),
            (wgpu::FilterMode::Linear, wgpu::AddressMode::ClampToEdge)
        );
        assert_eq!(base.address_mode_v, wgpu::AddressMode::Repeat);
    }
}
