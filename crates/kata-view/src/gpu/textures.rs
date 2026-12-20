use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use kata_model::{ColorSpace, Column, MagFilter, MinFilter, Wrap};
use wgpu::util::{DeviceExt, TextureDataOrder};

use super::context::{Context, gpu};
use crate::Error;
use crate::image::{decode16, validate_rgba};
use crate::material::{Encoding, Sampling, StructuredMaterial, TextureBinding, bind};
use crate::program::Program;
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
pub(super) fn sampler_descriptor(
    texture: Option<&TextureBinding>,
    encoding: Encoding,
) -> wgpu::SamplerDescriptor<'static> {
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

/// Every texture a part samples: its base colour, then each active program input, with its encoding.
pub(super) fn textures<'a>(
    material: Option<&'a StructuredMaterial>,
    program: &Program,
    active: &BTreeSet<String>,
) -> Vec<(Option<&'a TextureBinding>, Encoding, String)> {
    let base = material.and_then(|m| m.surface.base_color_texture.as_ref());
    let base_encoding = Encoding {
        color_space: ColorSpace::Srgb,
        sampling: Sampling::Linear,
    };
    let mut list = vec![(base, base_encoding, "open_pbr.base_color".to_owned())];
    list.extend(
        program
            .manifest
            .inputs
            .iter()
            .filter(|(name, _)| active.contains(*name))
            .map(|(_, input)| {
                (
                    bind(input, material).texture,
                    Program::encoding(input),
                    input.path.clone(),
                )
            }),
    );
    list
}

pub(super) type Images = BTreeMap<(String, ColorSpace), wgpu::TextureView>;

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
                    .flat_map(|&[r, g, b, a]| [decode16(r), decode16(g), decode16(b), a])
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
    materials: &[Option<&StructuredMaterial>],
    program: &Program,
    active: &BTreeSet<String>,
) -> Result<Images, Error> {
    let mut views: BTreeMap<(String, ColorSpace), wgpu::TextureView> = BTreeMap::new();
    for (part, material) in scene.shown.iter().zip(materials) {
        for (texture, encoding, pointer) in textures(*material, program, active) {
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

#[cfg(test)]
mod tests {
    use kata_model::Sampler;

    use super::*;

    #[test]
    fn nearest_encoding_overrides_texture_sampler_and_linear_honors_sampler() {
        let smooth = TextureBinding {
            image: "image/a".into(),
            tex_coord: 0,
            sampler: Some(Sampler {
                mag_filter: Some(MagFilter::Linear),
                wrap_s: Some(Wrap::ClampToEdge),
                ..Sampler::default()
            }),
            component: None,
            scale: None,
            offset: None,
            factor: None,
            transform: None,
        };
        let nearest = sampler_descriptor(
            Some(&smooth),
            Encoding {
                color_space: ColorSpace::Linear,
                sampling: Sampling::Nearest,
            },
        );
        assert_eq!(
            (nearest.mag_filter, nearest.min_filter),
            (wgpu::FilterMode::Nearest, wgpu::FilterMode::Nearest)
        );
        let linear = sampler_descriptor(
            Some(&smooth),
            Encoding {
                color_space: ColorSpace::Srgb,
                sampling: Sampling::Linear,
            },
        );
        assert_eq!(
            (linear.mag_filter, linear.address_mode_u),
            (wgpu::FilterMode::Linear, wgpu::AddressMode::ClampToEdge)
        );
        assert_eq!(linear.address_mode_v, wgpu::AddressMode::Repeat);
    }
}
