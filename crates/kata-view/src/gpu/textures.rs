use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use kata_image::DecodedPixels;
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

pub(super) const fn mip_levels(size: [u32; 2]) -> u32 {
    let max_dim = if size[0] > size[1] { size[0] } else { size[1] };
    if max_dim <= 1 { 1 } else { max_dim.bit_width() }
}

fn downsample_axis(src: &[[f32; 4]], width: usize, height: usize) -> (Vec<[f32; 4]>, usize, usize) {
    let nw = (width / 2).max(1);
    let nh = (height / 2).max(1);
    let mut horiz = vec![[0.0f32; 4]; nw * height];
    for y in 0..height {
        let row = &src[y * width..(y + 1) * width];
        let out = &mut horiz[y * nw..(y + 1) * nw];
        if width == 1 {
            out[0] = row[0];
        } else if width.is_multiple_of(2) {
            for (x, dst) in out.iter_mut().enumerate() {
                let a = row[2 * x];
                let b = row[2 * x + 1];
                for c in 0..4 {
                    dst[c] = f32::midpoint(a[c], b[c]);
                }
            }
        } else {
            #[allow(clippy::cast_precision_loss)]
            let inv_w = 1.0 / width as f32;
            #[allow(clippy::cast_precision_loss)]
            let w_mid = nw as f32 * inv_w;
            for (x, dst) in out.iter_mut().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let w0 = (nw - x) as f32 * inv_w;
                #[allow(clippy::cast_precision_loss)]
                let w2 = (x + 1) as f32 * inv_w;
                let (a, b, c_px) = (row[2 * x], row[2 * x + 1], row[2 * x + 2]);
                for c in 0..4 {
                    dst[c] = w2.mul_add(c_px[c], w_mid.mul_add(b[c], w0 * a[c]));
                }
            }
        }
    }
    let mut out = vec![[0.0f32; 4]; nw * nh];
    if height == 1 {
        out.copy_from_slice(&horiz);
    } else if height.is_multiple_of(2) {
        for y in 0..nh {
            let r0 = &horiz[(2 * y) * nw..(2 * y + 1) * nw];
            let r1 = &horiz[(2 * y + 1) * nw..(2 * y + 2) * nw];
            let dst = &mut out[y * nw..(y + 1) * nw];
            for x in 0..nw {
                for c in 0..4 {
                    dst[x][c] = f32::midpoint(r0[x][c], r1[x][c]);
                }
            }
        }
    } else {
        #[allow(clippy::cast_precision_loss)]
        let inv_h = 1.0 / height as f32;
        #[allow(clippy::cast_precision_loss)]
        let w_mid = nh as f32 * inv_h;
        for y in 0..nh {
            #[allow(clippy::cast_precision_loss)]
            let w0 = (nh - y) as f32 * inv_h;
            #[allow(clippy::cast_precision_loss)]
            let w2 = (y + 1) as f32 * inv_h;
            let r0 = &horiz[(2 * y) * nw..(2 * y + 1) * nw];
            let r1 = &horiz[(2 * y + 1) * nw..(2 * y + 2) * nw];
            let r2 = &horiz[(2 * y + 2) * nw..(2 * y + 3) * nw];
            let dst = &mut out[y * nw..(y + 1) * nw];
            for x in 0..nw {
                for c in 0..4 {
                    dst[x][c] = w2.mul_add(r2[x][c], w_mid.mul_add(r1[x][c], w0 * r0[x][c]));
                }
            }
        }
    }
    (out, nw, nh)
}

fn mip_chain_rgba8(size: [u32; 2], space: ColorSpace, base_pixels: &[u8]) -> (u32, Vec<u8>) {
    let mips = mip_levels(size);
    if mips <= 1 {
        return (1, base_pixels.to_vec());
    }
    let srgb_lut: [f32; 256] = std::array::from_fn(|i| {
        #[allow(clippy::cast_precision_loss)]
        let norm = i as f32 / 255.0;
        if space == ColorSpace::Srgb {
            crate::image::decode(norm)
        } else {
            norm
        }
    });
    let mut current: Vec<[f32; 4]> = base_pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[r, g, b, a]| {
            [
                srgb_lut[usize::from(r)],
                srgb_lut[usize::from(g)],
                srgb_lut[usize::from(b)],
                f32::from(a) / 255.0,
            ]
        })
        .collect();
    let mut bytes = Vec::with_capacity(base_pixels.len() * 4 / 3 + 16);
    bytes.extend_from_slice(base_pixels);
    let (mut w, mut h) = (size[0] as usize, size[1] as usize);
    for _ in 1..mips {
        let (next, nw, nh) = downsample_axis(&current, w, h);
        for &[r, g, b, a] in &next {
            let map = |v: f32| {
                if space == ColorSpace::Srgb {
                    crate::image::byte(crate::image::encode(v))
                } else {
                    crate::image::byte(v)
                }
            };
            bytes.extend_from_slice(&[map(r), map(g), map(b), crate::image::byte(a)]);
        }
        current = next;
        w = nw;
        h = nh;
    }
    (mips, bytes)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn mip_chain_rgba16(size: [u32; 2], base_pixels: &[u16]) -> (u32, Vec<u16>) {
    let mips = mip_levels(size);
    if mips <= 1 {
        return (1, base_pixels.to_vec());
    }
    let inv = 1.0 / f32::from(u16::MAX);
    let mut current: Vec<[f32; 4]> = base_pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[r, g, b, a]| {
            [
                f32::from(r) * inv,
                f32::from(g) * inv,
                f32::from(b) * inv,
                f32::from(a) * inv,
            ]
        })
        .collect();
    let mut samples = Vec::with_capacity(base_pixels.len() * 4 / 3 + 16);
    samples.extend_from_slice(base_pixels);
    let (mut w, mut h) = (size[0] as usize, size[1] as usize);
    let max_u16 = f32::from(u16::MAX);
    for _ in 1..mips {
        let (next, nw, nh) = downsample_axis(&current, w, h);
        for px in &next {
            for &ch in px {
                samples.push((ch.clamp(0.0, 1.0) * max_u16).round() as u16);
            }
        }
        current = next;
        w = nw;
        h = nh;
    }
    (mips, samples)
}

pub(super) fn upload(context: &Context, size: [u32; 2], format: wgpu::TextureFormat, rgba: &[u8]) -> wgpu::TextureView {
    upload_mips(context, size, 1, format, rgba)
}

fn upload_mips(
    context: &Context,
    size: [u32; 2],
    mips: u32,
    format: wgpu::TextureFormat,
    data: &[u8],
) -> wgpu::TextureView {
    let mut desc = texture_descriptor(size, format, wgpu::TextureUsages::TEXTURE_BINDING);
    desc.mip_level_count = mips;
    context
        .device
        .create_texture_with_data(&context.queue, &desc, TextureDataOrder::LayerMajor, data)
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn upload_rgba8(
    context: &Context,
    size: [u32; 2],
    space: ColorSpace,
    rgba: &[u8],
    mipmapped: bool,
) -> wgpu::TextureView {
    if !mipmapped {
        return upload(context, size, texture_format(space), rgba);
    }
    let (mips, chain) = mip_chain_rgba8(size, space, rgba);
    upload_mips(context, size, mips, texture_format(space), &chain)
}

pub(super) const fn address(wrap: Option<Wrap>) -> wgpu::AddressMode {
    match wrap {
        Some(Wrap::ClampToEdge) => wgpu::AddressMode::ClampToEdge,
        Some(Wrap::MirroredRepeat) => wgpu::AddressMode::MirrorRepeat,
        Some(Wrap::Repeat) | None => wgpu::AddressMode::Repeat,
    }
}

pub(super) fn wants_mipmaps(texture: Option<&TextureBinding>, encoding: Encoding) -> bool {
    if !encoding.mipmaps || encoding.sampling == Sampling::Nearest {
        return false;
    }
    !matches!(
        texture.and_then(|t| t.sampler).and_then(|s| s.min_filter),
        Some(MinFilter::Nearest | MinFilter::Linear)
    )
}

/// Deduplication key for pooled texture samplers (filter + address modes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct SamplerKey {
    pub address_mode_u: wgpu::AddressMode,
    pub address_mode_v: wgpu::AddressMode,
    pub mag_filter: wgpu::FilterMode,
    pub min_filter: wgpu::FilterMode,
    pub mipmap_filter: wgpu::MipmapFilterMode,
}

impl SamplerKey {
    pub(super) fn descriptor(self) -> wgpu::SamplerDescriptor<'static> {
        wgpu::SamplerDescriptor {
            address_mode_u: self.address_mode_u,
            address_mode_v: self.address_mode_v,
            mag_filter: self.mag_filter,
            min_filter: self.min_filter,
            mipmap_filter: self.mipmap_filter,
            ..Default::default()
        }
    }
}

/// The deduplicated sampler key a texture asks for; a channel that must not be interpolated is nearest whatever it asks.
pub(super) fn sampler_key(texture: Option<&TextureBinding>, encoding: Encoding) -> SamplerKey {
    let asked = texture.and_then(|texture| texture.sampler).unwrap_or_default();
    let nearest = encoding.sampling == Sampling::Nearest;
    let filter = |is_nearest: bool| {
        if is_nearest || nearest {
            wgpu::FilterMode::Nearest
        } else {
            wgpu::FilterMode::Linear
        }
    };
    let mipmap_filter = if nearest || !encoding.mipmaps {
        wgpu::MipmapFilterMode::Nearest
    } else {
        match asked.min_filter {
            Some(
                MinFilter::Nearest
                | MinFilter::Linear
                | MinFilter::NearestMipmapNearest
                | MinFilter::LinearMipmapNearest,
            ) => wgpu::MipmapFilterMode::Nearest,
            Some(MinFilter::NearestMipmapLinear | MinFilter::LinearMipmapLinear) | None => {
                wgpu::MipmapFilterMode::Linear
            }
        }
    };
    let address_mode = |wrap: Option<Wrap>| {
        if encoding.clamp {
            wgpu::AddressMode::ClampToEdge
        } else {
            address(wrap)
        }
    };
    SamplerKey {
        address_mode_u: address_mode(asked.wrap_s),
        address_mode_v: address_mode(asked.wrap_t),
        mag_filter: filter(asked.mag_filter == Some(MagFilter::Nearest)),
        min_filter: filter(matches!(
            asked.min_filter,
            Some(MinFilter::Nearest | MinFilter::NearestMipmapNearest | MinFilter::NearestMipmapLinear)
        )),
        mipmap_filter,
    }
}

/// The sampler a texture asks for; a channel that must not be interpolated is nearest whatever it asks.
pub(super) fn sampler_descriptor(
    texture: Option<&TextureBinding>,
    encoding: Encoding,
) -> wgpu::SamplerDescriptor<'static> {
    sampler_key(texture, encoding).descriptor()
}

/// Every texture a part samples: base colour, opacity, then each active program input, with its encoding.
pub(super) fn textures<'a>(
    material: Option<&'a StructuredMaterial>,
    program: &Program,
    active: &BTreeSet<String>,
) -> Vec<(Option<&'a TextureBinding>, Encoding, String)> {
    let base = material.and_then(|m| m.surface.base_color_texture.as_ref());
    let base_encoding = Encoding {
        color_space: ColorSpace::Srgb,
        sampling: Sampling::Linear,
        mipmaps: true,
        clamp: false,
    };
    let opacity = material.and_then(|m| m.surface.opacity_texture.as_ref());
    let opacity_encoding = Encoding {
        color_space: ColorSpace::Linear,
        sampling: Sampling::Linear,
        mipmaps: true,
        clamp: false,
    };
    let mut list = vec![
        (base, base_encoding, "open_pbr.base_color".to_owned()),
        (opacity, opacity_encoding, "open_pbr.geometry_opacity".to_owned()),
    ];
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

pub(super) type Images = BTreeMap<(String, ColorSpace, bool), wgpu::TextureView>;

fn upload_rgba16(
    context: &Context,
    size: [u32; 2],
    pixels: &[u16],
    mipmapped: bool,
) -> Result<wgpu::TextureView, Error> {
    if !context
        .device
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        return Err(Error::Gpu(
            "16-bit linear maps require TEXTURE_FORMAT_16BIT_NORM".into(),
        ));
    }
    if !mipmapped {
        return Ok(upload(
            context,
            size,
            wgpu::TextureFormat::Rgba16Unorm,
            bytemuck::cast_slice(pixels),
        ));
    }
    let (mips, chain) = mip_chain_rgba16(size, pixels);
    Ok(upload_mips(
        context,
        size,
        mips,
        wgpu::TextureFormat::Rgba16Unorm,
        bytemuck::cast_slice(&chain),
    ))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn upload_texture(
    context: &Context,
    data: &TextureData,
    space: ColorSpace,
    mipmapped: bool,
) -> Result<wgpu::TextureView, Error> {
    match data {
        TextureData::Encoded(bytes) => {
            let (size, pixels) = gpu(kata_image::decode_for_gpu(bytes, space == ColorSpace::Linear))?;
            match pixels {
                DecodedPixels::U16(raw) => upload_rgba16(context, size, &raw, mipmapped),
                DecodedPixels::U8(raw) => Ok(upload_rgba8(context, size, space, &raw, mipmapped)),
            }
        }
        TextureData::Rgba8 {
            size,
            pixels,
            color_space,
        } => {
            validate_rgba(*size, pixels)?;
            if *color_space == space {
                return Ok(upload_rgba8(context, *size, space, pixels, mipmapped));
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
            Ok(upload_rgba8(context, *size, space, &converted, mipmapped))
        }
        TextureData::Rgba16 {
            size,
            pixels,
            color_space,
        } => {
            validate_rgba(*size, pixels)?;
            if space == ColorSpace::Linear {
                if *color_space == ColorSpace::Linear {
                    return upload_rgba16(context, *size, pixels, mipmapped);
                }
                let converted: Vec<u16> = pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|&[r, g, b, a]| [decode16(r), decode16(g), decode16(b), a])
                    .collect();
                return upload_rgba16(context, *size, &converted, mipmapped);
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
            Ok(upload_rgba8(context, *size, space, &bytes, mipmapped))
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
    let mut views: Images = BTreeMap::new();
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
            let mipmapped = wants_mipmaps(Some(texture), encoding);
            if let Entry::Vacant(slot) = views.entry((name.to_owned(), encoding.color_space, mipmapped)) {
                slot.insert(upload_texture(context, image, encoding.color_space, mipmapped)?);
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
                mipmaps: true,
                clamp: false,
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
                mipmaps: true,
                clamp: false,
            },
        );
        assert_eq!(
            (linear.mag_filter, linear.address_mode_u),
            (wgpu::FilterMode::Linear, wgpu::AddressMode::ClampToEdge)
        );
        assert_eq!(linear.address_mode_v, wgpu::AddressMode::Repeat);
        assert_eq!(linear.mipmap_filter, wgpu::MipmapFilterMode::Linear);
        assert!(wants_mipmaps(
            Some(&smooth),
            Encoding {
                color_space: ColorSpace::Srgb,
                sampling: Sampling::Linear,
                mipmaps: true,
                clamp: false,
            }
        ));
        assert!(!wants_mipmaps(
            Some(&smooth),
            Encoding {
                color_space: ColorSpace::Linear,
                sampling: Sampling::Nearest,
                mipmaps: true,
                clamp: false,
            }
        ));

        let non_mip = TextureBinding {
            sampler: Some(Sampler {
                min_filter: Some(MinFilter::Linear),
                ..Sampler::default()
            }),
            ..smooth
        };
        let clamped = sampler_descriptor(
            Some(&non_mip),
            Encoding {
                color_space: ColorSpace::Srgb,
                sampling: Sampling::Linear,
                mipmaps: true,
                clamp: false,
            },
        );
        assert!(!wants_mipmaps(
            Some(&non_mip),
            Encoding {
                color_space: ColorSpace::Srgb,
                sampling: Sampling::Linear,
                mipmaps: true,
                clamp: false,
            }
        ));
        assert_eq!(clamped.mipmap_filter, wgpu::MipmapFilterMode::Nearest);
    }

    #[test]
    fn lut_encoding_skips_mipmaps_and_forces_clamp_to_edge() {
        let wrapping = TextureBinding {
            image: "image/lut".into(),
            tex_coord: 0,
            sampler: Some(Sampler {
                mag_filter: Some(MagFilter::Linear),
                wrap_s: Some(Wrap::Repeat),
                wrap_t: Some(Wrap::Repeat),
                ..Sampler::default()
            }),
            component: None,
            scale: None,
            offset: None,
            factor: None,
            transform: None,
        };
        let lut_encoding = Encoding {
            color_space: ColorSpace::Srgb,
            sampling: Sampling::Linear,
            mipmaps: false,
            clamp: true,
        };
        assert!(!wants_mipmaps(Some(&wrapping), lut_encoding));
        let lut_sampler = sampler_descriptor(Some(&wrapping), lut_encoding);
        assert_eq!(
            (
                lut_sampler.address_mode_u,
                lut_sampler.address_mode_v,
                lut_sampler.mipmap_filter
            ),
            (
                wgpu::AddressMode::ClampToEdge,
                wgpu::AddressMode::ClampToEdge,
                wgpu::MipmapFilterMode::Nearest
            )
        );
    }

    #[test]
    fn mip_chain_preserves_srgb_linear_energy_and_handles_odd_dimensions() {
        assert_eq!(mip_levels([1, 1]), 1);
        assert_eq!(mip_levels([8, 4]), 4);
        assert_eq!(mip_levels([5, 3]), 3);

        // 2x2 black/white sRGB checkerboard has linear average 0.5 -> sRGB ~188, not naive 128.
        let checker = [0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255];
        let (levels, chain) = mip_chain_rgba8([2, 2], ColorSpace::Srgb, &checker);
        assert_eq!(levels, 2);
        assert_eq!(chain.len(), (4 + 1) * 4);
        let mip1 = &chain[16..20];
        assert!((i32::from(mip1[0]) - 188).abs() <= 1, "expected sRGB 188, got {mip1:?}");
        assert_eq!(mip1[3], 255);

        // 5x3 constant texture stays constant across all odd-sized mip levels.
        let odd_pixels = [64u8, 128, 200, 180].repeat(5 * 3);
        let (odd_levels, odd_chain) = mip_chain_rgba8([5, 3], ColorSpace::Linear, &odd_pixels);
        assert_eq!(odd_levels, 3);
        // 5x3 + 2x1 + 1x1 = 18 pixels.
        assert_eq!(odd_chain.len(), 18 * 4);
        let tail = &odd_chain[17 * 4..];
        for (&got, &want) in tail.iter().zip(&[64u8, 128, 200, 180]) {
            assert!((i32::from(got) - i32::from(want)).abs() <= 1, "{tail:?}");
        }
    }
}
