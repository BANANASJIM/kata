//! Deterministic 2D procedural noise via `fastnoise-lite`.
use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use rayon::prelude::*;

fn parse_kind(kind: &str) -> Result<NoiseType, String> {
    match kind {
        "simplex" => Ok(NoiseType::OpenSimplex2),
        "perlin" => Ok(NoiseType::Perlin),
        "cellular" => Ok(NoiseType::Cellular),
        "value" => Ok(NoiseType::Value),
        other => Err(format!(
            "unknown noise kind {other:?}; choose 'simplex', 'perlin', 'cellular' or 'value'"
        )),
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn sample_coord(index: usize, inv_extent: f64, scale: f64, offset: f64) -> f32 {
    (((index as f64) + 0.5) * inv_extent).mul_add(scale, offset) as f32
}

/// Generate a `(height * width)` row-major `f32` noise grid normalized to `[0.0, 1.0]`.
#[allow(clippy::too_many_arguments)]
pub fn noise_2d(
    width: u32,
    height: u32,
    kind: &str,
    seed: i32,
    frequency: f32,
    octaves: i32,
    lacunarity: f32,
    gain: f32,
    scale_x: f32,
    scale_y: f32,
    offset_x: f32,
    offset_y: f32,
) -> Result<Vec<f32>, String> {
    if width == 0 || height == 0 {
        return Err("width and height must be positive".to_owned());
    }
    if !frequency.is_finite() || frequency <= 0.0 {
        return Err("frequency must be finite and positive".to_owned());
    }
    if octaves < 1 {
        return Err("octaves must be at least 1".to_owned());
    }
    if !lacunarity.is_finite() || lacunarity <= 0.0 {
        return Err("lacunarity must be finite and positive".to_owned());
    }
    if !gain.is_finite() || gain < 0.0 {
        return Err("gain must be finite and nonnegative".to_owned());
    }
    if !(scale_x.is_finite() && scale_y.is_finite() && offset_x.is_finite() && offset_y.is_finite()) {
        return Err("scale and offset must be finite".to_owned());
    }
    let noise_type = parse_kind(kind)?;
    let width_usize = width as usize;
    let height_usize = height as usize;
    let total = width_usize
        .checked_mul(height_usize)
        .ok_or_else(|| "noise dimensions overflow".to_owned())?;

    let mut generator = FastNoiseLite::with_seed(seed);
    generator.set_noise_type(Some(noise_type));
    generator.set_frequency(Some(frequency));
    if octaves > 1 {
        generator.set_fractal_type(Some(FractalType::FBm));
        generator.set_fractal_octaves(Some(octaves));
        generator.set_fractal_lacunarity(Some(lacunarity));
        generator.set_fractal_gain(Some(gain));
    } else {
        generator.set_fractal_type(Some(FractalType::None));
    }

    let inv_w = 1.0 / f64::from(width);
    let inv_h = 1.0 / f64::from(height);
    let sx = f64::from(scale_x);
    let sy = f64::from(scale_y);
    let ox = f64::from(offset_x);
    let oy = f64::from(offset_y);

    let mut out = vec![0.0_f32; total];
    out.par_chunks_exact_mut(width_usize)
        .enumerate()
        .for_each(|(row, slice)| {
            let coord_y = sample_coord(row, inv_h, sy, oy);
            for (col, slot) in slice.iter_mut().enumerate() {
                let coord_x = sample_coord(col, inv_w, sx, ox);
                let raw = generator.get_noise_2d(coord_x, coord_y);
                *slot = raw.mul_add(0.5, 0.5).clamp(0.0, 1.0);
            }
        });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::noise_2d;

    #[test]
    fn all_kinds_produce_bounded_varying_values() {
        for kind in ["simplex", "perlin", "cellular", "value"] {
            let values = noise_2d(32, 24, kind, 42, 4.0, 1, 2.0, 0.5, 1.0, 1.0, 0.0, 0.0).expect("valid noise");
            assert_eq!(values.len(), 32 * 24);
            let mut low = f32::INFINITY;
            let mut high = f32::NEG_INFINITY;
            for &value in &values {
                assert!(value.is_finite() && (0.0..=1.0).contains(&value), "{kind}: {value}");
                low = low.min(value);
                high = high.max(value);
            }
            assert!(high - low > 0.05, "{kind} had near-constant output");
        }
    }

    #[test]
    fn determinism_seed_and_octaves() {
        let first = noise_2d(16, 16, "simplex", 7, 4.0, 1, 2.0, 0.5, 1.0, 1.0, 0.0, 0.0).expect("first");
        let second = noise_2d(16, 16, "simplex", 7, 4.0, 1, 2.0, 0.5, 1.0, 1.0, 0.0, 0.0).expect("second");
        let seeded = noise_2d(16, 16, "simplex", 99, 4.0, 1, 2.0, 0.5, 1.0, 1.0, 0.0, 0.0).expect("seeded");
        let fbm = noise_2d(16, 16, "simplex", 7, 4.0, 4, 2.0, 0.5, 1.0, 1.0, 0.0, 0.0).expect("fbm");
        assert_eq!(first, second);
        assert_ne!(first, seeded);
        assert_ne!(first, fbm);
    }

    #[test]
    fn rejects_invalid_parameters() {
        assert!(noise_2d(0, 8, "simplex", 0, 4.0, 1, 2.0, 0.5, 1.0, 1.0, 0.0, 0.0).is_err());
        assert!(noise_2d(8, 8, "bogus", 0, 4.0, 1, 2.0, 0.5, 1.0, 1.0, 0.0, 0.0).is_err());
        assert!(noise_2d(8, 8, "simplex", 0, 0.0, 1, 2.0, 0.5, 1.0, 1.0, 0.0, 0.0).is_err());
        assert!(noise_2d(8, 8, "simplex", 0, 4.0, 0, 2.0, 0.5, 1.0, 1.0, 0.0, 0.0).is_err());
    }
}
