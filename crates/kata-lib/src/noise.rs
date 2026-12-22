//! Deterministic 2D procedural noise and divergence-free 3D curl-noise via `fastnoise-lite`.
use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use rayon::prelude::*;

const CURL_SEED_OFFSET_Y: i32 = 1_597_334_677;
const CURL_SEED_OFFSET_Z: i32 = -704_602_925;
const CURL_DOMAIN_OFFSET_Y: [f64; 3] = [3.713_59, -4.785_31, 1.279_37];
const CURL_DOMAIN_OFFSET_Z: [f64; 3] = [-2.935_13, 1.359_17, -3.772_11];
const CURL_NOISE_EPS: f64 = 5e-3;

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

fn make_generator(
    seed: i32,
    kind: NoiseType,
    frequency: f32,
    octaves: i32,
    lacunarity: f32,
    gain: f32,
) -> FastNoiseLite {
    let mut generator = FastNoiseLite::with_seed(seed);
    generator.set_noise_type(Some(kind));
    generator.set_frequency(Some(frequency));
    if octaves > 1 {
        generator.set_fractal_type(Some(FractalType::FBm));
        generator.set_fractal_octaves(Some(octaves));
        generator.set_fractal_lacunarity(Some(lacunarity));
        generator.set_fractal_gain(Some(gain));
    } else {
        generator.set_fractal_type(Some(FractalType::None));
    }
    generator
}

/// Divergence-free 3D curl-noise field backed by three decorrelated `fastnoise-lite` scalar potentials.
pub struct CurlNoise3D {
    psi_x: FastNoiseLite,
    psi_y: FastNoiseLite,
    psi_z: FastNoiseLite,
    frequency: f64,
    eps: f64,
    inv_scale: f64,
}

impl CurlNoise3D {
    /// Construct a deterministic 3D curl-noise field.
    pub fn new(
        seed: i32,
        frequency: f32,
        octaves: i32,
        lacunarity: f32,
        gain: f32,
        kind: &str,
    ) -> Result<Self, String> {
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
        let noise_type = parse_kind(kind)?;
        // Evaluate potentials in scaled noise space (frequency = 1.0) with fixed noise-space eps so
        // finite-difference curl never aliases at high frequencies.
        let eps = CURL_NOISE_EPS;
        let inv_scale = 1.0 / (2.0 * eps);
        Ok(Self {
            psi_x: make_generator(seed, noise_type, 1.0, octaves, lacunarity, gain),
            psi_y: make_generator(
                seed.wrapping_add(CURL_SEED_OFFSET_Y),
                noise_type,
                1.0,
                octaves,
                lacunarity,
                gain,
            ),
            psi_z: make_generator(
                seed.wrapping_add(CURL_SEED_OFFSET_Z),
                noise_type,
                1.0,
                octaves,
                lacunarity,
                gain,
            ),
            frequency: f64::from(frequency),
            eps,
            inv_scale,
        })
    }

    #[allow(clippy::cast_possible_truncation)]
    fn sample_component(noise: &FastNoiseLite, q: [f64; 3], offset: [f64; 3]) -> f64 {
        f64::from(noise.get_noise_3d(
            (q[0] + offset[0]) as f32,
            (q[1] + offset[1]) as f32,
            (q[2] + offset[2]) as f32,
        ))
    }

    /// Evaluate the divergence-free 3D curl vector `(dPsi_z/dy - dPsi_y/dz, dPsi_x/dz - dPsi_z/dx, dPsi_y/dx - dPsi_x/dy)`.
    #[allow(clippy::similar_names)]
    #[must_use]
    pub fn sample(&self, p: [f64; 3]) -> [f64; 3] {
        if !p.iter().all(|c| c.is_finite()) {
            return [0.0; 3];
        }
        let q = [p[0] * self.frequency, p[1] * self.frequency, p[2] * self.frequency];
        let h = self.eps;
        let d_pz_dy = Self::sample_component(&self.psi_z, [q[0], q[1] + h, q[2]], CURL_DOMAIN_OFFSET_Z)
            - Self::sample_component(&self.psi_z, [q[0], q[1] - h, q[2]], CURL_DOMAIN_OFFSET_Z);
        let d_py_dz = Self::sample_component(&self.psi_y, [q[0], q[1], q[2] + h], CURL_DOMAIN_OFFSET_Y)
            - Self::sample_component(&self.psi_y, [q[0], q[1], q[2] - h], CURL_DOMAIN_OFFSET_Y);

        let d_px_dz = Self::sample_component(&self.psi_x, [q[0], q[1], q[2] + h], [0.0; 3])
            - Self::sample_component(&self.psi_x, [q[0], q[1], q[2] - h], [0.0; 3]);
        let d_pz_dx = Self::sample_component(&self.psi_z, [q[0] + h, q[1], q[2]], CURL_DOMAIN_OFFSET_Z)
            - Self::sample_component(&self.psi_z, [q[0] - h, q[1], q[2]], CURL_DOMAIN_OFFSET_Z);

        let d_py_dx = Self::sample_component(&self.psi_y, [q[0] + h, q[1], q[2]], CURL_DOMAIN_OFFSET_Y)
            - Self::sample_component(&self.psi_y, [q[0] - h, q[1], q[2]], CURL_DOMAIN_OFFSET_Y);
        let d_px_dy = Self::sample_component(&self.psi_x, [q[0], q[1] + h, q[2]], [0.0; 3])
            - Self::sample_component(&self.psi_x, [q[0], q[1] - h, q[2]], [0.0; 3]);

        let out = [
            (d_pz_dy - d_py_dz) * self.inv_scale,
            (d_px_dz - d_pz_dx) * self.inv_scale,
            (d_py_dx - d_px_dy) * self.inv_scale,
        ];
        if out.iter().all(|c| c.is_finite()) {
            out
        } else {
            [0.0; 3]
        }
    }
}

/// Evaluate deterministic divergence-free 3D curl-noise at a batch of 3D positions.
#[allow(clippy::cast_possible_truncation)]
pub fn curl_noise_3d(
    points: &[[f32; 3]],
    kind: &str,
    seed: i32,
    frequency: f32,
    octaves: i32,
    lacunarity: f32,
    gain: f32,
) -> Result<Vec<[f32; 3]>, String> {
    if let Some((idx, _)) = points
        .iter()
        .enumerate()
        .find(|(_, p)| !p.iter().all(|c| c.is_finite()))
    {
        return Err(format!("points[{idx}] must be finite"));
    }
    let field = CurlNoise3D::new(seed, frequency, octaves, lacunarity, gain, kind)?;
    let out: Vec<[f32; 3]> = points
        .par_iter()
        .map(|&p| {
            let v = field.sample([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
            [v[0] as f32, v[1] as f32, v[2] as f32]
        })
        .collect();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{CurlNoise3D, curl_noise_3d, noise_2d};

    #[test]
    fn curl_noise_is_deterministic_finite_and_divergence_free() {
        let field = CurlNoise3D::new(17, 2.5, 2, 2.0, 0.5, "perlin").expect("valid curl field");
        let h = 2e-3_f64;
        let samples = [
            [0.13, -0.27, 0.41],
            [-0.52, 0.31, -0.19],
            [0.77, 0.08, -0.64],
            [0.0, 0.0, 0.0],
        ];
        let mut max_div = 0.0_f64;
        let mut max_mag = 0.0_f64;
        for &p in &samples {
            let v = field.sample(p);
            assert!(v.iter().all(|c| c.is_finite()));
            let mag = v[2].mul_add(v[2], v[1].mul_add(v[1], v[0] * v[0])).sqrt();
            max_mag = max_mag.max(mag);
            let dvx_dx =
                (field.sample([p[0] + h, p[1], p[2]])[0] - field.sample([p[0] - h, p[1], p[2]])[0]) / (2.0 * h);
            let dvy_dy =
                (field.sample([p[0], p[1] + h, p[2]])[1] - field.sample([p[0], p[1] - h, p[2]])[1]) / (2.0 * h);
            let dvz_dz =
                (field.sample([p[0], p[1], p[2] + h])[2] - field.sample([p[0], p[1], p[2] - h])[2]) / (2.0 * h);
            let div = (dvx_dx + dvy_dy + dvz_dz).abs();
            max_div = max_div.max(div);
        }
        assert!(max_mag > 0.1, "curl field should be non-trivial, got max_mag={max_mag}");
        assert!(
            max_div < 2e-2 * max_mag.max(1.0),
            "curl field divergence too large: max_div={max_div}, max_mag={max_mag}"
        );

        let pts = [[0.1_f32, 0.2, 0.3], [-0.4, 0.5, -0.6]];
        let a = curl_noise_3d(&pts, "simplex", 42, 3.0, 2, 2.0, 0.5).expect("a");
        let b = curl_noise_3d(&pts, "simplex", 42, 3.0, 2, 2.0, 0.5).expect("b");
        let c = curl_noise_3d(&pts, "simplex", 99, 3.0, 2, 2.0, 0.5).expect("c");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(curl_noise_3d(&[[f32::NAN, 0.0, 0.0]], "simplex", 0, 1.0, 1, 2.0, 0.5).is_err());
    }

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
