//! Deterministic 2D procedural noise (`fastnoise-lite`) and C2-smooth RMS-normalized divergence-free 3D curl-noise.
use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use rayon::prelude::*;

const CURL_SEED_OFFSET_Y: i32 = 1_597_334_677;
const CURL_SEED_OFFSET_Z: i32 = -704_602_925;
const CURL_OCTAVE_SEED_STEP: i32 = 101_390_422;
const CURL_DOMAIN_OFFSET_Y: [f64; 3] = [3.713_59, -4.785_31, 1.279_37];
const CURL_DOMAIN_OFFSET_Z: [f64; 3] = [-2.935_13, 1.359_17, -3.772_11];
const CURL_FD_EPS: f64 = 5e-3;

// 12 unit-length 3D lattice edge gradients (Perlin 2002).
const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const GRAD3: [[f64; 3]; 12] = [
    [INV_SQRT_2, INV_SQRT_2, 0.0],
    [-INV_SQRT_2, INV_SQRT_2, 0.0],
    [INV_SQRT_2, -INV_SQRT_2, 0.0],
    [-INV_SQRT_2, -INV_SQRT_2, 0.0],
    [INV_SQRT_2, 0.0, INV_SQRT_2],
    [-INV_SQRT_2, 0.0, INV_SQRT_2],
    [INV_SQRT_2, 0.0, -INV_SQRT_2],
    [-INV_SQRT_2, 0.0, -INV_SQRT_2],
    [0.0, INV_SQRT_2, INV_SQRT_2],
    [0.0, -INV_SQRT_2, INV_SQRT_2],
    [0.0, INV_SQRT_2, -INV_SQRT_2],
    [0.0, -INV_SQRT_2, -INV_SQRT_2],
];

// Single-octave RMS of `||curl(Psi)||` in noise-space for each potential kind, so `CurlNoise3D::sample`
// yields unit RMS magnitude (`rms(||v||) == 1.0`) and callers' `*_amplitude_m` genuinely match meters.
const PERLIN_CURL_RMS_1OCT: f64 = 1.225;
const SIMPLEX_CURL_RMS_1OCT: f64 = 0.039_56;
const VALUE_CURL_RMS_1OCT: f64 = 1.623;
const CELLULAR_CURL_RMS_1OCT: f64 = 1.505;

fn parse_kind(kind: &str) -> Result<NoiseType, String> {
    match kind {
        "simplex" => Ok(NoiseType::OpenSimplex2),
        "perlin" => Ok(NoiseType::Perlin),
        "cellular" => Ok(NoiseType::Cellular),
        "value" => Ok(NoiseType::Value),
        other => Err(format!(
            "unknown noise kind {other:?}; choose 'perlin', 'simplex', 'cellular' or 'value'"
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

#[inline]
#[allow(clippy::cast_sign_loss)]
fn grad3_at(cx: i32, cy: i32, cz: i32, seed: i32) -> [f64; 3] {
    let mut h = (i64::from(cx).cast_unsigned()).wrapping_mul(0x9E37_79B1_85EB_CA87)
        ^ (i64::from(cy).cast_unsigned()).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (i64::from(cz).cast_unsigned()).wrapping_mul(0x1656_67B1_9E37_79F9)
        ^ (i64::from(seed).cast_unsigned()).wrapping_mul(0x27D4_EB2F_1656_67C5);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    #[allow(clippy::cast_possible_truncation)]
    let idx = (h % 12) as usize;
    GRAD3[idx]
}

#[inline]
fn quintic_fade(t: f64) -> (f64, f64) {
    let t2 = t * t;
    let t3 = t2 * t;
    let f = t3 * t.mul_add(t.mul_add(6.0, -15.0), 10.0);
    let tm1 = t - 1.0;
    let df = 30.0 * t2 * tm1 * tm1;
    (f, df)
}

/// Exact analytical gradient `(dPsi/dx, dPsi/dy, dPsi/dz)` of C2 quintic 3D Perlin potential noise.
#[allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
fn perlin_grad_3d(q: [f64; 3], seed: i32) -> [f64; 3] {
    let x0 = q[0].floor();
    let y0 = q[1].floor();
    let z0 = q[2].floor();
    let cx = x0 as i32;
    let cy = y0 as i32;
    let cz = z0 as i32;
    let fx = q[0] - x0;
    let fy = q[1] - y0;
    let fz = q[2] - z0;

    let (u, du) = quintic_fade(fx);
    let (v, dv) = quintic_fade(fy);
    let (w, dw) = quintic_fade(fz);

    let us = [1.0 - u, u];
    let dus = [-du, du];
    let vs = [1.0 - v, v];
    let dvs = [-dv, dv];
    let ws = [1.0 - w, w];
    let dws = [-dw, dw];

    let mut gx = 0.0_f64;
    let mut gy = 0.0_f64;
    let mut gz = 0.0_f64;

    for dx in 0..2_i32 {
        let rx = fx - f64::from(dx);
        let ux = us[usize::try_from(dx).unwrap_or(0)];
        let dux = dus[usize::try_from(dx).unwrap_or(0)];
        for dy in 0..2_i32 {
            let ry = fy - f64::from(dy);
            let vy = vs[usize::try_from(dy).unwrap_or(0)];
            let dvy = dvs[usize::try_from(dy).unwrap_or(0)];
            let uv = ux * vy;
            let du_v = dux * vy;
            let u_dv = ux * dvy;
            for dz in 0..2_i32 {
                let rz = fz - f64::from(dz);
                let wz = ws[usize::try_from(dz).unwrap_or(0)];
                let dwz = dws[usize::try_from(dz).unwrap_or(0)];
                let g = grad3_at(cx.wrapping_add(dx), cy.wrapping_add(dy), cz.wrapping_add(dz), seed);
                let dot = g[2].mul_add(rz, g[1].mul_add(ry, g[0] * rx));
                let w_all = uv * wz;
                gx = (du_v * wz).mul_add(dot, w_all.mul_add(g[0], gx));
                gy = (u_dv * wz).mul_add(dot, w_all.mul_add(g[1], gy));
                gz = (uv * dwz).mul_add(dot, w_all.mul_add(g[2], gz));
            }
        }
    }
    [gx, gy, gz]
}

/// Exact analytical gradient of C3-smooth 3D Simplex noise with support `r_0^2 = 0.5` (zero face discontinuities).
#[allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
fn simplex_grad_3d(q: [f64; 3], seed: i32) -> [f64; 3] {
    const F3: f64 = 1.0 / 3.0;
    const G3: f64 = 1.0 / 6.0;
    const R0_SQ: f64 = 0.5;

    let s = (q[0] + q[1] + q[2]) * F3;
    let i_f = (q[0] + s).floor();
    let j_f = (q[1] + s).floor();
    let k_f = (q[2] + s).floor();
    let i = i_f as i32;
    let j = j_f as i32;
    let k = k_f as i32;

    let t = (i_f + j_f + k_f) * G3;
    let x0 = q[0] - (i_f - t);
    let y0 = q[1] - (j_f - t);
    let z0 = q[2] - (k_f - t);

    let (i1, j1, k1, i2, j2, k2) = if x0 >= y0 {
        if y0 >= z0 {
            (1, 0, 0, 1, 1, 0)
        } else if x0 >= z0 {
            (1, 0, 0, 1, 0, 1)
        } else {
            (0, 0, 1, 1, 0, 1)
        }
    } else if y0 < z0 {
        (0, 0, 1, 0, 1, 1)
    } else if x0 < z0 {
        (0, 1, 0, 0, 1, 1)
    } else {
        (0, 1, 0, 1, 1, 0)
    };

    let corners = [
        ([0, 0, 0], [x0, y0, z0]),
        (
            [i1, j1, k1],
            [
                x0 - f64::from(i1) + G3,
                y0 - f64::from(j1) + G3,
                z0 - f64::from(k1) + G3,
            ],
        ),
        (
            [i2, j2, k2],
            [
                2.0f64.mul_add(G3, x0 - f64::from(i2)),
                2.0f64.mul_add(G3, y0 - f64::from(j2)),
                2.0f64.mul_add(G3, z0 - f64::from(k2)),
            ],
        ),
        (
            [1, 1, 1],
            [
                3.0f64.mul_add(G3, x0 - 1.0),
                3.0f64.mul_add(G3, y0 - 1.0),
                3.0f64.mul_add(G3, z0 - 1.0),
            ],
        ),
    ];

    let mut out = [0.0_f64; 3];
    for ([di, dj, dk], [rx, ry, rz]) in corners {
        let r2 = rz.mul_add(rz, ry.mul_add(ry, rx * rx));
        let w = R0_SQ - r2;
        if w > 0.0 {
            let g = grad3_at(i.wrapping_add(di), j.wrapping_add(dj), k.wrapping_add(dk), seed);
            let dot = g[2].mul_add(rz, g[1].mul_add(ry, g[0] * rx));
            let w2 = w * w;
            let w3 = w2 * w;
            let w4 = w2 * w2;
            let coeff = -8.0 * w3 * dot;
            out[0] = coeff.mul_add(rx, w4.mul_add(g[0], out[0]));
            out[1] = coeff.mul_add(ry, w4.mul_add(g[1], out[1]));
            out[2] = coeff.mul_add(rz, w4.mul_add(g[2], out[2]));
        }
    }
    out
}

fn make_fd_generator(seed: i32, kind: NoiseType) -> FastNoiseLite {
    let mut generator = FastNoiseLite::with_seed(seed);
    generator.set_noise_type(Some(kind));
    generator.set_frequency(Some(1.0));
    generator.set_fractal_type(Some(FractalType::None));
    generator
}

enum CurlBackend {
    AnalyticPerlin,
    AnalyticSimplex,
    FiniteDiff {
        octaves: Vec<(FastNoiseLite, FastNoiseLite, FastNoiseLite)>,
        inv_two_eps: f64,
    },
}

/// RMS-normalized divergence-free 3D curl-noise field (`rms(||v||) == 1.0`).
///
/// Uses exact analytical derivatives of C2 quintic 3D Perlin (`"perlin"`, default) or C3 3D Simplex
/// (`"simplex"`, support `r_0^2 = 0.5`) potentials with Bridson 2007 fBm octave scaling so the output is
/// smooth, analytically divergence-free, and unit-RMS in meters when multiplied by `*_amplitude_m`.
pub struct CurlNoise3D {
    backend: CurlBackend,
    seed: i32,
    frequency: f64,
    octaves: usize,
    lacunarity: f64,
    gain: f64,
    inv_rms: f64,
}

impl CurlNoise3D {
    /// Construct a deterministic RMS-normalized 3D curl-noise field.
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
        let oct_count = usize::try_from(octaves).map_err(|_| "octaves must be positive".to_owned())?;
        let gain_f64 = f64::from(gain);

        // Bridson 2007 octave curl weights `a_k = gain^k` yield independent variance `sum_k gain^(2k)`.
        let mut amp_sq_sum = 0.0_f64;
        let mut amp = 1.0_f64;
        for _ in 0..oct_count {
            amp_sq_sum = amp.mul_add(amp, amp_sq_sum);
            amp *= gain_f64;
        }
        let fbm_rms_factor = amp_sq_sum.sqrt().max(1e-12);

        let (backend, base_rms) = match kind {
            "perlin" => (CurlBackend::AnalyticPerlin, PERLIN_CURL_RMS_1OCT),
            "simplex" => (CurlBackend::AnalyticSimplex, SIMPLEX_CURL_RMS_1OCT),
            "value" | "cellular" => {
                let noise_type = parse_kind(kind)?;
                let mut gens = Vec::with_capacity(oct_count);
                for k in 0..oct_count {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let oct_seed = seed.wrapping_add((k as i32).wrapping_mul(CURL_OCTAVE_SEED_STEP));
                    gens.push((
                        make_fd_generator(oct_seed, noise_type),
                        make_fd_generator(oct_seed.wrapping_add(CURL_SEED_OFFSET_Y), noise_type),
                        make_fd_generator(oct_seed.wrapping_add(CURL_SEED_OFFSET_Z), noise_type),
                    ));
                }
                let rms = if kind == "value" {
                    VALUE_CURL_RMS_1OCT
                } else {
                    CELLULAR_CURL_RMS_1OCT
                };
                (
                    CurlBackend::FiniteDiff {
                        octaves: gens,
                        inv_two_eps: 1.0 / (2.0 * CURL_FD_EPS),
                    },
                    rms,
                )
            }
            other => {
                return Err(format!(
                    "unknown noise kind {other:?}; choose 'perlin', 'simplex', 'cellular' or 'value'"
                ));
            }
        };

        Ok(Self {
            backend,
            seed,
            frequency: f64::from(frequency),
            octaves: oct_count,
            lacunarity: f64::from(lacunarity),
            gain: gain_f64,
            inv_rms: 1.0 / (base_rms * fbm_rms_factor),
        })
    }

    #[allow(clippy::cast_possible_truncation)]
    fn sample_fd_component(noise: &FastNoiseLite, q: [f64; 3], offset: [f64; 3]) -> f64 {
        f64::from(noise.get_noise_3d(
            (q[0] + offset[0]) as f32,
            (q[1] + offset[1]) as f32,
            (q[2] + offset[2]) as f32,
        ))
    }

    #[allow(clippy::similar_names)]
    fn sample_analytic_octave(q: [f64; 3], oct_seed: i32, grad_fn: fn([f64; 3], i32) -> [f64; 3]) -> [f64; 3] {
        let gx = grad_fn(q, oct_seed);
        let gy = grad_fn(
            [
                q[0] + CURL_DOMAIN_OFFSET_Y[0],
                q[1] + CURL_DOMAIN_OFFSET_Y[1],
                q[2] + CURL_DOMAIN_OFFSET_Y[2],
            ],
            oct_seed.wrapping_add(CURL_SEED_OFFSET_Y),
        );
        let gz = grad_fn(
            [
                q[0] + CURL_DOMAIN_OFFSET_Z[0],
                q[1] + CURL_DOMAIN_OFFSET_Z[1],
                q[2] + CURL_DOMAIN_OFFSET_Z[2],
            ],
            oct_seed.wrapping_add(CURL_SEED_OFFSET_Z),
        );
        [gz[1] - gy[2], gx[2] - gz[0], gy[0] - gx[1]]
    }

    /// Evaluate the RMS-normalized divergence-free 3D curl vector `(dPsi_z/dy - dPsi_y/dz, dPsi_x/dz - dPsi_z/dx, dPsi_y/dx - dPsi_x/dy)`.
    #[allow(clippy::similar_names)]
    #[must_use]
    pub fn sample(&self, p: [f64; 3]) -> [f64; 3] {
        if !p.iter().all(|c| c.is_finite()) {
            return [0.0; 3];
        }
        let mut q = [p[0] * self.frequency, p[1] * self.frequency, p[2] * self.frequency];
        let mut amp = 1.0_f64;
        let mut acc = [0.0_f64; 3];

        match &self.backend {
            CurlBackend::AnalyticPerlin => {
                for k in 0..self.octaves {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let oct_seed = self.seed.wrapping_add((k as i32).wrapping_mul(CURL_OCTAVE_SEED_STEP));
                    let v = Self::sample_analytic_octave(q, oct_seed, perlin_grad_3d);
                    acc[0] = amp.mul_add(v[0], acc[0]);
                    acc[1] = amp.mul_add(v[1], acc[1]);
                    acc[2] = amp.mul_add(v[2], acc[2]);
                    q = [q[0] * self.lacunarity, q[1] * self.lacunarity, q[2] * self.lacunarity];
                    amp *= self.gain;
                }
            }
            CurlBackend::AnalyticSimplex => {
                for k in 0..self.octaves {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let oct_seed = self.seed.wrapping_add((k as i32).wrapping_mul(CURL_OCTAVE_SEED_STEP));
                    let v = Self::sample_analytic_octave(q, oct_seed, simplex_grad_3d);
                    acc[0] = amp.mul_add(v[0], acc[0]);
                    acc[1] = amp.mul_add(v[1], acc[1]);
                    acc[2] = amp.mul_add(v[2], acc[2]);
                    q = [q[0] * self.lacunarity, q[1] * self.lacunarity, q[2] * self.lacunarity];
                    amp *= self.gain;
                }
            }
            CurlBackend::FiniteDiff { octaves, inv_two_eps } => {
                let h = CURL_FD_EPS;
                for (psi_x, psi_y, psi_z) in octaves {
                    let d_pz_dy = Self::sample_fd_component(psi_z, [q[0], q[1] + h, q[2]], CURL_DOMAIN_OFFSET_Z)
                        - Self::sample_fd_component(psi_z, [q[0], q[1] - h, q[2]], CURL_DOMAIN_OFFSET_Z);
                    let d_py_dz = Self::sample_fd_component(psi_y, [q[0], q[1], q[2] + h], CURL_DOMAIN_OFFSET_Y)
                        - Self::sample_fd_component(psi_y, [q[0], q[1], q[2] - h], CURL_DOMAIN_OFFSET_Y);

                    let d_px_dz = Self::sample_fd_component(psi_x, [q[0], q[1], q[2] + h], [0.0; 3])
                        - Self::sample_fd_component(psi_x, [q[0], q[1], q[2] - h], [0.0; 3]);
                    let d_pz_dx = Self::sample_fd_component(psi_z, [q[0] + h, q[1], q[2]], CURL_DOMAIN_OFFSET_Z)
                        - Self::sample_fd_component(psi_z, [q[0] - h, q[1], q[2]], CURL_DOMAIN_OFFSET_Z);

                    let d_py_dx = Self::sample_fd_component(psi_y, [q[0] + h, q[1], q[2]], CURL_DOMAIN_OFFSET_Y)
                        - Self::sample_fd_component(psi_y, [q[0] - h, q[1], q[2]], CURL_DOMAIN_OFFSET_Y);
                    let d_px_dy = Self::sample_fd_component(psi_x, [q[0], q[1] + h, q[2]], [0.0; 3])
                        - Self::sample_fd_component(psi_x, [q[0], q[1] - h, q[2]], [0.0; 3]);

                    let scale = amp * *inv_two_eps;
                    acc[0] = (d_pz_dy - d_py_dz).mul_add(scale, acc[0]);
                    acc[1] = (d_px_dz - d_pz_dx).mul_add(scale, acc[1]);
                    acc[2] = (d_py_dx - d_px_dy).mul_add(scale, acc[2]);

                    q = [q[0] * self.lacunarity, q[1] * self.lacunarity, q[2] * self.lacunarity];
                    amp *= self.gain;
                }
            }
        }

        let out = [acc[0] * self.inv_rms, acc[1] * self.inv_rms, acc[2] * self.inv_rms];
        if out.iter().all(|c| c.is_finite()) {
            out
        } else {
            [0.0; 3]
        }
    }
}

/// Evaluate deterministic RMS-normalized divergence-free 3D curl-noise at a batch of 3D positions.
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
    fn curl_noise_perlin_and_simplex_are_smooth_divergence_free_and_unit_rms() {
        for kind in ["perlin", "simplex"] {
            let field = CurlNoise3D::new(17, 2.5, 2, 2.0, 0.5, kind).expect("valid curl field");
            let h = 1e-4_f64;
            let samples = [
                [0.13, -0.27, 0.41],
                [-0.52, 0.31, -0.19],
                [0.77, 0.08, -0.64],
                [0.0, 0.0, 0.0],
                [0.4, 0.4, 0.4],
            ];
            let mut max_div = 0.0_f64;
            let mut max_jump = 0.0_f64;
            for &p in &samples {
                let v = field.sample(p);
                assert!(v.iter().all(|c| c.is_finite()));
                let dvx_dx =
                    (field.sample([p[0] + h, p[1], p[2]])[0] - field.sample([p[0] - h, p[1], p[2]])[0]) / (2.0 * h);
                let dvy_dy =
                    (field.sample([p[0], p[1] + h, p[2]])[1] - field.sample([p[0], p[1] - h, p[2]])[1]) / (2.0 * h);
                let dvz_dz =
                    (field.sample([p[0], p[1], p[2] + h])[2] - field.sample([p[0], p[1], p[2] - h])[2]) / (2.0 * h);
                let div = (dvx_dx + dvy_dy + dvz_dz).abs();
                max_div = max_div.max(div);

                // Continuity check across tiny 5e-6 step (must have zero micro-steps).
                let v_near = field.sample([p[0] + 5e-6, p[1] - 3e-6, p[2] + 4e-6]);
                let dv = [v_near[0] - v[0], v_near[1] - v[1], v_near[2] - v[2]];
                let jump = dv[2].mul_add(dv[2], dv[1].mul_add(dv[1], dv[0] * dv[0])).sqrt();
                max_jump = max_jump.max(jump);
            }
            assert!(max_div < 1e-3, "{kind}: divergence too large: {max_div}");
            assert!(max_jump < 1e-3, "{kind}: discontinuity jump too large: {max_jump}");

            // Measure RMS over a 16x16x16 grid in world space.
            let mut sq_sum = 0.0_f64;
            let mut count = 0_usize;
            for cx in 0..16_u32 {
                for cy in 0..16_u32 {
                    for cz in 0..16_u32 {
                        let p = [
                            f64::from(cx).mul_add(0.17, -1.2),
                            f64::from(cy).mul_add(0.19, -1.3),
                            f64::from(cz).mul_add(0.21, -1.4),
                        ];
                        let v = field.sample(p);
                        sq_sum += v[2].mul_add(v[2], v[1].mul_add(v[1], v[0] * v[0]));
                        count += 1;
                    }
                }
            }
            #[allow(clippy::cast_precision_loss)]
            let rms = (sq_sum / (count as f64)).sqrt();
            assert!(
                (0.85..=1.15).contains(&rms),
                "{kind}: expected unit RMS in [0.85, 1.15], got {rms}"
            );
        }

        // Verify unit RMS across all 4 kinds and octave counts.
        for kind in ["perlin", "simplex", "value", "cellular"] {
            for octaves in [1_i32, 2, 4] {
                let field = CurlNoise3D::new(23, 2.5, octaves, 2.0, 0.5, kind).expect("valid curl field");
                let mut sq_sum = 0.0_f64;
                let mut count = 0_usize;
                for cx in 0..14_u32 {
                    for cy in 0..14_u32 {
                        for cz in 0..14_u32 {
                            let p = [
                                f64::from(cx).mul_add(0.19, -1.3),
                                f64::from(cy).mul_add(0.21, -1.4),
                                f64::from(cz).mul_add(0.23, -1.5),
                            ];
                            let v = field.sample(p);
                            sq_sum += v[2].mul_add(v[2], v[1].mul_add(v[1], v[0] * v[0]));
                            count += 1;
                        }
                    }
                }
                #[allow(clippy::cast_precision_loss)]
                let rms = (sq_sum / (count as f64)).sqrt();
                assert!(
                    (0.85..=1.15).contains(&rms),
                    "{kind} (octaves={octaves}): expected unit RMS in [0.85, 1.15], got {rms}"
                );
            }
        }

        let pts = [[0.1_f32, 0.2, 0.3], [-0.4, 0.5, -0.6]];
        let a = curl_noise_3d(&pts, "perlin", 42, 3.0, 2, 2.0, 0.5).expect("a");
        let b = curl_noise_3d(&pts, "perlin", 42, 3.0, 2, 2.0, 0.5).expect("b");
        let c = curl_noise_3d(&pts, "perlin", 99, 3.0, 2, 2.0, 0.5).expect("c");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(curl_noise_3d(&[[f32::NAN, 0.0, 0.0]], "perlin", 0, 1.0, 1, 2.0, 0.5).is_err());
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
