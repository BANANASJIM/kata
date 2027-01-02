//! Smooth Skinning Decomposition with Rigid Bones (`DemBones`, BSD-3, vendored in `third_party/dem-bones`).
//!
//! Solves for rigid relative bone transforms and sparse convex skinning weights from rest geometry and
//! deformed pose samples. Every FFI call is confined to this crate behind [`solve`].
#![allow(unsafe_code)]

// Links the C++ standard library, by the name it has on this platform.
use link_cplusplus as _;
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char};

/// Input problem for [`solve`].
#[derive(Clone, Debug)]
pub struct Input {
    /// Rest-pose vertex positions, length `n_vertices`.
    pub rest_positions: Vec<[f64; 3]>,
    /// Mesh triangles indexing `rest_positions`.
    pub triangles: Vec<[u32; 3]>,
    /// Deformed vertex positions per frame; each frame has length `n_vertices`.
    pub frames: Vec<Vec<[f64; 3]>>,
    /// Initial relative 4x4 row-major bone transforms per frame; each frame has length `n_bones`.
    pub init_matrices: Vec<Vec<[[f64; 4]; 4]>>,
    /// Per-bone transform lock (`true` = locked, `false` = free), length `n_bones`.
    pub lock_m: Vec<bool>,
    /// Per-vertex weight soft-lock in `[0.0, 1.0]`, length `n_vertices`.
    pub lock_w: Vec<f64>,
    /// Initial skinning weights per vertex as `(bone_index, weight)` pairs, length `n_vertices`.
    pub weights: Vec<Vec<(u16, f64)>>,
}

/// Solver parameters for [`solve`].
#[derive(Clone, Debug)]
pub struct Params {
    pub iterations: usize,
    pub transform_iterations: usize,
    pub weight_iterations: usize,
    pub limit: usize,
    pub fit_weights: bool,
    pub weights_smooth: f64,
    pub weights_smooth_step: f64,
    pub trans_affine: f64,
    pub trans_affine_norm: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            iterations: 30,
            transform_iterations: 5,
            weight_iterations: 3,
            limit: 4,
            fit_weights: true,
            weights_smooth: 1e-4,
            weights_smooth_step: 1.0,
            trans_affine: 10.0,
            trans_affine_norm: 4.0,
        }
    }
}

/// Fitted transforms, packed sparse weights, and reconstruction RMSE from [`solve`].
#[derive(Clone, Debug)]
pub struct Output {
    /// Fitted relative 4x4 row-major bone transforms per frame: `[n_frames][n_bones]`.
    pub matrices: Vec<Vec<[[f64; 4]; 4]>>,
    /// Number of packed skin influence slots per vertex.
    pub weight_width: usize,
    /// Packed bone indices in row-major `(n_vertices, weight_width)` order.
    pub joints: Vec<u16>,
    /// Packed normalized weights in row-major `(n_vertices, weight_width)` order.
    pub weights: Vec<f64>,
    /// Reconstruction RMSE in meters before optimization.
    pub initial_rmse_m: f64,
    /// Reconstruction RMSE in meters after optimization.
    pub rmse_m: f64,
}

#[repr(C)]
struct RawParams {
    iterations: i32,
    transform_iterations: i32,
    weight_iterations: i32,
    nnz: i32,
    fit_weights: i32,
    weights_smooth: f64,
    weights_smooth_step: f64,
    trans_affine: f64,
    trans_affine_norm: f64,
}

#[repr(C)]
struct RawInput {
    n_vertices: usize,
    n_bones: usize,
    n_frames: usize,
    n_triangles: usize,
    rest_positions: *const f64,
    triangles: *const u32,
    frame_positions: *const f64,
    init_matrices: *const f64,
    lock_m: *const i32,
    lock_w: *const f64,
    n_weight_entries: usize,
    weight_vertices: *const u32,
    weight_bones: *const u32,
    weight_values: *const f64,
}

#[repr(C)]
struct RawOutput {
    out_matrices: *mut f64,
    weight_stride: usize,
    out_weight_bones: *mut u32,
    out_weight_values: *mut f64,
    initial_rmse: f64,
    final_rmse: f64,
}

unsafe extern "C" {
    fn kata_dembones_solve(
        input: *const RawInput,
        params: *const RawParams,
        output: *mut RawOutput,
        error: *mut c_char,
        error_length: usize,
    ) -> i32;
}

fn error_message(buffer: &[c_char]) -> String {
    // SAFETY: the C++ shim always writes a NUL-terminated error message within the buffer.
    unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn checked_i32(value: usize, name: &str) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("{name} ({value}) exceeds i32 range"))
}

fn validate_params(params: &Params) -> Result<RawParams, String> {
    if params.limit == 0 {
        return Err("limit must be at least 1".into());
    }
    if !params.weights_smooth.is_finite() || params.weights_smooth < 0.0 {
        return Err("weights_smooth must be finite and nonnegative".into());
    }
    if !params.weights_smooth_step.is_finite() || params.weights_smooth_step < 0.0 {
        return Err("weights_smooth_step must be finite and nonnegative".into());
    }
    if !params.trans_affine.is_finite() || params.trans_affine < 0.0 {
        return Err("trans_affine must be finite and nonnegative".into());
    }
    if !params.trans_affine_norm.is_finite() || params.trans_affine_norm <= 0.0 {
        return Err("trans_affine_norm must be finite and positive".into());
    }
    Ok(RawParams {
        iterations: checked_i32(params.iterations, "iterations")?,
        transform_iterations: checked_i32(params.transform_iterations, "transform_iterations")?,
        weight_iterations: checked_i32(params.weight_iterations, "weight_iterations")?,
        nnz: checked_i32(params.limit, "limit")?,
        fit_weights: i32::from(params.fit_weights),
        weights_smooth: params.weights_smooth,
        weights_smooth_step: params.weights_smooth_step,
        trans_affine: params.trans_affine,
        trans_affine_norm: params.trans_affine_norm,
    })
}

struct PackedWeights {
    vertices: Vec<u32>,
    bones: Vec<u32>,
    values: Vec<f64>,
    max_row_nnz: usize,
}

fn pack_weights(weights: &[Vec<(u16, f64)>], n_vertices: usize, n_bones: usize) -> Result<PackedWeights, String> {
    if weights.len() != n_vertices {
        return Err(format!(
            "weights length ({}) must match vertex count ({n_vertices})",
            weights.len()
        ));
    }
    let mut vertices = Vec::new();
    let mut bones = Vec::new();
    let mut values = Vec::new();
    let mut max_row_nnz = 0;
    for (v, row) in weights.iter().enumerate() {
        let mut merged: BTreeMap<u16, f64> = BTreeMap::new();
        for &(bone, w) in row {
            if usize::from(bone) >= n_bones {
                return Err(format!(
                    "vertex {v} references bone {bone}; active bone count is {n_bones}"
                ));
            }
            if !w.is_finite() || w < 0.0 {
                return Err(format!("vertex {v} bone {bone} weight must be finite and nonnegative"));
            }
            if w > 0.0 {
                *merged.entry(bone).or_insert(0.0) += w;
            }
        }
        let sum: f64 = merged.values().sum();
        if sum <= 0.0 {
            return Err(format!("vertex {v} has zero total skin weight"));
        }
        max_row_nnz = max_row_nnz.max(merged.len());
        let v_u32 = u32::try_from(v).map_err(|_| format!("vertex index {v} exceeds u32 range"))?;
        for (bone, w) in merged {
            vertices.push(v_u32);
            bones.push(u32::from(bone));
            values.push(w / sum);
        }
    }
    Ok(PackedWeights {
        vertices,
        bones,
        values,
        max_row_nnz,
    })
}

struct PackedInput {
    n_vertices: usize,
    n_bones: usize,
    n_frames: usize,
    rest_flat: Vec<f64>,
    tris_flat: Vec<u32>,
    frames_flat: Vec<f64>,
    matrices_flat: Vec<f64>,
    lock_m: Vec<i32>,
    lock_w: Vec<f64>,
    weights: PackedWeights,
}

const AFFINE_ROW: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
const AFFINE_ROW_TOLERANCE: f64 = 1e-6;

fn check_rest_variance(rest_positions: &[[f64; 3]]) -> Result<(), String> {
    if rest_positions.iter().flatten().any(|v| !v.is_finite()) {
        return Err("rest_positions contains non-finite values".into());
    }
    #[allow(clippy::cast_precision_loss)]
    let inv_n = 1.0 / (rest_positions.len() as f64);
    let mut centroid = [0.0_f64; 3];
    for p in rest_positions {
        for a in 0..3 {
            centroid[a] = p[a].mul_add(inv_n, centroid[a]);
        }
    }
    let variance: f64 = rest_positions
        .iter()
        .map(|p| {
            let dx = p[0] - centroid[0];
            let dy = p[1] - centroid[1];
            let dz = p[2] - centroid[2];
            dx.mul_add(dx, dy.mul_add(dy, dz * dz))
        })
        .sum();
    let rms = (variance * inv_n).sqrt();
    if !rms.is_finite() || rms <= 0.0 {
        return Err("rest_positions must have non-zero spatial variance (points cannot all coincide)".into());
    }
    Ok(())
}

fn validate_and_pack(input: &Input) -> Result<PackedInput, String> {
    let n_vertices = input.rest_positions.len();
    let n_bones = input.lock_m.len();
    let n_frames = input.frames.len();
    if n_vertices == 0 || n_bones == 0 || n_frames == 0 {
        return Err("rest_positions, lock_m, and frames must all be non-empty".into());
    }
    let _ = checked_i32(n_vertices, "n_vertices")?;
    let _ = checked_i32(n_bones, "n_bones")?;
    let _ = checked_i32(n_frames, "n_frames")?;
    if n_bones > usize::from(u16::MAX) + 1 {
        return Err(format!("active bone count ({n_bones}) exceeds u16 range"));
    }
    check_rest_variance(&input.rest_positions)?;
    for (f, &[a, b, c]) in input.triangles.iter().enumerate() {
        if a as usize >= n_vertices || b as usize >= n_vertices || c as usize >= n_vertices {
            return Err(format!(
                "triangle {f} references out-of-range vertex; vertex count is {n_vertices}"
            ));
        }
        if a == b || b == c || a == c {
            return Err(format!(
                "triangle {f} contains duplicate vertex indices [{a}, {b}, {c}]"
            ));
        }
    }
    if input.init_matrices.len() != n_frames {
        return Err(format!(
            "init_matrices frame count ({}) must match frames ({n_frames})",
            input.init_matrices.len()
        ));
    }
    if input.lock_w.len() != n_vertices
        || input
            .lock_w
            .iter()
            .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
    {
        return Err("lock_w needs one finite value in [0, 1] per vertex".into());
    }
    let mut frames_flat = Vec::with_capacity(n_frames * n_vertices * 3);
    for (k, frame) in input.frames.iter().enumerate() {
        if frame.len() != n_vertices {
            return Err(format!(
                "frame {k} vertex count ({}) does not match rest_positions ({n_vertices})",
                frame.len()
            ));
        }
        if frame.iter().flatten().any(|v| !v.is_finite()) {
            return Err(format!("frame {k} contains non-finite positions"));
        }
        frames_flat.extend_from_slice(frame.as_flattened());
    }
    let mut matrices_flat = Vec::with_capacity(n_frames * n_bones * 16);
    for (k, frame) in input.init_matrices.iter().enumerate() {
        if frame.len() != n_bones {
            return Err(format!(
                "init_matrices[{k}] bone count ({}) does not match lock_m ({n_bones})",
                frame.len()
            ));
        }
        for (j, mat) in frame.iter().enumerate() {
            let mut canonical = *mat;
            if canonical.as_flattened().iter().any(|v| !v.is_finite()) {
                return Err(format!("init_matrices[{k}][{j}] contains non-finite values"));
            }
            let last = canonical[3];
            if last
                .iter()
                .zip(AFFINE_ROW)
                .any(|(actual, expected)| (actual - expected).abs() > AFFINE_ROW_TOLERANCE)
            {
                return Err(format!(
                    "init_matrices[{k}][{j}] has non-affine last row {last:?}; expected [0, 0, 0, 1]"
                ));
            }
            canonical[3] = AFFINE_ROW;
            matrices_flat.extend_from_slice(canonical.as_flattened());
        }
    }
    let weights = pack_weights(&input.weights, n_vertices, n_bones)?;
    Ok(PackedInput {
        n_vertices,
        n_bones,
        n_frames,
        rest_flat: input.rest_positions.as_flattened().to_vec(),
        tris_flat: input.triangles.as_flattened().to_vec(),
        frames_flat,
        matrices_flat,
        lock_m: input.lock_m.iter().map(|&locked| i32::from(locked)).collect(),
        lock_w: input.lock_w.clone(),
        weights,
    })
}

fn unpack_matrices(flat: &[f64], n_frames: usize, n_bones: usize) -> Vec<Vec<[[f64; 4]; 4]>> {
    flat.chunks_exact(n_bones * 16)
        .take(n_frames)
        .map(|frame| frame.as_chunks::<4>().0.as_chunks::<4>().0.to_vec())
        .collect()
}

/// Solve for rigid relative bone transforms and optional sparse convex skinning weights.
pub fn solve(input: &Input, params: &Params) -> Result<Output, String> {
    let raw_params = validate_params(params)?;
    let packed = validate_and_pack(input)?;
    let preserve_weights = !params.fit_weights || params.iterations == 0 || params.weight_iterations == 0;
    let weight_width = if preserve_weights {
        params.limit.max(packed.weights.max_row_nnz)
    } else {
        params.limit
    };
    let mut out_matrices = vec![0.0_f64; packed.n_frames * packed.n_bones * 16];
    let mut out_weight_bones = vec![0_u32; packed.n_vertices * weight_width];
    let mut out_weight_values = vec![0.0_f64; packed.n_vertices * weight_width];
    let raw_input = RawInput {
        n_vertices: packed.n_vertices,
        n_bones: packed.n_bones,
        n_frames: packed.n_frames,
        n_triangles: input.triangles.len(),
        rest_positions: packed.rest_flat.as_ptr(),
        triangles: packed.tris_flat.as_ptr(),
        frame_positions: packed.frames_flat.as_ptr(),
        init_matrices: packed.matrices_flat.as_ptr(),
        lock_m: packed.lock_m.as_ptr(),
        lock_w: packed.lock_w.as_ptr(),
        n_weight_entries: packed.weights.values.len(),
        weight_vertices: packed.weights.vertices.as_ptr(),
        weight_bones: packed.weights.bones.as_ptr(),
        weight_values: packed.weights.values.as_ptr(),
    };
    let mut raw_output = RawOutput {
        out_matrices: out_matrices.as_mut_ptr(),
        weight_stride: weight_width,
        out_weight_bones: out_weight_bones.as_mut_ptr(),
        out_weight_values: out_weight_values.as_mut_ptr(),
        initial_rmse: 0.0,
        final_rmse: 0.0,
    };
    let mut error = [0 as c_char; 512];
    // SAFETY: all input/output buffers are live and sized according to the lengths passed in RawInput/RawOutput,
    // and the error buffer receives a NUL-terminated message on failure.
    let status = unsafe {
        kata_dembones_solve(
            &raw const raw_input,
            &raw const raw_params,
            &raw mut raw_output,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if status != 0 {
        return Err(error_message(&error));
    }
    if !raw_output.initial_rmse.is_finite()
        || !raw_output.final_rmse.is_finite()
        || out_matrices.iter().any(|v| !v.is_finite())
        || out_weight_values.iter().any(|v| !v.is_finite())
    {
        return Err("skinning solver produced non-finite output".into());
    }
    if out_weight_values.chunks_exact(weight_width).any(|row| {
        let sum: f64 = row.iter().sum();
        !sum.is_finite() || sum <= 0.0
    }) {
        return Err("skinning solver produced a vertex with zero total skin weight".into());
    }
    let joints = out_weight_bones
        .into_iter()
        .map(|bone| u16::try_from(bone).map_err(|_| format!("output bone index {bone} exceeds u16 range")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Output {
        matrices: unpack_matrices(&out_matrices, packed.n_frames, packed.n_bones),
        weight_width,
        joints,
        weights: out_weight_values,
        initial_rmse_m: raw_output.initial_rmse,
        rmse_m: raw_output.final_rmse,
    })
}

#[cfg(test)]
mod tests {
    use super::{Input, Params, solve};

    const IDENTITY: [[f64; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    fn rigid_z(degrees: f64, tx: f64, ty: f64, tz: f64) -> [[f64; 4]; 4] {
        let (s, c) = degrees.to_radians().sin_cos();
        [
            [c, -s, 0.0, tx],
            [s, c, 0.0, ty],
            [0.0, 0.0, 1.0, tz],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    fn same_matrix(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> bool {
        a.as_flattened()
            .iter()
            .zip(b.as_flattened())
            .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    fn apply_mat(m: &[[f64; 4]; 4], p: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|r| m[r][0].mul_add(p[0], m[r][1].mul_add(p[1], m[r][2].mul_add(p[2], m[r][3]))))
    }

    fn blend_frame(rest: &[[f64; 3]], weights: &[Vec<(u16, f64)>], mats: &[[[f64; 4]; 4]]) -> Vec<[f64; 3]> {
        rest.iter()
            .zip(weights)
            .map(|(&p, row)| {
                let mut acc = [0.0; 3];
                for &(bone, w) in row {
                    let tp = apply_mat(&mats[usize::from(bone)], p);
                    for a in 0..3 {
                        acc[a] = w.mul_add(tp[a], acc[a]);
                    }
                }
                acc
            })
            .collect()
    }

    type TestMesh = (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Vec<(u16, f64)>>);

    // Two disjoint rigid-skinned 3D blocks joined into one mesh along X.
    fn two_block_mesh() -> TestMesh {
        let mut pts = Vec::new();
        let mut tris = Vec::new();
        let mut weights = Vec::new();
        for (block, x0) in [(0_u16, 0.0_f64), (1_u16, 2.0_f64)] {
            let base = u32::try_from(pts.len()).expect("small mesh");
            let corners = [
                [x0, 0.0, 0.0],
                [x0 + 1.0, 0.0, 0.0],
                [x0 + 1.0, 1.0, 0.0],
                [x0, 1.0, 0.0],
                [x0, 0.0, 1.0],
                [x0 + 1.0, 0.0, 1.0],
                [x0 + 1.0, 1.0, 1.0],
                [x0, 1.0, 1.0],
            ];
            pts.extend_from_slice(&corners);
            weights.extend(std::iter::repeat_n(vec![(block, 1.0)], 8));
            let faces = [
                [0, 1, 2],
                [0, 2, 3],
                [4, 6, 5],
                [4, 7, 6],
                [0, 4, 5],
                [0, 5, 1],
                [2, 6, 7],
                [2, 7, 3],
                [0, 3, 7],
                [0, 7, 4],
                [1, 5, 6],
                [1, 6, 2],
            ];
            for [a, b, c] in faces {
                tris.push([base + a, base + b, base + c]);
            }
        }
        (pts, tris, weights)
    }

    #[test]
    fn recovers_two_bone_exact_rigid_transforms() {
        let (rest, tris, weights) = two_block_mesh();
        let gt_f0 = [rigid_z(15.0, 0.1, -0.2, 0.05), rigid_z(-40.0, 0.3, 0.4, -0.1)];
        let gt_f1 = [rigid_z(-25.0, -0.15, 0.25, 0.2), rigid_z(60.0, -0.2, 0.5, 0.3)];
        let input = Input {
            frames: vec![
                blend_frame(&rest, &weights, &gt_f0),
                blend_frame(&rest, &weights, &gt_f1),
            ],
            rest_positions: rest,
            triangles: tris,
            init_matrices: vec![vec![IDENTITY; 2]; 2],
            lock_m: vec![false, false],
            lock_w: vec![0.0; 16],
            weights,
        };
        let out = solve(&input, &Params::default()).expect("solve succeeds");
        assert!(out.rmse_m < 1e-5, "rmse was {}", out.rmse_m);
        for (gt, fitted) in [gt_f0, gt_f1].iter().zip(&out.matrices) {
            for (expected, actual) in gt.iter().zip(fitted) {
                for r in 0..4 {
                    for c in 0..4 {
                        assert!(
                            (expected[r][c] - actual[r][c]).abs() < 1e-5,
                            "matrix mismatch at ({r},{c}): {} vs {}",
                            expected[r][c],
                            actual[r][c]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn locked_primary_and_free_helper_decomposition() {
        let (rest, tris, true_weights) = two_block_mesh();
        let primary_f0 = rigid_z(20.0, 0.05, 0.0, 0.0);
        let helper_f0 = rigid_z(-35.0, 0.0, 0.25, 0.15);
        let primary_f1 = rigid_z(-10.0, -0.05, 0.1, 0.0);
        let helper_f1 = rigid_z(30.0, 0.1, -0.2, 0.25);
        // Seed initial weights with a 50/50 split on block 1 while block 0 is purely primary.
        let seeded: Vec<Vec<(u16, f64)>> = (0..16)
            .map(|i| {
                if i < 8 {
                    vec![(0, 1.0)]
                } else {
                    vec![(0, 0.5), (1, 0.5)]
                }
            })
            .collect();
        let input = Input {
            frames: vec![
                blend_frame(&rest, &true_weights, &[primary_f0, helper_f0]),
                blend_frame(&rest, &true_weights, &[primary_f1, helper_f1]),
            ],
            rest_positions: rest,
            triangles: tris,
            init_matrices: vec![vec![primary_f0, primary_f0], vec![primary_f1, primary_f1]],
            lock_m: vec![true, false],
            lock_w: vec![0.0; 16],
            weights: seeded,
        };
        let out = solve(&input, &Params::default()).expect("decomposition succeeds");
        assert!(out.rmse_m < 1e-4, "rmse was {}", out.rmse_m);
        assert!(out.rmse_m < out.initial_rmse_m * 0.01);
        assert!(same_matrix(&out.matrices[0][0], &primary_f0));
        assert!(same_matrix(&out.matrices[1][0], &primary_f1));
    }

    #[test]
    fn fit_weights_false_preserves_input_weights_and_recovers_transforms() {
        let (rest, tris, weights) = two_block_mesh();
        let gt_f0 = [IDENTITY, rigid_z(50.0, 0.2, 0.3, -0.15)];
        let input = Input {
            frames: vec![blend_frame(&rest, &weights, &gt_f0)],
            rest_positions: rest,
            triangles: tris,
            init_matrices: vec![vec![IDENTITY; 2]],
            lock_m: vec![true, false],
            lock_w: vec![0.0; 16],
            weights,
        };
        let params = Params {
            fit_weights: false,
            limit: 4,
            ..Params::default()
        };
        let out = solve(&input, &params).expect("transform-only solve succeeds");
        assert!(out.rmse_m < 1e-5, "rmse was {}", out.rmse_m);
        assert!(same_matrix(&out.matrices[0][0], &IDENTITY));
        for v in 0..16 {
            let expected_bone = u16::from(v >= 8);
            assert_eq!(out.joints[v * out.weight_width], expected_bone);
            assert!((out.weights[v * out.weight_width] - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        let (rest, tris, weights) = two_block_mesh();
        let valid = Input {
            frames: vec![rest.clone()],
            rest_positions: rest,
            triangles: tris,
            init_matrices: vec![vec![IDENTITY; 2]],
            lock_m: vec![false, false],
            lock_w: vec![0.0; 16],
            weights,
        };

        let mut empty_verts = valid.clone();
        empty_verts.rest_positions.clear();
        assert!(solve(&empty_verts, &Params::default()).is_err());

        let mut bad_tri = valid.clone();
        bad_tri.triangles.push([0, 1, 99]);
        assert!(solve(&bad_tri, &Params::default()).is_err());

        let mut bad_lock_w = valid.clone();
        bad_lock_w.lock_w[0] = 1.5;
        assert!(solve(&bad_lock_w, &Params::default()).is_err());

        let mut zero_weight = valid.clone();
        zero_weight.weights[0] = vec![(0, 0.0)];
        assert!(solve(&zero_weight, &Params::default()).is_err());

        let mut bad_bone = valid.clone();
        bad_bone.weights[0] = vec![(5, 1.0)];
        assert!(solve(&bad_bone, &Params::default()).is_err());

        let mut bad_nan = valid.clone();
        bad_nan.rest_positions[0][0] = f64::NAN;
        assert!(solve(&bad_nan, &Params::default()).is_err());

        let bad_params = Params {
            limit: 0,
            ..Params::default()
        };
        assert!(solve(&valid, &bad_params).is_err());

        let mut coincident_rest = valid.clone();
        coincident_rest.rest_positions = vec![[1.0, 2.0, 3.0]; 16];
        assert!(solve(&coincident_rest, &Params::default()).is_err());

        let mut dup_tri = valid.clone();
        dup_tri.triangles.push([0, 0, 1]);
        assert!(solve(&dup_tri, &Params::default()).is_err());

        let mut non_affine = valid.clone();
        non_affine.init_matrices[0][0][3] = [0.0, 0.0, 0.1, 1.0];
        assert!(solve(&non_affine, &Params::default()).is_err());

        // Tiny affine-row drift within 1e-6 is canonicalized to exact [0, 0, 0, 1].
        let mut drifted = valid;
        drifted.init_matrices[0][0][3] = [1e-8, -1e-8, 0.0, 1.0 - 1e-8];
        drifted.lock_m = vec![true, true];
        let out = solve(
            &drifted,
            &Params {
                iterations: 0,
                ..Params::default()
            },
        )
        .expect("tiny affine drift canonicalizes");
        assert!(same_matrix(&out.matrices[0][0], &IDENTITY));
    }

    #[test]
    fn zero_iterations_preserves_input_weights_wider_than_limit() {
        let (rest, tris, _) = two_block_mesh();
        let weights: Vec<Vec<(u16, f64)>> = (0..16)
            .map(|i| {
                if i == 0 {
                    vec![(0, 0.5), (1, 0.3), (2, 0.2)]
                } else {
                    vec![(u16::from(i >= 8), 1.0)]
                }
            })
            .collect();
        let input = Input {
            frames: vec![rest.clone()],
            rest_positions: rest,
            triangles: tris,
            init_matrices: vec![vec![IDENTITY; 3]],
            lock_m: vec![true, true, true],
            lock_w: vec![0.0; 16],
            weights,
        };
        for params in [
            Params {
                iterations: 0,
                limit: 2,
                fit_weights: true,
                ..Params::default()
            },
            Params {
                iterations: 1,
                weight_iterations: 0,
                limit: 2,
                fit_weights: true,
                ..Params::default()
            },
        ] {
            let out = solve(&input, &params).expect("preserves weights wider than limit");
            assert_eq!(out.weight_width, 3);
            assert_eq!(&out.joints[0..3], &[0, 1, 2]);
            assert!((out.weights[0] - 0.5).abs() < 1e-12);
            assert!((out.weights[1] - 0.3).abs() < 1e-12);
            assert!((out.weights[2] - 0.2).abs() < 1e-12);
        }
    }
}
