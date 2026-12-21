use kata_gpu::compute::{self as gpu, Program};
use kata_model::Mesh;
use std::sync::OnceLock;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Packed {
    pub joints: [u32; 4],
    pub weights: [f32; 4],
    pub dropped: f32,
    pub mass: f32,
    padding: [u32; 2],
}

pub fn compress(mesh: &Mesh, limit: usize) -> Result<Vec<Packed>, String> {
    super::check_limit(limit).map_err(|e| e.to_string())?;
    let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
        return Err("skin_compress needs an existing skin".into());
    };
    if let Some(i) = weights.values.iter().position(|w| !w.is_finite() || *w < 0.) {
        return Err(format!(
            "vertex {} slot {} needs a finite nonnegative weight",
            i / weights.width,
            i % weights.width
        ));
    }
    if joints.is_empty() {
        return Err("skin_compress needs vertices".into());
    }
    let mut slots = crate::lbs::entries(joints, weights);
    for row in slots.chunks_exact_mut(joints.width) {
        row.sort_by_key(|slot| slot[0]);
    }
    let ctx = gpu::context()?;
    let out = ctx.array::<Packed>(joints.len())?;
    ctx.run(
        &[program()?.bind(
            "compress",
            joints.len(),
            &[
                (0, &ctx.upload(&slots)?),
                (1, &out),
                (2, &ctx.upload(&[gpu::index(limit)])?),
            ],
        )],
        1,
    );
    ctx.read(&out)
}

fn program() -> Result<&'static Program, String> {
    static CACHE: OnceLock<Program> = OnceLock::new();
    Program::shared(&CACHE, source, &["compress", "loss"])
}

fn source() -> String {
    gpu::wgsl(&[crate::lbs::INFLUENCE, include_str!("compress.wgsl")])
}

pub fn discarded(source: &Mesh, fitted: &Mesh) -> Result<Vec<f32>, String> {
    let n = source.positions.len();
    if n == 0 {
        return Err("discarded needs non-empty meshes".into());
    }
    if fitted.positions.len() != n {
        return Err(format!(
            "fitted mesh vertex count ({}) must match source ({n})",
            fitted.positions.len()
        ));
    }
    let entries = |mesh: &Mesh, label: &str| -> Result<Vec<[u32; 2]>, String> {
        let (Some(j), Some(w)) = (&mesh.joints, &mesh.weights) else {
            return Err(format!("{label} mesh is missing skin"));
        };
        if j.width == 0 || j.width != w.width || j.len() != n || w.len() != n || j.values.len() != w.values.len() {
            return Err(format!(
                "{label} skin dimensions ({}x{} joints, {}x{} weights) must match {n} vertices",
                j.len(),
                j.width,
                w.len(),
                w.width
            ));
        }
        Ok(crate::lbs::entries(j, w))
    };
    let src_entries = entries(source, "source")?;
    let fit_entries = entries(fitted, "fitted")?;
    let ctx = gpu::context()?;
    let out = ctx.array::<f32>(n)?;
    ctx.run(
        &[program()?.bind(
            "loss",
            n,
            &[
                (0, &ctx.upload(&src_entries)?),
                (3, &ctx.upload(&fit_entries)?),
                (4, &out),
            ],
        )],
        1,
    );
    ctx.read(&out)
}

#[cfg(test)]
mod tests {
    use kata_model::Mesh;

    #[test]
    fn wgsl_is_valid() {
        kata_gpu::validate_wgsl(&super::source()).expect("WGSL validates");
    }

    #[test]
    fn discarded_rejects_empty_mismatched_and_unskinned_meshes() {
        let empty = Mesh::default();
        assert!(super::discarded(&empty, &empty).is_err());

        let (j2, w2) = kata_model::skin_columns(vec![vec![(0, 1.0)]; 2], 1);
        let (j3, w3) = kata_model::skin_columns(vec![vec![(0, 1.0)]; 3], 1);
        let two = Mesh {
            positions: vec![[0.0; 3]; 2].into(),
            joints: Some(j2),
            weights: Some(w2),
            ..Mesh::default()
        };
        let three = Mesh {
            positions: vec![[0.0; 3]; 3].into(),
            joints: Some(j3.clone()),
            weights: Some(w3.clone()),
            ..Mesh::default()
        };
        assert!(super::discarded(&two, &three).is_err());

        let unskinned = Mesh {
            positions: vec![[0.0; 3]; 2].into(),
            ..Mesh::default()
        };
        assert!(super::discarded(&two, &unskinned).is_err());

        let mismatched_skin = Mesh {
            positions: vec![[0.0; 3]; 2].into(),
            joints: Some(j3),
            weights: Some(w3),
            ..Mesh::default()
        };
        assert!(super::discarded(&two, &mismatched_skin).is_err());
    }
}
