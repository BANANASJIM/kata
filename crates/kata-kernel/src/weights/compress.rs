use crate::gpu::{self, Program};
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
    static CACHE: OnceLock<Result<Program, String>> = OnceLock::new();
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
    let program = CACHE
        .get_or_init(|| Program::new(&[crate::lbs::INFLUENCE, include_str!("compress.wgsl")], &["compress"]))
        .as_ref()
        .map_err(Clone::clone)?;
    let ctx = gpu::context()?;
    let out = ctx.array::<Packed>(joints.len())?;
    ctx.run(
        &[program.bind(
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
