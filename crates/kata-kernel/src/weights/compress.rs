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
    static CACHE: OnceLock<Result<Program, String>> = OnceLock::new();
    CACHE
        .get_or_init(|| Program::new(&source(), &["compress", "loss"]))
        .as_ref()
        .map_err(Clone::clone)
}

fn source() -> String {
    gpu::wgsl(&[crate::lbs::INFLUENCE, include_str!("compress.wgsl")])
}

pub fn discarded(source: &Mesh, fitted: &Mesh) -> Result<Vec<f32>, String> {
    let ctx = gpu::context()?;
    let upload = |mesh: &Mesh| {
        let (Some(j), Some(w)) = (&mesh.joints, &mesh.weights) else {
            return Err("missing skin".to_owned());
        };
        ctx.upload(&crate::lbs::entries(j, w))
    };
    let n = source.positions.len();
    let out = ctx.array::<f32>(n)?;
    ctx.run(
        &[program()?.bind("loss", n, &[(0, &upload(source)?), (3, &upload(fitted)?), (4, &out)])],
        1,
    );
    ctx.read(&out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn wgsl_is_valid() {
        crate::gpu::validate(&super::source()).expect("WGSL validates");
    }
}
