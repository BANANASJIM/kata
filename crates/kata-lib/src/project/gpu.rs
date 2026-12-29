//! Batched closest points on static, optionally overlapping target regions.
//! Trees and triangles stay resident for the whole fit. The report uses the
//! independent CPU projector even when correspondences were found on GPU.
use std::sync::OnceLock;

use glam::Vec3;
use kata_gpu::compute::{self as gpu, Buffer, Context, Program};
use kata_model::Mesh;

use super::Projector;

fn source() -> String {
    gpu::wgsl(&[super::TRIANGLE_WGSL, include_str!("nearest.wgsl")])
}

fn program() -> Result<&'static Program, String> {
    static CACHE: OnceLock<Program> = OnceLock::new();
    Program::shared(&CACHE, source, &["project"])
}

type Packed = [f32; 4];
type Triangle = [Packed; 3];

const fn pack([x, y, z]: [f32; 3], index: u32) -> Packed {
    [x, y, z, f32::from_bits(index)]
}

fn node(tris: &[Triangle], ids: &mut [u32], tree: &mut Vec<[Packed; 2]>) -> Result<u32, String> {
    let index = u32::try_from(tree.len()).map_err(|e| e.to_string())?;
    let at = tree.len();
    tree.push([[0.; 4]; 2]);
    let mut lo = Vec3::INFINITY;
    let mut hi = Vec3::NEG_INFINITY;
    for &i in ids.iter() {
        for p in tris[i as usize] {
            let v = Vec3::from_slice(&p);
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let (a, b) = if ids.len() == 1 {
        (ids[0], ids[0])
    } else {
        let axis = (hi - lo).max_position();
        let mid = ids.len() / 2;
        let key = |&id: &u32| tris[id as usize].iter().map(|v| v[axis]).sum::<f32>();
        ids.select_nth_unstable_by(mid, |i, j| key(i).total_cmp(&key(j)).then(i.cmp(j)));
        let (left, right) = ids.split_at_mut(mid);
        (node(tris, left, tree)?, node(tris, right, tree)?)
    };
    tree[at] = [pack(lo.to_array(), a), pack(hi.to_array(), b)];
    Ok(index)
}

pub struct Batch {
    ctx: Context,
    program: &'static Program,
    trees: Buffer,
    triangles: Buffer,
    normals: Vec<Vec3>,
    roots: Vec<u32>,
}

impl Batch {
    pub(crate) fn new(mesh: &Mesh, targets: &[Projector]) -> Result<Self, String> {
        let ctx = gpu::hardware_context()?;
        let program = program()?;
        let tris: Vec<_> = mesh
            .indices
            .iter()
            .map(|face| face.map(|i| pack(mesh.positions[i as usize], 0)))
            .collect();
        let normals = tris
            .iter()
            .map(|tri| {
                let [a, b, c] = tri.map(|v| Vec3::from_slice(&v));
                (b - a).cross(c - a).normalize_or_zero()
            })
            .collect();
        let mut tree = Vec::new();
        let mut roots = Vec::new();
        for t in targets {
            let mut ids = t
                .faces
                .as_ref()
                .map_or_else(|| (0_u32..).take(tris.len()).collect(), |ids| ids.to_vec());
            if ids.is_empty() {
                return Err("target region has no triangles".into());
            }
            roots.push(node(&tris, &mut ids, &mut tree)?);
        }
        Ok(Self {
            ctx,
            program,
            trees: ctx.upload(&tree)?,
            triangles: ctx.upload(&tris)?,
            normals,
            roots,
        })
    }

    pub(crate) const fn name(&self) -> &str {
        self.ctx.name
    }

    pub(crate) fn project(
        &self,
        queries: impl Iterator<Item = ([f32; 3], usize)>,
    ) -> Result<Vec<([f32; 3], Vec3, usize)>, String> {
        let data: Vec<_> = queries.map(|(p, i)| pack(p, self.roots[i])).collect();
        if data.is_empty() {
            return Ok(Vec::new());
        }
        let input = self.ctx.upload(&data)?;
        let output = self.ctx.array::<Packed>(data.len())?;
        let dispatch = self.program.bind(
            "project",
            data.len(),
            &[(0, &self.trees), (1, &self.triangles), (2, &input), (3, &output)],
        );
        self.ctx.run(&[dispatch], 1);
        self.ctx
            .read::<Packed>(&output)?
            .into_iter()
            .map(|[x, y, z, id]| {
                let i = id.to_bits() as usize;
                let n = self.normals.get(i).ok_or("GPU projection missed target")?;
                Ok(([x, y, z], *n, i))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn wgsl_is_valid() {
        kata_gpu::validate_wgsl(&super::source()).expect("WGSL validates");
    }
}
