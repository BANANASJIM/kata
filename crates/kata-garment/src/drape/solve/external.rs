//! Solve in welded point space, carry results back to the original render
//! rows. No dependency on a body generator or a particular skin topology.
use super::{Cloth, Collider, Vec3, index};
use crate::fit::{self, Contact};
use kata_kernel::{
    field::{Similarity, displace_mesh},
    spec::{Point, locate},
};
use kata_lib::mesh::position_remap;
use kata_model::{Mesh, PartTree};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fit {
    pub body: Contact,
    #[serde(default)]
    align: Vec<[Point; 2]>,
    #[serde(default)]
    pub pins: Vec<usize>,
    #[serde(default)]
    solve: Cloth,
    #[serde(default)]
    friction: f32,
}

pub struct Fitted {
    pub mesh: Mesh,
    pub before: fit::Review,
    pub after: fit::Review,
    pub backend: String,
    pub peak_m: f32,
}

pub(super) fn welded(mesh: &Mesh) -> (Vec<usize>, Vec<[u32; 3]>) {
    let remap = position_remap(&mesh.positions);
    let faces = mesh.indices.iter().map(|f| f.map(|i| remap[i as usize])).collect();
    (remap.into_iter().map(|i| i as usize).collect(), faces)
}

impl Fit {
    pub fn apply(&self, tree: &PartTree, source: &Mesh, body: &Mesh) -> Result<Fitted, String> {
        self.solve.validate()?;
        if self.friction < 0. || source.indices.is_empty() {
            return Err("use a triangulated garment and nonnegative friction".into());
        }
        let collider = Collider::new(&self.body, body)?;
        let samples = self
            .align
            .iter()
            .map(|[from, to]| {
                let point = |at| locate(tree, &tree.mapping.bones, at).map_err(|e| e.to_string());
                let p = point(from)?;
                Ok((p, point(to)? - p))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let aligned = if samples.is_empty() {
            source.clone()
        } else {
            let transform = Similarity::fit(&samples).map_err(|e| e.to_string())?;
            displace_mesh(source, &|_, p| transform.shift(p)).unwrap_or_else(|| source.clone())
        };
        let colliders = &[collider];
        let before = fit::review(&aligned, &aligned, colliders)?;
        let (leader, faces) = welded(&aligned);
        let mut x: Vec<Vec3> = aligned.positions.iter().copied().map(Vec3::from).collect();
        let mut fixed: Vec<_> = leader
            .iter()
            .enumerate()
            .filter_map(|(i, &j)| (i != j).then_some(index(i)))
            .collect();
        for &i in &self.pins {
            fixed.push(index(*leader.get(i).ok_or("pin outside garment vertex range")?));
        }
        let (peak_m, backend) = if self.solve.steps == 0 {
            (0., "placement".into())
        } else {
            let b = self.solve.membrane(&x, faces, fixed);
            self.solve
                .settle(&mut x, b, colliders, self.friction, super::Constraints::default())?
        };
        let mut mesh = displace_mesh(&aligned, &|i, p| x[leader[i]] - p).unwrap_or_else(|| aligned.clone());
        let count = x.len();
        crate::bind_skin(
            crate::Binding::Attached,
            &mut mesh,
            Some((body, &colliders[0].projector)),
            &[],
            None,
            count,
            |i| leader[i],
        )?;
        let after = fit::review(&aligned, &mesh, colliders)?;
        Ok(Fitted {
            mesh,
            before,
            after,
            backend,
            peak_m,
        })
    }
}
