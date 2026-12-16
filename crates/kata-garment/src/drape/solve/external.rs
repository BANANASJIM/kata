//! Solve in welded point space, carry results back to the original render
//! rows. No dependency on a body generator or a particular skin topology.
use super::{Cloth, Collider, Network, Node, Vec3, colors, curvature, gpu};
use crate::fit::{self, Contact};
use kata_kernel::{
    field::{Similarity, displace_mesh},
    spec::{Point, locate},
};
use kata_lib::{mesh::position_remap, topology::Opposites};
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
    pub last_step_m: f32,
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
        let Network { nodes, .. } = self.solve.mesh(&x, &faces, self.friction)?;
        let mut free: Vec<_> = nodes.iter().map(|node| node.mass > 0.).collect();
        for &i in &self.pins {
            free[*leader.get(i).ok_or("pin outside garment vertex range")?] = false;
        }
        let moving: Vec<_> = (0..x.len()).filter(|&i| free[i]).collect();
        let scene = gpu::Scene {
            nodes: &nodes,
            groups: &colors(&nodes, &moving),
            faces: &faces,
            creases: &[],
            cloth: &self.solve,
            colliders,
            motion: None,
        };
        let (last_step_m, backend) = scene.settle(&mut x, &free, &moving)?;
        let mut mesh = displace_mesh(&aligned, &|i, p| x[leader[i]] - p).unwrap_or_else(|| aligned.clone());
        let count = x.len();
        crate::bind(
            &mut mesh,
            Some((body, &colliders[0].projector)),
            kata_lib::blend::Joints::of(tree),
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
            last_step_m,
        })
    }
}

impl Cloth {
    pub(super) fn mesh(&self, x: &[Vec3], faces: &[[u32; 3]], friction: f32) -> Result<Network, String> {
        let mut nodes: Vec<_> = (0..x.len()).map(|_| Node::default()).collect();
        let mut edges = Opposites::default();
        for face in faces {
            let tri = face.map(|i| i as usize);
            let [origin, end, tip] = tri.map(|i| x[i]);
            let area = (end - origin).cross(tip - origin).length() / 6.;
            if area <= 0. {
                return Err("degenerate cloth face, weld seams before simulation".into());
            }
            for ([i, j, k], far) in edges.corners(tri) {
                nodes[i].lump(area, self.density, self.guide, self.dt);
                nodes[i].surface.friction = friction;
                if let Some(l) = far {
                    // Preserve the placed curvature of an interior edge.
                    let rest = x[k] + x[l] - x[i] - x[j];
                    curvature(&mut nodes, [i, j, k, l], [-1., -1., 1., 1.], rest, self.bend);
                } else {
                    let length = x[i].distance(x[j]);
                    super::connect(&mut nodes, [i, j], length, self.stretch, None);
                }
            }
        }
        if nodes.iter().any(|n| !n.mass.is_finite()) {
            return Err("each cloth vertex needs finite positive incident mass".into());
        }
        Ok(Network { nodes, creases: vec![] })
    }
}
