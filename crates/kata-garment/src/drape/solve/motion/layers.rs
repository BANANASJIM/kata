//! Assemble one contact world. Offset topology once and keep render rows
//! separate so the cache slices can be applied without remeshing.
use super::{Cloth, Face, MotionReport, MotionSettings, Network, Points, Vec3, bake};
use crate::drape::Draft;
use kata_model::{Column, Mesh};

pub struct Layer<'a> {
    pub mesh: &'a Mesh,
    pub draft: Option<Draft>,
    pub pins: Vec<usize>,
    pub frames: Vec<Column<[f32; 3]>>,
}

#[derive(Default)]
struct World {
    positions: Points,
    faces: Vec<Face>,
    leader: Vec<usize>,
    network: Network,
    pins: Vec<usize>,
}

impl World {
    fn append(&mut self, layer: Layer<'_>, cloth: &Cloth, friction: f32, track: &mut [Points]) -> Result<(), String> {
        let mesh = layer.mesh;
        let n = mesh.positions.len();
        if mesh.indices.is_empty() || layer.frames.len() + 1 != track.len() || layer.frames.iter().any(|f| f.len() != n)
        {
            return Err("motion requires thin triangles and fixed vertex counts in every pose".into());
        }
        let mut pinned = vec![false; n];
        let (leader, faces, mut network) = if let Some(mut draft) = layer.draft {
            let a = draft.assemble()?;
            if a.rest.len() != n || a.strip.indices.as_slice() != mesh.indices.as_ref() {
                return Err("motion needs the original thin panel topology, drape with thickness=0".into());
            }
            draft.solve.dt = cloth.dt;
            draft.solve.guide = cloth.guide;
            for cut in draft.panels.values_mut() {
                cut.guide = None;
                cut.pulls.clear();
            }
            let network = a.network(&draft, &a.guides(&draft)?, None)?;
            for (i, &j) in a.leader.iter().enumerate() {
                pinned[j] |= a.pinned[i];
            }
            let faces = a.simulation_faces();
            (a.leader, faces, network)
        } else {
            let (leader, faces) = super::super::external::welded(mesh);
            let x: Vec<_> = mesh.positions.iter().copied().map(Vec3::from).collect();
            let network = cloth.mesh(&x, &faces, friction)?;
            (leader, faces, network)
        };
        for i in layer.pins {
            pinned[*leader.get(i).ok_or("pin outside garment vertex range")?] = true;
        }
        let pins: Vec<_> = (0..n).filter(|&i| pinned[i]).collect();
        for (row, positions) in track
            .iter_mut()
            .zip(std::iter::once(&mesh.positions).chain(&layer.frames))
        {
            row.extend(pins.iter().map(|&i| positions[i]));
        }

        let offset = self.positions.len();
        u32::try_from(offset + n).map_err(|e| e.to_string())?;
        for (i, &j) in leader.iter().enumerate() {
            if Vec3::from(mesh.positions[i]) != Vec3::from(mesh.positions[j]) {
                return Err(format!("open seam at row {i}, re-drape before motion"));
            }
        }
        for node in &mut network.nodes {
            for link in &mut node.links {
                link.other += offset;
            }
            for (other, _) in &mut node.bends {
                *other += offset;
            }
        }
        for hinge in &mut network.creases {
            hinge.ids = hinge.ids.map(|i| i + offset);
            hinge.release = 0.;
        }
        self.positions.extend_from_slice(&mesh.positions);
        self.network.nodes.extend(network.nodes);
        self.network.creases.extend(network.creases);
        self.pins.extend(pins.into_iter().map(|i| i + offset));
        self.leader.extend(leader.into_iter().map(|i| i + offset));
        let base = u32::try_from(offset).expect("checked combined topology");
        self.faces.extend(faces.into_iter().map(|face| face.map(|i| i + base)));
        Ok(())
    }
}

pub fn garment_motion(
    mut layers: Vec<Layer<'_>>,
    body: &Mesh,
    frames: &[Column<[f32; 3]>],
    settings: &MotionSettings,
) -> Result<(Points, MotionReport), String> {
    if frames.is_empty()
        || body.indices.is_empty()
        || layers.is_empty()
        || frames.iter().any(|f| f.len() != body.positions.len())
    {
        return Err("give a garment, a body surface and at least one pose after bind".into());
    }
    let cloth = settings.solver(frames.len() + 1)?;
    layers[0].pins.extend(&settings.pins);
    let mut track: Vec<_> = std::iter::once(&body.positions)
        .chain(frames)
        .map(|f| f.to_vec())
        .collect();
    let mut world = World::default();
    for layer in layers {
        world.append(layer, &cloth, settings.friction, &mut track)?;
    }
    let mut fixed: Vec<_> = world
        .leader
        .iter()
        .enumerate()
        .map(|(i, &j)| i != j || world.network.nodes[i].mass == 0.)
        .collect();
    for &i in &world.pins {
        fixed[i] = true;
    }
    let points = track.concat();
    let motion = settings.track(&points, &body.indices, body.positions.len(), &world.pins);
    let (mut cache, report) = bake(&world.positions, &world.faces, &world.network, &fixed, &cloth, motion)?;
    for frame in cache.chunks_exact_mut(world.positions.len()) {
        for (i, &j) in world.leader.iter().enumerate() {
            frame[i] = frame[j];
        }
    }
    Ok((cache, report))
}
