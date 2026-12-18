//! The parts a caller brings for the lids to close over, read from the character at rest.
use glam::DVec3;
use kata_kernel::matrix;
use kata_model::PartTree;

use super::data::{Data, Design, Keep, Pivot};
use super::joint;
use super::opening::SIDES;
use crate::recipe::replay;
use crate::{Error, input, parse, part};

pub(super) struct Surfaces {
    pub triangles: Vec<[DVec3; 3]>,
    /// Each vertex and triangle centre with the side whose eye joint turns it.
    pub points: Vec<(DVec3, Option<usize>)>,
    /// The mapped eye joints at rest, by side.
    pub joints: [Option<DVec3>; 2],
}

pub(super) fn gather(tree: &PartTree, face: &str, d: &Design, data: &Data) -> Result<Option<Surfaces>, Error> {
    let Some(own) = &d.support else { return Ok(None) };
    let face_key = parse(face)?;
    let eyes = SIDES.map(|(side, _)| joint(tree, &format!("{}{side}", data.joints.moving)).ok());
    let world = crate::world_matrices(tree);
    let joints = eyes.map(|at| at.map(|i| matrix(&world[usize::from(i)]).as_dmat4().w_axis.truncate()));
    if own.pivot == Some(Pivot::Keep(Keep::Joint)) && joints.contains(&None) {
        return Err(input(format!(
            "support.pivot \"joint\" keeps mapped {0}L and {0}R joints. Map both or give [out, up, forward]",
            data.joints.moving
        )));
    }
    let mut triangles = Vec::new();
    let mut points = Vec::new();
    for path in &own.parts {
        let key = parse(path)?;
        if key == face_key {
            return Err(input(
                "support names the parts behind the openings, not the face itself",
            ));
        }
        let mesh = part(tree, path)?;
        if mesh.recipe.iter().any(|step| replay::reads(step).contains(&face_key)) {
            return Err(input(format!(
                "support part {path} is built from {face}. Name parts made independently of the face"
            )));
        }
        let xyz: Vec<DVec3> = mesh.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
        triangles.extend(mesh.indices.iter().map(|tri| tri.map(|v| xyz[v as usize])));
        let turning = |i: usize| -> Option<usize> {
            let (rows, weights) = (mesh.joints.as_ref()?, mesh.weights.as_ref()?);
            eyes.iter().position(|eye| {
                eye.is_some_and(|eye| {
                    let share: f32 = rows[i]
                        .iter()
                        .zip(&weights[i])
                        .filter(|(j, _)| **j == eye)
                        .map(|(_, w)| w)
                        .sum();
                    share >= data.envelope.turning_weight
                })
            })
        };
        let turns: Vec<_> = (0..xyz.len()).map(turning).collect();
        points.extend(xyz.iter().copied().zip(turns.iter().copied()));
        // Triangle centres catch a crossing between widely spaced vertices. A centre turns with an eye
        // only where its whole triangle does.
        points.extend(mesh.indices.iter().map(|tri| {
            let [a, b, c] = tri.map(|v| v as usize);
            let side = turns[a].filter(|side| turns[b] == Some(*side) && turns[c] == Some(*side));
            ((xyz[a] + xyz[b] + xyz[c]) / 3., side)
        }));
    }
    Ok(Some(Surfaces {
        triangles,
        points,
        joints,
    }))
}
