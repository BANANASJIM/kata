//! Rest geometry from the mesh, independent of the design that generated it.
use glam::DVec3;
use kata_face::Rig;
use kata_kernel::{matrix, spec::point};
use kata_model::{Mesh, PartTree, SemanticPath, bounds};
use serde_json::{Value, json};

use super::opening::{Opening, openings};
use super::{data::data, frame::surface_plane, joint};
use crate::{Error, input};

struct Iris {
    center: DVec3,
    low: DVec3,
    high: DVec3,
}

fn iris(tree: &PartTree, key: &SemanticPath) -> Option<Iris> {
    tree.parts.iter().find_map(|(path, mesh)| {
        let [low, high] = if let Some(region) = mesh.regions.get(key.as_str()) {
            bounds(mesh.face_vertices(region).iter().map(|&v| mesh.positions[v as usize]))
        } else if path == key {
            bounds(mesh.positions.iter().copied())
        } else {
            return None;
        }
        .map(|p| DVec3::from(p.map(f64::from)));
        if low.y >= high.y || low.x >= high.x {
            return None;
        }
        let center = mesh.landmarks.get(&format!("{key}.center")).map_or_else(
            || (low + high) / 2.,
            |&mark| point(mesh, &mesh.positions, mark).as_dvec3(),
        );
        Some(Iris { center, low, high })
    })
}

fn upper_gap(upper: &[DVec3], iris: &Iris) -> Option<f64> {
    upper
        .windows(2)
        .filter_map(|edge| {
            let t = (iris.center.x - edge[0].x) / (edge[1].x - edge[0].x);
            (0.0..=1.0).contains(&t).then(|| edge[0].lerp(edge[1], t).y)
        })
        .max_by(f64::total_cmp)
        .map(|y| y - iris.high.y)
}

fn measure(face: &Mesh, o: &Opening, disk: Option<&Iris>, pivot: Option<DVec3>) -> (Value, f64) {
    let ids = o.ring();
    let [low, high] = bounds(ids.iter().map(|&v| face.positions[v])).map(|p| DVec3::from(p.map(f64::from)));
    let center = (low + high) / 2.;
    let rim: Vec<_> = ids
        .iter()
        .map(|&v| DVec3::from(face.positions[v].map(f64::from)))
        .collect();
    let upper = &rim[..o.upper.len()];
    let mut values = json!({
        "width_m":o.width, "spacing_m":o.spacing,
        "height":(high.y-low.y)/o.width,
        "corner_recess":(upper[0].z-upper[upper.len()-1].z)/o.spacing,
    });
    let (offset, slope) = surface_plane(&rim);
    let surface = |p: DVec3| offset + p.truncate().dot(slope);
    if let Some(joint) = pivot {
        values["ball_depth"] = json!((surface(disk.map_or(center, |iris| iris.center)) - joint.z) / o.spacing);
    }
    if let Some(iris) = disk {
        let size = (iris.high - iris.low) / o.width;
        let local = (iris.center - center) / o.width;
        values["iris_width"] = json!(size.x);
        values["iris_height"] = json!(size.y);
        values["iris_out"] = json!(local.x * o.sign);
        values["iris_up"] = json!(local.y);
        values["iris_depth"] = json!((surface(iris.center) - iris.center.z) / o.width);
        values["radius"] = json!(pivot.map(|p| p.distance(iris.center) / o.width));
        values["upper_cover"] =
            json!(upper_gap(upper, iris).map(|gap| (-gap / (iris.high.y - iris.low.y)).clamp(0., 1.)));
    }
    // At +45 degrees the common 1/sqrt(2) factor cancels in the R/L ratio.
    let projected = rim.iter().map(|p| p.x - p.z);
    let width = projected.clone().fold(f64::NEG_INFINITY, f64::max) - projected.fold(f64::INFINITY, f64::min);
    (values, width)
}

pub(in crate::domain::face) fn append(report: &mut Value, tree: &PartTree, rig: &Rig) -> Result<(), Error> {
    let face = rig.part(tree).map_err(input)?;
    // A face rig can have landmark chains without open boundaries.
    let Ok(pair) = openings(face) else {
        return Ok(());
    };
    let data = data()?;
    let world = crate::world_matrices(tree);
    let down = if face.params(super::RIG.name).is_some() {
        let pose = super::gaze::gaze(tree, &data, [0., -data.motion.pitch], 0., None, DVec3::Z)?;
        let mut posed = crate::pose(tree, &pose, None)?;
        for (path, positions) in kata_kernel::evaluate(&posed) {
            posed.parts.get_mut(&path).expect("evaluated part").positions = positions;
        }
        Some(posed)
    } else {
        None
    };
    let mut projected = [0.; 2];
    for (o, width) in pair.iter().zip(&mut projected) {
        let name = format!("eye.{}", o.side);
        let key = rig.features.get(&name).and_then(|f| f.iris.as_ref());
        let disk = key.and_then(|k| iris(tree, k));
        let pivot = joint(tree, &format!("{}{}", data.joints.moving, o.side))
            .ok()
            .map(|index| matrix(&world[usize::from(index)]).w_axis.truncate().as_dvec3());
        let (values, span) = measure(face, o, disk.as_ref(), pivot);
        report["eyes"][o.side] = values;
        if let Some(posed) = &down
            && let Some(disk) = key.and_then(|k| iris(posed, k))
        {
            let points = &posed.parts[&rig.part].positions;
            let upper: Vec<_> = o.upper.iter().map(|&v| DVec3::from(points[v].map(f64::from))).collect();
            report["eyes"][o.side]["sclera_band_down"] =
                json!(upper_gap(&upper, &disk).map(|gap| gap.max(0.) / o.width));
        }
        *width = span;
    }
    let [near, far] = projected;
    report["far_near_45"] = json!((near > 0.).then(|| far / near));
    Ok(())
}
