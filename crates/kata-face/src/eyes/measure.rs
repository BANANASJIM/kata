//! Rest geometry from the mesh, independent of the design that generated it.
use crate::Rig;
use glam::{DVec3, Mat4};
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

fn iris(tree: &PartTree, key: &SemanticPath, skin: Option<&[Mat4]>) -> Result<Option<Iris>, Error> {
    for (path, mesh) in &tree.parts {
        let region = mesh.regions.get(key.as_str());
        if region.is_none() && path != key {
            continue;
        }
        let points = match skin {
            Some(skin) => kata_kernel::skin_points(mesh, skin).map_err(input)?,
            None => mesh.positions.clone(),
        };
        let [low, high] = region
            .map_or_else(
                || bounds(points.iter().copied()),
                |region| bounds(mesh.face_vertices(region).iter().map(|&v| points[v as usize])),
            )
            .map(|p| DVec3::from(p.map(f64::from)));
        if low.y >= high.y || low.x >= high.x {
            continue;
        }
        let center = mesh
            .landmarks
            .get(&format!("{key}.center"))
            .map_or_else(|| (low + high) / 2., |&mark| point(mesh, &points, mark).as_dvec3());
        return Ok(Some(Iris { center, low, high }));
    }
    Ok(None)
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

pub fn append(report: &mut Value, tree: &PartTree, rig: &Rig, pitch: Option<f64>) -> Result<(), Error> {
    let face = rig.part(tree).map_err(input)?;
    // A face rig can have landmark chains without open boundaries.
    let Ok(pair) = openings(face) else {
        return Ok(());
    };
    let mut data = data()?;
    let world = tree.skeleton.as_ref().map_or_default(kata_kernel::world_matrices);
    let mut projected = [0.; 2];
    for (o, width) in pair.iter().zip(&mut projected) {
        let name = format!("eye.{}", o.side);
        let key = rig.features.get(&name).and_then(|f| f.iris.as_ref());
        let disk = key.map(|k| iris(tree, k, None)).transpose().map_err(input)?.flatten();
        let pivot = joint(tree, &format!("{}{}", data.joints.moving, o.side))
            .ok()
            .map(|index| matrix(&world[usize::from(index)]).w_axis.truncate().as_dvec3());
        let (values, span) = measure(face, o, disk.as_ref(), pivot);
        report["eyes"][o.side] = values;
        *width = span;
    }
    if let Some(angle) = pitch {
        data.motion.pitch = angle;
        travel(report, tree, rig, &pair, &data)?;
    }
    let [near, far] = projected;
    report["far_near_45"] = json!((near > 0.).then(|| far / near));
    Ok(())
}

fn travel(
    report: &mut Value,
    tree: &PartTree,
    rig: &Rig,
    pair: &[Opening],
    data: &super::data::Data,
) -> Result<(), Error> {
    let neutral = kata_kernel::skinning(tree);
    let mut sources = Vec::new();
    for o in pair {
        let Some(key) = rig
            .features
            .get(&format!("eye.{}", o.side))
            .and_then(|f| f.iris.as_ref())
        else {
            continue;
        };
        if let Some(disk) = iris(tree, key, Some(&neutral))? {
            sources.push((o, key, disk.center));
        }
    }
    if sources.is_empty() {
        return Ok(());
    }
    let angle = data.motion.pitch;
    for (name, turn) in [
        ("left", [angle, 0.]),
        ("right", [-angle, 0.]),
        ("up", [0., angle]),
        ("down", [0., -angle]),
    ] {
        let pose = super::gaze::gaze(tree, data, turn, 0., None, DVec3::Z)?;
        let posed = kata_kernel::pose(tree, &pose, Some(&tree.mapping)).map_err(input)?;
        let skin = kata_kernel::skinning(&posed);
        let face = (name == "down")
            .then(|| kata_kernel::skin_points(&posed.parts[&rig.part], &skin))
            .transpose()
            .map_err(input)?;
        for &(o, key, center) in &sources {
            let Some(disk) = iris(&posed, key, Some(&skin))? else {
                continue;
            };
            let values = &mut report["eyes"][o.side];
            values["iris_travel"]["degrees"] = json!(angle);
            values["iris_travel"][name] = json!(((disk.center - center) / o.width).to_array());
            if let Some(points) = &face {
                let upper: Vec<_> = o.upper.iter().map(|&v| DVec3::from(points[v].map(f64::from))).collect();
                values["sclera_band_down"] = json!(upper_gap(&upper, &disk).map(|gap| gap.max(0.) / o.width));
            }
        }
    }
    Ok(())
}
