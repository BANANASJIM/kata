use glam::Vec3;
use kata_kernel::{
    field::morph_target,
    spec::{landmarks, point},
    weights,
};
use kata_lib::strip::Strip;
use kata_model::{Anchor, DROPPED_WEIGHT, Mesh};
use serde::{Deserialize, Serialize};

type Rows = Vec<[f32; 3]>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    curve: String,
    offsets: Rows,
    v: f32,
}

pub fn expanded(values: &[[f32; 3]], count: usize) -> Result<Rows, String> {
    match values {
        [one] => Ok(vec![*one; count]),
        all if all.len() == count => Ok(values.to_vec()),
        _ => Err(format!("expected one or {count} vectors, got {}", values.len())),
    }
}

pub fn strip_on(driver: &Mesh, rows: &[Row]) -> Result<(Mesh, Vec<Anchor>), String> {
    if rows.len() < 2 {
        return Err("give at least two rows".into());
    }
    let mut strip = Strip::default();
    let mut anchors = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let chain = landmarks(driver, &row.curve);
        if chain.is_empty() {
            return Err(format!("no marks on curve {}", row.curve));
        }
        let offsets = expanded(&row.offsets, chain.len())?;
        let points: Rows = chain
            .into_iter()
            .zip(offsets)
            .map(|((_, a), d)| {
                anchors.push(a);
                (point(driver, &driver.positions, a) + Vec3::from(d)).to_array()
            })
            .collect();
        strip.row(&points, row.v, i == 0).map_err(|e| format!("row {i}: {e}"))?;
    }
    Ok((strip.finish(), anchors))
}

pub fn bind_skin(mesh: &mut Mesh, driver: &Mesh, anchors: &[Anchor], seam: bool) -> Result<(), String> {
    mesh.joints = None;
    mesh.weights = None;
    mesh.attributes.remove(DROPPED_WEIGHT);
    if let (Some(joints), Some(weights)) = (&driver.joints, &driver.weights) {
        let skin = anchors
            .iter()
            .map(|&a| {
                // A coincident stitch needs the same accumulation order in
                // every pose. Re-ranking its influences can open a tiny gap.
                if seam && let Some(k) = a.barycentric.iter().position(|&w| w >= 1.) {
                    let i = driver.indices[a.face as usize][k] as usize;
                    return Ok(joints[i].iter().copied().zip(weights[i].iter().copied()).collect());
                }
                weights::interpolate(driver, a).map(|v| weights::normalized(v.into_iter()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        weights::bind(mesh, skin);
    }
    Ok(())
}

pub fn inherit_morphs(mesh: &mut Mesh, driver: &Mesh, anchors: &[Anchor], inherit: impl Fn(&String) -> bool) {
    mesh.morphs.clear();
    for (name, morph) in &driver.morphs {
        if inherit(name) {
            let values = anchors
                .iter()
                .map(|&a| point(driver, &morph.positions, a).to_array())
                .collect();
            mesh.morphs.push((name.clone(), morph_target(mesh, values)));
        }
    }
}
