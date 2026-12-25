use kata_kernel::{field::morph_target, spec::point, weights};
use kata_model::{Anchor, DROPPED_WEIGHT, Mesh};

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
