use super::data::Data;
use kata_model::{MorphBind, PartTree, SemanticPath};

fn bind(tree: &mut PartTree, path: &SemanticPath, key: &str, mix: &[(&str, f32)]) {
    let binds = tree.mapping.expressions.entry(key.to_owned()).or_default();
    binds.retain(|binding| binding.part != *path);
    binds.extend(mix.iter().map(|&(name, weight)| MorphBind {
        part: path.clone(),
        morph: name.to_owned(),
        weight,
    }));
}

pub(super) fn face(tree: &mut PartTree, path: &SemanticPath, data: &Data) {
    for key in [
        "eye.blink",
        "eye.blink.L",
        "eye.blink.R",
        "eye.look_up",
        "eye.look_down",
        "eye.blink_arc",
        "eye.lower_lift",
    ] {
        bind(tree, path, key, &[(key, 1.)]);
    }
    bind(
        tree,
        path,
        "eye.half",
        &[("eye.blink", data.motion.half), ("eye.blink_arc", 1.)],
    );
}

pub(super) fn clear(tree: &mut PartTree, path: &SemanticPath) {
    tree.mapping.expressions.retain(|_, binds| {
        binds.retain(|b| b.part != *path);
        !binds.is_empty()
    });
}

pub(super) fn layer(tree: &mut PartTree, path: &SemanticPath, face: &SemanticPath, data: &Data) {
    let mesh = &tree.parts[path];
    let has = |name: &str| mesh.morphs.iter().any(|(n, _)| n == name);
    for (key, binds) in &mut tree.mapping.expressions {
        let inherited: Vec<_> = binds
            .iter()
            .filter(|b| b.part == *face && has(&b.morph))
            .map(|b| MorphBind {
                part: path.clone(),
                ..b.clone()
            })
            .collect();
        binds.extend(inherited);
        if has("retract.L")
            && ["eye.blink", "eye.wink", "eye.smile", "eye.half"]
                .iter()
                .any(|k| key == k || key == &format!("{k}.L") || key == &format!("{k}.R"))
        {
            for (side, _) in super::opening::SIDES {
                if key.split('.').nth(2).is_none_or(|s| s == side) {
                    binds.push(MorphBind {
                        part: path.clone(),
                        morph: format!("retract.{side}"),
                        weight: if key == "eye.half" { data.motion.half } else { 1. },
                    });
                }
            }
        }
    }
    let controls = super::opening::SIDES
        .into_iter()
        .flat_map(|(side, _)| super::motion::yaw_controls(side))
        .chain(["eye.pupil_small".to_owned()]);
    for key in controls {
        if tree.parts[path].morphs.iter().any(|(name, _)| name == &key) {
            bind(tree, path, &key, &[(&key, 1.)]);
        }
    }
}
