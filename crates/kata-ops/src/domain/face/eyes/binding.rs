use super::data::Data;
use kata_model::{MorphBind, PartTree, SemanticPath, standard::standard};

fn bind(tree: &mut PartTree, path: &SemanticPath, key: &str, mix: &[(&str, f32)]) {
    let binds = tree.mapping.expressions.entry(key.to_owned()).or_default();
    binds.retain(|binding| binding.part != *path);
    binds.extend(mix.iter().map(|&(name, weight)| MorphBind {
        part: path.clone(),
        morph: name.to_owned(),
        weight,
    }));
}

// Compose just this part's contribution. Mouth and other authored bindings
// on the same standard expression belong to their own drivers.
fn compounds(tree: &mut PartTree, path: &SemanticPath, prefix: &str) {
    let expressions = &mut tree.mapping.expressions;
    for (name, recipe) in &standard().expressions.compounds {
        let mut mix = Vec::new();
        for (key, weight) in recipe {
            if key.starts_with(prefix)
                && let Some(binds) = expressions.get(key)
            {
                mix.extend(binds.iter().filter(|b| b.part == *path).map(|b| MorphBind {
                    weight: weight * b.weight,
                    ..b.clone()
                }));
            }
        }
        if !mix.is_empty() {
            let binds = expressions.entry(name.clone()).or_default();
            binds.retain(|b| b.part != *path || !b.morph.starts_with(prefix));
            binds.extend(mix);
        }
    }
}

pub(super) fn face(tree: &mut PartTree, path: &SemanticPath, data: &Data, expressive: bool) {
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
    if expressive {
        for key in [
            "eye.wide",
            "eye.squint",
            "eye.angry",
            "eye.sad",
            "eye.wink.L",
            "eye.wink.R",
            "eye.smile.L",
            "eye.smile.R",
        ] {
            bind(tree, path, key, &[(key, 1.)]);
        }
        bind(tree, path, "eye.smile", &[("eye.smile.L", 1.), ("eye.smile.R", 1.)]);
        compounds(tree, path, "eye.");
    } else {
        // Dropping the preset removes only bindings to targets that disappeared.
        let mesh = &tree.parts[path];
        tree.mapping.expressions.retain(|_, binds| {
            binds.retain(|b| {
                b.part != *path || !b.morph.starts_with("eye.") || mesh.morphs.iter().any(|(name, _)| *name == b.morph)
            });
            !binds.is_empty()
        });
    }
}

pub(super) fn clear(tree: &mut PartTree, path: &SemanticPath) {
    tree.mapping.expressions.retain(|_, binds| {
        binds.retain(|b| b.part != *path);
        !binds.is_empty()
    });
}

pub(super) fn layer(tree: &mut PartTree, path: &SemanticPath, face: &SemanticPath, data: &Data) {
    if tree.parts[path].regions.contains_key("brow.L") {
        for key in data.brows.poses.keys() {
            let [l, r] = super::opening::SIDES.map(|(side, _)| format!("{key}.{side}"));
            for name in [&l, &r] {
                bind(tree, path, name, &[(name, 1.)]);
            }
            bind(tree, path, key, &[(&l, 1.), (&r, 1.)]);
        }
        compounds(tree, path, "brow.");
        return;
    }
    let mesh = &tree.parts[path];
    let has = |name: &str| mesh.morphs.iter().any(|(n, _)| n == name);
    for binds in tree.mapping.expressions.values_mut() {
        let inherited: Vec<_> = binds
            .iter()
            .filter(|b| b.part == *face && has(&b.morph))
            .map(|b| MorphBind {
                part: path.clone(),
                ..b.clone()
            })
            .collect();
        binds.extend(inherited);
        if has("retract.L") {
            // Read the actual closure weights, including the half blink in a mix.
            for (side, _) in super::opening::SIDES {
                let weight: f32 = binds
                    .iter()
                    .filter(|b| {
                        b.part == *face
                            && (b.morph == "eye.blink"
                                || ["eye.blink", "eye.smile", "eye.wink"]
                                    .iter()
                                    .any(|k| b.morph == format!("{k}.{side}")))
                    })
                    .map(|b| b.weight)
                    .sum();
                if weight != 0. {
                    binds.push(MorphBind {
                        part: path.clone(),
                        morph: format!("retract.{side}"),
                        weight,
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
