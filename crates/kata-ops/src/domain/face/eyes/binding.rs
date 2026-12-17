use super::data::Data;
use crate::recipe::replay::Replayed;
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

fn preset(tree: &mut PartTree, path: &SemanticPath, key: &str, mix: &[(&str, f32)], report: &mut Replayed) {
    if tree.mapping.expressions.contains_key(key) {
        report
            .warnings
            .push(format!("Kept existing {key} binding instead of installing the preset."));
    } else {
        bind(tree, path, key, mix);
    }
}

// Compose just this part's contribution. Mouth and other authored bindings
// on the same standard expression belong to their own drivers.
fn compounds(
    tree: &mut PartTree,
    path: &SemanticPath,
    prefix: &str,
    report: &mut Replayed,
    preserve: impl Fn(&str) -> bool,
) {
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
        if !mix.is_empty() && !preserve(name) {
            if expressions
                .get(name)
                .is_some_and(|binds| binds.is_empty() || binds.iter().any(|b| b.part == *path))
            {
                report
                    .warnings
                    .push(format!("Kept existing {name} binding instead of adding the preset."));
            } else {
                expressions.entry(name.clone()).or_default().extend(mix);
            }
        }
    }
}

pub(super) fn face(tree: &mut PartTree, path: &SemanticPath, data: &Data, report: &mut Replayed) {
    for key in [
        "eye.blink",
        "eye.blink.L",
        "eye.blink.R",
        "eye.look_up",
        "eye.look_down",
        "eye.blink_arc",
        "eye.lower_lift",
    ] {
        if !tree.mapping.expressions.contains_key(key) {
            bind(tree, path, key, &[(key, 1.)]);
        }
    }
    // The rig replaces the native straight half-blink with a curved blink.
    let half = "eye.half";
    if let Some(binds) = tree.mapping.expressions.get(half) {
        if !matches!(binds.as_slice(), [b] if b.part == *path && b.morph == half && b.weight == 1.) {
            return;
        }
        report.losses.push(format!(
            "replaced the native {half} binding on {path} with the blink and its arc"
        ));
    }
    bind(
        tree,
        path,
        half,
        &[("eye.blink", data.motion.half), ("eye.blink_arc", 1.)],
    );
}

pub(super) const POSES: [&str; 8] = [
    "eye.wide",
    "eye.squint",
    "eye.angry",
    "eye.sad",
    "eye.wink.L",
    "eye.wink.R",
    "eye.smile.L",
    "eye.smile.R",
];

pub(super) fn poses(tree: &mut PartTree, path: &SemanticPath, enabled: bool, report: &mut Replayed) {
    if enabled {
        for key in POSES {
            preset(tree, path, key, &[(key, 1.)], report);
        }
        preset(
            tree,
            path,
            "eye.smile",
            &[("eye.smile.L", 1.), ("eye.smile.R", 1.)],
            report,
        );
        compounds(tree, path, "eye.", report, |_| false);
    } else {
        let dropped = POSES
            .into_iter()
            .filter(|key| !tree.parts[path].morphs.iter().any(|(k, _)| k == key))
            .collect::<Vec<_>>();
        remove(tree, |b| b.part == *path && dropped.contains(&b.morph.as_str()));
    }
}

fn remove(tree: &mut PartTree, matches: impl Fn(&MorphBind) -> bool) {
    tree.mapping.expressions.retain(|_, binds| {
        // An explicitly empty expression is part of the author's mapping.
        let empty = binds.is_empty();
        binds.retain(|b| !matches(b));
        empty || !binds.is_empty()
    });
}

pub(super) fn clear(tree: &mut PartTree, path: &SemanticPath) {
    remove(tree, |b| b.part == *path);
}

pub(super) fn brows(
    tree: &mut PartTree,
    path: &SemanticPath,
    data: &Data,
    report: &mut Replayed,
    original: &PartTree,
    face: &str,
) {
    for key in data.brows.poses.keys() {
        let [l, r] = super::opening::SIDES.map(|(side, _)| format!("{key}.{side}"));
        for name in [&l, &r] {
            preset(tree, path, name, &[(name, 1.)], report);
        }
        preset(tree, path, key, &[(&l, 1.), (&r, 1.)], report);
    }
    compounds(tree, path, "brow.", report, |name| {
        original
            .mapping
            .expressions
            .get(name)
            .is_some_and(|binds| binds.iter().any(|b| b.part.as_str() == face))
    });
}

pub(super) fn layer(tree: &mut PartTree, path: &SemanticPath, face: &SemanticPath) {
    let brow = tree.parts[path].regions.contains_key("brow.L");
    remove(tree, |b| b.part == *path && (!brow || b.morph.starts_with("eye.")));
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
                            && ["eye.blink", "eye.smile", "eye.wink"]
                                .iter()
                                .any(|k| b.morph == *k || b.morph == format!("{k}.{side}"))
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
