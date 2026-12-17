use super::data::Data;
use crate::recipe::replay::Replayed;
use kata_model::{MorphBind, PartTree, SemanticPath, standard::standard};

fn target(path: &SemanticPath, morph: &str, weight: f32) -> MorphBind {
    MorphBind {
        part: path.clone(),
        morph: morph.to_owned(),
        weight,
    }
}

fn paired(path: &SemanticPath, key: &str, weight: f32) -> Vec<MorphBind> {
    super::opening::SIDES
        .map(|(side, _)| target(path, &format!("{key}.{side}"), weight))
        .into()
}

fn eye(path: &SemanticPath, key: &str, weight: f32, data: &Data) -> Vec<MorphBind> {
    match key {
        "eye.smile" => paired(path, key, weight),
        "eye.half" => vec![
            target(path, "eye.blink", weight * data.motion.half),
            target(path, "eye.blink_arc", weight),
        ],
        _ => vec![target(path, key, weight)],
    }
}

fn mouth_component(tree: &PartTree, key: &str, bind: &MorphBind) -> bool {
    let Some(recipe) = standard().expressions.compounds.get(key) else {
        return false;
    };
    recipe.keys().filter(|k| k.starts_with("mouth.")).any(|k| {
        bind.morph == *k
            || tree
                .mapping
                .expressions
                .get(k)
                .is_some_and(|targets| targets.iter().any(|b| b.part == bind.part && b.morph == bind.morph))
    })
}

// Other parts can already answer the name, especially after replacing a head.
// An empty expression or a different mix on this part belongs to the author.
fn accepts(tree: &PartTree, path: &SemanticPath, key: &str, mix: &[MorphBind], report: &mut Replayed) -> bool {
    let Some(binds) = tree.mapping.expressions.get(key) else {
        return true;
    };
    let local: Vec<_> = binds
        .iter()
        .filter(|b| b.part == *path && !mouth_component(tree, key, b))
        .collect();
    let same = local.len() == mix.len() && mix.iter().all(|b| local.contains(&b));
    if !binds.is_empty() && (local.is_empty() || same) {
        return true;
    }
    let warning = format!("Kept existing {key} binding instead of installing the preset.");
    if !report.warnings.contains(&warning) {
        report.warnings.push(warning);
    }
    false
}

fn preset(tree: &mut PartTree, path: &SemanticPath, key: &str, mix: Vec<MorphBind>, report: &mut Replayed) {
    if accepts(tree, path, key, &mix, report) {
        let binds = tree.mapping.expressions.entry(key.to_owned()).or_default();
        if !mix.iter().all(|b| binds.contains(b)) {
            binds.extend(mix);
        }
    }
}

// Compare with the standard eye controls even when the current smile and
// happy both point to the same authored morph.
fn compounds(
    tree: &mut PartTree,
    path: &SemanticPath,
    data: &Data,
    report: &mut Replayed,
    prior_face: Option<(&PartTree, &SemanticPath)>,
) {
    let prefix = if prior_face.is_some() { "brow." } else { "eye." };
    for (name, recipe) in &standard().expressions.compounds {
        // A mix just assembled from a custom eye control is not an authored mix.
        let (original, face) = prior_face.unwrap_or((&*tree, path));
        let expressions = &tree.mapping.expressions;
        let mut mix = Vec::new();
        let mut eyes = Vec::new();
        for (key, &weight) in recipe {
            if key.starts_with(prefix)
                && let Some(binds) = expressions.get(key)
            {
                mix.extend(
                    binds
                        .iter()
                        .filter(|b| b.part == *path)
                        .map(|b| target(path, &b.morph, weight * b.weight)),
                );
            }
            if key.starts_with("eye.") {
                eyes.extend(eye(face, key, weight, data));
            }
        }
        if !mix.is_empty() && accepts(original, face, name, &eyes, report) {
            preset(tree, path, name, mix, report);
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
        preset(tree, path, key, eye(path, key, 1., data), report);
    }
    // The rig replaces the native straight half-blink with a curved blink.
    let key = "eye.half";
    let mix = eye(path, key, 1., data);
    if let Some(binds) = tree.mapping.expressions.get_mut(key)
        && binds.iter().filter(|b| b.part == *path).eq([&target(path, key, 1.)])
    {
        binds.retain(|b| b.part != *path);
        binds.extend(mix);
        report.losses.push(format!(
            "replaced the native {key} binding on {path} with the blink and its arc"
        ));
    } else {
        preset(tree, path, key, mix, report);
    }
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

pub(super) fn poses(tree: &mut PartTree, path: &SemanticPath, enabled: bool, data: &Data, report: &mut Replayed) {
    if enabled {
        for key in POSES.into_iter().chain(["eye.smile"]) {
            preset(tree, path, key, eye(path, key, 1., data), report);
        }
        compounds(tree, path, data, report, None);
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
    prior_face: (&PartTree, &SemanticPath),
) {
    for key in data.brows.poses.keys() {
        let sides = paired(path, key, 1.);
        for b in &sides {
            preset(tree, path, &b.morph, vec![b.clone()], report);
        }
        preset(tree, path, key, sides, report);
    }
    compounds(tree, path, data, report, Some(prior_face));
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
            let binds = tree.mapping.expressions.entry(key.clone()).or_default();
            binds.retain(|b| b.part != *path);
            binds.push(target(path, &key, 1.));
        }
    }
}
