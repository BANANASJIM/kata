use std::collections::BTreeMap;

use kata_model::standard::Standard;
use kata_model::{MorphBind, PartTree, SemanticPath};

use crate::names::Matcher;
use crate::report::{Item, Status};

pub type Expressions = BTreeMap<String, Vec<MorphBind>>;

pub fn infer(
    tree: &PartTree,
    authored: &Expressions,
    matcher: &Matcher,
    standard: &Standard,
) -> (Expressions, Vec<Item>) {
    let mut morphs: Vec<(String, SemanticPath, String)> = Vec::new();
    for (path, mesh) in &tree.parts {
        for (name, morph) in &mesh.morphs {
            if morph
                .positions
                .iter()
                .any(|delta| delta.iter().any(|&value| value != 0.0))
            {
                morphs.push((matcher.morph(name), path.clone(), name.clone()));
            }
        }
    }
    let mut expressions = authored.clone();
    let mut items: Vec<Item> = authored
        .iter()
        .map(|(name, binds)| {
            Item::new(
                name,
                Status::Authored,
                1.0,
                format!("given by the character ({} binds)", binds.len()),
            )
        })
        .collect();
    for (name, aliases) in matcher.expressions() {
        if expressions.contains_key(name) || !standard.is_expression(name) {
            continue;
        }
        let hit = aliases.iter().find_map(|alias| {
            let binds: Vec<MorphBind> = morphs
                .iter()
                .filter(|(normal, _, _)| alias.is_match(normal))
                .map(|(_, part, morph)| MorphBind {
                    part: part.clone(),
                    morph: morph.clone(),
                    weight: 1.0,
                })
                .collect();
            (!binds.is_empty()).then(|| (alias.as_str().to_owned(), binds))
        });
        if let Some((alias, binds)) = hit {
            let morph = binds[0].morph.clone();
            items.push(Item::new(
                name,
                Status::Inferred,
                1.0,
                format!(
                    "{} morph {morph} matches {alias} on {} parts",
                    matcher.name,
                    binds.len()
                ),
            ));
            expressions.insert(name.clone(), binds);
        }
    }
    compose(&mut expressions, &mut items, standard);
    let known = standard
        .expressions
        .controls
        .values()
        .flatten()
        .chain(standard.expressions.compounds.keys());
    for name in known {
        if !expressions.contains_key(name) {
            items.push(Item::new(name, Status::Missing, 0.0, "no morph matches its names"));
        }
    }
    (expressions, items)
}

fn compose(expressions: &mut Expressions, items: &mut Vec<Item>, standard: &Standard) {
    for (name, recipe) in &standard.expressions.compounds {
        if expressions.contains_key(name) {
            continue;
        }
        let (have, lack): (Vec<_>, Vec<_>) = recipe.keys().partition(|control| expressions.contains_key(*control));
        if !recipe.is_empty() && have.is_empty() {
            continue;
        }
        let binds: Vec<MorphBind> = recipe
            .iter()
            .filter_map(|(control, weight)| Some((expressions.get(control)?, weight)))
            .flat_map(|(binds, weight)| {
                binds.iter().map(move |bind| MorphBind {
                    weight: bind.weight * weight,
                    ..bind.clone()
                })
            })
            .collect();
        let used = if have.is_empty() {
            "nothing: the rest face".to_owned()
        } else {
            join(&have)
        };
        let missing = if lack.is_empty() {
            String::new()
        } else {
            format!("; without {}", join(&lack))
        };
        let evidence = format!("composed from {used}{missing}");
        #[allow(clippy::cast_precision_loss)]
        let confidence = if recipe.is_empty() {
            1.0
        } else {
            have.len() as f32 / recipe.len() as f32
        };
        items.push(Item::new(name, Status::Composed, confidence, evidence));
        expressions.insert(name.clone(), binds);
    }
}

fn join(names: &[&String]) -> String {
    names.iter().map(|name| name.as_str()).collect::<Vec<_>>().join(", ")
}
