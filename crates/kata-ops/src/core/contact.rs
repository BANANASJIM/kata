//! Contact parts garment and surface ops measure against.
use kata_garment::fit::{Collider, Contact};
use kata_model::PartTree;

use crate::{Error, input, part};

pub fn colliders<'a>(tree: &'a PartTree, path: &str, rules: &'a [Contact]) -> Result<Vec<Collider<'a>>, Error> {
    rules
        .iter()
        .map(|rule| {
            if rule.part.as_str() == path {
                return Err(input(
                    "self crossings are already measured, name a different contact part",
                ));
            }
            Collider::new(rule, part(tree, rule.part.as_str())?).map_err(|e| input(format!("{}: {e}", rule.part)))
        })
        .collect()
}
