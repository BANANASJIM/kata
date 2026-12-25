use std::collections::{BTreeMap, BTreeSet};

use super::{
    data::Data,
    lids::{BLINK, sided},
    opening::SIDES,
};

/// What an expression sets: morph names with their weights.
pub type Binds = BTreeMap<String, Vec<(String, f32)>>;

/// Each eye morph of the face by its own name, both sides of a pair by the name they share, and the half blink.
/// `made` are the ones the rig wrote, whatever they are called.
#[must_use]
pub fn expressions<'a>(morphs: impl Iterator<Item = &'a str>, made: &BTreeSet<String>, data: &Data) -> Binds {
    let names: Vec<_> = morphs
        .filter(|&name| name.starts_with("eye.") || made.contains(name))
        .collect();
    let mut binds: Binds = names
        .iter()
        .map(|&n| (n.to_owned(), vec![(n.to_owned(), 1.)]))
        .collect();
    let pair = |name: &str, weight: f32| -> Option<Vec<(String, f32)>> {
        SIDES
            .iter()
            .map(|(side, _)| sided(name, side))
            .map(|n| names.contains(&n.as_str()).then_some((n, weight)))
            .collect()
    };
    for name in names.iter().filter_map(|n| n.strip_suffix(".L")) {
        if let Some(both) = pair(name, 1.) {
            binds.insert(name.to_owned(), both);
        }
    }
    if let (Some(mut half), Some(arc)) = (pair(BLINK, data.motion.half), pair("eye.blink_arc", 1.)) {
        half.extend(arc);
        binds.insert("eye.half".into(), half);
    }
    binds
}
