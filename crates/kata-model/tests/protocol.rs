use std::collections::BTreeSet;

use kata_model::heuristics::inference;
use kata_model::protocol::protocol;
use kata_model::source::sources;

fn expand(name: &str) -> Vec<String> {
    let sides = protocol().skeleton.sides.keys();
    if name.contains("{S}") {
        sides.map(|side| name.replace("{S}", side)).collect()
    } else {
        vec![name.to_owned()]
    }
}

#[test]
fn the_protocol_refers_only_to_its_own_joints_and_expressions() {
    let protocol = protocol();
    let joint = |name: &str| assert!(protocol.joint(name).is_some(), "{name} is not a protocol joint");
    for item in &protocol.skeleton.joints {
        item.parent.as_deref().map(joint);
    }
    protocol.skeleton.deform.iter().for_each(|name| joint(name));
    protocol
        .skeleton
        .facing
        .pairs
        .iter()
        .flatten()
        .for_each(|name| joint(name));
    for aim in &protocol.rest.aims {
        joint(&aim.joint);
        joint(&aim.toward);
        assert!(protocol.side(&aim.joint).is_some(), "{} has no side", aim.joint);
        assert!(
            aim.down.is_some() != aim.out.is_some(),
            "{} needs down or out",
            aim.joint
        );
    }
    protocol.regions.values().flatten().for_each(|name| joint(name));
    inference().face.frame.iter().for_each(|name| joint(name));
    for kind in protocol.parts.values() {
        kind.landmarks.joints.values().for_each(|name| joint(name));
        for scope in kind.landmarks.top.values() {
            assert!(scope == "part" || protocol.regions.contains_key(scope), "{scope}");
        }
    }
    for (name, recipe) in &protocol.expressions.compounds {
        for control in recipe.keys() {
            assert!(protocol.is_expression(control), "{name} uses {control}");
        }
    }
    assert!(
        !protocol.expressions.blink_blend.is_empty(),
        "blink_blend must list at least one control"
    );
    let mut seen_blink_blend = BTreeSet::new();
    for control in &protocol.expressions.blink_blend {
        assert!(protocol.is_expression(control), "blink_blend uses {control}");
        assert!(
            !protocol.expressions.compounds.contains_key(control),
            "blink_blend control {control} must not be a compound"
        );
        assert!(
            seen_blink_blend.insert(control.as_str()),
            "blink_blend duplicates {control}"
        );
    }
    assert!(
        protocol
            .namespace(&format!("{}.x", protocol.skeleton.unmapped))
            .is_some()
    );
}

#[test]
fn internal_morphs_are_not_expressions() {
    let protocol = protocol();
    let internal = &protocol.internal_morphs;
    for name in internal.names.iter().chain(&internal.prefixes) {
        assert!(
            !protocol.is_expression(name),
            "{name} is both internal and an expression"
        );
    }
}

#[test]
fn source_maps_map_only_to_protocol_names() {
    let protocol = protocol();
    for map in sources() {
        let name = &map.name;
        for key in map.joints.keys() {
            for joint in expand(key) {
                assert!(protocol.joint(&joint).is_some(), "{name}: joints.{joint}");
            }
        }
        for joint in map.humanoid.values() {
            assert!(protocol.joint(joint).is_some(), "{name}: humanoid -> {joint}");
        }
        for expression in map.expressions.keys().chain(map.presets.values()) {
            assert!(protocol.is_expression(expression), "{name}: expression {expression}");
        }
        for rule in &map.parts {
            let kind = protocol
                .parts
                .get(&rule.role)
                .unwrap_or_else(|| panic!("{name}: role {}", rule.role));
            if let Some(slot) = &rule.slot {
                assert!(kind.slots.contains(slot), "{name}: {} has no slot {slot}", rule.role);
            }
        }
        for (role, slots) in &map.slots {
            let kind = protocol
                .parts
                .get(role)
                .unwrap_or_else(|| panic!("{name}: slots of {role}"));
            for slot in slots.keys() {
                assert!(kind.slots.contains(slot), "{name}: {role} has no slot {slot}");
            }
        }
        for rule in &map.secondary {
            let space = protocol.namespace(&rule.namespace);
            assert!(
                space.is_some_and(|space| space.prefix == rule.namespace),
                "{name}: {}",
                rule.namespace
            );
            if let Some(under) = &rule.under {
                assert!(protocol.joint(under).is_some(), "{name}: under {under}");
            }
        }
        if let Some(space) = &map.custom {
            assert!(protocol.namespace(space).is_some(), "{name}: custom {space}");
        }
    }
}
