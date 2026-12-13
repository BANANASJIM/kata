use kata_model::source::sources;
use kata_model::standard::standard;

fn expand(name: &str) -> Vec<String> {
    let sides = standard().skeleton.sides.keys();
    if name.contains("{S}") {
        sides.map(|side| name.replace("{S}", side)).collect()
    } else {
        vec![name.to_owned()]
    }
}

#[test]
fn the_standard_refers_only_to_its_own_joints_and_expressions() {
    let standard = standard();
    let joint = |name: &str| assert!(standard.joint(name).is_some(), "{name} is not a standard joint");
    for item in &standard.skeleton.joints {
        item.parent.as_deref().map(joint);
    }
    standard.skeleton.deform.iter().for_each(|name| joint(name));
    standard
        .skeleton
        .facing
        .pairs
        .iter()
        .flatten()
        .for_each(|name| joint(name));
    for aim in &standard.rest.aims {
        joint(&aim.joint);
        joint(&aim.toward);
        assert!(standard.side(&aim.joint).is_some(), "{} has no side", aim.joint);
        assert!(
            aim.down.is_some() != aim.out.is_some(),
            "{} needs down or out",
            aim.joint
        );
    }
    standard.regions.values().flatten().for_each(|name| joint(name));
    standard.inference.face.frame.iter().for_each(|name| joint(name));
    for kind in standard.parts.values() {
        kind.landmarks.joints.values().for_each(|name| joint(name));
        for scope in kind.landmarks.top.values() {
            assert!(scope == "part" || standard.regions.contains_key(scope), "{scope}");
        }
    }
    for (name, recipe) in &standard.expressions.compounds {
        for control in recipe.keys() {
            assert!(standard.is_expression(control), "{name} uses {control}");
        }
    }
    assert!(
        standard
            .namespace(&format!("{}.x", standard.skeleton.unmapped))
            .is_some()
    );
}

#[test]
fn source_maps_map_only_to_standard_names() {
    let standard = standard();
    for map in sources() {
        let name = &map.name;
        for key in map.joints.keys() {
            for joint in expand(key) {
                assert!(standard.joint(&joint).is_some(), "{name}: joints.{joint}");
            }
        }
        for joint in map.humanoid.values() {
            assert!(standard.joint(joint).is_some(), "{name}: humanoid -> {joint}");
        }
        for expression in map.expressions.keys().chain(map.presets.values()) {
            assert!(standard.is_expression(expression), "{name}: expression {expression}");
        }
        for rule in &map.parts {
            let kind = standard
                .parts
                .get(&rule.role)
                .unwrap_or_else(|| panic!("{name}: role {}", rule.role));
            if let Some(slot) = &rule.slot {
                assert!(kind.slots.contains(slot), "{name}: {} has no slot {slot}", rule.role);
            }
        }
        for (role, slots) in &map.slots {
            let kind = standard
                .parts
                .get(role)
                .unwrap_or_else(|| panic!("{name}: slots of {role}"));
            for slot in slots.keys() {
                assert!(kind.slots.contains(slot), "{name}: {role} has no slot {slot}");
            }
        }
        for rule in &map.secondary {
            let space = standard.namespace(&rule.namespace);
            assert!(
                space.is_some_and(|space| space.prefix == rule.namespace),
                "{name}: {}",
                rule.namespace
            );
            if let Some(under) = &rule.under {
                assert!(standard.joint(under).is_some(), "{name}: under {under}");
            }
        }
        if let Some(space) = &map.custom {
            assert!(standard.namespace(space).is_some(), "{name}: custom {space}");
        }
    }
}
