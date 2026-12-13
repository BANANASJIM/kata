use std::collections::BTreeSet;

use kata_export::Profile;
use kata_model::source::source;

#[test]
fn every_profile_bone_and_preset_matches_its_source_map() {
    for name in Profile::builtin_names() {
        let profile = Profile::builtin(name).expect("built-in profiles parse");
        let edge = source(&profile.source).expect("the profile names a source map");
        let bones: BTreeSet<_> = profile.humanoid.iter().map(|bone| &bone.name).collect();
        assert_eq!(bones, edge.humanoid.keys().collect(), "{name}: humanoid bones");
        let presets: BTreeSet<_> = profile.expressions.preset.iter().collect();
        assert_eq!(presets, edge.presets.keys().collect(), "{name}: expression presets");
    }
}
