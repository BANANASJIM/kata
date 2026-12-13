use kata_export::Profile;
use kata_model::source::source;

#[test]
fn every_profile_bone_and_preset_has_a_kata_name() {
    for name in Profile::builtin_names() {
        let profile = Profile::builtin(name).expect("built-in profiles parse");
        let edge = source(&profile.source).expect("the profile names a source map");
        for bone in &profile.humanoid {
            assert!(edge.humanoid.contains_key(&bone.name), "{name}: {}", bone.name);
        }
        for preset in &profile.expressions.preset {
            assert!(edge.presets.contains_key(preset), "{name}: {preset}");
        }
    }
}
