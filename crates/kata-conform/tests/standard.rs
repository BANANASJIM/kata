use kata_model::standard::standard;

#[test]
fn the_bundled_geometry_is_consistent() {
    let geometry = &standard().geometry;
    for (name, profile) in &geometry.profiles {
        if let Some(parent) = &profile.inherits {
            assert!(geometry.profiles.contains_key(parent), "{name} inherits {parent}");
            assert_ne!(parent, name, "{name} inherits itself");
        }
        for id in profile.items.keys() {
            assert!(geometry.metrics.contains_key(id), "{name} bands {id}");
        }
        kata_conform::items(geometry, name).expect("profile resolves");
    }
}

#[test]
fn metrics_keep_the_order_of_the_file() {
    let raw: serde_json::Value = serde_json::from_str(kata_model::standard::STANDARD).expect("parses");
    let order: Vec<&str> = raw["geometry"]["metrics"]
        .as_object()
        .expect("metrics")
        .keys()
        .map(String::as_str)
        .collect();
    let parsed: Vec<&str> = standard().geometry.metrics.keys().map(String::as_str).collect();
    assert_eq!(parsed, order);
}
