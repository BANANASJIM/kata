use kata_model::{AlphaMode, Material, Origin, Toon, registry};
use serde_json::{Value, json};

fn skin() -> Value {
    json!({
        "class": "skin",
        "channels": {
            "shade": {"baseTint": [0.853, 0.654, 0.693]},
            "shadow_bias": {"texture": {"image": "skin_bias", "texCoord": 0}, "scale": -0.25},
            "studio.fuzz": {"value": 0.5}
        },
        "ramp": {
            "stops": [{"at": -0.235, "color": "shade"}, {"at": 0.145, "color": "base"}],
            "interpolation": "linear"
        },
        "outline": {"mode": "hull", "width": 0.0015, "unit": "screen_ratio"}
    })
}

#[test]
fn a_two_colour_ramp_and_a_custom_channel_serialize_and_validate() {
    let toon: Toon = serde_json::from_value(skin()).expect("toon");
    registry().validate(&toon).expect("valid");
    let json = Material {
        toon: Some(toon.clone()),
        ..Material::default()
    }
    .to_json();
    assert_eq!(
        json["toon"]["channels"]["shade"].as_object().map(serde_json::Map::len),
        Some(1)
    );
    assert_eq!(
        json["toon"]["channels"]["shadow_bias"]["texture"],
        json!({"image": "skin_bias", "texCoord": 0})
    );
    assert_eq!(
        serde_json::from_value::<Toon>(json["toon"].clone()).expect("toon"),
        toon
    );
}

#[test]
fn new_materials_get_the_initial_core_values_and_a_cutoff_only_when_masked() {
    let opaque = Material::default().with_core(&registry().core);
    let json = opaque.to_json();
    assert_eq!(json["pbrMetallicRoughness"]["metallicFactor"], 0.0);
    assert_eq!(json["pbrMetallicRoughness"]["roughnessFactor"], 1.0);
    assert_eq!(json["alphaMode"], "OPAQUE");
    assert!(json.get("alphaCutoff").is_none());
    let masked = Material {
        alpha_mode: Some(AlphaMode::Mask),
        ..Material::default()
    }
    .with_core(&registry().core);
    assert_eq!(masked.alpha_cutoff, Some(0.5));
}

#[test]
fn a_channel_resolves_from_the_material_then_its_class_then_the_registry() {
    let toon: Toon = serde_json::from_value(skin()).expect("toon");
    let registry = registry();
    let bias = registry.resolve(&toon, "shadow_bias").expect("bias");
    assert_eq!((bias.source, bias.channel.scale), (Origin::Material, Some(-0.25)));
    assert_eq!(bias.channel.value, Some(json!(0)));
    let plain = Toon {
        class: Some("skin".into()),
        ..Toon::default()
    };
    let shade = registry.resolve(&plain, "shade").expect("shade");
    assert_eq!(
        (shade.source, shade.channel.base_tint),
        (Origin::Class, Some([0.853, 0.654, 0.693]))
    );
    let spec = registry.resolve(&plain, "spec_threshold").expect("spec");
    assert_eq!((spec.source, spec.channel.value), (Origin::Registry, Some(json!(0.9))));
    assert!(registry.resolve(&plain, "face.threshold").is_none());
    assert_eq!(registry.ramp(&plain).1, Origin::Registry);
}

#[test]
fn validation_names_the_pointer_what_was_expected_and_what_exists() {
    let check = |toon: Value| {
        registry()
            .validate(&serde_json::from_value(toon).expect("toon"))
            .expect_err("invalid")
    };
    let message = check(json!({"channels": {"shadow_bais": {"value": 0}}}));
    assert!(
        message.starts_with("/channels/shadow_bais") && message.contains("shadow_bias"),
        "{message}"
    );
    let message = check(json!({"channels": {"shade": {"value": [1, 1]}}}));
    assert!(message.starts_with("/channels/shade/value: expected Vec3"), "{message}");
    let message = check(json!({"channels": {"order.z_write": {"texture": {"image": "a"}}}}));
    assert!(message.contains("takes no texture"), "{message}");
    let message = check(json!({"ramp": {"stops": [{"at": 0, "color": "base"}, {"at": -1, "color": "base"}]}}));
    assert!(message.starts_with("/ramp/stops"), "{message}");
    let message = check(json!({"ramp": {"stops": [{"at": 0, "color": "spec_mask"}, {"at": 1, "color": "base"}]}}));
    assert!(
        message.starts_with("/ramp/stops/0/color") && message.contains("shade"),
        "{message}"
    );
}

#[test]
fn a_value_outside_its_range_is_valid_and_noted() {
    let toon: Toon = serde_json::from_value(json!({"channels": {
        "spec_mask": {"value": 2}, "hair_flow": {"value": [0.5, -1.5]}, "rim_mask": {"value": 1},
        "studio.fuzz": {"value": 9}
    }}))
    .expect("toon");
    assert_eq!(registry().validate(&toon), Ok(()));
    let notes: Vec<_> = registry().outside("skin", &toon).collect();
    assert_eq!(
        notes,
        [
            "material skin: /channels/hair_flow/value: -1.5 is outside the range [-1, 1]",
            "material skin: /channels/spec_mask/value: 2 is outside the range [0, 1]"
        ]
    );
}

#[test]
fn textures_are_read_by_their_meaning() {
    let registry = registry();
    assert_eq!(registry.encoding("base").color_space, kata_model::ColorSpace::Srgb);
    assert_eq!(registry.encoding("normal").color_space, kata_model::ColorSpace::Linear);
    assert_eq!(registry.encoding("class_id").sampling, kata_model::Sampling::Nearest);
    let toon: Toon = serde_json::from_value(skin()).expect("toon");
    let material = Material {
        toon: Some(toon),
        ..Material::default()
    };
    assert_eq!(
        material
            .bindings()
            .map(|(channel, texture)| (channel, texture.image.as_str()))
            .collect::<Vec<_>>(),
        [("shadow_bias", "skin_bias")]
    );
}
