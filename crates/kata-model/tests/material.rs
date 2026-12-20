use kata_model::{ColorSpace, MToon, Material, OutlineWidthMode, Pbr, TextureRef};
use serde_json::{Value, json};

fn skin_mtoon() -> Value {
    json!({
        "shadeColorFactor": [0.853, 0.654, 0.693],
        "shadeMultiplyTexture": {"image": "skin_shade", "texCoord": 0},
        "shadingShiftFactor": -0.05,
        "shadingShiftTexture": {"image": "skin_shift", "texCoord": 1, "scale": -0.25},
        "shadingToonyFactor": 0.85,
        "outlineWidthMode": "screenCoordinates",
        "outlineWidthFactor": 0.0015,
        "outlineWidthMultiplyTexture": {"image": "outline_w"},
        "renderQueueOffsetNumber": -2
    })
}

#[test]
fn mtoon_wire_struct_round_trips_through_material_json() {
    let mtoon: MToon = serde_json::from_value(skin_mtoon()).expect("mtoon");
    assert_eq!(mtoon.outline_width_mode, Some(OutlineWidthMode::ScreenCoordinates));
    let json = Material {
        mtoon: Some(mtoon.clone()),
        ..Material::default()
    }
    .to_json();
    assert_eq!(
        json["mtoon"]["shadingShiftTexture"],
        json!({"image": "skin_shift", "texCoord": 1, "scale": -0.25})
    );
    assert_eq!(
        serde_json::from_value::<MToon>(json["mtoon"].clone()).expect("mtoon"),
        mtoon
    );
}

#[test]
fn unknown_mtoon_fields_are_rejected() {
    let bad = json!({"unknownMtoonField": 1.0});
    assert!(serde_json::from_value::<MToon>(bad).is_err());
}

#[test]
fn material_texture_slots_assign_spec_fixed_color_spaces() {
    let mtoon: MToon = serde_json::from_value(skin_mtoon()).expect("mtoon");
    let material = Material {
        pbr_metallic_roughness: Some(Pbr {
            base_color_texture: Some(TextureRef::new("albedo".into())),
            metallic_roughness_texture: Some(TextureRef::new("mr".into())),
            ..Pbr::default()
        }),
        normal_texture: Some(TextureRef::new("normal".into())),
        emissive_texture: Some(TextureRef::new("emissive".into())),
        mtoon: Some(mtoon),
        ..Material::default()
    };
    let slots: Vec<(&str, ColorSpace)> = material
        .texture_slots()
        .map(|(texture, space)| (texture.image.as_str(), space))
        .collect();
    assert_eq!(
        slots,
        [
            ("normal", ColorSpace::Linear),
            ("emissive", ColorSpace::Srgb),
            ("albedo", ColorSpace::Srgb),
            ("mr", ColorSpace::Linear),
            ("skin_shade", ColorSpace::Srgb),
            ("skin_shift", ColorSpace::Linear),
            ("outline_w", ColorSpace::Linear),
        ]
    );
}
