use std::collections::BTreeMap;

use serde::Deserialize;

use crate::{Error, input};

pub const DATA: &str = include_str!("../../../../../assets/body.json");
pub type Layer = BTreeMap<String, f32>;

#[derive(Deserialize)]
pub struct Design {
    pub version: String,
    controls: BTreeMap<String, (f32, String)>,
    pub layout: Layout,
    pub navel_rings: Vec<[f32; 3]>,
}

impl Design {
    pub fn unit(&self, name: &str) -> &str {
        &self.controls[name].1
    }

    pub fn resolve(&self, layers: &[Layer]) -> Result<(Layer, BTreeMap<String, Vec<usize>>), Error> {
        let mut values: Layer = self.controls.iter().map(|(name, (v, _))| (name.clone(), *v)).collect();
        let mut writers = BTreeMap::<String, Vec<usize>>::new();
        for (index, layer) in layers.iter().enumerate() {
            for (name, &value) in layer {
                *values
                    .get_mut(name)
                    .ok_or_else(|| input(format!("Unknown body surface control {name}, see body_surface_spec")))? =
                    value;
                writers.entry(name.clone()).or_default().push(index);
            }
        }
        for name in [
            "breast.width",
            "breast.upper_slope",
            "breast.lower_pole",
            "breast.sternal_band",
            "waist.span",
        ] {
            if values[name] <= 0.0 {
                return Err(input(format!("{name} must be positive")));
            }
        }
        if values["breast.volume"] < 0.0 {
            return Err(input("breast.volume must be nonnegative"));
        }
        writers.retain(|_, layers| layers.len() > 1);
        Ok((values, writers))
    }
}

#[derive(Deserialize)]
pub struct Standard {
    pub body_surface: Boundary,
}

#[derive(Deserialize)]
pub struct Boundary {
    pub skin: String,
    pub template: String,
    pub modules: BTreeMap<String, Module>,
    pub seams: BTreeMap<String, [String; 2]>,
}

#[derive(Deserialize)]
pub struct Module {
    pub id: i32,
}

#[derive(Deserialize)]
pub struct Base {
    pub template: String,
    pub level: u32,
    pub form: Form,
}

#[derive(Deserialize)]
pub struct Form {
    pub trunk: f32,
    pub rib_width: f32,
    pub rib_depth: f32,
    pub breast_root: f32,
    pub breast_spacing: f32,
    pub breast_projection: f32,
    pub breast_height: f32,
    pub waist_height: f32,
    pub waist_width: f32,
    pub waist_depth: f32,
    pub pelvis_width: f32,
    pub pelvis_depth: f32,
    pub abdomen: f32,
    pub sternum: f32,
    pub pectoral: f32,
    pub gluteus: f32,
    pub lesser_toes: f32,
    pub big_toe: f32,
}

#[derive(Deserialize)]
pub struct Layout {
    pub low_blend: [f32; 2],
    pub upper_blend: [f32; 2],
    pub axilla_blend: [f32; 2],
    pub neck_blend: [f32; 2],
    pub chest_center: f32,
    pub waist_center: f32,
    pub hip_span: f32,
    pub rib_span: f32,
    pub depth_span: f32,
    pub waist_offset: f32,
    pub hip_offset: f32,
    pub rib_offset: f32,
    pub upper_rib: [f32; 2],
    pub rib_crown: f32,
    pub arch: [f32; 2],
    pub xiphoid: [f32; 2],
    pub xiphoid_width: f32,
    pub sternum: [f32; 2],
    pub sternal_width: f32,
    pub gluteal_span: f32,
    pub upper_radius: f32,
    pub lower_roundness: f32,
    pub fold_width: f32,
    pub fold_lift: f32,
    pub medial_fade: [f32; 2],
    pub breast_spread: f32,
    pub tail: [f32; 2],
    pub tail_axis: [f32; 2],
    pub oblique: [f32; 2],
    pub oblique_axis: [f32; 2],
    pub flank: [f32; 2],
    pub abdomen: [f32; 2],
    pub abdominal_pad: [f32; 2],
    pub inguinal: [f32; 2],
    pub groin_incline: f32,
    pub linea: [f32; 2],
    pub linea_width: f32,
    pub navel: [f32; 2],
    pub navel_width: f32,
    pub lumbar: [f32; 2],
    pub spine_width: f32,
    pub column: [f32; 2],
    pub blade: [f32; 2],
    pub blade_axis: [f32; 2],
    pub blade_skew: f32,
    pub sacrum: [f32; 2],
    pub dimple_width: f32,
    pub iliac: [f32; 2],
    pub iliac_incline: f32,
    pub asis_axis: [f32; 2],
    pub lateral_pad: [f32; 2],
    pub clavicle: [f32; 2],
    pub clavicle_sweep: f32,
    pub notch_width: f32,
    pub tendon: [f32; 2],
    pub tendon_axis: [f32; 2],
    pub tendon_incline: f32,
    pub interphalangeal: [[f32; 2]; 2],
    pub finger_pad: [f32; 2],
    pub finger_shaft: [f32; 2],
    pub toe_joint: [f32; 2],
    pub toe_angles: [f32; 5],
    pub toe_curl: [f32; 5],
    pub toe_pad: [f32; 2],
    pub toe_start: [f32; 2],
}
