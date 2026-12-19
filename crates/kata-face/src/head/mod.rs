#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
mod design;
mod ears;
mod layout;
mod mesh;
mod openings;
mod pinna;
mod skin;
mod skull;

use design::{Design, Head};

pub const NEEDS_DESIGN: &str = "head_surface needs a design that names its head version. Pass a preset's design, such as \
     kata.data('head_presets')['heads/start']['design'], edited or whole";
use crate::{Error, input};
pub use design::presets;
use kata_lib::loft::step;
use kata_model::{MM_PER_M, Mesh};
use serde_json::{Value, json};
pub fn spec() -> Result<Value, Error> {
    let mut spec = skull::specification()?;
    let head: Head = serde_json::from_value(spec.clone()).expect("bundled head");
    spec["ears"] = pinna::specification()?;
    spec["controls"] = json!(head.defaults());
    for (name, shape) in &head.volumes {
        spec["relief"][name] = json!({"point":shape,"mirror":true});
    }
    Ok(spec)
}
pub fn build(value: &Value, derivatives: bool) -> Result<(Mesh, Value), Error> {
    let mut design: Design = crate::typed("design", value)?;
    if design.version.is_none() {
        return Err(input(NEEDS_DESIGN));
    }
    let head: Head = serde_json::from_value(skull::specification()?).expect("bundled head");
    let mut ears = design.ears.take();
    let profile = ears.as_mut().map(pinna::Ears::resolve).transpose()?;
    let pinnae = profile.as_ref().zip(ears.as_ref());
    let (controls, overlap) = head.resolve(design)?;
    let scale = controls["scale"] / f64::from(MM_PER_M);
    let mut net = layout::Net::build(&head, &controls, pinnae.map(|(p, e)| p.window(e)));
    let mut skin = skin::Skin::build(&head, &net, &controls);

    let (patches, construction) = pinnae
        .map(|(p, e)| ears::attach(&mut net, &mut skin.points, e, p, scale, derivatives))
        .transpose()?
        .unwrap_or_default();
    let mut mesh = mesh::build(&head.layout, &net, &skin.points, scale);
    let (cage, error) =
        kata_lib::subd::interpolate(&mut mesh, head.layout.inverse_steps, net.uv.len()).map_err(input)?;
    let landmarks = mesh::landmarks(&mesh);
    mesh.positions = cage.into();
    mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));

    let mut resolved = json!({"version":head.version,"controls":controls});
    if let Some(e) = ears {
        resolved["ears"] = json!(e);
    }
    let mut report = json!({
        "design": resolved, "overlap": overlap, "rings": net.rings, "neck": net.neck,
        "ears": patches, "source_indices": net.points, "vault_contacts": skin.contacts,
        "landmarks_mm": landmarks, "interpolation_max_m": error,
    });
    if derivatives {
        if !construction.is_null() {
            report["construction"] = construction;
        }
        report["basis"] = json!({"names":skin.names,"rows":skin.rows,
            "uv":net.uv.iter().map(glam::DVec2::to_array).collect::<Vec<_>>(),
            "rays":skin.rays.iter().map(glam::DVec3::to_array).collect::<Vec<_>>()});
    }
    Ok((mesh, report))
}
