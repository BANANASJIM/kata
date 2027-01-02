#![allow(clippy::needless_pass_by_value)] // PyO3 extracts owned arguments.
mod anatomy;
mod body;
mod connect;
mod curve;
mod deform;
mod export;
mod expression;
mod face;
mod garment;
mod hair;
mod import;
mod layer;
mod mesh;
mod record;
mod render;
mod rest;
mod rig;
mod sculpt;
mod simulate;
mod skin;
mod surface;
mod texture;
mod topology;
mod volume;

use std::collections::BTreeMap;

use kata_model::Mesh;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::{Part, owned, to_python};

type Parts = BTreeMap<String, Geometry>;

struct Geometry(Mesh);

impl Geometry {
    // The opt-out only hides the field during a topology-preserving edit.
    fn deform<T, E>(
        mut self,
        respect_stiffness: bool,
        edit: impl FnOnce(&Mesh) -> Result<(Mesh, T), E>,
    ) -> Result<(Mesh, T), E> {
        let saved = if respect_stiffness {
            None
        } else {
            self.0.remove_column(kata_model::Level::Point, "stiffness")
        };
        let (mut out, report) = edit(&self.0)?;
        if let Some(column) = saved {
            kata_model::insert_column(&mut out.attributes, "stiffness", column);
        }
        Ok((out, report))
    }
}

impl FromPyObject<'_, '_> for Geometry {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let part = obj.cast::<Part>()?.get();
        Ok(Self(part.0.clone()))
    }
}

pub fn input(message: impl ToString) -> PyErr {
    let text = message.to_string();
    Python::attach(|py| told(py, &text)).map_or_else(|error| error, PyValueError::new_err)
}

/// A message of serde about a key, in the words of `kata.core.fields`. Any other message stays as it is.
fn told(py: Python<'_>, text: &str) -> PyResult<String> {
    if let Some((place, field)) = text.split_once(": missing field `") {
        return Ok(format!("{place} needs '{}'", field.trim_end_matches('`'))
            .trim_start()
            .to_owned());
    }
    let Some((place, fields)) = text.split_once(": unknown field `") else {
        return Ok(text.to_owned());
    };
    // What a tool adds to the message of serde stands after the last of the names.
    let (fields, note) = fields.rsplit_once('`').unwrap_or((fields, ""));
    let mut names = fields.split('`').step_by(2);
    let key = names.next().unwrap_or_default();
    let known: Vec<_> = names.collect();
    let place = place.strip_suffix(&format!(".{key}")).unwrap_or(place);
    let words: String = py
        .import("kata.core.fields")?
        .call_method1("no_key", (key, known))?
        .extract()?;
    Ok(format!("{place} {words}{note}").trim_start().to_owned())
}

#[pyfunction]
fn plain<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    let mapping = py.import("collections.abc")?.getattr("Mapping")?;
    if value.is_instance(&mapping)? {
        return py.import("builtins")?.getattr("dict")?.call1((value,));
    }
    value.call_method0("tolist")
}

fn dumps(value: &Bound<'_, PyAny>, what: &str) -> PyResult<String> {
    let py = value.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("default", wrap_pyfunction!(plain, py)?)?;
    kwargs.set_item("allow_nan", false)?;
    py.import("json")?
        .call_method("dumps", (value,), Some(&kwargs))
        .map_err(|cause| PyValueError::new_err(format!("{what}: {cause}")))?
        .extract()
}

pub fn from_python<T: serde::de::DeserializeOwned>(value: &Bound<'_, PyAny>, what: &str) -> PyResult<T> {
    let text = dumps(value, what)?;
    let mut de = serde_json::Deserializer::from_str(&text);
    serde_path_to_error::deserialize(&mut de).map_err(|err| {
        let path = match err.path().to_string() {
            path if path == "." => what.to_owned(),
            path if what.is_empty() => path,
            path if path.starts_with('[') => format!("{what}{path}"),
            path => format!("{what}.{path}"),
        };
        let text = err.into_inner().to_string();
        // The line and column are those of the JSON text that the caller never sees.
        input(format!("{path}: {}", text.split(" at line ").next().unwrap_or(&text)))
    })
}

fn from_python_opt<T: serde::de::DeserializeOwned>(
    value: Option<&Bound<'_, PyAny>>,
    what: &str,
) -> PyResult<Option<T>> {
    value.filter(|v| !v.is_none()).map(|v| from_python(v, what)).transpose()
}

use kata_kernel::fit::rows_by_id as lookup;

fn vectors<'py>(py: Python<'py>, values: &[[f32; 3]]) -> PyResult<Bound<'py, PyAny>> {
    owned(py, values.as_flattened(), &[values.len(), 3])
}

macro_rules! attach {
    ($module:expr, $( $path:ident :: $name:ident ),+ $(,)?) => {{
        $( $module.add_function(wrap_pyfunction!($path::$name, $module)?)?; )+
    }};
}

fn register_domain(module: &Bound<'_, PyModule>) -> PyResult<()> {
    attach!(
        module,
        record::kernel_record_active,
        record::kernel_record_began,
        record::kernel_record_ended,
        record::kernel_record_note,
        anatomy::kernel_anatomy_extract,
        anatomy::kernel_annotate,
        anatomy::kernel_protocol,
        anatomy::kernel_landmark_names,
        anatomy::kernel_part_role,
        face::kernel_brow_design,
        face::kernel_brow_rig,
        face::kernel_validate_expression_options,
        face::kernel_eye_design,
        face::kernel_eye_rig,
        face::kernel_eye_layers,
        face::kernel_mouth_design,
        face::kernel_mouth_rig,
        face::kernel_mouth_layers,
        face::kernel_face_measure,
        hair::kernel_hair_cards,
        hair::kernel_strand_thickness,
        hair::kernel_hair_canopy,
        hair::kernel_hair_sheet,
        layer::kernel_layer_transfer,
        layer::kernel_layer_seat,
        expression::kernel_reversals,
        expression::kernel_expression_bind,
        connect::kernel_connect_bind,
        connect::kernel_connect_follow,
        body::kernel_measure_rest,
        body::kernel_soft_rest_digest,
        body::kernel_oriented_hinges,
        body::kernel_muscle_shape,
        body::kernel_muscle_profile,
        body::kernel_structure_align,
        body::kernel_body_proportion,
        body::kernel_body_cuff_check,
        body::kernel_contact_gap,
        body::kernel_soft_material,
        body::kernel_soft_solve,
        render::kernel_clipped_points,
        render::kernel_render,
        import::kernel_import,
        import::kernel_decode_image,
        import::kernel_encode_image,
        export::kernel_export_glb,
        export::kernel_export_vrm,
        export::kernel_profile_mtoon_ranges,
        garment::kernel_garment_assemble,
        garment::kernel_garment_prepare,
        garment::kernel_garment_align,
        garment::kernel_garment_fold,
        garment::kernel_garment_shell,
        garment::kernel_garment_measure,
        garment::kernel_garment_seam_anchors,
        rig::kernel_world,
        rig::kernel_frames,
        rig::kernel_coupling,
        rig::kernel_chains,
        rig::kernel_cluster_chains,
        rig::kernel_sheet_chains,
        rig::kernel_fit_colliders,
        rig::kernel_prune,
        rig::kernel_refit,
        rig::kernel_retarget,
        rig::kernel_pose,
        rig::kernel_carriers,
        simulate::kernel_spring_settle,
        simulate::kernel_spring_swing,
        skin::kernel_pose_skin,
        skin::kernel_closest_points,
        skin::kernel_transfer_weights,
        skin::kernel_transfer_weights_robust,
        skin::kernel_bind_chains,
        skin::kernel_skin_seams,
        skin::kernel_skin_compress,
        skin::kernel_skin_fit,
        skin::kernel_fit_bone_transforms,
        skin::kernel_skin_correctives,
        skin::kernel_skin_report,
    );
    Ok(())
}

fn register_geometry(module: &Bound<'_, PyModule>) -> PyResult<()> {
    attach!(
        module,
        mesh::kernel_vertex_normals,
        mesh::kernel_position_remap,
        mesh::kernel_fair,
        mesh::kernel_flip_caps,
        mesh::kernel_boundary_loops,
        mesh::kernel_intersecting_faces,
        mesh::kernel_intersecting_pairs,
        mesh::kernel_intersecting_pairs_detailed,
        mesh::kernel_intersection_segments,
        mesh::kernel_ray_hits,
        mesh::kernel_bake_ao,
        mesh::kernel_coverage_raycast,
        mesh::kernel_sheets,
        sculpt::kernel_soft_select,
        sculpt::kernel_proximity_weights,
        sculpt::kernel_sculpt_brush,
        sculpt::kernel_sculpt_stroke,
        sculpt::kernel_displace_mesh,
        sculpt::kernel_folds,
        deform::kernel_deform_apply,
        deform::kernel_deform_residual,
        deform::kernel_deform_displace,
        deform::kernel_patch_sculpt,
        deform::kernel_deform_points,
        deform::kernel_deform_skeleton,
        deform::kernel_geodesic_weights,
        deform::kernel_dqs_deform,
        deform::kernel_ring_rotations,
        deform::kernel_cage_bind,
        deform::kernel_cage_deform,
        deform::kernel_surface_conform,
        deform::kernel_resolve_clearance,
        deform::kernel_surface_relax,
        deform::kernel_envelope_relief,
        deform::kernel_transfer_morphs,
        deform::kernel_rbf_warp_mesh,
        deform::kernel_rbf_warp_skeleton,
        topology::kernel_quad_patch,
        topology::kernel_topology_edit,
        topology::kernel_subdivide_region,
        topology::kernel_edge_slide,
        topology::kernel_cage_topology,
        topology::kernel_trace_loop,
        topology::kernel_curve_bind_refine,
        topology::kernel_curve_bind_fit,
        texture::kernel_svg_raster,
        texture::kernel_noise_2d,
        texture::kernel_uv_mask,
        texture::kernel_uv_bleed,
        texture::kernel_uv_wireframe,
        texture::kernel_uv_bake_attribute,
        texture::kernel_uv_bake_maps,
        texture::kernel_bake_shadow_sdf,
        texture::kernel_bake_threshold_map,
        texture::kernel_uv_unwrap,
        texture::kernel_uv_pack,
        texture::kernel_uv_pack_boxes,
        texture::kernel_uv_rectify,
        texture::kernel_uv_inspect,
        volume::kernel_tet_audit,
        volume::kernel_tet_boundary,
        volume::kernel_tet_diagnostics,
        volume::kernel_tet_moduli_from_pins,
        volume::kernel_tet_update,
    );
    Ok(())
}

fn register_curves_and_surfaces(module: &Bound<'_, PyModule>) -> PyResult<()> {
    attach!(
        module,
        curve::kernel_curl_noise_3d,
        curve::kernel_curve_resample,
        curve::kernel_curve_field_deform,
        curve::kernel_curve_helix,
        curve::kernel_curve_braid,
        curve::kernel_curve_gather,
        curve::kernel_curve_sub_strands,
        curve::kernel_curve_clump_bundle,
        curve::kernel_curve_resolve_overlap,
        curve::kernel_curve_fair,
        curve::kernel_curve_curvature,
        curve::kernel_curve_indent_by_collider,
        curve::kernel_curve_wrap_surface,
        curve::kernel_curve_knot,
        curve::kernel_curve_interpolate_guides,
        curve::kernel_curve_clump,
        curve::kernel_curve_align_normal,
        surface::kernel_curve_fit,
        surface::kernel_curve_through,
        surface::kernel_curve_sample,
        surface::kernel_curve_trace,
        surface::kernel_joined_borders,
        surface::kernel_round_facets,
        surface::kernel_surface_basis,
        surface::kernel_surface_relief,
        surface::kernel_surface_section,
        surface::kernel_surface_rings,
        surface::kernel_subd_cage,
        surface::kernel_sheet_sections,
        surface::kernel_surface_loft_grid,
        surface::kernel_surface_patch,
        surface::kernel_subd_max_sharpness,
        surface::kernel_subd_evaluate,
        surface::kernel_subd_fit,
        surface::kernel_subd_measure,
        surface::kernel_subd_curves,
        surface::kernel_subd_shapes,
        surface::kernel_subd_fair,
        surface::kernel_surface_panels,
        surface::kernel_surface_offset,
        surface::kernel_surface_shell,
        surface::kernel_surface_clearance,
        surface::kernel_surface_settle,
        surface::kernel_surface_contact_review,
        surface::kernel_vector_heat_field,
        surface::kernel_surface_curvature,
        surface::kernel_surface_scatter_points,
        surface::kernel_heat_distance,
        surface::kernel_tufted_fiedler,
        surface::kernel_marching_isolines,
        surface::kernel_stripe_polylines,
        surface::kernel_surface_trace_guides,
        surface::kernel_surface_grid_curves,
        surface::kernel_extract_strands,
    );
    Ok(())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_domain(module)?;
    register_geometry(module)?;
    register_curves_and_surfaces(module)
}
