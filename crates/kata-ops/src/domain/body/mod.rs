mod cover;
mod drape;
mod muscle;
mod proportion;
mod register;
mod section;
mod structure;
mod tissue;

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "body",
    summary: "Atlas registration, soft tissue equilibrium, skeleton and muscle alignment, and proportion, muscle and cover edits",
    replays: &[
        register::REPLAY,
        register::WARP_REPLAY,
        register::follow::REPLAY,
        crate::recipe::replay::Replay::new(section::MESH.name, crate::recipe::replay::call).start(),
        crate::recipe::replay::Replay::new(tissue::SPEC.name, crate::recipe::replay::call),
        drape::REPLAY,
        proportion::REPLAY,
        muscle::REPLAY.geometry_reads(),
        muscle::PROFILE_REPLAY,
        muscle::ATTACH_REPLAY.geometry_reads(),
        cover::REPLAY.geometry_reads(),
    ],
    ops: &[
        crate::Op::new(register::chain::SPEC, register::chain::run_chain),
        crate::Op::new(register::SPEC, register::run_register),
        crate::Op::new(register::WARP, register::run_warp),
        crate::Op::new(register::follow::SPEC, register::follow::run_follow),
        crate::Op::new(register::trace::SPEC, register::trace::run_trace),
        crate::Op::new(register::basis::SPEC, register::basis::run_basis),
        crate::Op::new(register::basis::JACOBIAN, register::basis::run_jacobian),
        crate::Op::new(register::estimate::SPEC, register::estimate::run_estimate),
        crate::Op::new(section::FIT, section::run_fit),
        crate::Op::new(section::MESH, section::run_mesh),
        crate::Op::new(tissue::SPEC, tissue::run_tissue),
        crate::Op::new(drape::SPEC, drape::run_drape),
        crate::Op::new(drape::BASIS, drape::run_basis),
        crate::Op::new(structure::ALIGN, structure::run_align),
        crate::Op::new(structure::CHECK, structure::run_check),
        crate::Op::new(proportion::SPEC, proportion::run),
        crate::Op::new(muscle::SPEC, muscle::run_muscle),
        crate::Op::new(muscle::PROFILE, muscle::run_profile),
        crate::Op::new(muscle::ATTACH, muscle::run_attach),
        crate::Op::new(cover::SPEC, cover::run_cover),
    ],
};
