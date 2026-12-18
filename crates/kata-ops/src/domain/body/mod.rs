mod cover;
mod muscle;
mod proportion;
mod soft;
mod structure;

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "body",
    summary: "Soft objects and contact, skeleton and muscle alignment, proportion, muscle and cover edits",
    replays: &[
        crate::recipe::replay::Replay::new(soft::MATERIAL.name, crate::recipe::replay::call),
        proportion::REPLAY,
        muscle::REPLAY.geometry_reads(),
        muscle::PROFILE_REPLAY,
        muscle::ATTACH_REPLAY.geometry_reads(),
        cover::REPLAY.geometry_reads(),
    ],
    ops: &[
        crate::Op::new(soft::MATERIAL, soft::run_material),
        crate::Op::new(soft::SOLVE, soft::run_solve),
        crate::Op::new(structure::ALIGN, structure::run_align),
        crate::Op::new(proportion::SPEC, proportion::run),
        crate::Op::new(muscle::SPEC, muscle::run_muscle),
        crate::Op::new(muscle::PROFILE, muscle::run_profile),
        crate::Op::new(muscle::ATTACH, muscle::run_attach),
        crate::Op::new(cover::SPEC, cover::run_cover),
    ],
    data: &[],
};
