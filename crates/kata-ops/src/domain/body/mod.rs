mod cover;
mod muscle;
mod proportion;
mod structure;

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "body",
    summary: "Skeleton and muscle alignment, and proportion, muscle and cover edits",
    replays: &[
        proportion::REPLAY,
        muscle::REPLAY.geometry_reads(),
        muscle::PROFILE_REPLAY,
        muscle::ATTACH_REPLAY.geometry_reads(),
        cover::REPLAY.geometry_reads(),
    ],
    ops: &[
        crate::Op::new(structure::ALIGN, structure::run_align),
        crate::Op::new(proportion::SPEC, proportion::run),
        crate::Op::new(muscle::SPEC, muscle::run_muscle),
        crate::Op::new(muscle::PROFILE, muscle::run_profile),
        crate::Op::new(muscle::ATTACH, muscle::run_attach),
        crate::Op::new(cover::SPEC, cover::run_cover),
    ],
};
