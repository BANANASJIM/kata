//! Constants the CPU solver and the WGSL kernels must agree on; the kernels receive them as a generated prelude.

/// Two moving features must consume strictly less than the gap.
pub const CONTACT_SHARE: f32 = 0.45;
/// Separation counts only beyond this many multiples of the floating-point margin of the pair.
pub const MARGIN: f32 = 4.0;
/// Subdivisions of the verification interval for a pair of incident faces.
pub const FAN_STEPS: u32 = 16;
/// Share of the proven separation a fan subdivision advances.
pub const FAN_ADVANCE: f32 = 0.9;
pub const WORKGROUP: u32 = 64;

pub fn prelude() -> String {
    format!(
        "const CONTACT_SHARE: f32 = {CONTACT_SHARE:?};\nconst MARGIN: f32 = {MARGIN:?};\nconst FAN_STEPS: u32 = \
         {FAN_STEPS}u;\nconst FAN_ADVANCE: f32 = {FAN_ADVANCE:?};\nconst WORKGROUP: u32 = {WORKGROUP}u;\n"
    )
}
