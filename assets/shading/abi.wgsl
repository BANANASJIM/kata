// kata.shading/1. A program defines its pass entry, fn shade(g: Geometry, s: Surface, ctx: ShadingContext) ->
// ShadeResult, and reads its manifest inputs with the generated read_<input>(uv) and its params as params.<name>.
// Names that start with kata_ or Kata are the host's.

struct Geometry {
    // posed world position and the mesh normal, interpolated and unflipped
    position: vec3<f32>,
    normal: vec3<f32>,
    uv0: vec2<f32>,
    // framebuffer position, pixel centres at .5
    pixel: vec2<f32>,
    part: u32,
    face: u32,
}

struct Surface {
    // linear base colour and opacity: the factor times the texture
    base: vec4<f32>,
    // the mesh normal turned toward the viewer
    normal: vec3<f32>,
    metallic: f32,
    roughness: f32,
    emissive: vec3<f32>,
    // whether the material carries KATA_materials_toon
    toon: bool,
}

struct Light {
    // world direction toward the light
    direction: vec3<f32>,
    color: vec3<f32>,
    intensity: f32,
}

// world axes
struct Frame {
    right: vec3<f32>,
    up: vec3<f32>,
    forward: vec3<f32>,
}

struct ShadingContext {
    eye: vec3<f32>,
    // from the surface toward the eye
    view_dir: vec3<f32>,
    perspective: bool,
    lights: array<Light, LIGHTS>,
    light_count: u32,
    ambient: vec3<f32>,
    // rim colour times intensity, and its Fresnel power; black without a rim
    rim_color: vec3<f32>,
    rim_power: f32,
    head: Frame,
    time: f32,
    seed: u32,
}

struct ShadeResult {
    // linear HDR colour and opacity; opacity counts for BLEND materials only
    color: vec3<f32>,
    alpha: f32,
}

// The material's ramp: where the shade colour starts giving way to the base, and where the base is reached, in N.L.
fn ramp_bounds() -> vec2<f32> {
    return kata_material.pbr.zw;
}
