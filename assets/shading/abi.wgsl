// kata.shading/1. A program defines its pass entries, fn entry(g: Geometry, s: Surface, ctx: ShadingContext) ->
// ShadeResult, reads its manifest inputs with read_<input>(uv) / has_<input>() / textured_<input>(), and reads its
// params as params.<name>. Names that start with kata_ or Kata are the host's.

struct Geometry {
    // posed world position and the mesh normal, interpolated and unflipped
    position: vec3<f32>,
    normal: vec3<f32>,
    uv0: vec2<f32>,
    // framebuffer position, pixel centres at .5
    pixel: vec2<f32>,
    part: u32,
    face: u32,
    uv1: vec2<f32>,
    flow: vec2<f32>,
    tangent: vec4<f32>,
    base_uv: vec2<f32>,
    color: vec4<f32>,
    ao: f32,
    front_facing: bool,
    depth: f32,
}

struct Surface {
    // linear base colour and opacity: the factor times the texture
    base: vec4<f32>,
    // the mesh normal turned toward the viewer
    normal: vec3<f32>,
    metallic: f32,
    roughness: f32,
    specular_weight: f32,
    specular_color: vec3<f32>,
    specular_ior: f32,
    coat_weight: f32,
    coat_roughness: f32,
    fuzz_weight: f32,
    fuzz_color: vec3<f32>,
    fuzz_roughness: f32,
    subsurface_weight: f32,
    subsurface_color: vec3<f32>,
    emissive: vec3<f32>,
    // whether the material carries a non-empty kata_toon section
    has_toon: bool,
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
    // The frame the material names in kata_toon.reference_frame, else the camera's, whose forward points at the viewer.
    reference_frame: Frame,
    time: f32,
    seed: u32,
    cool: f32,
    resolution: vec2<f32>,
}

struct ShadeResult {
    // Linear HDR colour and opacity. displacedAlpha applies the cutout test to this opacity,
    // so a resampled highlight can move past its original boundary without changing picking.
    color: vec3<f32>,
    alpha: f32,
}

// The material's ramp: where the shade colour starts giving way to the base, and where the base is reached, in N.L.
fn ramp_bounds() -> vec2<f32> {
    return kata_material.pbr.zw;
}

// First and last stop positions in N.L for a ramp row, falling back to row 0 when the row ID is absent.
fn ramp_row_bounds(id: u32) -> vec2<f32> {
    var row = kata_rows[1];
    for (var i = 2u; i <= bitcast<u32>(kata_rows[0].x); i++) {
        if bitcast<u32>(kata_rows[i].x) == id { row = kata_rows[i]; break; }
    }
    let first = bitcast<u32>(row.y);
    let last = bitcast<u32>(row.z) - 1u;
    return vec2<f32>(kata_rows[first].x, kata_rows[first + 3u * last].x);
}

// Whether outline mode is explicit on the material.
fn has_outline() -> bool { return kata_material.outline.z > 0.5; }

// Normal map tangent-space XY strength from open_pbr.geometry_normal.scale.
fn normal_scale() -> f32 { return kata_material.coat.w; }

// Receiver shadow settings from draw.receive_shadow: (layer, weight, radius, bias).
fn shadow_receiver() -> vec4<f32> { return kata_material.shadow; }

// Receiver shadow integration mode from draw.receive_shadow.mode: 0 = mix, 1 = ramp.
fn shadow_receive_mode() -> u32 { return u32(round(kata_material.extras.w)); }

// Matcap blend mode from kata_toon.matcap_blend: 0 = add, 1 = multiply, 2 = screen.
fn matcap_blend_mode() -> u32 { return u32(round(kata_material.extras.z)); }

// Anisotropic specular band tangent axis from kata_toon.specular_band.tangent_axis: 0 = u, 1 = v.
fn spec_band_tangent_axis() -> u32 { return u32(round(kata_material.outline_clamp.z)); }

// Whether kata_toon.reference_frame was explicitly configured on the material.
fn has_reference_frame() -> bool { return kata_material.frame[0].w > 0.5; }

// Whether open_pbr.base_color binds a texture.
fn textured_base() -> bool { return kata_material.transform.w > 0.5; }

// Sample the base again, for displaced UVs. Texture transforms apply after displacement.
fn read_base(uv: vec2<f32>) -> vec4<f32> { return kata_base(uv); }

fn view_space(n: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(n, kata_host.right.xyz), dot(n, kata_host.up.xyz), -dot(n, kata_host.forward.xyz));
}

// Project a surface normal into an orthonormal basis aligned with the per-fragment view ray.
fn view_ray_uv(n: vec3<f32>, v: vec3<f32>) -> vec2<f32> {
    let r_raw = cross(kata_host.up.xyz, v);
    let r_len = length(r_raw);
    let r = select(kata_host.right.xyz, r_raw / r_len, r_len > 1e-5);
    let u = cross(v, r);
    return vec2<f32>(dot(n, r), -dot(n, u)) * 0.5 + 0.5;
}

// Project a world direction onto framebuffer pixel axes (+X right, +Y down).
fn screen_dir(v: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(dot(v, kata_host.right.xyz), -dot(v, kata_host.up.xyz));
}

// Screen-space depth discontinuity in [0, 1] between `pixel` and `pixel + offset_px` in the retained depth buffer,
// subtracting the local surface depth slope so smooth curved interiors do not trigger false silhouette rims.
fn depth_edge(pixel: vec2<f32>, offset_px: vec2<f32>, depth_grad: vec2<f32>, threshold: f32) -> f32 {
    let step = vec2<i32>(round(offset_px));
    if step.x == 0 && step.y == 0 {
        return 0.0;
    }
    let dims = vec2<i32>(textureDimensions(kata_depth));
    let max_coord = max(dims - vec2<i32>(1), vec2<i32>(0));
    let center = clamp(vec2<i32>(floor(pixel)), vec2<i32>(0), max_coord);
    let probe = clamp(center + step, vec2<i32>(0), max_coord);
    let back = clamp(center - step, vec2<i32>(0), max_coord);
    let delta = vec2<f32>(probe - center);
    let d_center = textureLoad(kata_depth, center, 0);
    let d_probe = textureLoad(kata_depth, probe, 0);
    let d_back = textureLoad(kata_depth, back, 0);
    let sx = select(0, select(-1, 1, step.x > 0), step.x != 0);
    let sy = select(0, select(-1, 1, step.y > 0), step.y != 0);
    let d_px = textureLoad(kata_depth, clamp(probe + vec2<i32>(sx, 0), vec2<i32>(0), max_coord), 0);
    let d_py = textureLoad(kata_depth, clamp(probe + vec2<i32>(0, sy), vec2<i32>(0), max_coord), 0);
    let exp_grad = max(dot(depth_grad, delta), 0.0);
    let exp_here = select(exp_grad, min(exp_grad, max(d_center - d_back, 0.0) * 1.5), d_back < d_center);
    let exp_probe = max(d_px - d_probe, 0.0) * abs(delta.x) + max(d_py - d_probe, 0.0) * abs(delta.y);
    let expected = max(exp_here, exp_probe);
    let excess = (d_probe - d_center) - expected;
    let edge = max(max(threshold, 1e-5), expected * 0.75);
    return smoothstep(edge, edge * 2.0, excess);
}

fn ramp_color(i: u32, base: vec3<f32>, shade: vec3<f32>, mid: vec3<f32>, cool: f32) -> vec3<f32> {
    let codes = kata_rows[i].yz;
    var pair = array<vec3<f32>, 2>(kata_rows[i + 1u].rgb, kata_rows[i + 2u].rgb);
    for (var j = 0u; j < 2u; j++) {
        switch u32(codes[j]) {
            case 1u: { pair[j] = shade; }
            case 2u: { pair[j] = base; }
            case 3u: { pair[j] *= base; }
            case 4u: { pair[j] = mid; }
            default: {}
        }
    }
    return mix(pair[0], pair[1], cool);
}

// Returns the colour and the normalized position along the row. Exact ties use the right stop.
fn regional_ramp(id: u32, x: f32, base: vec3<f32>, shade: vec3<f32>, mid: vec3<f32>, cool: f32) -> vec4<f32> {
    return filtered_ramp(id, x, base, shade, mid, cool, 0.0);
}

// A fragment may pass the pixel footprint of its ramp coordinate to smooth
// hard steps. Keep the ordinary accessor derivative-free for vertex programs.
fn filtered_ramp(id: u32, x: f32, base: vec3<f32>, shade: vec3<f32>, mid: vec3<f32>, cool: f32, footprint: f32) -> vec4<f32> {
    var row = kata_rows[1];
    for (var i = 2u; i <= bitcast<u32>(kata_rows[0].x); i++) {
        if bitcast<u32>(kata_rows[i].x) == id { row = kata_rows[i]; break; }
    }
    let first = bitcast<u32>(row.y);
    let last = bitcast<u32>(row.z) - 1u;
    var c = ramp_color(first, base, shade, mid, cool);
    var weight = 0.0;
    for (var j = 0u; j < last; j++) {
        let i = first + 3u * j;
        let a = kata_rows[i].x;
        let b = kata_rows[i + 3u].x;
        var t = step(b, x);
        if b > a && row.w != 2.0 {
            t = saturate((x - a) / (b - a));
            if row.w == 1.0 { t = t * t * (3.0 - 2.0 * t); }
        } else if footprint > 0.0 {
            t = saturate(0.5 + (x - b) / footprint);
        }
        c = mix(c, ramp_color(i + 3u, base, shade, mid, cool), t);
        weight = mix(weight, f32(j + 1u) / f32(last), t);
        if x < b { break; }
    }
    return vec4<f32>(c, weight);
}

// Projected occlusion in [0, 1] from one of SHADOW_LAYERS selective depth maps. Radius and bias are in texels.
struct KataShadow {
    clip: mat4x4<f32>,
    scale: vec4<f32>,
}
@group(3) @binding(0) var<uniform> kata_projections: array<KataShadow, SHADOW_LAYERS>;
@group(3) @binding(1) var kata_maps: texture_depth_2d_array;
@group(3) @binding(2) var kata_compare: sampler_comparison;

fn cast_shadow(p: vec3<f32>, normal: vec3<f32>, layer: u32, radius: f32, bias: f32) -> f32 {
    if layer >= SHADOW_LAYERS { return 0.0; }
    let light = kata_projections[layer];
    if light.scale.w == 0.0 { return 0.0; }
    // Shift the receiver along its geometric normal to keep tilted surfaces
    // from shadowing themselves across the filter footprint.
    let away = (light.clip * vec4<f32>(normal, 0.0)).z > 0.0;
    let offset = select(normal, -normal, away) * light.scale.x * (radius + 1.0) * bias;
    let q = light.clip * vec4<f32>(p + offset, 1.0);
    if any(abs(q.xy) > vec2<f32>(1.0)) || q.z < 0.0 || q.z > 1.0 { return 0.0; }
    let uv = q.xy * vec2<f32>(0.5, -0.5) + 0.5;
    let depth = q.z - bias * light.scale.z * light.scale.y;
    let step_uv = radius / vec2<f32>(textureDimensions(kata_maps));
    var sum = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let d = vec2<f32>(f32(x), f32(y)) * step_uv;
            sum += textureSampleCompareLevel(kata_maps, kata_compare, uv + d, i32(layer), depth);
        }
    }
    return saturate(1.0 - sum / 9.0);
}
