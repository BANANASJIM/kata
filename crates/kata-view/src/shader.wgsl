enable primitive_index;

struct Camera {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    forward: vec4<f32>,
    // world direction toward each light and its intensity; its colour; ambient colour; rim colour and power;
    // perspective flag, near and far
    lights: array<vec4<f32>, LIGHTS>,
    colors: array<vec4<f32>, LIGHTS>,
    ambient: vec4<f32>,
    rim: vec4<f32>,
    params: vec4<f32>,
}

// base colour and opacity; shade colour and the toon flag; ramp start, ramp end, clay flag and alpha mode
// (0 opaque, 1 mask, 2 blend); mask cutoff and the opacity a blend texel needs to be picked.
struct Material {
    base: vec4<f32>,
    shade: vec4<f32>,
    params: vec4<f32>,
    alpha: vec4<f32>,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var base_texture: texture_2d<f32>;
@group(1) @binding(2) var shade_texture: texture_2d<f32>;
@group(1) @binding(3) var base_sampler: sampler;
@group(1) @binding(4) var shade_sampler: sampler;

struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @builtin(instance_index) part: u32,
}

struct Varying {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) part: u32,
}

struct Geometry {
    @location(0) id: vec2<u32>,
    @location(1) surface: vec4<f32>,
}

@vertex
fn vertex_main(vertex: Vertex) -> Varying {
    var out: Varying;
    out.clip = camera.view_proj * vec4<f32>(vertex.position, 1.0);
    out.world = vertex.position;
    out.normal = vertex.normal;
    out.uv = vertex.uv;
    out.part = vertex.part;
    return out;
}

fn base_color(in: Varying) -> vec4<f32> {
    let sampled = textureSampleLevel(base_texture, base_sampler, in.uv, 0.0);
    return vec4<f32>(select(material.base.rgb * sampled.rgb, material.base.rgb, material.params.z > 0.5), material.base.a * sampled.a);
}

// Whether the geometry pass sees a texel: a mask by its cutoff, a blend by the pick opacity.
fn picked(opacity: f32) -> bool {
    let mode = u32(material.params.w);
    return select(select(true, opacity >= material.alpha.x, mode == 1u), opacity >= material.alpha.y, mode == 2u);
}

// Whether the colour pass draws a texel: a mask by its cutoff, a blend whenever it has any opacity.
fn drawn(opacity: f32) -> bool {
    let mode = u32(material.params.w);
    return select(select(true, opacity >= material.alpha.x, mode == 1u), opacity > 0.0, mode == 2u);
}

@fragment
fn geometry_main(in: Varying, @builtin(primitive_index) face: u32) -> Geometry {
    if !picked(base_color(in).a) {
        discard;
    }
    let normal = normalize(in.normal);
    let near = camera.params.z;
    let far = camera.params.w;
    let span = far - near;
    let z = clamp(in.clip.z, 0.0, 1.0);
    let depth = select(near + z * span, near * far / (far - z * span), camera.params.y > 0.5);
    var out: Geometry;
    out.id = vec2<u32>(in.part, face);
    out.surface = vec4<f32>(normal, depth);
    return out;
}

@fragment
fn color_main(in: Varying) -> @location(0) vec4<f32> {
    let base = base_color(in);
    if !drawn(base.a) {
        discard;
    }
    let normal = normalize(in.normal);
    let view = select(camera.forward.xyz, normalize(in.world - camera.eye.xyz), camera.params.y > 0.5);
    let facing = select(normal, -normal, dot(normal, view) > 0.0);
    var lit = 0.0;
    var lit_front = vec3<f32>(0.0);
    for (var slot = 0u; slot < LIGHTS; slot++) {
        let light = camera.lights[slot];
        let along = dot(facing, light.xyz) * light.w;
        lit += along;
        lit_front += max(along, 0.0) * camera.colors[slot].rgb;
    }
    var rgb = base.rgb * mix(camera.ambient.rgb, vec3<f32>(1.0), min(lit_front, vec3<f32>(1.0)));
    if material.shade.w > 0.5 {
        let start = material.params.x;
        let end = material.params.y;
        let step = select(clamp((lit - start) / (end - start), 0.0, 1.0), select(0.0, 1.0, lit >= start), end <= start);
        let shade = material.shade.rgb * textureSampleLevel(shade_texture, shade_sampler, in.uv, 0.0).rgb;
        rgb = mix(shade, base.rgb, step);
    }
    if material.params.z < 0.5 {
        rgb += camera.rim.rgb * pow(1.0 - clamp(dot(facing, -view), 0.0, 1.0), camera.rim.w);
    }
    return vec4<f32>(rgb, select(1.0, base.a, u32(material.params.w) == 2u));
}
