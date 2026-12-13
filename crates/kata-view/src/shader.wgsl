enable primitive_index;

struct Camera {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    forward: vec4<f32>,
    lights: array<vec4<f32>, LIGHTS>,
    params: vec4<f32>,
}

struct Material {
    base: vec4<f32>,
    shade: vec4<f32>,
    params: vec4<f32>,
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

struct Output {
    @location(0) color: vec4<f32>,
    @location(1) id: vec2<u32>,
    @location(2) surface: vec4<f32>,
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

@fragment
fn fragment_main(in: Varying, @builtin(primitive_index) face: u32) -> Output {
    let sampled = textureSampleLevel(base_texture, base_sampler, in.uv, 0.0);
    let base = vec4<f32>(select(material.base.rgb * sampled.rgb, material.base.rgb, material.params.w > 0.5), material.base.a * sampled.a);
    if base.a < material.params.z {
        discard;
    }
    let normal = normalize(in.normal);
    let view = select(camera.forward.xyz, normalize(in.world - camera.eye.xyz), camera.params.y > 0.5);
    let facing = select(normal, -normal, dot(normal, view) > 0.0);
    var lit = 0.0;
    var lit_front = 0.0;
    for (var slot = 0u; slot < LIGHTS; slot++) {
        let light = camera.lights[slot];
        let along = dot(facing, light.xyz) * light.w;
        lit += along;
        lit_front += max(along, 0.0);
    }
    var rgb = base.rgb * mix(camera.params.x, 1.0, min(lit_front, 1.0));
    if material.shade.w > 0.5 {
        let start = material.params.x;
        let end = material.params.y;
        let step = select(clamp((lit - start) / (end - start), 0.0, 1.0), select(0.0, 1.0, lit >= start), end <= start);
        let shade = material.shade.rgb * textureSampleLevel(shade_texture, shade_sampler, in.uv, 0.0).rgb;
        rgb = mix(shade, base.rgb, step);
    }
    var out: Output;
    out.color = vec4<f32>(rgb, 1.0);
    out.id = vec2<u32>(in.part, face);
    let near = camera.params.z;
    let far = camera.params.w;
    let span = far - near;
    let z = clamp(in.clip.z, 0.0, 1.0);
    let depth = select(near + z * span, near * far / (far - z * span), camera.params.y > 0.5);
    out.surface = vec4<f32>(normal, depth);
    return out;
}
