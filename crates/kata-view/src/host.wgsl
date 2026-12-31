struct KataHost {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    forward: vec4<f32>,
    lights: array<vec4<f32>, LIGHTS>,
    colors: array<vec4<f32>, LIGHTS>,
    ambient: vec4<f32>,
    rim: vec4<f32>,
    params: vec4<f32>,
    clock: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    viewport: vec4<f32>,
    planes: array<vec4<f32>, 2>,
    clip: vec4<f32>,
}

struct KataMaterial {
    base: vec4<f32>,
    pbr: vec4<f32>,
    emissive: vec4<f32>,
    alpha: vec4<f32>,
    outline: vec4<f32>,
    uv: vec4<f32>,
    transform: vec4<f32>,
    shadow: vec4<f32>,
    specular: vec4<f32>,
    coat: vec4<f32>,
    fuzz: vec4<f32>,
    subsurface: vec4<f32>,
    extras: vec4<f32>,
    frame: array<vec4<f32>, 3>,
    opacity_uv: vec4<f32>,
    opacity_transform: vec4<f32>,
    opacity_decode: vec4<f32>,
    outline_clamp: vec4<f32>,
}

@group(0) @binding(0) var<uniform> kata_host: KataHost;
@group(0) @binding(1) var kata_depth: texture_depth_2d;
@group(1) @binding(0) var<uniform> kata_material: KataMaterial;
@group(1) @binding(1) var kata_base_texture: texture_2d<f32>;
@group(1) @binding(2) var kata_base_sampler: sampler;

@group(1) @binding(3) var<storage, read> kata_rows: array<vec4<f32>>;
@group(1) @binding(4) var kata_opacity_texture: texture_2d<f32>;
@group(1) @binding(5) var kata_opacity_sampler: sampler;

struct KataVertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) art: vec3<f32>,
    @location(4) hull: vec3<f32>,
    @location(5) width_z: vec2<f32>,
    @location(6) flow: vec2<f32>,
    @location(7) tangent: vec4<f32>,
    @location(8) uv1: vec2<f32>,
    @location(9) color: vec4<f32>,
    @location(10) ao: f32,
    @builtin(instance_index) part: u32,
}

struct KataVarying {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(perspective, sample) world: vec3<f32>,
    @location(1) @interpolate(perspective, sample) normal: vec3<f32>,
    @location(2) @interpolate(perspective, sample) uv: vec2<f32>,
    @location(4) @interpolate(perspective, sample) art: vec3<f32>,
    @location(5) @interpolate(perspective, sample) flow: vec2<f32>,
    @location(6) @interpolate(perspective, sample) tangent: vec4<f32>,
    @location(7) @interpolate(perspective, sample) uv1: vec2<f32>,
    @location(8) width: f32,
    @location(9) @interpolate(perspective, sample) color: vec4<f32>,
    @location(10) @interpolate(perspective, sample) ao: f32,
    // Interpolating zero preserves a coplanar face. Interpolating xyz before the dot loses that equality.
    @location(11) @interpolate(perspective, sample) distance_to_cut: f32,
    @location(3) @interpolate(flat) part: u32,
}

fn kata_varying(vertex: KataVertex) -> KataVarying {
    var out: KataVarying;
    out.clip = kata_host.view_proj * vec4<f32>(vertex.position, 1.0);
    out.world = vertex.position;
    out.normal = vertex.normal;
    out.uv = vertex.uv;
    out.part = vertex.part;
    out.art = vertex.art;
    out.flow = vertex.flow;
    out.tangent = vertex.tangent;
    out.uv1 = vertex.uv1;
    out.width = 0.0;
    out.color = vertex.color;
    out.ao = vertex.ao;
    let point = vec4<f32>(vertex.position, 1.0);
    let distance = dot(kata_host.clip, point);
    let roundoff = KATA_EPSILON * dot(abs(kata_host.clip), abs(point));
    out.distance_to_cut = select(distance, 0.0, abs(distance) <= roundoff);
    return out;
}

@vertex
fn kata_vertex(vertex: KataVertex) -> KataVarying { return kata_varying(vertex); }

// Expand an edge-curve centerline vertex along the camera-facing ribbon side vector.
// `vertex.normal` holds the curve tangent, `vertex.width_z.x` holds signed half-width,
// and `vertex.art` holds an optional reference shading normal (zero falls back to camera-facing normal).
@vertex
fn kata_ribbon_vertex(vertex: KataVertex) -> KataVarying {
    let t_len = length(vertex.normal);
    let tangent = select(vec3<f32>(0.0, 1.0, 0.0), vertex.normal / t_len, t_len > 1e-6);
    let perspective = kata_host.params.y > 0.5;
    let to_eye = kata_host.eye.xyz - vertex.position;
    let to_eye_len = length(to_eye);
    let view_dir = select(
        -kata_host.forward.xyz,
        select(-kata_host.forward.xyz, to_eye / to_eye_len, to_eye_len > 1e-6),
        perspective,
    );
    let side_raw = cross(view_dir, tangent);
    let side_len = length(side_raw);
    var side: vec3<f32>;
    if side_len > 1e-5 {
        side = side_raw / side_len;
    } else {
        let alt = cross(kata_host.up.xyz, tangent);
        let alt_len = length(alt);
        side = select(kata_host.right.xyz, alt / alt_len, alt_len > 1e-5);
    }
    let world_pos = vertex.position + side * vertex.width_z.x;
    let n_raw = cross(tangent, side);
    let n_len = length(n_raw);
    let face_normal = select(view_dir, n_raw / n_len, n_len > 1e-6);
    let art_len = length(vertex.art);
    let art_normal = select(face_normal, vertex.art / art_len, art_len > 1e-6);

    var ribbon = vertex;
    ribbon.position = world_pos;
    ribbon.normal = face_normal;
    ribbon.art = art_normal;
    ribbon.tangent = vec4<f32>(tangent, 1.0);
    ribbon.ao = 1.0;
    return kata_varying(ribbon);
}

fn kata_uv(uv: vec2<f32>, st: vec4<f32>, tr: vec4<f32>) -> vec2<f32> {
    let v = uv * st.xy;
    return st.zw + vec2<f32>(tr.x * v.x - tr.y * v.y, tr.y * v.x + tr.x * v.y);
}

fn kata_base_uv(v: KataVarying) -> vec2<f32> {
    return select(v.uv, v.uv1, kata_material.transform.z == 1.0);
}

fn kata_opacity_uv(v: KataVarying) -> vec2<f32> {
    return select(v.uv, v.uv1, kata_material.opacity_transform.z == 1.0);
}

fn kata_opacity(uv: vec2<f32>) -> f32 {
    let sample = textureSample(
        kata_opacity_texture,
        kata_opacity_sampler,
        kata_uv(uv, kata_material.opacity_uv, kata_material.opacity_transform),
    );
    let channel = sample[u32(kata_material.opacity_decode.z)];
    let mapped = saturate(channel * kata_material.opacity_decode.x + kata_material.opacity_decode.y);
    return kata_material.base.a * mapped;
}

fn kata_base_with_opacity(base_uv: vec2<f32>, opacity_uv: vec2<f32>) -> vec4<f32> {
    let base = kata_material.base * textureSample(
        kata_base_texture,
        kata_base_sampler,
        kata_uv(base_uv, kata_material.uv, kata_material.transform),
    );
    let opacity = kata_opacity(opacity_uv);
    return vec4<f32>(base.rgb, select(base.a, opacity, kata_material.opacity_transform.w > 0.5));
}

fn kata_base(uv: vec2<f32>) -> vec4<f32> {
    return kata_base_with_opacity(uv, uv);
}

fn kata_opacity_shares_base_uv() -> bool {
    return kata_material.opacity_transform.w <= 0.5
        || kata_material.opacity_transform.z == kata_material.transform.z;
}

fn kata_between(v: KataVarying) -> bool {
    let point = vec4<f32>(v.world, 1.0);
    return v.distance_to_cut >= 0.0 && dot(kata_host.planes[0], point) >= 0.0 && dot(kata_host.planes[1], point) >= 0.0;
}

// Whether the geometry pass sees a texel: a mask by its cutoff, a blend by the pick opacity.
fn kata_picked(opacity: f32) -> bool {
    let mode = u32(kata_material.alpha.x);
    return select(select(true, opacity >= kata_material.alpha.y, mode == 1u), opacity >= kata_material.alpha.z, mode == 2u);
}

// Whether the colour pass draws a texel: a mask by its cutoff, a blend whenever it has any opacity.
fn kata_drawn(opacity: f32) -> bool {
    let mode = u32(kata_material.alpha.x);
    return select(select(true, opacity >= kata_material.alpha.y, mode == 1u), opacity > 0.0, mode == 2u);
}
