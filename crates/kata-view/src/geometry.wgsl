struct KataGeometry {
    @location(0) id: vec2<u32>,
    @location(1) surface: vec4<f32>,
}

@fragment
fn kata_geometry(in: KataVarying, @builtin(primitive_index) face: u32) -> KataGeometry {
    if !kata_picked(kata_base(kata_base_uv(in)).a) {
        discard;
    }
    let near = kata_host.params.z;
    let far = kata_host.params.w;
    let span = far - near;
    let z = clamp(in.clip.z, 0.0, 1.0);
    let depth = select(near + z * span, near * far / (far - z * span), kata_host.params.y > 0.5);
    var out: KataGeometry;
    out.id = vec2<u32>(in.part, face);
    out.surface = vec4<f32>(normalize(in.normal), depth);
    return out;
}

// Reuse evaluated vertices, UV transforms and the geometry alpha test from the light.
@fragment
fn kata_shadow(in: KataVarying) {
    if !kata_picked(kata_base(kata_base_uv(in)).a) { discard; }
}
