struct KataGeometry {
    @location(0) id: vec2<u32>,
    @location(1) normal: vec4<f32>,
}

@fragment
fn kata_geometry(in: KataVarying, @builtin(primitive_index) face: u32) -> KataGeometry {
    if !kata_between(in) || !kata_picked(kata_base_with_opacity(kata_base_uv(in), kata_opacity_uv(in)).a * in.color.a) {
        discard;
    }
    var out: KataGeometry;
    out.id = vec2<u32>(in.part, face);
    out.normal = vec4<f32>(normalize(in.normal), 0.0);
    return out;
}

// Reuse evaluated vertices, UV transforms and the geometry alpha test from the light.
@fragment
fn kata_shadow(in: KataVarying) {
    if in.distance_to_cut < 0.0 || !kata_picked(kata_base_with_opacity(kata_base_uv(in), kata_opacity_uv(in)).a * in.color.a) { discard; }
}
