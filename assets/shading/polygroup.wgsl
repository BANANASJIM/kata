// Shaded matte clay coloured by per-element linear vertex colour, for discrete group inspection.
fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
    var lit = vec3<f32>(0.0);
    for (var slot = 0u; slot < ctx.light_count; slot++) {
        let light = ctx.lights[slot];
        lit += max(dot(s.normal, light.direction) * light.intensity, 0.0) * light.color;
    }
    let hemi = mix(params.hemi_low, params.hemi_high, 0.5 * s.normal.y + 0.5);
    let ambient = ctx.ambient * hemi;
    return ShadeResult(g.color.rgb * mix(ambient, vec3<f32>(1.0), min(lit, vec3<f32>(1.0))), s.base.a * g.color.a);
}
