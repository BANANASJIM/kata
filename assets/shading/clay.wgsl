// One matte colour lit by the lights, for judging the surface itself; the material decides only what is cut out.
fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
    var lit = vec3<f32>(0.0);
    for (var slot = 0u; slot < ctx.light_count; slot++) {
        let light = ctx.lights[slot];
        lit += max(dot(s.normal, light.direction) * light.intensity, 0.0) * light.color;
    }
    return ShadeResult(params.color * mix(ctx.ambient, vec3<f32>(1.0), min(lit, vec3<f32>(1.0))), s.base.a);
}
