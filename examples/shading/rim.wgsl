// An agent program: the toon ramp, then a coloured Fresnel sheen on the lit side of the silhouette.
// studio.sheen is a channel of its own; materials without it take the manifest default.
fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
    var lit = 0.0;
    for (var slot = 0u; slot < ctx.light_count; slot++) {
        lit += dot(s.normal, ctx.lights[slot].direction) * ctx.lights[slot].intensity;
    }
    let ramp = ramp_bounds();
    let step = select(clamp((lit - ramp.x) / (ramp.y - ramp.x), 0.0, 1.0), select(0.0, 1.0, lit >= ramp.x), ramp.y <= ramp.x);
    let dark = select(s.base.rgb * ctx.ambient, read_shade(g.uv0), s.toon);
    let facing = clamp(dot(s.normal, ctx.view_dir), 0.0, 1.0);
    let edge = pow(1.0 - facing, read_rim_power(g.uv0)) * read_rim_mask(g.uv0);
    let side = smoothstep(params.lit_band.x, params.lit_band.y, lit + 1.0);
    return ShadeResult(mix(dark, s.base.rgb, step) + read_sheen(g.uv0) * edge * side, s.base.a);
}
