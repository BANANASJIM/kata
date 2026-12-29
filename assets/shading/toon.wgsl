// Two-tone ramp from the shade colour to the base by N.L summed over the lights; plain diffuse for materials without
// toon data; plus the rim.
fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
    var lit = 0.0;
    var lit_front = vec3<f32>(0.0);
    for (var slot = 0u; slot < ctx.light_count; slot++) {
        let light = ctx.lights[slot];
        let along = dot(s.normal, light.direction) * light.intensity;
        lit += along;
        lit_front += max(along, 0.0) * light.color;
    }
    var rgb = s.base.rgb * mix(ctx.ambient, vec3<f32>(1.0), min(lit_front, vec3<f32>(1.0)));
    if s.has_toon {
        let ramp = ramp_bounds();
        let step_t = select(
            clamp((lit - ramp.x) / (ramp.y - ramp.x), 0.0, 1.0),
            select(0.0, 1.0, lit >= ramp.x),
            ramp.y <= ramp.x,
        );
        let shade_rgb = read_shade(uv_shade(g));
        let tinted = select(shade_rgb, s.base.rgb * shade_rgb, textured_base() && !textured_shade());
        rgb = mix(tinted, s.base.rgb, step_t);
    }
    rgb += ctx.rim_color * pow(1.0 - clamp(dot(s.normal, ctx.view_dir), 0.0, 1.0), ctx.rim_power);
    return ShadeResult(rgb, s.base.a);
}
