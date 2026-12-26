// The diagnostic RGB stream carries (u, v, present), leaving both material UVs intact for cutouts.
fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
    let p = g.color.xy * params.tiles;
    let footprint = max(fwidth(p), vec2<f32>(1e-5));
    // A triangle wave integrates the alternating signs over each pixel, including negative tiles.
    let lo = abs(fract((p - 0.5 * footprint) * 0.5) * 2.0 - 1.0);
    let hi = abs(fract((p + 0.5 * footprint) * 0.5) * 2.0 - 1.0);
    let wave = clamp((hi - lo) / footprint, vec2<f32>(-1.0), vec2<f32>(1.0));
    let checks = mix(params.dark, params.light, 0.5 - 0.5 * wave.x * wave.y);
    let tint = vec3<f32>(g.color.xy, 1.0 - g.color.x);
    var color = checks * (0.72 + 0.36 * saturate(tint));

    // Unequal arms point along +U and +V. Fade out before a tile becomes too small for the mark.
    let q = fract(p) - 0.22;
    let stroke = 0.052;
    let line = 1.0 - smoothstep(-0.5 * footprint, 0.5 * footprint, abs(q) - stroke);
    let span = vec2<f32>(0.55, 0.34);
    let ends = 1.0 - smoothstep(-0.5 * footprint, 0.5 * footprint, abs(q - 0.5 * span) - 0.5 * span - stroke);
    let detail = 1.0 - smoothstep(0.045, 0.11, max(footprint.x, footprint.y));
    color = mix(color, params.v_color, detail * line.x * ends.y);
    color = mix(color, params.u_color, detail * line.y * ends.x);
    let n = view_space(s.normal);
    let light = 0.72 + 0.28 * dot(n, normalize(vec3<f32>(-0.4, 0.6, 1.0)));
    return ShadeResult(select(params.missing, color, g.color.b > 0.5) * light, s.base.a * g.color.a);
}
