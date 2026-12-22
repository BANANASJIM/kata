// Unlit per-element attribute visualization from linear vertex colour.
fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
    return ShadeResult(g.color.rgb, s.base.a * g.color.a);
}
