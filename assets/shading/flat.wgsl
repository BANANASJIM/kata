// The base colour unlit, for judging colours, textures, UVs and regions.
fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
    return ShadeResult(s.base.rgb, s.base.a);
}
