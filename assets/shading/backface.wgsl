// Diagnostic shading for triangle winding and inverted stored shading normals.
fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
    let raw_geo = cross(dpdy(g.position), dpdx(g.position));
    let geo_len = length(raw_geo);
    let geo = select(g.normal, raw_geo / geo_len, geo_len > 1e-12);
    let headlight = 0.42 + 0.58 * abs(dot(geo, ctx.view_dir));
    if !g.front_facing {
        return ShadeResult(params.back_color * headlight, s.base.a);
    }
    let opposes_vertex = dot(s.normal, g.normal) < 0.0;
    let opposes_geo = geo_len > 1e-12 && dot(s.normal, geo) < 0.0;
    let tint = select(params.front_color, params.inverted_color, opposes_vertex || opposes_geo);
    return ShadeResult(tint * headlight, s.base.a);
}
