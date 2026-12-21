// Reflection-line curvature diagnostic: maps view-reflected rays onto a reference axis as anti-aliased
// zebra bands so surface creases and G1/G2 continuity kinks stand out on any mesh.
const ZEBRA_PI = 3.14159265359;
const ZEBRA_TAU = 6.28318530718;

fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
    let n = normalize(s.normal);
    let v = normalize(ctx.view_dir);
    let r = reflect(-v, n);
    let axis = params.axis / max(length(params.axis), 1e-6);
    let proj = dot(r, axis);
    let ortho = length(r - axis * proj);
    let angle = atan2(ortho, proj);
    let wave = sin(angle * (params.stripes * ZEBRA_TAU / ZEBRA_PI));
    let edge = max(fwidth(wave), max(1.0 - saturate(params.contrast), 1e-4));
    let band = smoothstep(-edge, edge, wave);
    return ShadeResult(mix(params.dark, params.light, band), s.base.a);
}
