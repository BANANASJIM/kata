@fragment
fn kata_color(in: KataVarying, @builtin(primitive_index) face: u32) -> @location(0) vec4<f32> {
    // Screen Y increases downwards. Under smooth_grazing the visible side of the triangle orients
    // the surface even when the shading normal crosses grazing inside it.
    let side = cross(dpdy(in.world), dpdx(in.world));
    let base = kata_base(kata_base_uv(in));
    if !kata_between(in.world) || (!MOVE_ALPHA && !kata_drawn(base.a)) || (IS_EXTRUDE && in.width <= 0.0) {
        discard;
    }
    let normal = normalize(in.normal);
    let perspective = kata_host.params.y > 0.5;
    let view = select(kata_host.forward.xyz, normalize(in.world - kata_host.eye.xyz), perspective);
    let art = normalize(in.art);
    let oriented = select(art, -art, dot(art, side) < 0.0);
    // Keep the tangent component continuous and Surface.normal in the view hemisphere.
    let smooth_normal = oriented - 2.0 * max(dot(oriented, view), 0.0) * view;
    let facing = select(select(art, -art, dot(art, view) > 0.0), smooth_normal, kata_material.extras.y > 0.5);
    var ctx: ShadingContext;
    ctx.eye = kata_host.eye.xyz;
    ctx.view_dir = -view;
    ctx.perspective = perspective;
    for (var slot = 0u; slot < LIGHTS; slot++) {
        let light = kata_host.lights[slot];
        ctx.lights[slot] = Light(light.xyz, kata_host.colors[slot].rgb, light.w);
    }
    ctx.light_count = u32(kata_host.params.x);
    ctx.ambient = kata_host.ambient.rgb;
    ctx.rim_color = kata_host.rim.rgb;
    ctx.rim_power = kata_host.rim.w;
    ctx.head = Frame(kata_host.head[0].xyz, kata_host.head[1].xyz, kata_host.head[2].xyz);
    ctx.time = kata_host.clock.x;
    ctx.seed = u32(kata_host.clock.y);
    ctx.cool = kata_host.clock.z;
    ctx.resolution = kata_host.viewport.xy;
    let pbr = kata_material.pbr;
    let surface = Surface(
        base,
        facing,
        pbr.x,
        pbr.y,
        kata_material.specular.w,
        kata_material.specular.rgb,
        kata_material.coat.z,
        kata_material.coat.x,
        kata_material.coat.y,
        kata_material.fuzz.w,
        kata_material.fuzz.rgb,
        kata_material.extras.x,
        kata_material.subsurface.w,
        kata_material.subsurface.rgb,
        kata_material.emissive.rgb,
        kata_material.emissive.w > 0.5,
    );
    let result = ENTRY(
        Geometry(in.world, normal, in.uv, in.clip.xy, in.part, face, in.uv1, in.flow, in.tangent, kata_base_uv(in)),
        surface,
        ctx,
    );
    if MOVE_ALPHA && !kata_drawn(result.alpha) { discard; }
    let blended = IS_SURFACE && u32(kata_material.alpha.x) == 2u;
    let premultiply = PASS_IS_MULTIPLY || (!PASS_HAS_BLEND && blended && kata_material.alpha.w > 0.5);
    let rgb = select(result.color, result.color * result.alpha, premultiply);
    return vec4<f32>(rgb, select(1.0, result.alpha, !IS_SURFACE || blended));
}
