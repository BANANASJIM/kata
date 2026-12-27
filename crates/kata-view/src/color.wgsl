@fragment
fn kata_color(
    in: KataVarying,
    @builtin(primitive_index) face: u32,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    let base = kata_base_with_opacity(kata_base_uv(in), kata_opacity_uv(in));
    let pass_has_blend = kata_pass_blend != 0u;
    let pass_is_multiply = kata_pass_blend == 2u;
    let pass_is_premultiplied = kata_pass_blend == 4u;
    let a2c = IS_SURFACE && !pass_has_blend && kata_host.clock.w > 0.5 && u32(kata_material.alpha.x) == 1u;
    if !kata_between(in.world) || (!MOVE_ALPHA && !a2c && !kata_drawn(base.a * in.color.a)) || (IS_EXTRUDE && in.width <= 0.0) {
        discard;
    }
    let normal = normalize(in.normal);
    let perspective = kata_host.params.y > 0.5;
    let view = select(kata_host.forward.xyz, normalize(in.world - kata_host.eye.xyz), perspective);
    let art = normalize(in.art);
    let oriented = select(-art, art, front_facing);
    // Keep the tangent component continuous and Surface.normal in the view hemisphere.
    let smooth_normal = oriented - 2.0 * max(dot(oriented, view), 0.0) * view;
    let facing = select(oriented, smooth_normal, kata_material.extras.y > 0.5);
    let tangent = vec4<f32>(in.tangent.xyz, select(-in.tangent.w, in.tangent.w, front_facing));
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
    let frame = kata_material.frame;
    ctx.reference_frame = Frame(frame[0].xyz, frame[1].xyz, frame[2].xyz);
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
        Geometry(
            in.world,
            normal,
            in.uv,
            in.clip.xy,
            in.part,
            face,
            in.uv1,
            in.flow,
            tangent,
            kata_base_uv(in),
            in.color,
            in.ao,
            front_facing,
            in.clip.z,
        ),
        surface,
        ctx,
    );
    let alpha_fw = fwidth(result.alpha);
    let a2c_alpha = select(
        select(0.0, 1.0, result.alpha >= kata_material.alpha.y),
        saturate((result.alpha - kata_material.alpha.y) / alpha_fw + 0.5),
        alpha_fw > 1e-4,
    );
    if a2c {
        if a2c_alpha <= 0.0 { discard; }
    } else if MOVE_ALPHA && !kata_drawn(result.alpha) {
        discard;
    }
    let blended = IS_SURFACE && u32(kata_material.alpha.x) == 2u;
    let premultiply = pass_is_multiply || (!pass_has_blend && blended && kata_material.alpha.w > 0.5);
    let pass_opacity = select(1.0, kata_pass_opacity, pass_has_blend);
    let alpha = result.alpha * pass_opacity;
    let color = result.color * select(1.0, pass_opacity, pass_is_premultiplied);
    let rgb = select(color, color * alpha, premultiply);
    let out_alpha = select(select(1.0, alpha, !IS_SURFACE || blended), a2c_alpha, a2c);
    return vec4<f32>(rgb, out_alpha);
}
