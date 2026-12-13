@fragment
fn kata_color(in: KataVarying, @builtin(primitive_index) face: u32) -> @location(0) vec4<f32> {
    let base = kata_base(in.uv);
    if !kata_drawn(base.a) {
        discard;
    }
    let normal = normalize(in.normal);
    let perspective = kata_host.params.y > 0.5;
    let view = select(kata_host.forward.xyz, normalize(in.world - kata_host.eye.xyz), perspective);
    let facing = select(normal, -normal, dot(normal, view) > 0.0);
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
    let pbr = kata_material.pbr;
    let surface = Surface(base, facing, pbr.x, pbr.y, kata_material.emissive.rgb, kata_material.emissive.w > 0.5);
    let result = ENTRY(Geometry(in.world, normal, in.uv, in.clip.xy, in.part, face), surface, ctx);
    return vec4<f32>(result.color, select(1.0, result.alpha, u32(kata_material.alpha.x) == 2u));
}
