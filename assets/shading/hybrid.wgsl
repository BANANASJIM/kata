// Hybrid, cel and physical share the same material. All lighting and blending is linear.
const PI = 3.14159265359;

fn unit(v: vec3<f32>) -> vec3<f32> {
    return v / max(1e-7,length(v));
}

fn transition(x: f32, width: f32) -> f32 {
    if width <= 0.0 { return step(0.0,x); }
    return smoothstep(-width,width,x);
}

// Reconstruct both tangent directions, including mirrored islands. Degenerate UVs give zero.
fn basis(g: Geometry, uv: vec2<f32>) -> mat2x3<f32> {
    let a = dpdx(g.position);
    let b = dpdy(g.position);
    let x = dpdx(uv);
    let y = dpdy(uv);
    let hand = sign(x.x*y.y - x.y*y.x);
    return mat2x3<f32>(hand*unit(y.y*a-x.y*b), hand*unit(x.x*b-y.x*a));
}

fn face_weight(g: Geometry, frame: Frame, l: vec3<f32>, bias: f32) -> f32 {
    let d = vec2<f32>(dot(frame.forward,l), dot(frame.right,l));
    var yaw = 0.0;
    if length(d)>1e-6 { yaw = atan2(d.y,d.x)/PI; }
    var uv = uv_face_threshold(g);
    if yaw < 0.0 && read_face_layout(uv)==face_layout_mirrored_half {
        uv.x = 2.0*read_face_mirror(uv)-uv.x;
    }
    var t = read_face_threshold(uv);
    if yaw < 0.0 && read_face_layout(uv)==face_layout_full && has_face_opposite() {
        t = read_face_opposite(uv_face_opposite(g));
    }
    return transition(t-abs(yaw)+bias, read_face_softness(uv));
}

// Smith height-correlated visibility, Trowbridge-Reitz distribution, Schlick Fresnel.
fn ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
    let h = unit(v+l);
    let nv = saturate(dot(n,v));
    let nl = saturate(dot(n,l));
    let nh = saturate(dot(n,h));
    let a2 = pow(max(rough,params.minimum_roughness),4.0);
    let d = nh*nh*(a2-1.0)+1.0;
    let vis = nl*sqrt(nv*nv*(1.0-a2)+a2)+nv*sqrt(nl*nl*(1.0-a2)+a2);
    let f = f0+(1.0-f0)*pow(1.0-saturate(dot(v,h)),5.0);
    return f * (nl*a2/(PI*d*d*max(2.0*vis,1e-6)));
}

// One curved band in head space. The transverse tangent tilts it locally;
// the strand field breaks up the edges without resetting the phase at each lock.
fn band(g: Geometry, ctx: ShadingContext, n: vec3<f32>, l: vec3<f32>, tbn: mat2x3<f32>) -> f32 {
    let uv = g.uv0;
    let up = ctx.head.up;
    let p = (g.position-ctx.crown.xyz)/ctx.crown.w;
    let side = unit(cross(up,ctx.view_dir));
    let x = dot(p,side);
    let flow = select(g.flow,read_hair_flow(uv_hair_flow(g)),has_hair_flow());
    let down = unit(tbn*flow);
    let across = select(unit(cross(n,down)),unit(g.across),length(g.across)>0.0);
    let h = unit(l+ctx.view_dir);
    let tilt = dot(across,up) * dot(across,side);
    let shift = params.band_light*dot(h,up) + params.band_tilt*tilt + params.band_follow*dot(down,h);
    let level = dot(p,up) + read_hair_level(uv) - shift + params.band_slope*x*x - read_hair_shift(uv_hair_shift(g));
    let strand = dot(uv, vec2<f32>(flow.y,-flow.x))*params.strand_count*2.0*PI;
    let variation = 1.0 + read_hair_breakup(uv)*sin(strand)*sin(strand*0.37);
    let width = read_hair_width(uv)*variation;
    let feather = width*params.band_feather;
    let main = transition(width-abs(level),feather);
    let inner = transition(width*params.secondary_band-abs(level+2.0*width),feather);
    return (main+params.secondary_band*inner)*saturate(dot(n,h))*saturate(dot(n,ctx.view_dir));
}

fn iris_uv(g: Geometry, ctx: ShadingContext, tbn: mat2x3<f32>, n: vec3<f32>) -> vec2<f32> {
    let uv = g.base_uv;
    let mode = read_eye_parallax(uv);
    if mode == eye_parallax_none { return uv; }
    let ray = (transpose(tbn)*ctx.view_dir)*read_eye_depth(uv)/max(0.2,dot(n,ctx.view_dir));
    let start = uv_iris_height(g);
    if mode == eye_parallax_offset { return uv - ray*(1.0-read_iris_height(start)); }
    var previous = 1.0-read_iris_height(start);
    for (var j = 1u; j <= params.pom_steps; j++) {
        let t = f32(j)/f32(params.pom_steps);
        let gap = 1.0-read_iris_height(start-ray*t)-t;
        if gap <= 0.0 {
            let hit = t + gap/max(1e-6,previous-gap)/f32(params.pom_steps);
            return uv - ray*hit;
        }
        previous = gap;
    }
    return uv-ray;
}

// Offset in the eye's own chart and intensity. Bone motion is already in the mesh.
fn sparkle(g: Geometry, ctx: ShadingContext, tbn: mat2x3<f32>) -> vec3<f32> {
    let uv = g.uv0;
    let follow = read_eye_highlight_follow(uv);
    var motion = vec2<f32>(0.0);
    if follow != eye_highlight_follow_bone {
        let light = ctx.lights[0].direction;
        let h = select(light,unit(light+ctx.view_dir),follow==eye_highlight_follow_half_vector);
        motion = transpose(tbn)*h*read_eye_travel(uv);
    }
    let phase = 2.0*PI*(ctx.time*read_eye_frequency(uv)+read_eye_phase(uv));
    let amplitude = read_eye_amplitude(uv);
    var gain = read_eye_intensity(uv);
    switch read_eye_animation(uv) {
        case eye_animation_tremble: { motion += amplitude*vec2<f32>(sin(phase*2.3),cos(phase*3.7)); }
        case eye_animation_sine: { motion.y += amplitude*sin(phase); }
        case eye_animation_flash: { gain *= 1.0+amplitude*pow(max(0.0,sin(phase)),8.0); }
        default: {}
    }
    return vec3<f32>(motion,gain);
}

fn eye(g: Geometry,s: Surface,ctx: ShadingContext,tbn: mat2x3<f32>,cap: vec3<f32>) -> ShadeResult {
    let uv = g.uv0;
    let layer = read_eye_layer(uv);
    let light = sparkle(g,ctx,tbn);
    var base = s.base;
    let mask = read_iris_mask(uv_iris_mask(g));
    if layer == eye_layer_iris {
        let coord = iris_uv(g,ctx,tbn,s.normal);
        let iris = read_base(coord);
        let y = saturate(coord.y);
        let tint = 1.0-read_eye_gradient(uv)*(1.0-y)+read_eye_caustic(uv)*y*y;
        base = vec4<f32>(mix(base.rgb,iris.rgb*tint,mask),base.a);
    }
    if layer == eye_layer_highlight {
        base = read_base(g.base_uv-light.xy);
        base = vec4<f32>(base.rgb*light.z,base.a);
    }
    if layer == eye_layer_lid_shadow {
        base = vec4<f32>(base.rgb*read_eye_lid_color(uv),base.a);
    }
    let peak = max(ctx.ambient.x,max(ctx.ambient.y,ctx.ambient.z));
    let tint = select(vec3<f32>(1.0),ctx.ambient/max(peak,1e-6),peak>0.0);
    var rgb = base.rgb * params.eye_white * tint;
    if layer == eye_layer_iris || layer == eye_layer_highlight {
        rgb += cap*mask;
        if has_eye_highlight() {
            let shine = read_eye_highlight(uv_eye_highlight(g)-light.xy);
            rgb += shine.rgb*shine.a*light.z*mask;
        }
    }
    return ShadeResult(rgb,base.a*read_eye_opacity(uv));
}

fn visible(uv: vec2<f32>) -> bool {
    return read_eye_visible(uv) && (read_eye_layer(uv)!=eye_layer_overlay || has_eye_visible());
}

// A separate additive draw. Screen coordinates stay fixed across crops.
// Stencil and depth restrict it to the visible cornea.
fn cornea(g: Geometry,s: Surface,ctx: ShadingContext) -> ShadeResult {
    if !params.eyes || !visible(g.uv0) { discard; }
    let n = view_space(s.normal);
    let v = view_space(ctx.view_dir);
    let ior = max(1.0,read_eye_ior(g.uv0));
    let ray = refract(-v,n,1.0/ior);
    let fresnel = pow(1.0-saturate(dot(n,v)),params.screen_power);
    let center = params.screen_center*ctx.resolution;
    let p = (g.pixel-center)/ctx.resolution.y + ray.xy*read_eye_depth(g.uv0);
    let weight = transition(params.screen_size-length(p),params.screen_size*params.eye_softness);
    return ShadeResult(vec3<f32>(read_eye_screen(g.uv0)*(weight+fresnel)),read_iris_mask(uv_iris_mask(g)));
}

fn reveal(g: Geometry,s: Surface,ctx: ShadingContext) -> ShadeResult {
    let tbn = basis(g,g.base_uv);
    if !params.eyes || !visible(g.uv0) { discard; }
    let result = eye(g,s,ctx,tbn,vec3<f32>(0.0));
    let visibility = read_eye_see_through_hair(g.uv0)*read_eye_visibility_mask(uv_eye_visibility_mask(g));
    let front = saturate(dot(ctx.view_dir,ctx.head.forward));
    return ShadeResult(result.color,result.alpha*visibility*front*front);
}

fn extrude(uv: vec2<f32>, uv1: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(read_outline_width(coord_outline_width(uv,uv1)),read_outline_z_offset(coord_outline_z_offset(uv,uv1)));
}

fn ink(g: Geometry,s: Surface,ctx: ShadingContext) -> ShadeResult {
    if params.mtoon && !has_outline() { discard; }
    let color = select(params.outline_tint*s.base.rgb,read_outline_color(uv_outline_color(g)),has_outline_color());
    let lit = mix(vec3<f32>(1.0),ctx.lights[0].color*ctx.lights[0].intensity,read_outline_lighting_mix(g.uv0));
    return ShadeResult(select(color*lit,vec3<f32>(1.0),params.debug==8u),s.base.a);
}

fn shade(g: Geometry,s: Surface,ctx: ShadingContext) -> ShadeResult {
    let uv = g.uv0;
    let tbn = basis(g,g.base_uv);
    let normal_basis = basis(g,uv_normal(g));
    let model = read_specular(uv);
    let v = ctx.view_dir;
    var n = s.normal;
    if has_normal() {
        let map = 2.0*read_normal(uv_normal(g))-1.0;
        n = unit(normal_basis*map.xy+map.z*s.normal);
    }
    let ao = read_occlusion(uv_occlusion(g));
    let mr = read_metallic_roughness(uv_metallic_roughness(g));
    let metal = mr.b*s.metallic;
    let rough = mr.g*s.roughness;
    let base = s.base.rgb;
    let f0 = mix(vec3<f32>(0.04),base,metal);
    let shadow = select(base*params.shade_tint, read_shade(uv_shade(g)),has_shade() || params.mtoon);
    let id = read_class_id(uv_class_id(g));
    let bias = read_shadow_bias(uv_shadow_bias(g));
    let key = ctx.lights[0];
    let nl = dot(n,key.direction);
    var ramp = regional_ramp(id,nl+bias,base,shadow,read_mid(uv_mid(g)),ctx.cool);
    if params.face && has_face_threshold() {
        let w = face_weight(g,ctx.head,key.direction,bias);
        ramp = vec4<f32>(mix(shadow,base,w),w);
    } else if params.cel {
        let w = step(dot(ramp_bounds(),vec2<f32>(0.5)),nl+bias);
        ramp = vec4<f32>(mix(shadow,base,w),w);
    }
    let ambient = ctx.ambient*ao;
    var diffuse = ramp.rgb*mix(key.color*key.intensity,vec3<f32>(1.0),saturate(ambient));
    if params.face && has_face_threshold() && !params.physical {
        let q = uv_face_threshold(g);
        let center = 1.0-smoothstep(params.detail_width.x,params.detail_width.y,abs(q.x-read_face_mirror(uv)));
        let form = smoothstep(params.detail_slope.x,params.detail_slope.y,-dot(ctx.head.up,n));
        let chin = smoothstep(params.detail_chin.x,params.detail_chin.y,q.y);
        diffuse *= 1.0-read_face_detail(uv)*center*form*(1.0-chin)*params.detail_tint;
    }
    if ctx.light_count==0u { diffuse = base*ambient; }
    var spec = vec3<f32>(0.0);
    let hair = band(g,ctx,n,key.direction,tbn);
    let physical = params.physical || (params.mtoon && !s.toon);
    if physical { diffuse = base*ambient*(1.0-metal); }
    for (var i = 0u; i<ctx.light_count; i++) {
        let light = ctx.lights[i];
        let energy = light.color*light.intensity;
        let direct = energy*max(0.0,dot(n,light.direction));
        if physical {
            diffuse += direct*base*((1.0-metal)/PI);
        } else if i>0u {
            diffuse += direct*base*params.ambient_lift;
        }
        if physical || (model==specular_ggx && !params.cel) {
            spec += ggx(n,v,light.direction,f0,rough)*energy;
        } else if model==specular_hair_band && i==0u && !params.cel {
            spec += hair*energy*sqrt(base);
        } else if model==specular_step || (params.cel && model!=specular_none) {
            spec += direct*step(read_spec_threshold(uv_spec_threshold(g)),dot(n,unit(v+light.direction)));
        }
    }
    if !physical {
        spec = min(spec*read_spec_strength(uv)*read_spec_color(uv)*read_spec_mask(uv_spec_mask(g)),vec3<f32>(params.spec_limit));
    }
    if !params.specular { spec = vec3<f32>(0.0); }
    var cap = vec3<f32>(0.0);
    if has_matcap() && params.matcap && !params.physical {
        cap = read_matcap(view_space(n).xy*vec2<f32>(0.5,-0.5)+0.5)*read_matcap_mask(uv_matcap_mask(g));
    }
    let edge = 1.0-saturate(dot(n,v));
    var rim = ctx.rim_color*pow(edge,ctx.rim_power)*params.rim_gain;
    if params.mtoon { rim = vec3<f32>(0.0); }
    let rim_light = mix(vec3<f32>(1.0),key.color*key.intensity,read_rim_lighting_mix(uv));
    rim += rim_light*read_rim_color(uv_rim_color(g))*pow(saturate(edge+read_rim_lift(uv)),read_rim_fresnel_power(uv));
    rim *= read_rim_mask(uv_rim_mask(g));
    if !params.rim || params.physical { rim = vec3<f32>(0.0); }
    let emission = s.emissive*read_emission(uv_emission(g))*read_emission_mask(uv_emission_mask(g));
    let is_eye = params.eyes && read_eye_layer(uv)!=eye_layer_none && !params.physical;
    if is_eye && !visible(uv) { discard; }
    var result = ShadeResult(diffuse+spec+rim+emission+cap,s.base.a);
    if is_eye {
        result = eye(g,s,ctx,tbn,cap);
        result.color += emission;
    }
    switch params.debug {
        case 1u: { result.color = vec3<f32>(1.0-ramp.w); }
        case 2u: { result.color = spec; }
        case 3u: { result.color = cap; }
        case 4u: { result.color = rim; }
        case 5u: { result.color = select(vec3<f32>(0.0),vec3<f32>(hair),model==specular_hair_band); }
        case 6u: { result.color = select(vec3<f32>(0.0),result.color,is_eye); }
        case 7u: { result.color = diffuse; }
        case 8u: { result.color = vec3<f32>(0.0); }
        case 9u: { result.color = vec3<f32>(f32(id)); }
        default: {}
    }
    return result;
}
