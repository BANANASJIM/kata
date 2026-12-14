// Hybrid, cel and physical share the same material. All lighting and blending is linear.
const PI = 3.14159265359;

fn unit(v: vec3<f32>) -> vec3<f32> {
    return v / max(1e-7,length(v));
}

fn transition(x: f32, width: f32) -> f32 {
    let half_width = max(width,0.5*kata_host.clock.w*fwidth(x));
    if half_width <= 0.0 { return step(0.0,x); }
    return smoothstep(-half_width,half_width,x);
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

// The difference between opposite crossing angles estimates horizontal tilt.
// It stays fixed on the face even as the light crosses the midline.
fn face_field(g: Geometry, frame: Frame, l: vec3<f32>, bias: f32) -> vec4<f32> {
    let uv = uv_face_threshold(g);
    let positive = read_face_threshold(uv);
    var negative = positive;
    if read_face_layout(uv)==face_layout_mirrored_half {
        negative = read_face_threshold(vec2<f32>(2.0*read_face_mirror(uv)-uv.x,uv.y));
    } else if has_face_opposite() {
        negative = read_face_opposite(uv_face_opposite(g));
    }
    let tilt = (positive-negative)*0.5*PI;
    let normal = frame.forward*cos(tilt)+frame.right*sin(tilt);
    let front = dot(frame.forward,l);
    let side = dot(frame.right,l);
    let horizontal = front*front+side*side;
    var yaw = 0.0;
    if horizontal>0.0 { yaw = atan2(abs(side),front)/PI; }
    let t = select(positive,negative,side<0.0);
    let width = read_face_softness(uv)+read_face_penumbra(uv_face_penumbra(g))*side*side;
    let lit = transition(t-saturate(yaw-bias),width);
    return vec4<f32>(normal,mix(1.0,lit,horizontal*(2.0-horizontal)));
}

fn shade_color(g: Geometry, base: vec3<f32>, shade: vec3<f32>) -> vec3<f32> {
    let gain = dot(base,params.luma)/max(dot(shade,params.luma),1e-6);
    return shade*mix(1.0,clamp(gain,1.0,params.lift_limit),read_shadow_lift(uv_shadow_lift(g)));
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
    // On uncharted hair, follow meridians of the head. Integer harmonics
    // meet at the back seam and fade out where they converge at the pole.
    let axis = vec2<f32>(dot(p,ctx.head.right),dot(p,ctx.head.forward));
    var phase = dot(uv,vec2<f32>(flow.y,-flow.x))*2.0*PI;
    let meridian = all(flow==vec2<f32>(0.0));
    if meridian && any(axis!=vec2<f32>(0.0)) { phase = atan2(axis.x,axis.y); }
    let strand = phase*params.strand_count;
    let spacing = select(1.0,length(axis),meridian);
    let fade = saturate(1.0-fwidth(sin(strand)))*saturate(spacing/params.band_pole);
    let cuts = sin(strand)*sin(phase*round(params.strand_count*params.band_harmonic));
    let variation = read_hair_breakup(uv)*cuts*fade;
    let width = read_hair_width(uv)*max(0.0,1.0+variation);
    let feather = width*params.band_feather;
    let main = transition(width+level,feather)*transition(width-level,feather*params.band_top);
    let inner = transition(width*params.secondary_band-abs(level+2.0*width),feather);
    // A latitude band closes into a ring from above. Switch to a lobe around
    // the half vector on the crown, retaining the strand breakup.
    let dome = unit(p+up);
    let gloss = read_hair_gloss(uv_hair_gloss(g));
    let top = smoothstep(params.band_overhead.x,params.band_overhead.y,dot(up,ctx.view_dir));
    let crown_lobe = transition(width-(1.0-dot(dome,h)),feather);
    let shape = mix(main+params.secondary_band*inner,crown_lobe,top)*saturate(1.0+variation);
    let spec_n = unit(mix(n,dome,gloss*saturate(dot(dome,ctx.view_dir))));
    return shape*saturate(dot(spec_n,h))*saturate(dot(spec_n,ctx.view_dir));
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

fn projection(g: Geometry) -> f32 {
    let geometric = unit(cross(dpdy(g.position),dpdx(g.position)));
    if read_shadow_receive(uv_shadow_receive(g))<=0.0 { return 0.0; }
    return cast_shadow(g.position,geometric,read_shadow_fringe(uv_shadow_fringe(g)),
        read_shadow_radius(uv_shadow_radius(g)),read_receiver_bias(uv_receiver_bias(g)));
}

fn contact(g: Geometry, projected: f32) -> f32 {
    return saturate(max(projected*read_shadow_receive(uv_shadow_receive(g)),read_shadow_paint(uv_shadow_paint(g))));
}

fn eye_light(g: Geometry, ctx: ShadingContext, tint: vec3<f32>, occlusion: f32) -> vec3<f32> {
    var light = ctx.ambient;
    for (var i = 0u; i<ctx.light_count; i++) {
        let lamp = ctx.lights[i];
        let facing = saturate(0.5+0.5*dot(ctx.head.forward,lamp.direction));
        let weight = select(params.ambient_lift,1.0-occlusion,i==0u);
        light += facing*weight*lamp.color*lamp.intensity;
    }
    return mix(tint,light,read_eye_light(uv_eye_light(g)));
}

fn eye(g: Geometry,s: Surface,ctx: ShadingContext,tbn: mat2x3<f32>,cap: vec3<f32>,occlusion: f32) -> ShadeResult {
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
    let tint = ctx.ambient/max(peak,params.eye_ambient);
    var illumination = tint;
    if layer == eye_layer_iris || layer == eye_layer_sclera {
        illumination = eye_light(g,ctx,tint,occlusion);
    }
    var rgb = base.rgb*params.eye_white*illumination;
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
    let result = eye(g,s,ctx,tbn,vec3<f32>(0.0),contact(g,projection(g)));
    let visibility = read_eye_see_through_hair(g.uv0)*read_eye_visibility_mask(uv_eye_visibility_mask(g));
    let front = saturate(dot(ctx.view_dir,ctx.head.forward));
    return ShadeResult(result.color,result.alpha*visibility*front*front);
}

fn extrude(uv: vec2<f32>, uv1: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(read_outline_width(coord_outline_width(uv,uv1)),read_outline_z_offset(coord_outline_z_offset(uv,uv1)));
}

fn ink(g: Geometry,s: Surface,ctx: ShadingContext) -> ShadeResult {
    if params.mtoon && !has_outline() { discard; }
    let light = saturate(0.5 + 0.5 * dot(s.normal,ctx.lights[0].direction));
    let fade = read_outline_lighten(uv_outline_lighten(g)) * light;
    let tint = mix(params.outline_tint,vec3<f32>(1.0),fade);
    let color = select(tint*s.base.rgb,read_outline_color(uv_outline_color(g)),has_outline_color());
    let lit = mix(vec3<f32>(1.0),ctx.lights[0].color*ctx.lights[0].intensity,read_outline_lighting_mix(g.uv0));
    return ShadeResult(select(color*lit,vec3<f32>(1.0),params.debug==8u),s.base.a);
}

// Charlie distribution with Neubelt visibility, integrated against one directional light.
fn cloth_lobe(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32) -> f32 {
    let nl = saturate(dot(n,l));
    let nv = saturate(dot(n,v));
    let nh = saturate(dot(n,unit(v+l)));
    let power = 1.0/max(rough*rough,0.04);
    let density = (power+2.0)*pow(saturate(1.0-nh*nh),0.5*power)/(2.0*PI);
    return nl*density/max(4.0*(nl+nv-nl*nv),1e-5);
}

// Warm bleeding across the ramp/occlusion boundary and an independent thin-area
// transmission mask. The chart supplies the boundary on a stylised face.
fn scattering(g: Geometry, nl: f32, chart: bool, w: f32, occlusion: f32, back: f32) -> vec3<f32> {
    let width = max(1e-5,read_skin_wrap(uv_skin_wrap(g)));
    let band = 1.0-smoothstep(0.0,width,abs(nl));
    let edge = select(band,4.0*w*(1.0-w),chart)*(1.0-occlusion);
    let penumbra = 4.0*occlusion*(1.0-occlusion)*saturate(read_shadow_receive(uv_shadow_receive(g)));
    let bleed = max(edge,penumbra)*read_skin_scatter(uv_skin_scatter(g));
    let transmitted = back*back*read_skin_transmission(uv_skin_transmission(g));
    return read_skin_warmth(uv_skin_warmth(g))*(bleed+transmitted);
}

// A long reflected softbox. Broaden both edges with roughness, keeping
// the integrated response finite even for a narrow strip.
fn studio(g: Geometry, n: vec3<f32>, v: vec3<f32>, rough: f32, f0: vec3<f32>) -> vec3<f32> {
    let ray = view_space(reflect(-v,n));
    let d = ray.y-params.strip.x;
    let blur = rough*rough;
    let strip = transition(d+params.strip.y,blur)-transition(d-params.strip.y,blur);
    let f = f0+(1.0-f0)*pow(1.0-saturate(dot(n,v)),5.0);
    return read_studio(uv_studio(g))*f*strip*saturate(ray.z);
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
    let physical = params.physical || (params.mtoon && !s.toon);
    let hybrid = !physical && !params.cel && !params.mtoon;
    let mask = select(0.0,saturate(read_skin_mask(uv_skin_mask(g))),hybrid);
    let ratio = read_skin_tone(uv_skin_tone(g))/max(vec3<f32>(1e-5),read_skin_reference(uv_skin_reference(g)));
    let tint = mix(vec3<f32>(1.0),ratio,mask);
    let base = s.base.rgb*tint;
    let f0 = mix(vec3<f32>(0.04),base,metal);
    var shadow = select(base*params.shade_tint,read_shade(uv_shade(g))*tint,has_shade() || params.mtoon);
    if hybrid { shadow = shade_color(g,base,shadow); }
    let id = read_class_id(uv_class_id(g));
    let bias = read_shadow_bias(uv_shadow_bias(g));
    let key = ctx.lights[0];
    let volume = select(0.0,read_hair_volume(uv_hair_volume(g)),hybrid);
    let radial = unit(g.position-ctx.crown.xyz+ctx.crown.w*ctx.head.up);
    let smooth_normal = mix(n,s.normal,select(0.0,read_smooth_diffuse(uv_smooth_diffuse(g)),hybrid));
    var nl = dot(unit(mix(smooth_normal,radial,volume)),key.direction);
    var form_normal = n;
    let footprint = kata_host.clock.w*fwidth(nl+bias);
    var ramp = filtered_ramp(id,nl+bias,base,shadow,read_mid(uv_mid(g))*tint,ctx.cool,footprint);
    let chart = params.face && has_face_threshold();
    if chart {
        let field = face_field(g,ctx.head,key.direction,bias);
        let w = field.w;
        form_normal = unit(mix(n,field.xyz,read_face_normal(uv_face_normal(g))));
        nl = dot(form_normal,key.direction);
        ramp = vec4<f32>(mix(shadow,base,w),w);
    } else if params.cel {
        let w = transition(nl+bias-dot(ramp_bounds(),vec2<f32>(0.5)),0.0);
        ramp = vec4<f32>(mix(shadow,base,w),w);
    }
    // Blend toward a broad ramp on the crown. This groups thin locks even when
    // the authored ramp has a very narrow transition.
    let broad = smoothstep(-0.25,0.9,nl+bias);
    ramp = mix(ramp,vec4<f32>(mix(shadow,base,broad),broad),volume);
    var projected = 0.0;
    var occlusion = 0.0;
    if hybrid {
        projected = projection(g);
        occlusion = contact(g,projected);
    }
    let ambient = ctx.ambient*ao;
    let energy = key.color*key.intensity;
    let light_tint = mix(energy,vec3<f32>(1.0),saturate(ambient));
    var diffuse = mix(ramp.rgb,shadow,occlusion)*light_tint;
    if chart && !physical {
        let q = uv_face_threshold(g);
        let center = 1.0-smoothstep(params.detail_width.x,params.detail_width.y,abs(q.x-read_face_mirror(uv)));
        let form = smoothstep(params.detail_slope.x,params.detail_slope.y,-dot(ctx.head.up,n));
        let chin = smoothstep(params.detail_chin.x,params.detail_chin.y,q.y);
        diffuse *= 1.0-read_face_detail(uv)*center*form*(1.0-chin)*params.detail_tint;
    }
    let wrap = max(0.0,read_skin_wrap(uv_skin_wrap(g)));
    let rounded = saturate((nl+wrap)/(1.0+wrap));
    diffuse *= 1.0-mask*read_skin_form(uv_skin_form(g))*(1.0-rounded);
    let back = saturate(-dot(v,key.direction))*saturate(-nl);
    let scatter = mask*scattering(g,nl+bias,chart,ramp.a,projected,back)*base*energy;
    diffuse += scatter;
    if ctx.light_count==0u { diffuse = base*ambient; }
    var spec = vec3<f32>(0.0);
    var hair = 0.0;
    if model==specular_hair_band {
        hair = band(g,ctx,n,key.direction,tbn)*ramp.w;
    }
    let blend = select(select(0.0,saturate(read_pbr_mix(uv_pbr_mix(g))),hybrid),1.0,physical);
    let gain = select(read_pbr_gain(uv_pbr_gain(g)),1.0,physical);
    var lambert = base*ambient;
    var reflection = vec3<f32>(0.0);
    var sheen = vec3<f32>(0.0);
    for (var i = 0u; i<ctx.light_count; i++) {
        let light = ctx.lights[i];
        let power = light.color*light.intensity*select(1.0,1.0-occlusion,i==0u);
        let direct = power*max(0.0,dot(n,light.direction));
        lambert += direct*base/PI;
        if i>0u { diffuse += direct*base*params.ambient_lift; }
        var microfacet = vec3<f32>(0.0);
        if blend>0.0 || (model==specular_ggx && !params.cel) {
            microfacet = ggx(n,v,light.direction,f0,rough)*power;
            reflection += microfacet;
        }
        if hybrid && blend>0.0 {
            sheen += cloth_lobe(n,v,light.direction,rough)*power;
        }
        if model==specular_ggx && !params.cel {
            spec += microfacet;
        } else if model==specular_hair_band && i==0u && !params.cel {
            spec += hair*power*sqrt(base);
        } else if model==specular_step || (params.cel && model!=specular_none) {
            spec += direct*transition(dot(n,unit(v+light.direction))-read_spec_threshold(uv_spec_threshold(g)),0.0);
        }
    }
    var strip = vec3<f32>(0.0);
    if params.specular && hybrid && blend>0.0 {
        strip = studio(g,n,v,rough,f0)*ao;
        reflection += strip;
    }
    diffuse = mix(diffuse,lambert*(1.0-metal)*gain,blend);
    sheen *= read_sheen(uv_sheen(g))*(1.0-metal)*gain*blend;
    let spec_mask = read_spec_mask(uv_spec_mask(g));
    let stylized = spec*read_spec_strength(uv)*read_spec_color(uv);
    spec = mix(stylized,reflection*gain,blend);
    if !physical {
        spec = min(spec*spec_mask,vec3<f32>(params.spec_limit));
        sheen *= spec_mask;
    }
    if !params.specular { spec = vec3<f32>(0.0); sheen = vec3<f32>(0.0); }
    var cap = vec3<f32>(0.0);
    if has_matcap() && params.matcap && !params.physical {
        cap = read_matcap(view_space(n).xy*vec2<f32>(0.5,-0.5)+0.5)*read_matcap_mask(uv_matcap_mask(g));
    }
    let edge = 1.0-saturate(dot(form_normal,v));
    var rim = ctx.rim_color*pow(edge,ctx.rim_power)*params.rim_gain;
    if params.mtoon { rim = vec3<f32>(0.0); }
    let rim_light = mix(vec3<f32>(1.0),key.color*key.intensity,read_rim_lighting_mix(uv));
    rim += rim_light*read_rim_color(uv_rim_color(g))*pow(saturate(edge+read_rim_lift(uv)),read_rim_fresnel_power(uv));
    let toward_key = smoothstep(-0.1,0.35,dot(form_normal,key.direction-v*dot(v,key.direction)));
    let directional = select(0.0,read_rim_directional(uv_rim_directional(g)),hybrid);
    rim *= read_rim_mask(uv_rim_mask(g))*mix(1.0,toward_key,directional);
    if !params.rim || params.physical { rim = vec3<f32>(0.0); }
    let emission = s.emissive*read_emission(uv_emission(g))*read_emission_mask(uv_emission_mask(g));
    let is_eye = params.eyes && read_eye_layer(uv)!=eye_layer_none && !params.physical;
    if is_eye && !visible(uv) { discard; }
    var result = ShadeResult(diffuse+spec+sheen+rim+emission+cap,s.base.a);
    if is_eye {
        result = eye(g,s,ctx,tbn,cap,occlusion);
        result.color += emission;
    }
    switch params.debug {
        case 1u: { result.color = vec3<f32>(1.0-ramp.w*(1.0-occlusion)); }
        case 2u: { result.color = spec; }
        case 3u: { result.color = cap; }
        case 4u: { result.color = rim; }
        case 5u: { result.color = vec3<f32>(hair); }
        case 6u: { result.color = select(vec3<f32>(0.0),result.color,is_eye); }
        case 7u: { result.color = diffuse; }
        case 8u: { result.color = vec3<f32>(0.0); }
        case 9u: { result.color = vec3<f32>(f32(id)); }
        case 10u: { result.color = vec3<f32>(occlusion); }
        case 11u: { result.color = scatter; }
        case 12u: { result.color = sheen; }
        case 13u: { result.color = vec3<f32>(1.0-ramp.w); }
        case 14u: { result.color = strip*gain*blend*spec_mask; }
        case 15u: { result.color = emission; }
        default: {}
    }
    return result;
}
