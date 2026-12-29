// Generic modeling-feedback shader supporting hybrid, cel, mtoon, and pbr modes on {open_pbr, kata_toon, draw}.
const PI = 3.14159265359;
const TAU = 6.28318530718;

fn unit(v: vec3<f32>) -> vec3<f32> {
    return v / max(1e-7, length(v));
}

// Reconstruct OpenGL/glTF tangent basis (T = +dP/du, B = -dP/dv for top-left UVs); degenerate UVs yield zero.
fn basis(g: Geometry, uv: vec2<f32>) -> mat2x3<f32> {
    let a = dpdx(g.position);
    let b = dpdy(g.position);
    let x = dpdx(uv);
    let y = dpdy(uv);
    let hand = sign(x.x * y.y - x.y * y.x);
    return mat2x3<f32>(hand * unit(y.y * a - x.y * b), hand * unit(y.x * a - x.x * b));
}

// Build an orthonormal tangent/bitangent pair from vertex MikkTSpace tangent when valid, else fallback.
fn tangent_basis(g: Geometry, n: vec3<f32>, fallback: mat2x3<f32>) -> mat2x3<f32> {
    if length(g.tangent.xyz) >= 1e-4 {
        let projected = g.tangent.xyz - n * dot(g.tangent.xyz, n);
        if length(projected) >= 1e-4 {
            let handedness = select(1.0, sign(g.tangent.w), abs(g.tangent.w) >= 1e-4);
            let t = unit(projected);
            return mat2x3<f32>(t, cross(n, t) * handedness);
        }
    }
    return fallback;
}

fn schlick_fresnel(f0: vec3<f32>, cos_theta: f32) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(1.0 - saturate(cos_theta), 5.0);
}

// Smith height-correlated visibility, Trowbridge-Reitz GGX distribution, Schlick Fresnel.
fn ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
    let h = unit(v + l);
    let nv = saturate(dot(n, v));
    let nl = saturate(dot(n, l));
    let nh = saturate(dot(n, h));
    let a2 = pow(max(rough, params.minimum_roughness), 4.0);
    let d = nh * nh * (a2 - 1.0) + 1.0;
    let vis = nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2);
    let f = schlick_fresnel(f0, dot(v, h));
    return f * (nl * a2 / (PI * d * d * max(2.0 * vis, 1e-6)));
}

// Charlie distribution with Neubelt visibility for fuzz/sheen feedback.
fn charlie_lobe(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32) -> f32 {
    let nl = saturate(dot(n, l));
    let nv = saturate(dot(n, v));
    let nh = saturate(dot(n, unit(v + l)));
    let power = 1.0 / max(rough * rough, 0.04);
    let density = (power + 2.0) * pow(saturate(1.0 - nh * nh), 0.5 * power) / (2.0 * PI);
    return nl * density / max(4.0 * (nl + nv - nl * nv), 1e-5);
}

fn aniso_lobe(t: vec3<f32>, n: vec3<f32>, h: vec3<f32>, nl_wrap: f32, shift: f32, width: f32, sharp: f32) -> f32 {
    let shifted = unit(t + n * shift);
    let tdoth = dot(shifted, h);
    let sin_th = sqrt(max(0.0, 1.0 - tdoth * tdoth));
    let w = max(0.01, width);
    let dist = sin_th - (1.0 - w);
    let aa = 0.75 * fwidth(dist);
    let edge = max(max(aa, 1e-4), mix(w, 0.0, saturate(sharp)));
    return smoothstep(-edge, edge, dist) * nl_wrap;
}

// Generic shifted-tangent dual-lobe anisotropic specular band preferring the vertex tangent basis over UV derivatives.
fn specular_band(
    g: Geometry,
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    tbn: mat2x3<f32>,
    ctx: ShadingContext,
) -> vec3<f32> {
    let has_pri = has_spec_band_strength();
    let has_sec = has_spec_band_secondary_strength();
    if !has_pri && !has_sec {
        return vec3<f32>(0.0);
    }
    let frame = tangent_basis(g, n, tbn);
    let basis_t = frame[0];
    let basis_b = frame[1];
    var raw_t = select(basis_t, basis_b, spec_band_tangent_axis() == 1u);
    if length(g.flow) > 1e-5 {
        let flow_t = basis_t * g.flow.x + basis_b * g.flow.y;
        if length(flow_t) > 1e-5 {
            raw_t = flow_t;
        }
    }
    let t = unit(raw_t - n * dot(raw_t, n));
    let pitch_clamp = saturate(read_spec_band_view_pitch_clamp(uv_spec_band_view_pitch_clamp(g)));
    let up_axis = unit(select(vec3<f32>(0.0, 1.0, 0.0), ctx.reference_frame.up, has_reference_frame()));
    let v_damped = v - up_axis * (dot(v, up_axis) * pitch_clamp);
    let v_len = length(v_damped);
    let v_eff = select(v, v_damped / max(v_len, 1e-6), pitch_clamp > 0.0 && v_len > 1e-5);
    let h = unit(v_eff + l);
    let nl_wrap = saturate(dot(n, l) * 0.5 + 0.5);
    var out = vec3<f32>(0.0);
    if has_pri {
        let strength = max(read_spec_band_strength(uv_spec_band_strength(g)), 0.0);
        let band = aniso_lobe(
            t,
            n,
            h,
            nl_wrap,
            read_spec_band_shift(uv_spec_band_shift(g)),
            read_spec_band_width(uv_spec_band_width(g)),
            read_spec_band_sharpness(uv_spec_band_sharpness(g)),
        );
        out += read_spec_band_color(uv_spec_band_color(g)) * (strength * band);
    }
    if has_sec {
        let sec_strength = max(read_spec_band_secondary_strength(uv_spec_band_secondary_strength(g)), 0.0);
        let sec_band = aniso_lobe(
            t,
            n,
            h,
            nl_wrap,
            read_spec_band_secondary_shift(uv_spec_band_secondary_shift(g)),
            read_spec_band_secondary_width(uv_spec_band_secondary_width(g)),
            read_spec_band_secondary_sharpness(uv_spec_band_secondary_sharpness(g)),
        );
        out += read_spec_band_secondary_color(uv_spec_band_secondary_color(g)) * (sec_strength * sec_band);
    }
    return out;
}

// Sample a 2D multi-row ramp LUT texture with row selection and texel-center U coordinates to avoid endpoint bleed.
fn sample_ramp_lut(coord: f32, row_id: u32, base: vec3<f32>, row_count: u32) -> vec4<f32> {
    let bounds = ramp_bounds();
    let span = max(bounds.y - bounds.x, 1e-5);
    let u = saturate((coord - bounds.x) / span);
    let rows = max(row_count, 1u);
    let row = min(row_id, rows - 1u);
    let v = (f32(row) + 0.5) / f32(rows);
    let width = f32(max(size_ramp_texture().x, 1u));
    let u_texel = (0.5 + u * (width - 1.0)) / width;
    let lut = read_ramp_texture(vec2<f32>(u_texel, v));
    return vec4<f32>(base * lut, u);
}

struct DirectionalThreshold {
    coord: f32,
    footprint: f32,
    diff: f32,
    half_width: f32,
    weight: f32,
}

// Compare a threshold map with the light's yaw in a reference frame. The map is painted for light from the frame's right;
// light from its left reads the map mirrored about u = 0.5, so the UV chart must be symmetric about that line.
fn directional_threshold(g: Geometry, frame: Frame, l: vec3<f32>, bias: f32, bounds: vec2<f32>) -> DirectionalThreshold {
    let uv = uv_shadow_threshold(g);
    let front = dot(frame.forward, l);
    let side = dot(frame.right, l);
    let up = dot(frame.up, l);
    let horizontal = front * front + side * side;
    let horiz_len = sqrt(max(horizontal, 0.0));
    var yaw = 0.0;
    if horiz_len > 1e-5 {
        yaw = atan2(abs(side), front) / PI;
    }
    let sample_uv = select(uv, vec2<f32>(1.0 - uv.x, uv.y), side < 0.0);
    let threshold = read_shadow_threshold(sample_uv);
    let eff_yaw = saturate(yaw - bias);
    let raw_diff = threshold - eff_yaw;

    // Widen transition near front/back mirroring and high elevation, and keep at least one screen-space pixel via fwidth.
    let grazing = 1.0 - abs(side) / max(horiz_len, 1e-5);
    let adaptive_width = mix(
        read_shadow_transition_width(uv_shadow_transition_width(g)),
        read_shadow_transition_grazing_width(uv_shadow_transition_grazing_width(g)),
        saturate(grazing * 0.6 + abs(up) * 0.4),
    );
    let fw = fwidth(raw_diff);
    let half_width = max(max(adaptive_width, 0.75 * fw), 1e-5);
    // Stretch [0, 1] by half_width at both ends so 0 stays strictly shadowed and 1 stays strictly lit.
    let mapped_threshold = threshold * (1.0 + 2.0 * half_width) - half_width;
    let diff = mapped_threshold - eff_yaw;

    let mid = 0.5 * (bounds.x + bounds.y);
    let half_span = 0.5 * max(bounds.y - bounds.x, 0.0);
    let coord = select(mid + diff, mid + (diff / half_width) * half_span, half_span > 1e-5);
    let footprint = select(
        2.0 * half_width,
        (fw / half_width) * half_span,
        half_span > 1e-5,
    );

    // Blend smoothly back to normal shading at extreme vertical elevation and across the mask channel.
    // A texture may give either end, and smoothstep is undefined unless they are in order.
    let fade_start = saturate(read_shadow_transition_horizontal_start(uv_shadow_transition_horizontal_start(g)));
    let fade_end = max(
        saturate(read_shadow_transition_horizontal_end(uv_shadow_transition_horizontal_end(g))),
        fade_start + 1e-5,
    );
    let elevation_weight = smoothstep(fade_start, fade_end, horiz_len);
    let mask = saturate(read_shadow_threshold_mask(uv_shadow_threshold_mask(g)));
    return DirectionalThreshold(coord, footprint, diff, half_width, mask * elevation_weight);
}

fn animate_uv(g: Geometry, ctx: ShadingContext, uv: vec2<f32>) -> vec2<f32> {
    if ctx.time == 0.0 {
        return uv;
    }
    let sx = read_uv_anim_scroll_x(g.uv0);
    let sy = read_uv_anim_scroll_y(g.uv0);
    let rot = read_uv_anim_rotation(g.uv0);
    let mask = read_uv_anim_mask(uv_uv_anim_mask(g));
    if sx == 0.0 && sy == 0.0 && rot == 0.0 {
        return uv;
    }
    let angle = rot * ctx.time * TAU * mask;
    let c = cos(angle);
    let s = sin(angle);
    let centered = uv - vec2<f32>(0.5);
    let rotated = vec2<f32>(c * centered.x - s * centered.y, s * centered.x + c * centered.y) + vec2<f32>(0.5);
    return rotated + vec2<f32>(sx, sy) * (ctx.time * mask);
}

// How high the picture lies at a place, from 0 at the depth of kata_toon.parallax.depth to 1 on the surface. Without a
// height map it is a bowl, deepest in the middle of the picture and level with the surface at its edge.
fn parallax_height(g: Geometry, uv: vec2<f32>) -> f32 {
    if textured_parallax_height() {
        return saturate(read_parallax_height(uv_parallax_height(g) + uv - g.base_uv));
    }
    let out = 2.0 * (uv - vec2<f32>(0.5));
    // The dark edge most pictures of an iris have stays where it is.
    return saturate(dot(out, out) / 0.8);
}

// Where the view ray meets a picture that lies below the surface, so that its middle moves against its edge as the view
// turns. depth is a share of the picture's width.
fn sunk_uv(g: Geometry, n: vec3<f32>, v: vec3<f32>, tbn: mat2x3<f32>, uv: vec2<f32>) -> vec2<f32> {
    if !has_parallax_depth() {
        return uv;
    }
    let depth = read_parallax_depth(g.uv0);
    let slant = vec2<f32>(dot(tbn[0], v), -dot(tbn[1], v)) * (depth / max(0.25, dot(n, v)));
    var before = 1.0 - parallax_height(g, uv);
    var hit = false;
    var result = uv - slant;
    for (var i = 1u; i <= 16u; i++) {
        let t = f32(i) / 16.0;
        let gap = 1.0 - parallax_height(g, uv - slant * t) - t;
        if !hit && gap <= 0.0 {
            result = uv - slant * (t + gap / max(1e-6, before - gap) / 16.0);
            hit = true;
        }
        before = gap;
    }
    return select(result, uv, depth == 0.0);
}

fn extrude(uv: vec2<f32>, uv1: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(read_outline_width(coord_outline_width(uv, uv1)), 0.0);
}

fn ink(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
    let surface_rgb = s.base.rgb * g.color.rgb;
    let explicit_color = read_outline_color(uv_outline_color(g));
    let base_mix = saturate(read_outline_base_color_mix(g.uv0));
    let color = select(
        params.outline_tint * surface_rgb,
        mix(explicit_color, explicit_color * surface_rgb, base_mix),
        has_outline_color(),
    );
    let key = select(vec3<f32>(1.0), ctx.lights[0].color * ctx.lights[0].intensity, ctx.light_count > 0u);
    let lit = mix(vec3<f32>(1.0), key, read_outline_lighting_mix(g.uv0));
    return ShadeResult(select(color * lit, vec3<f32>(1.0), params.debug == 6u), s.base.a * g.color.a);
}

fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
    let uv = g.uv0;
    let base_uv = sunk_uv(g, s.normal, ctx.view_dir, basis(g, g.base_uv), animate_uv(g, ctx, g.base_uv));
    let displaced = read_base(base_uv);
    let displaced_rgba = vec4<f32>(displaced.rgb, select(s.base.a, displaced.a, kata_opacity_shares_base_uv()));
    let base_rgba = select(s.base, displaced_rgba, any(base_uv != g.base_uv)) * g.color;
    let base = base_rgba.rgb;
    let tbn = basis(g, base_uv);
    let normal_uv = uv_normal_map(g);
    let normal_tbn = basis(g, normal_uv);
    let geometric = unit(cross(dpdy(g.position), dpdx(g.position)));
    let v = ctx.view_dir;

    var n = s.normal;
    if textured_normal_map() {
        let map = 2.0 * read_normal_map(normal_uv) - 1.0;
        let scaled = vec3<f32>(map.xy * normal_scale(), map.z);
        var frame = normal_tbn;
        if coord_normal_map(vec2<f32>(0.0), vec2<f32>(1.0)).x < 0.5 {
            frame = tangent_basis(g, s.normal, normal_tbn);
        }
        n = unit(frame * scaled.xy + scaled.z * s.normal);
    }

    let rough = select(s.roughness, read_roughness_map(uv_roughness_map(g)), textured_roughness_map());
    let metal = select(s.metallic, read_metalness_map(uv_metalness_map(g)), textured_metalness_map());
    let physical = params.physical || (params.mtoon && !s.has_toon);

    let ior_ratio = (s.specular_ior - 1.0) / max(s.specular_ior + 1.0, 1e-4);
    let dielectric_f0 = vec3<f32>(ior_ratio * ior_ratio) * s.specular_weight * s.specular_color;
    let f0 = mix(dielectric_f0, base, metal);

    let shade_rgb = read_shade(uv_shade(g));
    let tinted = select(shade_rgb, base * shade_rgb, textured_base() && !textured_shade());
    let shadow_color = select(base * params.shade_tint, tinted, has_shade() || params.mtoon);
    let mid_color = select(base * 0.72, read_mid_color(uv_mid_color(g)), has_mid_color());
    let row_id = read_ramp_id(uv_ramp_id(g));
    let row_count = read_ramp_row_count(uv_ramp_row_count(g));
    let ao = saturate(g.ao) * saturate(read_occlusion(uv_occlusion(g)));
    let ao_bias = max(0.0, read_occlusion_shadow_bias(uv_occlusion_shadow_bias(g)));
    let ao_shift = -(1.0 - ao) * ao_bias;
    let shift_val = read_shading_shift(uv_shading_shift(g));
    let shift_tex = select(0.0, shift_val, textured_shading_shift());
    let recv = shadow_receiver();
    var occlusion = 0.0;
    if recv.y > 0.0 {
        let projected = cast_shadow(g.position, geometric, u32(recv.x), recv.z, recv.w);
        occlusion = saturate(projected * recv.y);
    }
    let ramp_shadow = shadow_receive_mode() == 1u;
    let bounds = select(ramp_row_bounds(row_id), ramp_bounds(), textured_ramp_texture());
    let pad = select(0.0, 0.01, bounds.y - bounds.x < 1e-4);
    let shadow_bound = mix(bounds.y + pad, bounds.x - pad, occlusion);

    let key = ctx.lights[0];
    let nl = select(0.0, dot(n, key.direction), ctx.light_count > 0u);
    let ramp_coord = nl + shift_tex + ao_shift;
    let use_shadow = ramp_shadow && occlusion > 0.0 && shadow_bound < ramp_coord;
    let eff_ramp_coord = select(ramp_coord, shadow_bound, use_shadow);
    let fw_ramp = fwidth(ramp_coord);
    let fw_shadow = (max(bounds.y - bounds.x, 0.0) + 2.0 * pad) * fwidth(occlusion);
    let footprint = kata_host.clock.w * select(fw_ramp, fw_shadow, use_shadow);

    var ramp = select(
        filtered_ramp(row_id, eff_ramp_coord, base, shadow_color, mid_color, ctx.cool, footprint),
        sample_ramp_lut(eff_ramp_coord, row_id, base, row_count),
        textured_ramp_texture(),
    );
    if params.cel && !physical && !textured_ramp_texture() {
        let diff = eff_ramp_coord - dot(bounds, vec2<f32>(0.5));
        let half_w = 0.5 * footprint;
        var w = step(0.0, diff);
        if half_w > 0.0 {
            w = smoothstep(-half_w, half_w, diff);
        }
        ramp = vec4<f32>(mix(shadow_color, base, w), w);
    }
    if textured_shadow_threshold() && !physical {
        let dt = directional_threshold(g, ctx.reference_frame, key.direction, shift_val + ao_shift, bounds);
        let dt_pad = select(0.0, max(0.01, dt.half_width + 1e-3), bounds.y - bounds.x < 1e-4);
        let dt_shadow_bound = mix(bounds.y + dt_pad, bounds.x - dt_pad, occlusion);
        let eff_dt_coord = select(dt.coord, min(dt.coord, dt_shadow_bound), ramp_shadow && occlusion > 0.0);
        var sdf_ramp = select(
            filtered_ramp(row_id, eff_dt_coord, base, shadow_color, mid_color, ctx.cool, dt.footprint),
            sample_ramp_lut(eff_dt_coord, row_id, base, row_count),
            textured_ramp_texture(),
        );
        if params.cel && !textured_ramp_texture() {
            let w = smoothstep(-dt.half_width, dt.half_width, dt.diff) * select(1.0, 1.0 - occlusion, ramp_shadow);
            sdf_ramp = vec4<f32>(mix(shadow_color, base, w), w);
        }
        ramp = mix(ramp, sdf_ramp, dt.weight);
    }

    let gi_eq = read_gi_equalization(uv);
    let key_energy = select(vec3<f32>(0.0), key.color * key.intensity, ctx.light_count > 0u);
    let ambient_tint = mix(ctx.ambient, vec3<f32>(dot(ctx.ambient, vec3<f32>(0.33333334))), gi_eq);
    let light_tint = mix(key_energy, vec3<f32>(1.0), saturate(ambient_tint));
    let cast_mix = select(occlusion, 0.0, ramp_shadow);
    var diffuse = select(base * ambient_tint, mix(ramp.rgb, shadow_color, cast_mix) * light_tint, ctx.light_count > 0u);

    let fresnel_nv = schlick_fresnel(f0, dot(n, v));
    let coat_fresnel_nv = schlick_fresnel(vec3<f32>(0.04), dot(n, v));
    let ambient_coat_atten = select(vec3<f32>(1.0), 1.0 - s.coat_weight * coat_fresnel_nv, s.coat_weight > 0.0);
    var lambert = base * (1.0 - fresnel_nv) * ambient_coat_atten * ctx.ambient * ao;
    var spec = vec3<f32>(0.0);
    var coat = vec3<f32>(0.0);
    var fuzz = vec3<f32>(0.0);
    var subsurface = vec3<f32>(0.0);
    var aniso = vec3<f32>(0.0);

    for (var i = 0u; i < ctx.light_count; i++) {
        let light = ctx.lights[i];
        let power = light.color * light.intensity * select(1.0, 1.0 - occlusion, i == 0u);
        let ndl = max(0.0, dot(n, light.direction));
        let direct = power * ndl;
        let h = unit(v + light.direction);
        let fresnel_nl = schlick_fresnel(f0, ndl);
        let fresnel_vh = schlick_fresnel(f0, dot(v, h));
        let k_spec = max(max(fresnel_nv, fresnel_nl), fresnel_vh);
        var coat_atten = vec3<f32>(1.0);
        if s.coat_weight > 0.0 {
            let coat_f = max(
                max(coat_fresnel_nv, schlick_fresnel(vec3<f32>(0.04), ndl)),
                schlick_fresnel(vec3<f32>(0.04), dot(v, h)),
            );
            coat_atten = 1.0 - s.coat_weight * coat_f;
            coat += ggx(n, v, light.direction, vec3<f32>(0.04), s.coat_roughness) * power * s.coat_weight;
        }
        lambert += direct * base * (1.0 - k_spec) * coat_atten / PI;
        if i > 0u {
            diffuse += direct * base * params.ambient_lift;
        }
        if physical || s.specular_weight > 0.0 {
            spec += ggx(n, v, light.direction, f0, rough) * power * select(vec3<f32>(1.0), coat_atten, physical);
        }
        if s.fuzz_weight > 0.0 {
            fuzz += charlie_lobe(n, v, light.direction, s.fuzz_roughness) * power * s.fuzz_color * s.fuzz_weight;
        }
        if s.subsurface_weight > 0.0 {
            let wrap = saturate((dot(n, light.direction) + 0.5) / 1.5);
            let back = saturate(-dot(v, light.direction)) * saturate(-dot(n, light.direction));
            subsurface += (wrap * (1.0 - ndl) + back * 0.5) * power * s.subsurface_color * base * s.subsurface_weight;
        }
    }

    if !physical && ctx.light_count > 0u {
        let shadow_gain = max(read_spec_band_shadow_gain(uv_spec_band_shadow_gain(g)), 0.0);
        let band_vis = mix(shadow_gain, 1.0, ramp.w * (1.0 - occlusion));
        aniso = specular_band(g, n, v, key.direction, tbn, ctx) * key_energy * band_vis;
    }

    if physical {
        diffuse = lambert * (1.0 - metal);
    } else {
        let spec_scale = select(0.25, 0.0, params.cel || params.mtoon);
        spec *= spec_scale;
    }

    let cap_mask = saturate(read_matcap_mask(uv_matcap_mask(g)));
    var raw_cap = vec3<f32>(0.0);
    let cap_active = has_matcap() && !physical;
    if cap_active {
        raw_cap = read_matcap(view_ray_uv(n, v));
    }
    let cap = raw_cap * cap_mask;

    let depth_grad = vec2<f32>(dpdx(g.depth), dpdy(g.depth));
    let edge = 1.0 - saturate(dot(n, v));
    var rim = select(ctx.rim_color * pow(edge, ctx.rim_power) * params.rim_gain, vec3<f32>(0.0), params.mtoon || physical);
    if !physical {
        let rim_light = mix(vec3<f32>(1.0), key_energy, read_rim_lighting_mix(uv));
        let rim_tint = read_rim_color(uv_rim_color(g));
        rim += rim_light * rim_tint * pow(saturate(edge + read_rim_lift(uv)), read_rim_fresnel_power(uv));
        let depth_width = read_rim_depth_width_px(uv);
        if depth_width > 0.0 {
            let l_dir = select(vec3<f32>(0.0), key.direction, ctx.light_count > 0u);
            let l_scr = screen_dir(l_dir);
            let n_scr = screen_dir(n);
            let scr_dir = select(n_scr, l_scr, length(l_scr) > 1e-4);
            let scr_len = length(scr_dir);
            let offset_px = select(vec2<f32>(0.0), (scr_dir / scr_len) * depth_width, scr_len > 1e-4);
            let d_rim = depth_edge(g.pixel, offset_px, depth_grad, read_rim_depth_threshold(uv));
            rim += rim_light * rim_tint * d_rim;
        }
    }

    let emission = select(s.emissive, s.emissive * read_emission_map(uv_emission_map(g)), textured_emission_map());
    let base_lit = diffuse + spec + coat + fuzz + subsurface + aniso + rim;
    var color = base_lit;
    if cap_active {
        switch matcap_blend_mode() {
            case 1u: { color = base_lit * mix(vec3<f32>(1.0), raw_cap, cap_mask); }
            case 2u: {
                let s_cap = saturate(raw_cap) * cap_mask;
                color = base_lit + s_cap - saturate(base_lit) * s_cap;
            }
            default: { color = base_lit + cap; }
        }
    }
    color += emission;

    switch params.debug {
        case 1u: { color = vec3<f32>(1.0 - ramp.w * (1.0 - occlusion)); }
        case 2u: { color = spec; }
        case 3u: { color = cap; }
        case 4u: { color = rim; }
        case 5u: { color = diffuse; }
        case 6u: { color = vec3<f32>(0.0); }
        case 7u: { color = vec3<f32>(occlusion); }
        case 8u: { color = subsurface; }
        case 9u: { color = fuzz; }
        case 10u: { color = vec3<f32>(1.0 - ramp.w); }
        case 11u: { color = coat; }
        case 12u: { color = emission; }
        case 13u: { color = aniso; }
        case 14u: { color = vec3<f32>(ao); }
        default: {}
    }
    return ShadeResult(color, base_rgba.a);
}
