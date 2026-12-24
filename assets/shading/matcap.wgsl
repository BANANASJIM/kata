// Procedural view-space glossy studio MatCap for surface continuity and normal inspection.
fn matcap_unit(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len2 = dot(v, v);
    let valid = len2 > 1e-12;
    let safe_len2 = select(1.0, len2, valid);
    return select(fallback, v * inverseSqrt(safe_len2), valid);
}

fn matcap_pow(x: f32, exponent: f32) -> f32 {
    let clamped = saturate(x);
    return select(0.0, pow(max(clamped, 1e-6), exponent), clamped > 0.0);
}

fn matcap_lobe(vr: vec3<f32>, dir: vec3<f32>, exponent: f32) -> f32 {
    return matcap_pow(dot(vr, matcap_unit(dir, vec3<f32>(0.0, 0.0, 1.0))), exponent);
}

fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
    let view_fallback = matcap_unit(ctx.view_dir, vec3<f32>(0.0, 0.0, 1.0));
    let n = matcap_unit(s.normal, view_fallback);
    let vn = matcap_unit(view_space(n), vec3<f32>(0.0, 0.0, 1.0));
    let vz = saturate(vn.z);
    // View-space reflection of the camera ray doubles angular sensitivity to subtle curvature ripples.
    let vr = matcap_unit(reflect(vec3<f32>(0.0, 0.0, -1.0), vn), vec3<f32>(0.0, 0.0, 1.0));

    // Three-zone studio diffuse dome (cool upper fill, neutral key, deep studio floor bounce).
    let hemi = 0.5 * vn.y + 0.5;
    let diffuse_dome = mix(vec3<f32>(0.06, 0.07, 0.09), vec3<f32>(0.88, 0.90, 0.95), hemi);
    let key_diff = saturate(dot(vn, matcap_unit(vec3<f32>(-0.32, 0.58, 0.75), vec3<f32>(0.0, 0.0, 1.0))));
    let fill_diff = saturate(dot(vn, matcap_unit(vec3<f32>(0.68, 0.18, 0.71), vec3<f32>(0.0, 0.0, 1.0))));
    let diffuse = params.base * (0.34 * diffuse_dome + 0.58 * key_diff + 0.16 * fill_diff);

    // Glossy clearcoat studio reflections: overhead softbox, key highlight, secondary strip, and horizon line.
    let rough = clamp(params.roughness, 0.03, 0.85);
    let r2 = rough * rough;
    let tight = clamp(2.0 / (r2 * r2 + 1e-4), 8.0, 320.0);
    let broad = max(tight * 0.18, 4.0);

    let key_spec = matcap_lobe(vr, vec3<f32>(-0.28, 0.56, 0.78), tight);
    let top_box = smoothstep(0.45, 0.88, vr.y) * (1.0 - smoothstep(0.08, 0.65, abs(vr.x)));
    let rim_strip = matcap_lobe(vr, vec3<f32>(0.62, 0.34, 0.71), broad);
    let horizon = (1.0 - smoothstep(0.0, 0.18, abs(vr.y + 0.06))) * (0.35 + 0.65 * saturate(vr.z * 0.5 + 0.5));

    let fresnel = 0.04 + 0.96 * matcap_pow(1.0 - vz, 5.0);
    let clearcoat = vec3<f32>(1.00, 0.99, 0.97) * (2.40 * key_spec + 0.65 * top_box)
        + vec3<f32>(0.76, 0.84, 0.96) * (0.42 * rim_strip + 0.18 * horizon);
    let spec = clearcoat * mix(0.40, 1.0, fresnel) * max(params.contrast, 0.0);
    let grazing = vec3<f32>(0.65, 0.72, 0.84) * (max(params.rim, 0.0) * matcap_pow(1.0 - vz, 3.0));

    return ShadeResult(diffuse + spec + grazing, s.base.a);
}
