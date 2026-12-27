// The normal is projected onto the screen plane before applying Camera::pixel.
// A world displacement in this plane accounts for the viewport aspect and crop.
@vertex
fn kata_extrude(v: KataVertex) -> KataVarying {
    var out = kata_varying(v);
    let style = kata_material.outline;
    let clamp_px = kata_material.outline_clamp;
    let local = extrude(v.uv, v.uv1);
    let z = dot(v.position - kata_host.eye.xyz, kata_host.forward.xyz);
    let pixel = kata_host.right.w * select(1.0, z, kata_host.params.y > 0.5);
    let pixel_safe = max(pixel, 1e-6);
    var width = (style.x * pixel + style.y) * local.x * v.width_z.x;
    if width > 0.0 {
        if clamp_px.x > 0.0 {
            width = max(width, clamp_px.x * pixel_safe);
        }
        if clamp_px.y >= 0.0 {
            width = min(width, clamp_px.y * pixel_safe);
        }
    }
    let hull_len = length(v.hull);
    let hull_dir = select(vec3<f32>(0.0), v.hull / hull_len, hull_len > 1e-6);
    let axis = hull_dir - kata_host.forward.xyz * dot(hull_dir, kata_host.forward.xyz);
    let axis_len = length(axis);
    let damp = smoothstep(0.05, 0.25, axis_len);
    let offset = axis * (width * damp / max(axis_len, 1e-6));
    let dz = local.y + v.width_z.y;
    let p = v.position + offset + dz * kata_host.forward.xyz;
    out.clip = kata_host.view_proj * vec4<f32>(p, 1.0);
    // Move the depth alone. Moving along camera forward also narrows the
    // silhouette at the edges of a wide perspective shot.
    if style.w != 0.0 {
        let bias = style.w * width * kata_host.forward.xyz;
        let recessed = kata_host.view_proj * vec4<f32>(p + bias, 1.0);
        out.clip.z = recessed.z * out.clip.w / max(1e-6, recessed.w);
    }
    // The depth range holds the mesh, and an outline may reach out of it.
    out.clip.z = clamp(out.clip.z, 0.0, out.clip.w * 0.999999);
    out.width = width;
    return out;
}
