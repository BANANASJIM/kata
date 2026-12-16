// The normal is projected onto the screen plane before applying Camera::pixel.
// A world displacement in this plane accounts for the viewport aspect and crop.
@vertex
fn kata_extrude(v: KataVertex) -> KataVarying {
    var out = kata_varying(v);
    let style = kata_material.outline;
    let local = extrude(v.uv, v.uv1);
    let z = dot(v.position-kata_host.eye.xyz, kata_host.forward.xyz);
    let pixel = kata_host.right.w * select(1.0, z, kata_host.params.y > 0.5);
    let width = (style.x * pixel + style.y) * local.x * v.width_z.x;
    let axis = v.hull - kata_host.forward.xyz * dot(v.hull,kata_host.forward.xyz);
    let offset = axis * (width/max(length(axis), 1e-6));
    let dz = local.y + v.width_z.y;
    let p = v.position + offset + dz * kata_host.forward.xyz;
    out.clip = kata_host.view_proj * vec4<f32>(p,1.0);
    // Move the depth alone. Moving along camera forward also narrows the
    // silhouette at the edges of a wide perspective shot.
    if style.w != 0.0 {
        let bias = style.w * width * kata_host.forward.xyz;
        let recessed = kata_host.view_proj * vec4<f32>(p+bias,1.0);
        out.clip.z = recessed.z * out.clip.w / max(1e-6,recessed.w);
    }
    // The depth range holds the mesh, and an outline may reach out of it.
    out.clip.z = clamp(out.clip.z, 0.0, out.clip.w * 0.999999);
    out.width = width;
    return out;
}
