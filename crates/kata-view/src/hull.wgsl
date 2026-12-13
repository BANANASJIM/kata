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
    out.clip = kata_host.view_proj * vec4<f32>(v.position + offset + dz * kata_host.forward.xyz,1.0);
    out.width = width;
    return out;
}
