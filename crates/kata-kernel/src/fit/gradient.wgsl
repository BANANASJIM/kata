fn surface_gradient(u:vec3f,w:vec3f,a:vec3f,b:vec3f)->f32{
    let n=cross(u,w);
    let trace=dot(w,w)*dot(a,a)+dot(u,u)*dot(b,b)-2.*dot(u,w)*dot(a,b);
    return sqrt(max(0.,trace/dot(n,n)));
}
