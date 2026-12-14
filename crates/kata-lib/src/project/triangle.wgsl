struct Triangle { a: vec4f, b: vec4f, c: vec4f }

fn segment(p: vec3f, a: vec3f, b: vec3f) -> vec3f {
    let d = b-a;
    return a + d*saturate(dot(d,p-a)/max(dot(d,d),1e-32));
}

fn nearest(p: vec3f, tri: Triangle) -> vec3f {
    let a = tri.a.xyz;
    let b = tri.b.xyz;
    let c = tri.c.xyz;
    let n = cross(b-a,c-a);
    if (dot(n,n)>0. && dot(n,cross(b-a,p-a))>=0. &&
            dot(n,cross(c-b,p-b))>=0. && dot(n,cross(a-c,p-c))>=0.) {
        return p-n*(dot(n,p-a)/dot(n,n));
    }
    let e = segment(p,a,b);
    let f = segment(p,b,c);
    let g = segment(p,c,a);
    let h = select(e,f,dot(f-p,f-p)<dot(e-p,e-p));
    return select(h,g,dot(g-p,g-p)<dot(h-p,h-p));
}
