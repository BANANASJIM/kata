// Complete binary tree, spatially partitioned once. Refit bottom up. A node's
// leaf interval lets one tree service multiple independently directed meshes.
fn pointBox(p: vec3f, b: Box) -> f32 {
    let d = max(max(p-b.hi,b.lo-p),vec3f());
    return dot(d,d);
}
fn skip(k: u32) -> u32 {
    // Ascend past right children and take the next right sibling, or exit.
    let parent = k >> countTrailingZeros(~k);
    return select(parent+1u,0u,parent==0u);
}
fn overlaps(a: Box, b: Box, r: f32) -> bool {
    return all(max(a.lo-b.hi,b.lo-a.hi)<=vec3f(r));
}
@compute @workgroup_size(WORKGROUP)
fn refit(@builtin(global_invocation_id) id: vec3u) {
    let level = jobs[0];
    if (id.x>=level) { return; }
    let node = level+id.x;
    if (level<s.leaves) {
        let a = boxes[2u*node];
        let b = boxes[2u*node+1u];
        boxes[node] = Box(min(a.lo,b.lo),a.start,max(a.hi,b.hi),b.end);
    } else {
        let i = id.x;
        var lo = vec3f(1e30);
        var hi = -lo;
        if (i<arrayLength(&faces)) {
            let tri = faces[i].xyz;
            for (var k=0u; k<3u; k++) {
                let j = tri[k];
                lo = min(lo,x[j].xyz);
                hi = max(hi,x[j].xyz);
                if (s.substeps!=0u) {
                    lo = min(lo,v[j].old);
                    hi = max(hi,v[j].old);
                }
            }
        }
        boxes[node] = Box(lo,i,hi,i+1u);
    }
}

// Voronoi regions with signed subareas. Resolve a collapsed face on its
// longest edge. The same stable ordering is used in triangle_weights.
fn weights(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> vec3f {
    let ab=b-a; let ac=c-a; let bc=c-b;
    let ap=p-a; let bp=p-b; let cp=p-c;
    let d1=dot(ab,ap); let d2=dot(ac,ap);
    if (d1<=0. && d2<=0.) { return vec3f(1,0,0); }
    let d3=dot(ab,bp); let d4=dot(ac,bp);
    if (d3>=0. && d4<=d3) { return vec3f(0,1,0); }
    let d5=dot(ab,cp); let d6=dot(ac,cp);
    if (d6>=0. && d5<=d6) { return vec3f(0,0,1); }
    let n=cross(ab,ac);
    let z=dot(n,cross(ab,ap));
    let y=-dot(n,cross(ac,cp));
    let t=dot(n,cross(bc,bp));
    let area=t+y+z;
    let l=vec3f(dot(ab,ab),dot(ac,ac),dot(bc,bc));
    if ((z<0. && d1>=0. && d3<=0.) || (area==0. && l.x>=max(l.y,l.z))) {
        let f=saturate(d1/l.x);
        return vec3f(1.-f,f,0);
    }
    if ((y<0. && d2>=0. && d6<=0.) || (area==0. && l.y>=l.z)) {
        let f=saturate(d2/l.y);
        return vec3f(1.-f,0,f);
    }
    if ((t<0. && d4>=d3 && d5>=d6) || area==0.) {
        let f=saturate(dot(bc,bp)/l.z);
        return vec3f(0,1.-f,f);
    }
    return vec3f(1.-y/area-z/area,y/area,z/area);
}

struct Hit { d: f32, witness: f32, eps: f32, gap: vec3f, a: vec3f, b: vec3f }
fn test(h: ptr<function, Hit>, d: vec3f, a: vec3f, b: vec3f) {
    let r = length(d);
    (*h).d = min((*h).d,r);
    if (r+(*h).eps<(*h).witness || r==0.) {
        (*h).witness = r;
        (*h).gap = d;
        (*h).a = a;
        (*h).b = b;
    }
}
fn incident(a: vec3u, b: vec3u) -> bool {
    return any(b==vec3u(a.x)) || any(b==vec3u(a.y)) || any(b==vec3u(a.z));
}
fn snapshot(f: vec3u) -> mat3x3f { return mat3x3f(v[f.x].old,v[f.y].old,v[f.z].old); }
fn maxAbs(a: mat3x3f) -> vec3f { return max(max(abs(a[0]),abs(a[1])),abs(a[2])); }
fn largest(d: vec3f) -> f32 { return max(max(d.x,d.y),d.z); }
fn closest(f: vec3u, g: vec3u) -> Hit {
    return measure(f,g,snapshot(f),snapshot(g));
}
fn measure(f: vec3u, g: vec3u, a: mat3x3f, b: mat3x3f) -> Hit {
    let eps = largest(max(maxAbs(a),maxAbs(b)))*1.1920928955078125e-7;
    let basis = mat3x3f(vec3f(1,0,0),vec3f(0,1,0),vec3f(0,0,1));
    let d = a[0]-b[0];
    let dist = select(length(d),1e30,incident(f,g));
    var h = Hit(dist,dist,eps,d,basis[0],basis[0]);
    for (var i=0u; i<3u; i++) {
        if (all(g!=vec3u(f[i]))) {
            let w = weights(a[i],b[0],b[1],b[2]);
            test(&h,a[i]-b*w,basis[i],w);
        }
    }
    for (var j=0u; j<3u; j++) {
        if (all(f!=vec3u(g[j]))) {
            let w = weights(b[j],a[0],a[1],a[2]);
            test(&h,a*w-b[j],w,basis[j]);
        }
    }
    for (var i=0u; i<3u; i++) {
        let k=(i+1u)%3u;
        let u=a[k]-a[i];
        for (var j=0u; j<3u; j++) {
            let l=(j+1u)%3u;
            if (f[i]==g[j] || f[i]==g[l] || f[k]==g[j] || f[k]==g[l]) { continue; }
            let e=b[l]-b[j];
            let axis=cross(u,e);
            let det=dot(axis,axis);
            if (det==0.) { continue; }
            let delta=b[j]-a[i];
            let r=dot(cross(delta,e),axis)/det;
            let q=dot(cross(delta,u),axis)/det;
            if (r>=0. && r<=1. && q>=0. && q<=1.) {
                test(&h,r*u-q*e-delta,(1.-r)*basis[i]+r*basis[k],(1.-q)*basis[j]+q*basis[l]);
            }
        }
    }
    return h;
}
