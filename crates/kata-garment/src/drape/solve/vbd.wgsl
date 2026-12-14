// One colour per dispatch. No two invocations share a stretch or bend term.
fn outer(n: vec3f, k: f32) -> mat3x3f {
    let v = n*k;
    return mat3x3f(n*v.x,n*v.y,n*v.z);
}

@compute @workgroup_size(WORKGROUP)
fn sweep(@builtin(global_invocation_id) invocation: vec3u) {
    if (invocation.x >= arrayLength(&jobs)) { return; }
    let i = jobs[invocation.x];
    let p = x[i].xyz;
    let topology = terms[i];
    let range = bitcast<vec3u>(topology.xyz);
    let old = v[i].old;
    var diag = topology.w;
    var rhs = v[i].load - diag*p;
    var H = mat3x3f();
    for (var j = range.x; j < range.y; j++) {
        let link = terms[j];
        let delta = x[bitcast<u32>(link.x)].xyz - p;
        let len = length(delta);
        let rest = fma(max(link.w,0.),v[i].remaining,link.y);
        if (len > 0. && (link.w < 0. || len > rest)) {
            let axis = delta/len;
            let force = link.z*(len-rest);
            rhs += force*axis;
            let iso = max(force/len,0.);
            diag += iso;
            H += outer(axis,link.z-iso);
        }
    }
    for (var j = range.y; j < range.z; j++) {
        let bend = terms[j];
        rhs -= bend.y*x[bitcast<u32>(bend.x)].xyz;
    }
    var j = atomicLoad(&heads[i].first);
    while (j!=NONE) {
        let plane = planes[j];
        let gap = plane.offset-dot(plane.normal,p-old);
        let hinge = plane.friction<0.;
        if (hinge || gap>0.) {
            let k = select(s.stiffness,1.,hinge);
            rhs += plane.normal*(k*gap);
            H += outer(plane.normal,k);
        }
        j = plane.next;
    }
    H[0][0]+=diag;
    H[1][1]+=diag;
    H[2][2]+=diag;
    // H is symmetric positive definite, solve H * step = rhs by cofactors.
    let cof = mat3x3f(cross(H[1],H[2]),cross(H[2],H[0]),cross(H[0],H[1]));
    let step = (cof*rhs)/dot(H[0],cof[0]);
    let d = cap(p-old+step*s.relaxation,bound(i));
    x[i] = vec4f(old+d,0.);
}
