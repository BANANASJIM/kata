// Motion uses a moving support plane instead of a world-space DAT radius.
// An axis separating two convex triangles at BOTH ends separates every pair
// of linearly interpolated material points throughout the interval.
fn endPoints(f: vec3u) -> mat3x3f { return mat3x3f(x[f.x].xyz,x[f.y].xyz,x[f.z].xyz); }
fn rejectStep() {
    let tick=atomicLoad(&heads[s.cloth].tick);
    atomicMax(&heads[s.cloth].failed,NONE-tick);
}

// Incident pairs cannot be strictly separated. Bound the motion of every
// nonincident VF/EE difference, factoring out common translation. Subdivide
// the verification interval for skinny triangles and fast relative motion.
fn checkFan(f: vec3u, g: vec3u) {
    let a=snapshot(f);
    let b=snapshot(g);
    let da=endPoints(f)-a;
    let db=endPoints(g)-b;
    var rate=0.;
    for (var i=0u;i<3u;i++) {
        for (var j=0u;j<3u;j++) { rate=max(rate,length(da[i]-db[j])); }
    }
    var t=0.;
    for (var k=0u;k<FAN_STEPS;k++) {
        let h=measure(f,g,a+da*t,b+db*t);
        let safe=h.d-MARGIN*h.eps;
        if (safe>rate*(1.-t)) { return; }
        if (safe<=0.) { break; }
        t+=FAN_ADVANCE*safe/rate;
    }
    rejectStep();
}

fn displace(f: vec3u, g: vec3u, n: vec3f, w: vec3f, gap: f32, key: vec2u) {
    let a=n*endPoints(f);
    let b=n*endPoints(g);
    for (var i=0u; i<3u; i++) {
        if (v[f[i]].free==0u) { continue; }
        var depth=0.;
        for (var j=0u; j<3u; j++) {
            let share=select(1.,0.5,v[g[j]].free!=0u);
            depth=max(depth,(b[j]+gap-a[i])*share);
        }
        if (depth>0.) { push(f[i],n,depth,g,w,v[f[i]].friction,key); }
    }
}
fn movingPair(i: u32, j: u32, gap: f32, verify: bool) {
    let f=faces[i].xyz;
    let g=faces[j].xyz;
    if (incident(f,g)) {
        if (verify) { checkFan(f,g); }
        return;
    }
    let h=closest(f,g);
    if (h.d<=MARGIN*h.eps) { rejectStep(); return; }
    var n=normalize(h.gap);
    var endGap=-largest(-n*endPoints(f))-largest(n*endPoints(g));
    let startGap=-largest(-n*snapshot(f))-largest(n*snapshot(g));
    var lower=min(startGap,endGap);
    // A rotating fold can lose separation on its old normal. A new
    // normal must still separate both endpoints, even after tunnelling.
    if (lower<gap) {
        let end=measure(f,g,endPoints(f),endPoints(g));
        if (end.d>MARGIN*end.eps) {
            let m=normalize(end.gap);
            let finish=-largest(-m*endPoints(f))-largest(m*endPoints(g));
            let start=-largest(-m*snapshot(f))-largest(m*snapshot(g));
            let alternate=min(finish,start);
            if (start>=0.5*gap && alternate>lower) { n=m; lower=alternate; endGap=finish; }
        }
    }
    if (verify) {
        if (!(lower>=max(MARGIN*h.eps,0.5*gap))) { rejectStep(); return; }
        // Invert the nonnegative float's bits so zeroed atomicMax records
        // a minimum. Unvisited boxes have separation greater than gap.
        let inverted=~bitcast<u32>(lower);
        if (j<s.triangles) { atomicMax(&heads[s.cloth+1u].first,inverted); }
        else { atomicMax(&heads[s.cloth+1u].bound,inverted); }
    } else if (endGap<gap) {
        let key=vec2u(i,j);
        displace(f,g,n,h.b,gap,key);
        if (j<s.triangles) { displace(g,f,-n,h.a,gap,key); }
    }
}

@compute @workgroup_size(WORKGROUP)
fn swept(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x;
    if (i>=s.triangles) { return; }
    let a=boxes[s.leaves+i];
    var node=1u;
    while (node!=0u) {
        let b=boxes[node];
        if (b.end>i+1u && b.start<arrayLength(&faces) && overlaps(a,b,max(s.selfGap,s.clearance))) {
            if (node<s.leaves) { node*=2u; continue; }
            let gap=select(s.clearance,s.selfGap,b.start<s.triangles);
            if (gap>=0. && overlaps(a,b,gap)) { movingPair(i,b.start,gap,jobs[0]!=0u); }
        }
        node=skip(node);
    }
}

@compute @workgroup_size(WORKGROUP)
fn resetProjection(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x;
    if (i==0u) { atomicStore(&heads[s.cloth].first,0u); }
    if (i<s.cloth) { atomicStore(&heads[i].first,NONE); }
    if (i<arrayLength(&x)) { v[i].velocity=x[i].xyz-v[i].old; }
}

// Jacobi: take the deepest violated plane, not the sum over triangles
// (otherwise tessellation changes the impulse). Refresh swept boxes next.
@compute @workgroup_size(WORKGROUP)
fn correct(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x;
    if (i>=s.cloth) { return; }
    var j=atomicLoad(&heads[i].first);
    var best=Plane();
    while (j!=NONE) {
        let p=planes[j];
        let before=p.key.x<best.key.x || (p.key.x==best.key.x && p.key.y<best.key.y);
        if (p.offset>best.offset || (p.offset==best.offset && before)) { best=p; }
        j=p.next;
    }
    if (best.offset>0.) {
        let q=best.peer;
        let peer=mat3x3f(v[q.x].velocity,v[q.y].velocity,v[q.z].velocity)*best.bary;
        let d=v[i].velocity-peer;
        let tangent=d-best.normal*dot(best.normal,d);
        let shift=best.normal*best.offset-cap(tangent,best.offset*best.friction);
        x[i]=vec4f(x[i].xyz+shift,0.);
    }
}
