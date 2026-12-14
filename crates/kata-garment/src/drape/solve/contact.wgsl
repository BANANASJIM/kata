// Static drape. Keep a true minimum bound even on an almost parallel tie.
fn props(a: vec3u, w: vec3f) -> vec2f {
    var p = vec2f();
    for (var i=0u; i<3u; i++) {
        p += vec2f(v[a[i]].radius,v[a[i]].friction)*w[i];
    }
    return p;
}
fn scatter(a: vec3u, b: vec3u, u: vec3f, w: vec3f, n: vec3f, gap: f32, mu: f32, key: vec2u) {
    for (var k=0u; k<3u; k++) {
        if (u[k]>0. && v[a[k]].free!=0u) { push(a[k],n*u[k],gap,b,w,mu,key); }
    }
}
fn staticPair(left: vec4u, right: vec4u, j: u32, other: bool) {
    let a=left.xyz;
    let b=right.xyz;
    let h=closest(a,b);
    if (h.d>=s.search && !incident(a,b)) { return; }
    let r=max(0.,CONTACT_SHARE*h.d-h.eps);
    for (var k=0u; k<3u; k++) {
        atomicMin(&heads[a[k]].bound,bitcast<u32>(r));
        if (other) { atomicMin(&heads[b[k]].bound,bitcast<u32>(r)); }
    }
    if (r==0. || incident(a,b)) { return; }
    let first=props(a,h.a);
    var mu=first.y;
    var gap=first.x;
    if (other) {
        let second=props(b,h.b);
        gap=s.selfGap+first.x+second.x;
        mu=(first.y+second.y)*0.5;
    } else { gap+=rules[right.w].gap; }
    if (gap>h.d) {
        let key=select(vec2u(s.triangles+j,left.w),vec2u(left.w,right.w),other);
        let n=normalize(h.gap);
        scatter(a,b,h.a,h.b,n,gap-h.d,mu,key);
        if (other) { scatter(b,a,h.b,h.a,-n,gap-h.d,mu,key); }
    }
}

@compute @workgroup_size(WORKGROUP)
fn contacts(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x;
    if (i>=s.triangles) { return; }
    let a=faces[i];
    let box=boxes[s.leaves+i];
    var node=1u;
    while (node!=0u) {
        let b=boxes[node];
        if (b.start<arrayLength(&faces) && (s.selfGap>=0. || b.end>s.triangles) && overlaps(box,b,s.search)) {
            if (node<s.leaves) { node*=2u; continue; }
            let f=faces[b.start];
            let other=b.start<s.triangles;
            if (!other || a.w<f.w) { staticPair(a,f,b.start,other); }
        }
        node=skip(node);
    }
}

// Directed contact extends the plane beyond an open boundary. Descend the
// nearer child first to tighten the pruning radius even with no reach limit.
fn shift(p: vec3f, rule: Rule) -> vec3f {
    if (rule.mode==0u) { return vec3f(); }
    var best=rule.reach*rule.reach;
    var normal=vec3f();
    var delta=vec3f();
    var stack: array<u32,32>;
    stack[0]=1u;
    var top=1u;
    while (top>0u) {
        top--;
        let node=stack[top];
        let b=boxes[node];
        if (b.start>=rule.end || b.end<=rule.begin || pointBox(p,b)>best) { continue; }
        if (node<s.leaves) {
            let l=2u*node;
            let r=l+1u;
            let left=pointBox(p,boxes[l])<pointBox(p,boxes[r]);
            stack[top]=select(l,r,left);
            stack[top+1u]=select(r,l,left);
            top+=2u;
        } else {
            let f=faces[b.start];
            let a0=x[f.x].xyz; let a1=x[f.y].xyz; let a2=x[f.z].xyz;
            let w=weights(p,a0,a1,a2);
            let d=p-(w.x*a0+w.y*a1+w.z*a2);
            if (dot(d,d)<=best) {
                best=dot(d,d);
                normal=cross(a1-a0,a2-a0);
                delta=d;
            }
        }
    }
    if (dot(normal,normal)==0.) { return vec3f(); }
    var n=normalize(normal);
    if (rule.mode==2u) { n=-n; }
    if (rule.mode>=3u && best>0.) {
        let inside=rule.mode==4u && dot(n,delta)<0.;
        n=normalize(delta)*select(1.,-1.,inside);
    }
    return n*max(0.,rule.gap-dot(n,delta));
}
@compute @workgroup_size(WORKGROUP)
fn place(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x;
    if (i>=s.cloth || v[i].free==0u) { return; }
    var p=x[i].xyz;
    for (var k=0u;k<s.obstacles;k++) { p+=shift(p,rules[k]); }
    x[i]=vec4f(p,0.);
}
@compute @workgroup_size(WORKGROUP)
fn velocity(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x;
    if (i<s.cloth) { v[i].velocity=x[i].xyz-v[i].old; }
}
@compute @workgroup_size(WORKGROUP)
fn project(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x;
    if (i>=s.cloth || v[i].free==0u) { return; }
    let old=v[i].old;
    var p=x[i].xyz;
    for (var k=0u;k<s.obstacles;k++) {
        p=old+cap(p-old+shift(p,rules[k]),bound(i));
    }
    var d=p-old;
    var j=atomicLoad(&heads[i].first);
    while (j!=NONE) {
        let plane=planes[j];
        let n=plane.normal;
        let compression=plane.offset-dot(n,d);
        if (compression>0. && plane.friction>0.) {
            let q=plane.peer;
            let peer=mat3x3f(v[q.x].velocity,v[q.y].velocity,v[q.z].velocity)*plane.bary;
            let axis=normalize(n);
            let tangent=d-peer-axis*dot(d-peer,axis);
            d-=cap(tangent,plane.friction*compression*length(n));
        }
        j=plane.next;
    }
    x[i]=vec4f(old+cap(d,bound(i)),0.);
}
