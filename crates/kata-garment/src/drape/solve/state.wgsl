// One recording spans the whole simulation. The final Head holds the allocator,
// sticky error flags, step number and first unverified motion step.
struct Params {
    cloth: u32, triangles: u32, leaves: u32, obstacles: u32,
    gravity: vec3f, damping: f32,
    relaxation: f32, stiffness: f32, search: f32, selfGap: f32,
    radius: f32, clearance: f32, substeps: u32, hinges: u32,
    steps: u32, stride: u32,
}
struct Vertex {
    origin: vec3f, free: u32,
    bias: vec3f, mass: f32,
    guide: f32, radius: f32, friction: f32, remaining: f32,
    old: vec3f, track: u32,
    velocity: vec3f, pad2: f32,
    load: vec3f, pad3: f32,
}
struct Head {
    first: atomic<u32>, bound: atomic<u32>, tick: atomic<u32>, failed: atomic<u32>,
}
struct Plane {
    normal: vec3f, offset: f32,
    peer: vec3u, next: u32,
    bary: vec3f, friction: f32,
    key: vec2u, pad: vec2u,
}
struct Box { lo: vec3f, start: u32, hi: vec3f, end: u32 }
struct Rule { begin: u32, end: u32, mode: u32, gap: f32, reach: f32 }
struct Hinge { ids: vec4u, rest: f32, weight: f32, release: f32 }
@group(0) @binding(0) var<uniform> s: Params;
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> v: array<Vertex>;
@group(0) @binding(3) var<storage, read_write> heads: array<Head>;
@group(0) @binding(4) var<storage, read_write> planes: array<Plane>;
@group(0) @binding(5) var<storage, read> faces: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> boxes: array<Box>;
@group(0) @binding(7) var<storage, read> rules: array<Rule>;
@group(0) @binding(8) var<storage, read> terms: array<vec4f>;
@group(0) @binding(9) var<storage, read> jobs: array<u32>;
@group(0) @binding(10) var<storage, read> creases: array<Hinge>;
@group(0) @binding(11) var<storage, read> motion: array<vec4f>;

const NONE = 0xffffffffu;
fn cap(d: vec3f, r: f32) -> vec3f {
    if (length(d)>r) { return normalize(d)*r; }
    return d;
}
fn bound(i: u32) -> f32 { return bitcast<f32>(atomicLoad(&heads[i].bound)); }

fn push(i: u32, n: vec3f, b: f32, peer: vec3u, w: vec3f, mu: f32, key: vec2u) {
    let j = atomicAdd(&heads[s.cloth].first, 1u);
    if (j >= arrayLength(&planes)) {
        atomicOr(&heads[s.cloth].bound, 1u);
        return;
    }
    let next = atomicExchange(&heads[i].first, j);
    planes[j] = Plane(n,b,peer,next,w,mu,key,vec2u());
}

// Reproducible accumulation and Coulomb projection despite parallel scatter.
@compute @workgroup_size(WORKGROUP)
fn sortPlanes(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i>=s.cloth) { return; }
    var j = atomicLoad(&heads[i].first);
    var head = NONE;
    while (j != NONE) {
        let next = planes[j].next;
        let a = planes[j].key;
        var prev = NONE;
        var k = head;
        while (k != NONE) {
            let b = planes[k].key;
            if (b.x>a.x || (b.x==a.x && b.y>=a.y)) { break; }
            prev = k;
            k = planes[k].next;
        }
        if (prev == NONE) { head = j; } else { planes[prev].next = j; }
        planes[j].next = k;
        j = next;
    }
    atomicStore(&heads[i].first,head);
}

@compute @workgroup_size(WORKGROUP)
fn beginStep(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i==0u) { atomicStore(&heads[s.cloth].first,0u); }
    if (i>=arrayLength(&x)) { return; }
    let p = x[i].xyz;
    v[i].old = p;
    if (i<s.cloth) { atomicStore(&heads[i].first,NONE); }
    if (i>=s.cloth || v[i].track!=0u) {
        if (s.substeps>0u) {
            let tick = atomicLoad(&heads[s.cloth].tick);
            let stride = s.stride;
            let j = (tick/s.substeps)*stride + select(i-s.cloth,v[i].track-1u,i<s.cloth);
            let t = (tick%s.substeps)+1u;
            let goal = motion[j+stride];
            x[i] = select(mix(motion[j],goal,f32(t)/f32(s.substeps)),goal,t==s.substeps);
        }
        return;
    }
    atomicStore(&heads[i].bound,bitcast<u32>(s.radius));
    let tick = atomicLoad(&heads[s.cloth].tick);
    v[i].remaining = f32(s.steps-min(tick+1u,s.steps))/f32(s.steps);
    let inertia = p + v[i].velocity*s.damping + s.gravity;
    // Warm start motion at the inertial predictor. Swept contact covers
    // the whole displacement from old, including this prediction.
    if (s.substeps>0u && v[i].free!=0u) { x[i]=vec4f(inertia,0.); }
    v[i].load = inertia*v[i].mass + v[i].origin*v[i].guide + v[i].bias;
}

@compute @workgroup_size(WORKGROUP)
fn finishStep(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i==0u) { atomicAdd(&heads[s.cloth].tick,1u); }
    if (i>=s.cloth) { return; }
    let d = x[i].xyz-v[i].old;
    if (!(dot(d,d)<1e30)) { atomicOr(&heads[s.cloth].bound,2u); }
    v[i].velocity = d;
    x[i].w = length(d);
}

@compute @workgroup_size(WORKGROUP)
fn press(@builtin(global_invocation_id) id: vec3u) {
    if (id.x>=s.hinges) { return; }
    let h = creases[id.x];
    let a = v[h.ids.x].old;
    let e = v[h.ids.y].old-a;
    let c = v[h.ids.z].old-a;
    let d = v[h.ids.w].old-a;
    if (dot(e,e)==0.) { return; }
    let axis = normalize(e);
    let l = cross(axis,c);
    let r = cross(d,axis);
    if (dot(l,l)==0. || dot(r,r)==0.) { return; }
    let u = normalize(l);
    let w = normalize(r);
    let delta = fma(h.release,v[h.ids.x].remaining,h.rest)-atan2(dot(axis,cross(u,w)),dot(u,w));
    let error = atan2(sin(delta),cos(delta));
    let dc = -u/length(l);
    let dd = -w/length(r);
    let db = -(dc*dot(e,c)+dd*dot(e,d))/dot(e,e);
    let g = array(-db-dc-dd,db,dc,dd);
    var sum = 0.;
    for (var j=0u; j<4u; j++) {
        if (v[h.ids[j]].free!=0u) { sum+=dot(g[j],g[j]); }
    }
    if (sum==0.) { return; }
    for (var j=0u; j<4u; j++) {
        let i = h.ids[j];
        if (v[i].free!=0u) {
            push(i,g[j]*h.weight,h.weight*error*(dot(g[j],g[j])/sum),vec3u(),vec3f(),-1.,vec2u(NONE,id.x));
        }
    }
}

@compute @workgroup_size(WORKGROUP)
fn filterDisplacement(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i>=s.cloth || v[i].free==0u) { return; }
    let range = bitcast<vec2u>(terms[i].xy);
    var avg = vec3f();
    for (var k=range.x; k<range.y; k++) {
        let j = bitcast<u32>(terms[k].x);
        avg += v[j].old-v[j].origin;
    }
    if (range.y>range.x) {
        let p = v[i].old;
        let goal = (p + (v[i].origin + avg/f32(range.y-range.x)))*0.5;
        x[i] = vec4f(p+cap(goal-p,bound(i)),x[i].w);
    }
}
