// One colour per dispatch. No two invocations share a stretch or bend term.
@group(0) @binding(0) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> terms: array<vec4f>;
@group(0) @binding(2) var<storage, read> frame: array<vec4f>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;

fn outer(n: vec3f, k: f32) -> mat3x3f {
    let v = n*k;
    return mat3x3f(n*v.x,n*v.y,n*v.z);
}

@compute @workgroup_size(64)
fn sweep(@builtin(global_invocation_id) invocation: vec3u) {
    if (invocation.x >= arrayLength(&jobs)) { return; }
    let i = jobs[invocation.x];
    let p = x[i].xyz;
    let topology = terms[i];
    let range = bitcast<vec3u>(topology.xyz);
    let old = frame[3u*i];
    let load = frame[3u*i+1u];
    let contact = frame[3u*i+2u];
    var diag = topology.w;
    var rhs = load.xyz - diag*p;
    var H = mat3x3f();
    for (var j = range.x; j < range.y; j++) {
        let link = terms[j];
        let delta = x[bitcast<u32>(link.x)].xyz - p;
        let len = length(delta);
        if (len > 0.) {
            let axis = delta/len;
            let force = link.z*(len-link.y);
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
    for (var j = bitcast<u32>(contact.x); j < bitcast<u32>(contact.y); j++) {
        let plane = frame[j];
        let gap = plane.w - dot(plane.xyz,p-old.xyz);
        if (gap > 0.) {
            rhs += plane.xyz*(contact.z*gap);
            H += outer(plane.xyz,contact.z);
        }
    }
    for (var j = bitcast<u32>(contact.y); j < bitcast<u32>(contact.w); j++) {
        let press = frame[j];
        rhs += press.xyz * (press.w - dot(press.xyz,p-old.xyz));
        H += outer(press.xyz,1.);
    }
    H[0][0]+=diag;
    H[1][1]+=diag;
    H[2][2]+=diag;
    // H is symmetric positive definite, solve H * step = rhs by cofactors.
    let cof = mat3x3f(cross(H[1],H[2]),cross(H[2],H[0]),cross(H[0],H[1]));
    let step = (cof*rhs)/dot(H[0],cof[0]);
    var d = p-old.xyz + step*load.w;
    if (length(d)>old.w) { d = normalize(d)*old.w; }
    x[i] = vec4f(old.xyz+d,0.);
}
