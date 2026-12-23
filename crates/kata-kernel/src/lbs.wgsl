@group(0) @binding(5) var<storage,read> influences:array<Influence>;
@group(0) @binding(0) var<storage,read> rows:array<vec4f>;
@group(0) @binding(1) var<storage,read> transforms:array<mat4x4f>;
@group(0) @binding(2) var<storage,read_write> output:array<vec4f>;
@group(0) @binding(3) var<storage,read> goals:array<vec4f>;
@group(0) @binding(4) var<storage,read> shapes:array<vec4f>;

fn blend(i:u32)->mat4x4f {
    var m=mat4x4f();
    let width=arrayLength(&influences)/arrayLength(&rows);
    for(var j=0u;j<width;j++){
        let slot=influences[i*width+j];
        m+=transforms[slot.joint]*slot.weight;
    }
    return m;
}

@compute @workgroup_size(LANES)
fn skin(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u){
    let i=linear(id,size);
    if(i>=arrayLength(&rows)){return;}
    output[i]=blend(i)*rows[i];
}

// Normals transform by the inverse transpose of the blended linear skin matrix A = sum(w_i * A_i).
@compute @workgroup_size(LANES)
fn skin_normal(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u){
    let i=linear(id,size);
    if(i>=arrayLength(&rows)){return;}
    let m=blend(i);
    let c0=m[0].xyz;
    let c1=m[1].xyz;
    let c2=m[2].xyz;
    let scale=max(length(c0),max(length(c1),length(c2)));
    let n=rows[i].xyz;
    if(scale<=0.){output[i]=vec4f(0.);return;}
    let inv_s=1./scale;
    let u0=c0*inv_s;
    let u1=c1*inv_s;
    let u2=c2*inv_s;
    let a=cross(u1,u2);
    let det_s=dot(a,u0);
    if(abs(det_s)<=EPSILON){
        output[i]=vec4f(c0*n.x+c1*n.y+c2*n.z,0.);
        return;
    }
    let b=cross(u2,u0);
    let c=cross(u0,u1);
    output[i]=vec4f((a*n.x+b*n.y+c*n.z)*(inv_s/det_s),0.);
}

// Displacements must be pulled through the inverse of the blended matrix.
@compute @workgroup_size(LANES)
fn pull(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u){
    let i=linear(id,size);
    if(i>=arrayLength(&rows)){return;}
    let m=blend(i);
    let d=(goals[i].xyz-(m*rows[i]).xyz)*goals[i].w;
    if(all(d==vec3f(0.))){output[i]=vec4f(0.);return;}
    let c0=m[0].xyz;
    let c1=m[1].xyz;
    let c2=m[2].xyz;
    let scale=max(length(c0),max(length(c1),length(c2)));
    if(scale<=0.){output[i]=vec4f(0.,0.,0.,1.);return;}
    let inv_s=1./scale;
    let u0=c0*inv_s;
    let u1=c1*inv_s;
    let u2=c2*inv_s;
    let a=cross(u1,u2);
    let det_s=dot(a,u0);
    if(abs(det_s)<=EPSILON){output[i]=vec4f(0.,0.,0.,1.);return;}
    let b=cross(u2,u0);
    let c=cross(u0,u1);
    output[i]=vec4f((vec3f(dot(a,d),dot(b,d),dot(c,d))/det_s)*inv_s,0.);
}

@compute @workgroup_size(LANES)
fn morph(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u){
    let i=linear(id,size);
    let n=arrayLength(&output);
    if(i>=n){return;}
    var value=shapes[i].xyz;
    for(var j=n+i;j<arrayLength(&shapes);j+=n){
        value+=shapes[j].xyz*shapes[j].w;
    }
    output[i]=vec4f(value,0.);
}
