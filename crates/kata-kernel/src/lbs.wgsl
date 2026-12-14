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

// Displacements must be pulled through the inverse of the blended matrix.
@compute @workgroup_size(LANES)
fn pull(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u){
    let i=linear(id,size);
    if(i>=arrayLength(&rows)){return;}
    let m=blend(i);
    let d=(goals[i].xyz-(m*rows[i]).xyz)*goals[i].w;
    let a=cross(m[1].xyz,m[2].xyz);
    let determinant=dot(a,m[0].xyz);
    if(all(d==vec3f(0.))){output[i]=vec4f(0.);return;}
    if(abs(determinant)<=EPSILON){output[i]=vec4f(0.,0.,0.,1.);return;}
    let b=cross(m[2].xyz,m[0].xyz);
    let c=cross(m[0].xyz,m[1].xyz);
    output[i]=vec4f(vec3f(dot(a,d),dot(b,d),dot(c,d))/determinant,0.);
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
