struct Config {
    samples:u32, points:u32, bones:u32, width:u32,
    initial:f32, ceiling:f32, goal:f32, lo:f32,
    hi:f32, normal:f32, bend:f32, prior:f32
}
struct Row { joints:vec4u, weights:vec4f }
struct Vertex {
    point:vec3f, begin:u32, split:u32, end:u32, padding:vec2u, prior:Row
}
@group(0) @binding(0) var<storage, read> cfg:Config;
@group(0) @binding(1) var<storage, read> vertices:array<Vertex>;
@group(0) @binding(2) var<storage, read_write> fitted:array<Row>;
@group(0) @binding(3) var<storage, read> samples:array<vec4f>;
@group(0) @binding(4) var<storage, read> transforms:array<mat4x4f>;
@group(0) @binding(5) var<storage, read> palette:array<u32>;
@group(0) @binding(6) var<storage, read> links:array<vec4u>;
@group(0) @binding(7) var<storage, read> triangles:array<vec4u>;
@group(0) @binding(8) var<storage, read_write> penalty:array<f32>;
@group(0) @binding(9) var<storage, read> task:array<u32>;
@group(0) @binding(10) var<storage, read> supports:array<vec4u>;
@group(0) @binding(11) var<storage, read_write> errors:array<vec4f>;
@group(0) @binding(12) var<storage, read_write> terms:array<mat3x4f>;
@group(0) @binding(13) var<storage, read_write> gram:array<f32>;
@group(0) @binding(14) var<storage, read_write> status:array<atomic<u32>>;
@group(0) @binding(15) var<storage, read_write> previous:array<vec4f>;

fn offset(p:u32,i:u32)->u32 {return p*cfg.points+i;}
fn count()->u32 {return arrayLength(&task)-1u;}

@compute @workgroup_size(LANES)
fn residual(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u){
    let t=linear(id,size);
    if(t>=count()*cfg.samples){return;}
    let i=task[t/cfg.samples+1u];
    let p=t%cfg.samples;
    let k=offset(p,i);
    let row=fitted[i];
    let pos=vec4f(vertices[i].point,1.);
    var x=vec3f(0.);
    for(var j=0u;j<4u;j++){
        x+=(transforms[p*cfg.bones+row.joints[j]]*pos).xyz*row.weights[j];
    }
    let err=x-samples[k].xyz;
    errors[k]=vec4f(err,length(err));
}

var<workgroup> sums:array<f32,LANES>;
@compute @workgroup_size(LANES)
fn movement(@builtin(workgroup_id) g:vec3u,@builtin(num_workgroups) size:vec3u,@builtin(local_invocation_index) lane:u32){
    let p=g.x+g.y*size.x;
    if(p>=cfg.samples){return;}
    var sum=0.;
    var peak=0.;
    for(var j=lane;j<count();j+=LANES){
        let k=offset(p,task[j+1u]);
        let v=errors[k].xyz-previous[k].xyz;
        let d=dot(v,v);
        peak=max(d,peak);
        sum+=d;
        previous[k]=errors[k];
    }
    atomicMax(&status[2],bitcast<u32>(sqrt(peak)));
    sums[lane]=sum;
    for(var d=LANES/2u;d>0u;d/=2u){
        workgroupBarrier();
        if(lane<d){sums[lane]+=sums[lane+d];}
    }
    if(lane==0u){atomicMax(&status[1],bitcast<u32>(sqrt(sums[0]/f32(count()))));}
}
