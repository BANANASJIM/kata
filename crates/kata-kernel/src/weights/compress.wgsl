struct Packed {
    joints:vec4u, weights:vec4f, dropped:f32, mass:f32, padding:vec2u
}
@group(0) @binding(0) var<storage,read> source:array<Influence>;
@group(0) @binding(1) var<storage,read_write> packed:array<Packed>;
@group(0) @binding(2) var<storage,read> limit:u32;
@group(0) @binding(5) var<storage,read> ranges:array<vec2u>;

@compute @workgroup_size(LANES)
fn compress(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u){
    let i=linear(id,size);
    let count=arrayLength(&packed);
    if(i>=count){return;}
    let span=ranges[i];
    var out=Packed();
    // Equal IDs are adjacent in the upload. Rank their total once.
    var j=span.x;
    while(j<span.y){
        var slot=source[j];
        j++;
        while(j<span.y && source[j].joint==slot.joint){
            slot.weight+=source[j].weight;
            j++;
        }
        out.mass+=slot.weight;
        for(var k=0u;k<limit;k++){
            let old=Influence(out.joints[k],out.weights[k]);
            if(slot.weight>old.weight || (slot.weight==old.weight && slot.joint<old.joint)){
                out.joints[k]=slot.joint;
                out.weights[k]=slot.weight;
                slot=old;
            }
        }
        out.dropped+=slot.weight;
    }
    let retained=dot(out.weights,vec4f(1.));
    if(retained>0.){out.weights/=retained;}
    packed[i]=out;
}

@group(0) @binding(3) var<storage,read> fitted:array<Influence>;
@group(0) @binding(4) var<storage,read_write> dropped:array<f32>;

// A joint outside the ranked support may re-enter during a pose fit.
@compute @workgroup_size(LANES)
fn loss(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u){
    let i=linear(id,size);
    let n=arrayLength(&dropped);
    if(i>=n){return;}
    let width=arrayLength(&source)/n;
    let slots=arrayLength(&fitted)/n;
    var total=0.;
    for(var j=0u;j<width;j++){
        let s=source[i*width+j];
        var kept=false;
        for(var k=0u;k<slots;k++){
            let f=fitted[i*slots+k];
            kept=kept || (s.joint==f.joint && f.weight>0.);
        }
        if(!kept){total+=s.weight;}
    }
    dropped[i]=total;
}
