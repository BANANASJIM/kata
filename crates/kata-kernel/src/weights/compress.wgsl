struct Packed {
    joints:vec4u, weights:vec4f, dropped:f32, mass:f32, padding:vec2u
}
@group(0) @binding(0) var<storage,read> source:array<Influence>;
@group(0) @binding(1) var<storage,read_write> packed:array<Packed>;
@group(0) @binding(2) var<storage,read> limit:u32;

@compute @workgroup_size(LANES)
fn compress(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u){
    let i=linear(id,size);
    let count=arrayLength(&packed);
    if(i>=count){return;}
    let width=arrayLength(&source)/count;
    let begin=i*width;
    var out=Packed();
    // Equal IDs are adjacent in the upload. Rank their total once.
    var j=begin;
    while(j<begin+width){
        var slot=source[j];
        j++;
        while(j<begin+width && source[j].joint==slot.joint){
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
