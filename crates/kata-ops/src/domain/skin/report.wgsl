struct Sample{posed:vec4f,reference:vec4f}
@group(0) @binding(0) var<storage,read> x:array<Sample>;
@group(0) @binding(1) var<storage,read> ids:array<vec4u>;
@group(0) @binding(2) var<storage,read_write> result:array<vec4f>;

fn angle(x0:vec3f,x1:vec3f,x2:vec3f,x3:vec3f)->vec2f{
    let e=x1-x0;
    let u=cross(e,x2-x0);
    let v=cross(x3-x0,e);
    if(dot(u,u)==0. || dot(v,v)==0.){return vec2f(0.);}
    return vec2f(atan2(dot(normalize(e),cross(u,v)),dot(u,v)),1.);
}

@compute @workgroup_size(LANES)
fn measure(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u){
    let i=linear(id,size);
    if(i>=arrayLength(&ids)){return;}
    let t=ids[i];
    let a=x[t.x];
    if(t.y==0xffffffffu){
        result[i]=vec4f(distance(a.posed.xyz,a.reference.xyz),0,0,0);
        return;
    }
    let b=x[t.y];
    let c=x[t.z];
    if(t.w!=0xffffffffu){
        let d=x[t.w];
        let base=angle(a.reference.xyz,b.reference.xyz,c.reference.xyz,d.reference.xyz);
        let obs=angle(a.posed.xyz,b.posed.xyz,c.posed.xyz,d.posed.xyz);
        let delta=obs.x-base.x;
        result[i]=vec4f(degrees(base.x),degrees(atan2(sin(delta),cos(delta))),base.y,base.y*obs.y);
        return;
    }
    let u=b.reference.xyz-a.reference.xyz;
    let v=c.reference.xyz-a.reference.xyz;
    let n=cross(u,v);
    let area=length(n);
    let p=b.posed.xyz-a.posed.xyz;
    let q=c.posed.xyz-a.posed.xyz;
    let m=cross(p,q);
    if(area==0.){result[i]=vec4f(0.,0.,-1.,-1.);return;}
    let axis=p/length(u);
    let trans=(q*length(u)-axis*dot(u,v))/area;
    let sum=sqrt(dot(axis,axis)+dot(trans,trans)+2.*length(cross(axis,trans)));
    let gap=length(vec2f(dot(axis,axis)-dot(trans,trans),2.*dot(axis,trans)));
    let diff=select(0.,gap/sum,sum>0.);
    let turn=select(-1.,degrees(atan2(length(cross(n,m)),dot(n,m))),dot(m,m)>0.);
    result[i]=vec4f((sum+diff)*0.5,(sum-diff)*0.5,turn,surface_gradient(u,v,p-u,q-v));
}
