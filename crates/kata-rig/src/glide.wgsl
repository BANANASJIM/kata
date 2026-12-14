@group(0) @binding(0) var<storage,read> points:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> corrections:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> contacts:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> gaps:array<f32>;
@group(0) @binding(4) var<storage,read> surface:array<Triangle>;

fn rotate(q:vec4f,v:vec3f)->vec3f {
    return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);
}

fn angles(q:vec4f)->vec3f {
    let s=length(q.xyz);
    if(s==0.){return vec3f(0.);}
    return q.xyz*(2.*atan2(s,q.w)/s);
}

fn correct(q:vec4f,axis:vec3f)->vec4f{
    let h=length(axis)*0.5;
    if(h==0.){return q;}
    let u=normalize(axis)*sin(h);
    let c=cos(h);
    return normalize(vec4f(c*q.xyz+q.w*u+cross(u,q.xyz),c*q.w-dot(u,q.xyz)));
}

var<workgroup> best:array<vec4f,LANES>;
fn closest(p:vec3f,lane:u32)->vec4f{
    var hit=vec4f(0.,0.,0.,3.4e38);
    for(var i=lane;i<arrayLength(&surface);i+=LANES){
        let d=p-nearest(p,surface[i]);
        if(dot(d,d)<hit.w){hit=vec4f(d,dot(d,d));}
    }
    best[lane]=hit;
    for(var n=LANES/2u;n>0u;n/=2u){
        workgroupBarrier();
        if(lane<n && best[lane+n].w<best[lane].w){best[lane]=best[lane+n];}
    }
    workgroupBarrier();
    return best[0];
}

@compute @workgroup_size(LANES)
fn scan(@builtin(workgroup_id) g:vec3u,@builtin(num_workgroups) size:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=g.x+g.y*size.x;
    if(i>=arrayLength(&gaps)){return;}
    let a=rotate(corrections[0],points[1].xyz);
    let b=rotate(corrections[1],points[2u*i+3u].xyz);
    let d=closest(points[0].xyz+a+b,lane);
    if(lane==0u){contacts[i]=vec4f(d.xyz,sqrt(d.w));}
}

@compute @workgroup_size(LANES)
fn bind_clearance(@builtin(workgroup_id) g:vec3u,@builtin(num_workgroups) size:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=g.x+g.y*size.x;
    if(i>=arrayLength(&gaps)){return;}
    let d=closest(points[2u*i+2u].xyz,lane);
    if(lane==0u){gaps[i]=sqrt(d.w);}
}

// The two rigid links share a closed pivot. Only their normal clearance
// contributes to this regularized six-variable Gauss-Newton step.
@compute @workgroup_size(1)
fn step_rotations(){
    let a=rotate(corrections[0],points[1].xyz);
    let x=angles(corrections[0]);
    let y=angles(corrections[1]);
    var m:array<f32,42>;
    for(var j=0u;j<6u;j++){m[8u*j]=points[0].w*points[0].w;}
    for(var i=0u;i<arrayLength(&gaps);i++){
        let b=rotate(corrections[1],points[2u*i+3u].xyz);
        let d=contacts[i];
        if(d.w==0.){corrections[2].x=1.;return;}
        let n=d.xyz/d.w;
        let u=cross(a,n);
        let v=cross(b,n);
        let rhs=gaps[i]-d.w+dot(u,x)+dot(v,y);
        let row=array<f32,7>(u.x,u.y,u.z,v.x,v.y,v.z,rhs);
        for(var j=0u;j<6u;j++){
            for(var k=0u;k<7u;k++){m[j*7u+k]+=row[j]*row[k];}
        }
    }
    for(var j=0u;j<6u;j++){
        let scale=1./m[8u*j];
        for(var k=j+1u;k<7u;k++){m[7u*j+k]*=scale;}
        for(var i=0u;i<6u;i++){
            if(i==j){continue;}
            for(var k=j+1u;k<7u;k++){m[7u*i+k]-=m[7u*i+j]*m[7u*j+k];}
        }
    }
    corrections[0]=correct(corrections[0],vec3f(m[6],m[13],m[20])-x);
    corrections[1]=correct(corrections[1],vec3f(m[27],m[34],m[41])-y);
}
