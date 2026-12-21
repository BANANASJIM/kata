@group(0) @binding(0) var<storage,read> points:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> corrections:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> contacts:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> gaps:array<f32>;
@group(0) @binding(4) var<storage,read> surface:array<Triangle>;

fn rotate(q:vec4f,v:vec3f)->vec3f {
    return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);
}

fn angles(q:vec4f)->vec3f {
    let u=select(q,-q,q.w<0.);
    let s=length(u.xyz);
    if(s==0.){return vec3f(0.);}
    return u.xyz*(2.*atan2(s,u.w)/s);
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
        let tri=surface[i];
        let d=p-nearest(p,tri);
        let r2=dot(d,d);
        if(r2<abs(hit.w)){
            let normal=cross(tri.b.xyz-tri.a.xyz,tri.c.xyz-tri.a.xyz);
            if(dot(normal,normal)==0.){continue;}
            let inside=points[1].w>=0. && dot(normal,d)<0.;
            hit=vec4f(select(d,normalize(normal),r2==0.),select(r2,-r2,inside));
        }
    }
    best[lane]=hit;
    for(var n=LANES/2u;n>0u;n/=2u){
        workgroupBarrier();
        if(lane<n && abs(best[lane+n].w)<abs(best[lane].w)){best[lane]=best[lane+n];}
    }
    workgroupBarrier();
    let q=best[0];
    let gap=sign(q.w)*sqrt(abs(q.w));
    if(gap==0.){return q;}
    return vec4f(q.xyz/gap,gap);
}

@compute @workgroup_size(LANES)
fn scan(@builtin(workgroup_id) g:vec3u,@builtin(num_workgroups) size:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=g.x+g.y*size.x;
    if(i>=arrayLength(&gaps)){return;}
    let a=rotate(corrections[0],points[1].xyz);
    let b=rotate(corrections[1],points[2u*i+3u].xyz);
    let d=closest(points[0].xyz+a+b,lane);
    if(lane==0u){contacts[i]=d;}
}

@compute @workgroup_size(LANES)
fn bind_clearance(@builtin(workgroup_id) g:vec3u,@builtin(num_workgroups) size:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=g.x+g.y*size.x;
    if(i>=arrayLength(&gaps)){return;}
    let d=closest(points[2u*i+2u].xyz,lane);
    if(lane==0u){gaps[i]=d.w;}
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
        if(d.w==0. && points[1].w<0.){corrections[2].x=1.;return;}
        let n=d.xyz;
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

// Switching a single active marker can jump the blade between frames.
// Blend the normal projections over the patch, weighted by violation
// and rotational mobility. Rescan after each step to allow sliding.
@compute @workgroup_size(1)
fn project(){
    let a=rotate(corrections[0],points[1].xyz);
    var du=vec3f(0.);
    var dv=vec3f(0.);
    var weight=0.;
    for(var i=0u;i<arrayLength(&gaps);i++){
        if(gaps[i]<0.){corrections[2].y=1.;return;}
        let depth=min(gaps[i],points[1].w)-contacts[i].w;
        if(depth<=0.){continue;}
        let n=contacts[i].xyz;
        let u=cross(a,n);
        let v=cross(rotate(corrections[1],points[2u*i+3u].xyz),n);
        let mobility=dot(u,u)+dot(v,v);
        if(mobility==0.){corrections[2].z=1.;return;}
        du+=u*depth*depth;
        dv+=v*depth*depth;
        weight+=depth*mobility;
    }
    if(weight==0.){return;}
    corrections[0]=correct(corrections[0],du/weight);
    corrections[1]=correct(corrections[1],dv/weight);
}
