@compute @workgroup_size(LANES)
fn adapt(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u){
    let k=linear(id,size);
    if(k>=arrayLength(&triangles)*cfg.samples){return;}
    let p=k%cfg.samples;
    let v=triangles[k/cfg.samples].xyz+vec3u(offset(p,0u));
    let u=samples[v.y].xyz-samples[v.x].xyz;
    let w=samples[v.z].xyz-samples[v.x].xyz;
    let a=errors[v.y].xyz-errors[v.x].xyz;
    let b=errors[v.z].xyz-errors[v.x].xyz;
    let delta=surface_gradient(u,w,a,b);
    let factor=clamp(delta/cfg.goal,cfg.lo,cfg.hi);
    penalty[k]=clamp(max(cfg.initial,penalty[k])*factor,cfg.initial,cfg.ceiling);
}

fn outer(v:vec3f)->mat3x3f {return mat3x3f(v*v.x,v*v.y,v*v.z);}

fn gradient(t:vec4u)->array<vec3f,4>{
    let a=samples[t.x].xyz;
    let e=samples[t.y].xyz-a;
    let c=samples[t.z].xyz-a;
    let d=samples[t.w].xyz-a;
    let axis=normalize(e);
    let l=cross(axis,c);
    let r=cross(d,axis);
    let dc=-l/dot(l,l);
    let dd=-r/dot(r,r);
    let db=-(dc*dot(e,c)+dd*dot(e,d))/dot(e,e);
    return array<vec3f,4>(-db-dc-dd,db,dc,dd);
}

// Freeze the neighboring residuals for one independent set. With the
// signed angle linearized at the solved pose each term is quadratic.
@compute @workgroup_size(LANES)
fn metric(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u) {
    let k=linear(id,size);
    if(k>=count()*cfg.samples){return;}
    let i=task[k/cfg.samples+1u];
    let p=k%cfg.samples;
    let base=offset(p,0u);
    let v=vertices[i];
    let obs=samples[base+i];
    var weight=obs.w;
    var rhs=vec3f(0.);
    var normal=vec3f(0.);
    for(var j=v.begin;j<v.split;j++){
        let t=links[j];
        let a=samples[base+t.x].xyz-obs.xyz;
        let b=samples[base+t.y].xyz-obs.xyz;
        let n=cross(a,b);
        normal+=n;
        if(dot(n,n)==0.){atomicOr(&status[0],1u);continue;}
        if(task[0]==0u){
            let factor=max(cfg.initial,penalty[t.z*cfg.samples+p])/dot(n,n);
            let u=factor*dot(b,b-a);
            let w=factor*dot(a,a-b);
            weight+=u+w;
            rhs+=u*errors[base+t.x].xyz+w*errors[base+t.y].xyz;
        }
    }
    var h=mat3x3f(vec3f(weight,0,0),vec3f(0,weight,0),vec3f(0,0,weight));
    if(cfg.normal>0. && dot(normal,normal)>0.){
        h+=outer(normalize(normal))*(cfg.normal*obs.w);
    }
    if(task[0]==0u){
        for(var j=v.split;j<v.end;j++){
            let ids=links[j]+vec4u(base);
            let g=gradient(ids);
            var others=0.;
            var own=vec3f(0.);
            for(var r=0u;r<4u;r++){
                if(ids[r]==base+i){own=g[r];}
                else{others+=dot(g[r],errors[ids[r]].xyz);}
            }
            h+=outer(own)*cfg.bend;
            rhs-=own*(cfg.bend*others);
        }
    }
    terms[k]=mat3x4f(vec4f(h[0],rhs.x),vec4f(h[1],rhs.y),vec4f(h[2],rhs.z));
}
