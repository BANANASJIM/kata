fn prior(row:Row,j:u32)->f32{
    return dot(row.weights,select(vec4f(0.),vec4f(1.),row.joints==vec4u(j)));
}

@compute @workgroup_size(LANES)
fn form(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) size:vec3u){
    let k=linear(id,size);
    let r=k/(cfg.width*cfg.width);
    if(r>=count()){return;}
    let i=(k/cfg.width)%cfg.width;
    let j=k%cfg.width;
    if(j>i){return;}
    let u=palette[i];
    let v=palette[j];
    let idx=task[r+1u];
    let pt=vertices[idx];
    let x=vec4f(pt.point,1.);
    var loss=cfg.prior*(select(0.,1.,i==j)-prior(pt.prior,u)-prior(pt.prior,v));
    for(var p=0u;p<cfg.samples;p++){
        let y=samples[offset(p,idx)].xyz;
        let a=(transforms[p*cfg.bones+u]*x).xyz-y;
        let b=(transforms[p*cfg.bones+v]*x).xyz-y;
        let h=terms[r*cfg.samples+p];
        let linearPart=vec3f(h[0].w,h[1].w,h[2].w);
        loss+=dot((h*a).xyz,b)-dot(linearPart,a+b);
    }
    gram[k]=loss;
    if(i!=j){gram[(r*cfg.width+j)*cfg.width+i]=loss;}
}

struct Trial{weights:vec4f,loss:f32,support:u32}
const INF=3.402823e38;
const NONE=0xffffffffu;
fn value(base:u32,i:u32,j:u32)->f32{return gram[base+i*cfg.width+j];}

// Eliminate the first coefficient by the unit sum. Every proper subset
// is also searched, including the boundary minima of singular systems.
fn trial(base:u32,s:u32)->Trial{
    let t=supports[s];
    let i=t.x;
    let j=t.y;
    let k=t.z;
    let l=t.w;
    let invalid=Trial(vec4f(0.),INF,s);
    let q=value(base,i,i);
    var loss=q;
    var a=0.;
    var b=0.;
    var c=0.;
    if(j!=NONE){
        let x=q-value(base,i,j);
        let u=value(base,j,j)-q+2.*x;
        if(u<=0.){return invalid;}
        a=x/u;
        if(k!=NONE){
            let y=q-value(base,i,k);
            let v=value(base,j,k)-q+x+y;
            let d=value(base,k,k)-q+2.*y-v*v/u;
            if(d<=0.){return invalid;}
            b=(y-v*a)/d;
            if(l!=NONE){
                let z=q-value(base,i,l);
                let w=value(base,j,l)-q+x+z;
                let e=value(base,k,l)-q+y+z-w*v/u;
                let f=value(base,l,l)-q+2.*z-w*w/u-e*e/d;
                if(f<=0.){return invalid;}
                c=(z-w*a-e*b)/f;
                b-=e*c/d;
                a-=w*c/u;
                loss-=z*c;
            }
            a-=v*b/u;
            loss-=y*b;
        }
        loss-=x*a;
    }
    let weights=vec4f(1.-a-b-c,a,b,c);
    if(!all(weights>=vec4f(0.))){return invalid;}
    return Trial(weights,loss,s);
}

fn better(a:Trial,b:Trial)->bool{
    return a.loss<b.loss || (a.loss==b.loss && a.support<b.support);
}
var<workgroup> winners:array<Trial,LANES>;
@compute @workgroup_size(LANES)
fn search(@builtin(workgroup_id) g:vec3u,@builtin(num_workgroups) size:vec3u,@builtin(local_invocation_index) lane:u32){
    let row=g.x+size.x*g.y;
    if(row>=count()){return;}
    var best=Trial(vec4f(0.),INF,NONE);
    for(var s=lane;s<arrayLength(&supports);s+=LANES){
        let candidate=trial(row*cfg.width*cfg.width,s);
        if(better(candidate,best)){best=candidate;}
    }
    winners[lane]=best;
    for(var d=LANES/2u;d>0u;d/=2u){
        workgroupBarrier();
        if(lane<d && better(winners[lane+d],winners[lane])){
            winners[lane]=winners[lane+d];
        }
    }
    if(lane==0u){
        let win=winners[0];
        if(win.loss>=INF){atomicOr(&status[0],2u);return;}
        let choice=supports[win.support];
        var joints=vec4u(0u);
        for(var j=0u;j<4u;j++){
            if(choice[j]!=NONE){joints[j]=palette[choice[j]];}
        }
        fitted[task[row+1u]]=Row(joints,win.weights);
    }
}
