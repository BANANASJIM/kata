// One balanced tree per region. Both children of a leaf name its triangle.
struct Node { lo: vec3f, left: u32, hi: vec3f, right: u32 }
struct Record { p: vec3f, index: u32 }
@group(0) @binding(0) var<storage,read> trees: array<Node>;
@group(0) @binding(1) var<storage,read> tris: array<Triangle>;
@group(0) @binding(2) var<storage,read> queries: array<Record>;
@group(0) @binding(3) var<storage,read_write> results: array<Record>;

fn boxDist(p: vec3f, i: u32) -> f32 {
    let d = max(vec3f(0.),max(trees[i].lo-p,p-trees[i].hi));
    return dot(d,d);
}

@compute @workgroup_size(LANES)
fn project(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) size: vec3u) {
    let idx = linear(id, size);
    if (idx>=arrayLength(&queries)) { return; }
    let query = queries[idx];
    let p = query.p;
    var best = 3.4e38;
    var hit = Record(p,0xffffffffu);
    // Median splits, at most 31 levels for a u32-indexed binary tree.
    var stack: array<u32,32>;
    var top = 1u;
    stack[0] = query.index;
    while (top>0u) {
        top--;
        let i = stack[top];
        if (boxDist(p,i)>best) { continue; }
        let node = trees[i];
        if (node.left==node.right) {
            let q = nearest(p,tris[node.left]);
            let d = dot(q-p,q-p);
            if (d<best || (d==best && node.left<hit.index)) {
                hit = Record(q,node.left);
                best = d;
            }
        } else {
            let left = boxDist(p,node.left);
            let right = boxDist(p,node.right);
            if (max(left,right)<=best) {
                stack[top] = select(node.left,node.right,left<right);
                top++;
            }
            if (min(left,right)<=best) {
                stack[top] = select(node.right,node.left,left<right);
                top++;
            }
        }
    }
    results[idx] = hit;
}
