use glam::DVec3;

const BVH_LEAF_MAX: usize = 8;

#[derive(Clone, Copy)]
pub struct Aabb {
    pub min: DVec3,
    pub max: DVec3,
}

impl Aabb {
    #[must_use]
    pub fn from_points(points: impl IntoIterator<Item = DVec3>) -> Self {
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        for p in points {
            min = min.min(p);
            max = max.max(p);
        }
        Self { min, max }
    }

    #[must_use]
    pub fn padded(self, pad: f64) -> Self {
        let delta = DVec3::splat(pad);
        Self {
            min: self.min - delta,
            max: self.max + delta,
        }
    }

    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[must_use]
    pub const fn contains(&self, p: DVec3, pad: f64) -> bool {
        p.x >= self.min.x - pad
            && p.y >= self.min.y - pad
            && p.z >= self.min.z - pad
            && p.x <= self.max.x + pad
            && p.y <= self.max.y + pad
            && p.z <= self.max.z + pad
    }

    #[must_use]
    pub const fn overlaps(&self, other: Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    fn centroid(&self) -> DVec3 {
        (self.min + self.max) * 0.5
    }
}

enum BvhNode {
    Leaf { bounds: Aabb, start: usize, len: usize },
    Branch { bounds: Aabb, left: usize, right: usize },
}

pub struct AabbBvh {
    nodes: Vec<BvhNode>,
    order: Vec<usize>,
}

impl AabbBvh {
    #[must_use]
    pub fn build(aabbs: &[Aabb]) -> Self {
        let mut order: Vec<usize> = (0..aabbs.len()).collect();
        let mut nodes = Vec::with_capacity(aabbs.len().max(1) * 2);
        if !order.is_empty() {
            Self::build_node(aabbs, &mut order, 0, aabbs.len(), &mut nodes);
        }
        Self { nodes, order }
    }

    fn build_node(aabbs: &[Aabb], order: &mut [usize], start: usize, end: usize, nodes: &mut Vec<BvhNode>) -> usize {
        let mut bounds = aabbs[order[start]];
        for &idx in &order[start + 1..end] {
            bounds = bounds.union(aabbs[idx]);
        }
        let len = end - start;
        let my_idx = nodes.len();
        if len <= BVH_LEAF_MAX {
            nodes.push(BvhNode::Leaf { bounds, start, len });
            return my_idx;
        }
        let ext = bounds.max - bounds.min;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let mid = start + len / 2;
        order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            aabbs[a].centroid()[axis].total_cmp(&aabbs[b].centroid()[axis])
        });
        nodes.push(BvhNode::Leaf { bounds, start, len: 0 });
        let left = Self::build_node(aabbs, order, start, mid, nodes);
        let right = Self::build_node(aabbs, order, mid, end, nodes);
        nodes[my_idx] = BvhNode::Branch { bounds, left, right };
        my_idx
    }

    pub fn query(&self, p: DVec3, pad: f64, out: &mut Vec<usize>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0usize; 64];
        let mut top = 1usize;
        while top > 0 {
            top -= 1;
            match self.nodes[stack[top]] {
                BvhNode::Leaf { bounds, start, len } => {
                    if bounds.contains(p, pad) {
                        out.extend_from_slice(&self.order[start..start + len]);
                    }
                }
                BvhNode::Branch { bounds, left, right } => {
                    if bounds.contains(p, pad) {
                        stack[top] = right;
                        top += 1;
                        stack[top] = left;
                        top += 1;
                    }
                }
            }
        }
    }

    pub fn query_aabb(&self, query: Aabb, out: &mut Vec<usize>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);
        while let Some(node_idx) = stack.pop() {
            match self.nodes[node_idx] {
                BvhNode::Leaf { bounds, start, len } => {
                    if bounds.overlaps(query) {
                        out.extend_from_slice(&self.order[start..start + len]);
                    }
                }
                BvhNode::Branch { bounds, left, right } => {
                    if bounds.overlaps(query) {
                        stack.push(right);
                        stack.push(left);
                    }
                }
            }
        }
    }
}
