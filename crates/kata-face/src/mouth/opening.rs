use std::collections::{BTreeMap, BTreeSet, HashMap};

use glam::DVec3;
use kata_lib::mesh::boundary_loops;
use kata_model::{Anchor, Attribute, Carry, Level, Mesh, Values, insert_column};

use super::data::{EdgeNames, OpeningSelector};
use crate::{Error, input};

pub const MIN_CHAIN: usize = 3;

/// Annotated mouth opening on a face mesh, both lip chains running right corner (-X) to left corner (+X).
#[derive(Clone, Debug)]
pub struct MouthOpening {
    pub upper: Vec<usize>,
    pub lower: Vec<usize>,
    pub width: f64,
    /// Bilateral X=0 mirror pairs `(left_or_mid, right_or_mid)` covering all vertices when symmetric.
    pub symmetry_pairs: Vec<(usize, usize)>,
    pub symmetry_max_error_m: f64,
    pub is_symmetric: bool,
}

impl MouthOpening {
    /// Closed boundary ring: upper from R->L followed by lower interior from L->R.
    #[must_use]
    pub fn ring(&self) -> Vec<usize> {
        let inner = &self.lower[1..self.lower.len() - 1];
        self.upper.iter().chain(inner.iter().rev()).copied().collect()
    }

    #[must_use]
    pub fn right_corner(&self) -> usize {
        self.upper[0]
    }

    #[must_use]
    pub fn left_corner(&self) -> usize {
        *self.upper.last().expect("nonempty upper chain")
    }

    #[must_use]
    pub fn middle(&self, face: &Mesh) -> DVec3 {
        let [low, high] = kata_model::bounds(self.ring().iter().map(|&v| face.positions[v]));
        DVec3::from(low.map(f64::from)).midpoint(DVec3::from(high.map(f64::from)))
    }
}

fn edge_region_attr<'a>(face: &'a Mesh, name: &str) -> Option<&'a Attribute> {
    let prefixed = if name.starts_with("region/") {
        name.to_owned()
    } else {
        format!("region/{name}")
    };
    face.column(Level::Edge, &prefixed)
        .or_else(|| face.column(Level::Edge, name))
}

fn active_edges(face: &Mesh, attr: &Attribute) -> Result<Vec<(usize, usize)>, Error> {
    let edges = attr
        .edges
        .as_ref()
        .ok_or_else(|| input("edge region attribute is missing edge pairs"))?;
    let keys = face.point_keys();
    let mut id_to_vertex: HashMap<u64, usize> = HashMap::with_capacity(keys.len());
    for (v, &id) in keys.iter().enumerate() {
        id_to_vertex.entry(id).or_insert(v);
    }
    let flags: Vec<bool> = match &attr.values {
        Values::I32(vals) => vals.iter().map(|&v| v != 0).collect(),
        Values::F32(vals) => vals.iter().map(|&v| v != 0.0).collect(),
    };
    let mut result = Vec::new();
    for (&[a, b], active) in edges.iter().zip(flags) {
        if active {
            let (&va, &vb) = (
                id_to_vertex
                    .get(&a)
                    .ok_or_else(|| input(format!("edge region references unknown point id {a}")))?,
                id_to_vertex
                    .get(&b)
                    .ok_or_else(|| input(format!("edge region references unknown point id {b}")))?,
            );
            if va != vb {
                result.push((va, vb));
            }
        }
    }
    Ok(result)
}

/// Trace an open simple chain from a set of undirected edges, ordered from smaller-X endpoint to larger-X endpoint.
fn trace_open_chain(face: &Mesh, edges: &[(usize, usize)], label: &str) -> Result<Vec<usize>, Error> {
    if edges.is_empty() {
        return Err(input(format!("mouth edge region {label} has no active edges")));
    }
    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut seen_edges = BTreeSet::new();
    for &(a, b) in edges {
        let key = if a < b { (a, b) } else { (b, a) };
        if seen_edges.insert(key) {
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
    }
    if adj.values().any(|nbrs| nbrs.len() > 2) {
        return Err(input(format!(
            "mouth edge region {label} branches; expected a single non-branching lip chain"
        )));
    }
    let endpoints: Vec<usize> = adj
        .iter()
        .filter_map(|(&v, nbrs)| (nbrs.len() == 1).then_some(v))
        .collect();
    if endpoints.len() != 2 {
        return Err(input(format!(
            "mouth edge region {label} must form one open lip chain with two corner endpoints (found {} endpoints)",
            endpoints.len()
        )));
    }
    let start = if face.positions[endpoints[0]][0] <= face.positions[endpoints[1]][0] {
        endpoints[0]
    } else {
        endpoints[1]
    };
    let mut chain = vec![start];
    let mut prev = usize::MAX;
    let mut cur = start;
    while let Some(&next) = adj[&cur].iter().find(|&&n| n != prev) {
        chain.push(next);
        prev = cur;
        cur = next;
    }
    if chain.len() != adj.len() {
        return Err(input(format!(
            "mouth edge region {label} is disconnected; expected a single continuous chain"
        )));
    }
    Ok(chain)
}

/// Trace a single closed loop from a set of undirected edges.
fn trace_closed_loop(edges: &[(usize, usize)], label: &str) -> Result<Vec<usize>, Error> {
    if edges.len() < 4 {
        return Err(input(format!(
            "mouth edge region {label} has too few edges to form a closed lip loop"
        )));
    }
    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut seen_edges = BTreeSet::new();
    for &(a, b) in edges {
        let key = if a < b { (a, b) } else { (b, a) };
        if seen_edges.insert(key) {
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
    }
    for neighbors in adj.values_mut() {
        neighbors.sort_unstable();
    }
    if adj.values().any(|nbrs| nbrs.len() != 2) {
        return Err(input(format!(
            "mouth edge region {label} must form a single simple closed loop"
        )));
    }
    let start = *adj.keys().next().expect("nonempty loop");
    let mut ring = vec![start];
    let mut prev = usize::MAX;
    let mut cur = start;
    loop {
        let next = *adj[&cur].iter().find(|&&n| n != prev).expect("degree 2");
        if next == start {
            break;
        }
        ring.push(next);
        prev = cur;
        cur = next;
    }
    if ring.len() != adj.len() {
        return Err(input(format!(
            "mouth edge region {label} contains multiple loops; expected one mouth loop"
        )));
    }
    Ok(ring)
}

fn curve_mean_y(face: &Mesh, chain: &[usize]) -> f64 {
    let mut area = 0.0_f64;
    let mut span = 0.0_f64;
    for pair in chain.windows(2) {
        let a = face.positions[pair[0]];
        let b = face.positions[pair[1]];
        let dx = (f64::from(b[0]) - f64::from(a[0])).abs();
        area += f64::midpoint(f64::from(a[1]), f64::from(b[1])) * dx;
        span += dx;
    }
    if span > 1e-12 {
        area / span
    } else {
        chain.iter().map(|&v| f64::from(face.positions[v][1])).sum::<f64>() / chain.len() as f64
    }
}

fn split_ring(face: &Mesh, ring: &[usize], right: usize, left: usize) -> Result<(Vec<usize>, Vec<usize>), Error> {
    if right == left {
        return Err(input("mouth right and left corners are the same vertex"));
    }
    let start = ring
        .iter()
        .position(|&v| v == right)
        .ok_or_else(|| input("mouth right corner is not on the mouth loop"))?;
    let ordered: Vec<usize> = ring.iter().cycle().skip(start).take(ring.len()).copied().collect();
    let split = ordered
        .iter()
        .position(|&v| v == left)
        .ok_or_else(|| input("mouth left corner is not on the mouth loop"))?;
    let mut a = ordered[..=split].to_vec();
    let mut b: Vec<usize> = std::iter::once(right)
        .chain(ordered[split..].iter().rev().copied())
        .collect();
    if curve_mean_y(face, &a) < curve_mean_y(face, &b) {
        std::mem::swap(&mut a, &mut b);
    }
    Ok((a, b))
}

fn landmark_vertex_on(face: &Mesh, key: &str, on_target: impl Fn(usize) -> bool) -> Result<usize, Error> {
    let anchor = face
        .landmarks
        .get(key)
        .ok_or_else(|| input(format!("missing head.face landmark {key}")))?;
    let tri = face
        .indices
        .get(anchor.face as usize)
        .ok_or_else(|| input(format!("landmark {key} references out-of-range face {}", anchor.face)))?;
    if let Some((&v, _)) = tri
        .iter()
        .zip(anchor.barycentric)
        .filter(|&(&v, w)| w > 0.0 && on_target(v as usize))
        .max_by(|a, b| a.1.total_cmp(&b.1))
    {
        return Ok(v as usize);
    }
    tri.iter()
        .zip(anchor.barycentric)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(&v, _)| v as usize)
        .ok_or_else(|| input(format!("landmark {key} has invalid triangle weights")))
}

fn landmark_vertex(face: &Mesh, loops: &[Vec<u32>], key: &str) -> Result<usize, Error> {
    landmark_vertex_on(face, key, |v| loops.iter().any(|l| l.iter().any(|&u| u as usize == v)))
}

fn lip_chain(face: &Mesh, names: &EdgeNames) -> Result<Vec<usize>, Error> {
    let names = match names {
        EdgeNames::One(name) => std::slice::from_ref(name),
        EdgeNames::Many(list) => list.as_slice(),
    };
    let mut edges = Vec::new();
    for name in names {
        let attr =
            edge_region_attr(face, name).ok_or_else(|| input(format!("missing edge region {name:?} on head.face")))?;
        edges.extend(active_edges(face, attr)?);
    }
    trace_open_chain(face, &edges, &names.join(", "))
}

// Only edges shared with the exterior belong to the lip seam. A hole at the back of the pouch does not.
fn cavity_ring(face: &Mesh, name: &str) -> Result<Vec<usize>, Error> {
    let rows = face
        .regions
        .get(name)
        .ok_or_else(|| input(format!("missing cavity region {name:?} on head.face")))?;
    let mut inside = vec![false; face.indices.len()];
    for &row in rows.iter() {
        let Some(slot) = inside.get_mut(row as usize) else {
            return Err(input(format!(
                "cavity region {name:?} references out-of-range face {row}"
            )));
        };
        *slot = true;
    }
    let mut sides = HashMap::<_, u8>::new();
    for (&[a, b, c], inner) in face.indices.iter().zip(inside) {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *sides.entry((u.min(v) as usize, u.max(v) as usize)).or_default() |= if inner { 1 } else { 2 };
        }
    }
    let edges: Vec<_> = sides
        .into_iter()
        .filter_map(|(edge, mask)| (mask == 3).then_some(edge))
        .collect();
    trace_closed_loop(&edges, name)
}

fn split_at_extremes(face: &Mesh, ring: &[usize]) -> Result<Chains, Error> {
    let by_x = |&&a: &&usize, &&b: &&usize| face.positions[a][0].total_cmp(&face.positions[b][0]);
    let right = *ring.iter().min_by(by_x).expect("nonempty ring");
    let left = *ring.iter().max_by(by_x).expect("nonempty ring");
    split_ring(face, ring, right, left)
}

fn from_corner_landmarks(
    face: &Mesh,
    loops: &[Vec<u32>],
    right_key: &str,
    left_key: &str,
) -> Result<(Vec<usize>, Vec<usize>), Error> {
    let right = landmark_vertex(face, loops, right_key)?;
    let left = landmark_vertex(face, loops, left_key)?;
    let mut matching = loops
        .iter()
        .filter(|l| l.iter().any(|&v| v as usize == right) && l.iter().any(|&v| v as usize == left));
    let ring = match (matching.next(), matching.next()) {
        (Some(found), None) => found.iter().map(|&v| v as usize).collect::<Vec<_>>(),
        (Some(_), Some(_)) => {
            return Err(input(format!(
                "expected mouth corners {right_key} and {left_key} on a single open boundary loop of head.face"
            )));
        }
        (None, _) => {
            let mut seams = BTreeSet::new();
            for (name, rows) in &face.regions {
                if rows.iter().any(|&row| {
                    face.indices
                        .get(row as usize)
                        .is_some_and(|tri| tri.contains(&(right as u32)))
                }) && let Ok(ring) = cavity_ring(face, name)
                    && ring.contains(&right)
                    && ring.contains(&left)
                {
                    seams.insert(ring);
                }
            }
            if seams.len() > 1 {
                for key in ["mouth.top", "mouth.bottom"] {
                    if seams.len() <= 1 {
                        break;
                    }
                    if face.landmarks.contains_key(key) {
                        let mid = landmark_vertex_on(face, key, |v| seams.iter().any(|ring| ring.contains(&v)))?;
                        if seams.iter().any(|ring| ring.contains(&mid)) {
                            seams.retain(|ring| ring.contains(&mid));
                        }
                    }
                }
            }
            if seams.len() != 1 {
                return Err(input(format!(
                    "expected mouth corners {right_key} and {left_key} on a single open boundary loop or cavity seam of head.face; found {} seams, specify opening.cavity_region or upper and lower edge regions",
                    seams.len()
                )));
            }
            seams.pop_first().expect("one seam")
        }
    };
    let (r, l) = if face.positions[right][0] <= face.positions[left][0] {
        (right, left)
    } else {
        (left, right)
    };
    split_ring(face, &ring, r, l)
}

type Chains = (Vec<usize>, Vec<usize>);

fn from_numbered_landmarks(face: &Mesh, loops: &[Vec<u32>]) -> Result<Option<Chains>, Error> {
    let collect = |stem: &str| -> Result<Vec<usize>, Error> {
        let mut keys: Vec<_> = face
            .landmarks
            .keys()
            .filter(|k| {
                k.strip_prefix(stem)
                    .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            })
            .collect();
        keys.sort_by_key(|k| {
            k.strip_prefix(stem)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(usize::MAX)
        });
        keys.into_iter().map(|k| landmark_vertex(face, loops, k)).collect()
    };
    let mut upper = collect("mouth.upper.")?;
    let mut lower = collect("mouth.lower.")?;
    if upper.len() < MIN_CHAIN || lower.len() < MIN_CHAIN {
        return Ok(None);
    }
    if face.positions[upper[0]][0] > face.positions[*upper.last().expect("nonempty upper")][0] {
        upper.reverse();
    }
    if face.positions[lower[0]][0] > face.positions[*lower.last().expect("nonempty lower")][0] {
        lower.reverse();
    }
    Ok(Some((upper, lower)))
}

fn validate_and_build(
    face: &Mesh,
    mut upper: Vec<usize>,
    mut lower: Vec<usize>,
    symmetry_tol_m: f64,
    require_mirror: Option<bool>,
    zone_scale: f64,
) -> Result<MouthOpening, Error> {
    if upper.len() < MIN_CHAIN || lower.len() < MIN_CHAIN {
        return Err(input(
            "mouth opening needs at least 3 vertices on both upper and lower lip chains",
        ));
    }
    let mut in_face = vec![false; face.positions.len()];
    for tri in face.indices.iter() {
        for &v in tri {
            if let Some(flag) = in_face.get_mut(v as usize) {
                *flag = true;
            }
        }
    }
    if upper
        .iter()
        .chain(lower.iter())
        .any(|&v| !in_face.get(v).copied().unwrap_or(false))
    {
        return Err(input("mouth opening vertices must belong to face triangles"));
    }
    // Ensure consistent right (-X) to left (+X) ordering.
    if face.positions[upper[0]][0] > face.positions[*upper.last().expect("nonempty upper")][0] {
        upper.reverse();
    }
    if face.positions[lower[0]][0] > face.positions[*lower.last().expect("nonempty lower")][0] {
        lower.reverse();
    }
    if upper[0] != lower[0] || upper.last() != lower.last() {
        return Err(input(
            "mouth.upper and mouth.lower must share both corner vertices (right and left)",
        ));
    }
    // Check upper vs lower ordering by horizontal integral mean Y (swap only if strictly inverted).
    if curve_mean_y(face, &upper) < curve_mean_y(face, &lower) - 1e-6 {
        std::mem::swap(&mut upper, &mut lower);
    }
    let upper_inner: BTreeSet<usize> = upper[1..upper.len() - 1].iter().copied().collect();
    let lower_inner: BTreeSet<usize> = lower[1..lower.len() - 1].iter().copied().collect();
    if upper_inner.len() != upper.len() - 2 || lower_inner.len() != lower.len() - 2 {
        return Err(input("mouth lip chains must not contain duplicate interior vertices"));
    }
    if !upper_inner.is_disjoint(&lower_inner) {
        return Err(input(
            "mouth.upper and mouth.lower must have distinct interior lip vertices around an open mouth",
        ));
    }
    let left_x = f64::from(face.positions[*upper.last().expect("nonempty upper")][0]);
    let right_x = f64::from(face.positions[upper[0]][0]);
    let width = left_x - right_x;
    if !width.is_finite() || width <= 1e-6 {
        return Err(input(format!(
            "mouth opening needs positive horizontal width between right and left corners (got {width})"
        )));
    }

    let (symmetry_pairs, symmetry_max_error_m) = detect_x_symmetry(face, &upper, &lower, zone_scale);
    let is_symmetric = match require_mirror {
        Some(false) => false,
        Some(true) => {
            if symmetry_max_error_m > symmetry_tol_m {
                return Err(input(format!(
                    "mouth mirror=true requires bilateral X=0 symmetry within {:.3} mm (measured {:.3} mm)",
                    symmetry_tol_m * 1000.0,
                    symmetry_max_error_m * 1000.0
                )));
            }
            true
        }
        None => symmetry_max_error_m <= symmetry_tol_m && !symmetry_pairs.is_empty(),
    };

    Ok(MouthOpening {
        upper,
        lower,
        width,
        symmetry_pairs,
        symmetry_max_error_m,
        is_symmetric,
    })
}

/// Detect bilateral X=0 symmetry on the mouth rim and surrounding mesh vertices.
fn detect_x_symmetry(face: &Mesh, upper: &[usize], lower: &[usize], zone_scale: f64) -> (Vec<(usize, usize)>, f64) {
    let mut rim_err = 0.0_f64;
    for chain in [upper, lower] {
        let n = chain.len();
        for i in 0..=n / 2 {
            let a = DVec3::from(face.positions[chain[i]].map(f64::from));
            let b = DVec3::from(face.positions[chain[n - 1 - i]].map(f64::from));
            let mirrored = DVec3::new(-a.x, a.y, a.z);
            rim_err = rim_err.max(mirrored.distance(b));
        }
    }
    // Build full vertex symmetry pairs for vertices near the mouth (and rim) in an X=0 centered sphere.
    let n_verts = face.positions.len();
    let pos: Vec<DVec3> = face.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
    let mouth_center = {
        let all = upper.iter().chain(lower.iter()).map(|&v| pos[v]);
        let count = (upper.len() + lower.len()) as f64;
        all.sum::<DVec3>() / count
    };
    let zone_center = DVec3::new(0.0, mouth_center.y, mouth_center.z);
    let width = (pos[*upper.last().expect("nonempty upper")].x - pos[upper[0]].x)
        .abs()
        .max(1e-4);
    let zone = width * zone_scale.max(2.5);
    let near: Vec<usize> = (0..n_verts).filter(|&v| pos[v].distance(zone_center) <= zone).collect();
    let mut pairs = Vec::new();
    let mut visited = vec![false; n_verts];
    let mut zone_err = rim_err;
    for &v in &near {
        if visited[v] {
            continue;
        }
        let target = DVec3::new(-pos[v].x, pos[v].y, pos[v].z);
        let mut best_u = v;
        let mut best_d = f64::INFINITY;
        for &u in &near {
            if visited[u] {
                continue;
            }
            let d = pos[u].distance(target);
            if d < best_d {
                best_d = d;
                best_u = u;
            }
        }
        zone_err = zone_err.max(best_d);
        visited[v] = true;
        visited[best_u] = true;
        if pos[v].x >= pos[best_u].x {
            pairs.push((v, best_u));
        } else {
            pairs.push((best_u, v));
        }
    }
    (pairs, zone_err)
}

/// Detect and validate the mouth opening on `face` via selector, edge regions, or landmarks.
pub fn detect(face: &Mesh, selector: Option<&OpeningSelector>, symmetry_tol_m: f64) -> Result<MouthOpening, Error> {
    detect_with_zone(face, selector, symmetry_tol_m, 2.5)
}

/// Detect and validate the mouth opening on `face` with an explicit bilateral symmetry zone radius (in mouth widths).
pub fn detect_with_zone(
    face: &Mesh,
    selector: Option<&OpeningSelector>,
    symmetry_tol_m: f64,
    zone_scale: f64,
) -> Result<MouthOpening, Error> {
    let loops = boundary_loops(&face.positions, &face.indices);
    let require_mirror = selector.and_then(|s| s.mirror);

    if let Some(sel) = selector {
        if sel.upper.is_some() ^ sel.lower.is_some() {
            return Err(input(
                "opening selector requires both 'upper' and 'lower' edge region names when specifying lip chains",
            ));
        }
        if let (Some(u_name), Some(l_name)) = (&sel.upper, &sel.lower) {
            let upper = lip_chain(face, u_name)?;
            let lower = lip_chain(face, l_name)?;
            return validate_and_build(face, upper, lower, symmetry_tol_m, require_mirror, zone_scale);
        }
        if let Some(name) = &sel.cavity_region {
            let ring = cavity_ring(face, name.strip_prefix("region/").unwrap_or(name))?;
            let (upper, lower) = split_at_extremes(face, &ring)?;
            return validate_and_build(face, upper, lower, symmetry_tol_m, require_mirror, zone_scale);
        }
        if let Some(loop_name) = &sel.edge_region {
            let attr = edge_region_attr(face, loop_name)
                .ok_or_else(|| input(format!("missing edge region {loop_name:?} on head.face")))?;
            let ring = trace_closed_loop(&active_edges(face, attr)?, loop_name)?;
            let (upper, lower) = split_at_extremes(face, &ring)?;
            return validate_and_build(face, upper, lower, symmetry_tol_m, require_mirror, zone_scale);
        }
        if let Some([c0, c1]) = &sel.corners {
            let (upper, lower) = from_corner_landmarks(face, &loops, c0, c1)?;
            return validate_and_build(face, upper, lower, symmetry_tol_m, require_mirror, zone_scale);
        }
    }

    // Auto-detect order:
    // 1. Explicit edge regions `region/mouth.upper` and `region/mouth.lower`
    if let (Some(u_attr), Some(l_attr)) = (
        edge_region_attr(face, "mouth.upper"),
        edge_region_attr(face, "mouth.lower"),
    ) {
        let upper = trace_open_chain(face, &active_edges(face, u_attr)?, "mouth.upper")?;
        let lower = trace_open_chain(face, &active_edges(face, l_attr)?, "mouth.lower")?;
        return validate_and_build(face, upper, lower, symmetry_tol_m, require_mirror, zone_scale);
    }

    // 2. Combined edge region `region/mouth_rim`
    if let Some(attr) = edge_region_attr(face, "mouth_rim") {
        let ring = trace_closed_loop(&active_edges(face, attr)?, "mouth_rim")?;
        let (upper, lower) = split_at_extremes(face, &ring)?;
        return validate_and_build(face, upper, lower, symmetry_tol_m, require_mirror, zone_scale);
    }

    // 3. Corner landmarks: `mouth.R` + `mouth.L` or `mouth.corner.R` + `mouth.corner.L`
    for (r_key, l_key) in [("mouth.R", "mouth.L"), ("mouth.corner.R", "mouth.corner.L")] {
        if face.landmarks.contains_key(r_key) && face.landmarks.contains_key(l_key) {
            let (upper, lower) = from_corner_landmarks(face, &loops, r_key, l_key)?;
            return validate_and_build(face, upper, lower, symmetry_tol_m, require_mirror, zone_scale);
        }
    }

    // 4. Numbered landmark chains `mouth.upper.00..` and `mouth.lower.00..`
    if let Some((upper, lower)) = from_numbered_landmarks(face, &loops)? {
        return validate_and_build(face, upper, lower, symmetry_tol_m, require_mirror, zone_scale);
    }

    Err(input(
        "could not locate a mouth opening on head.face; set landmarks mouth.R and mouth.L on the open mouth boundary, \
         or tag edge regions region/mouth.upper and region/mouth.lower (or region/mouth_rim)",
    ))
}

/// Tag `mouth.upper.00..`, `mouth.lower.00..`, `mouth.R`, `mouth.L` landmarks and `edge["region/mouth.upper"]` /
/// `edge["region/mouth.lower"]` on `face`.
pub fn tag_curves(face: &mut Mesh, opening: &MouthOpening) {
    let mut first = HashMap::new();
    for (face_row, tri) in (0_u32..).zip(face.indices.iter()) {
        for (corner, &v) in tri.iter().enumerate() {
            first.entry(v as usize).or_insert((face_row, corner));
        }
    }
    let anchor_for = |v: usize| -> Option<Anchor> {
        let &(face_row, corner) = first.get(&v)?;
        let mut barycentric = [0.0_f32; 3];
        barycentric[corner] = 1.0;
        Some(Anchor {
            face: face_row,
            barycentric,
        })
    };
    for (edge, ids) in [("upper", &opening.upper), ("lower", &opening.lower)] {
        let stem = format!("mouth.{edge}.");
        face.landmarks.retain(|key, _| {
            !key.strip_prefix(&stem)
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        });
        for (i, &v) in ids.iter().enumerate() {
            if let Some(anchor) = anchor_for(v) {
                face.landmarks.insert(format!("{stem}{i:02}"), anchor);
            }
        }
    }
    if let Some(anchor) = anchor_for(opening.right_corner()) {
        face.landmarks.entry("mouth.R".to_owned()).or_insert(anchor);
    }
    if let Some(anchor) = anchor_for(opening.left_corner()) {
        face.landmarks.entry("mouth.L".to_owned()).or_insert(anchor);
    }

    // Tag `edge["region/mouth.upper"]` and `edge["region/mouth.lower"]` safely without breaking existing edge tables.
    let keys = face.point_keys();
    let chain_edges = |ids: &[usize]| -> Vec<[u64; 2]> {
        ids.windows(2)
            .map(|pair| {
                let (a, b) = (keys[pair[0]], keys[pair[1]]);
                if a <= b { [a, b] } else { [b, a] }
            })
            .collect()
    };
    let upper_edges = chain_edges(&opening.upper);
    let lower_edges = chain_edges(&opening.lower);

    // If `edge/point` already exists on the mesh, ensure all lip edges are included in its edge list so unpacking
    // finds every tagged lip edge.
    if let Some(point_edge_attr) = face.column_mut(Level::Edge, "point")
        && let Some(existing_edges) = point_edge_attr.edges.as_ref()
    {
        let mut edge_set: BTreeSet<[u64; 2]> = existing_edges
            .iter()
            .map(|&[a, b]| if a <= b { [a, b] } else { [b, a] })
            .collect();
        let mut appended = Vec::new();
        for &e in upper_edges.iter().chain(lower_edges.iter()) {
            if edge_set.insert(e) {
                appended.push(e);
            }
        }
        if !appended.is_empty() {
            let mut all_edges = existing_edges.to_vec();
            all_edges.extend_from_slice(&appended);
            point_edge_attr.edges = Some(all_edges.into());
            let width = point_edge_attr.width;
            match &mut point_edge_attr.values {
                Values::I32(vals) => {
                    let mut v = vals.to_vec();
                    v.extend(std::iter::repeat_n(0_i32, appended.len() * width));
                    *vals = v.into();
                }
                Values::F32(vals) => {
                    let mut v = vals.to_vec();
                    v.extend(std::iter::repeat_n(0.0_f32, appended.len() * width));
                    *vals = v.into();
                }
            }
        }
    }

    for (name, edges) in [("region/mouth.upper", upper_edges), ("region/mouth.lower", lower_edges)] {
        let count = edges.len();
        insert_column(
            &mut face.attributes,
            name,
            Attribute {
                level: Level::Edge,
                carry: Carry::EdgeSplit,
                width: 1,
                values: Values::I32(vec![1_i32; count].into()),
                edges: Some(edges.into()),
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_corners_mesh() -> Mesh {
        let positions = vec![
            [-0.02, 0.0, 0.06],
            [0.0, 0.01, 0.06],
            [0.02, 0.0, 0.06],
            [0.0, -0.01, 0.06],
        ];
        let indices = vec![[0, 1, 2], [0, 2, 3]];
        let mut landmarks = BTreeMap::new();
        landmarks.insert(
            "mouth.R".to_owned(),
            Anchor {
                face: 0,
                barycentric: [1.0, 0.0, 0.0],
            },
        );
        landmarks.insert(
            "mouth.L".to_owned(),
            Anchor {
                face: 0,
                barycentric: [0.0, 0.0, 1.0],
            },
        );
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            landmarks,
            ..Mesh::default()
        }
    }

    #[test]
    fn from_corner_landmarks_rejects_ambiguous_open_boundary_loops() {
        let face = minimal_corners_mesh();
        let loops = vec![vec![0, 1, 2, 3], vec![0, 3, 2, 1]];
        let err =
            from_corner_landmarks(&face, &loops, "mouth.R", "mouth.L").expect_err("ambiguous open loops must fail");
        assert!(
            err.to_string().contains("single open boundary loop"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn cavity_ring_and_seam_scan_reject_out_of_range_region_rows_without_panicking() {
        let mut face = minimal_corners_mesh();
        face.regions.insert("bad".to_owned(), vec![99_u32].into());
        let err = cavity_ring(&face, "bad").expect_err("out-of-range row must error");
        assert!(err.to_string().contains("out-of-range face 99"), "unexpected: {err}");
        let err =
            from_corner_landmarks(&face, &[], "mouth.R", "mouth.L").expect_err("no valid seam must error cleanly");
        assert!(err.to_string().contains("found 0 seams"), "unexpected: {err}");
    }
}
