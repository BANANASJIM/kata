//! The regular quad grid of a surface: which vertices make its rows, from the side its curves start on to the far one.

use std::collections::{BTreeMap, HashMap};

use glam::{DVec3, Vec3};
use kata_lib::mesh::vertex_normals;
use kata_model::Mesh;

struct CanonicalQuads {
    quads: Vec<[usize; 4]>,
    vertex_of: Vec<usize>,
    pos: Vec<DVec3>,
    nrm: Vec<DVec3>,
}

fn canonical_quads(surface: &Mesh) -> Result<CanonicalQuads, String> {
    let polys = surface.polygons();
    if polys.is_empty() {
        return Err("strips need a quad-grid surface".into());
    }
    // By ID and not by position: the two banks of a parting may touch without being joined.
    let keys = surface.point_keys();
    let raw_normals = vertex_normals(&surface.positions, &surface.indices);
    let mut canon_id_of_raw = vec![0_usize; surface.positions.len()];
    let mut canon_pos: Vec<DVec3> = Vec::new();
    let mut canon_nrm_sum: Vec<DVec3> = Vec::new();
    let mut first_to_canon: HashMap<u64, usize> = HashMap::new();
    for (i, &key) in keys.iter().enumerate() {
        let cid = *first_to_canon.entry(key).or_insert_with(|| {
            let id = canon_pos.len();
            canon_pos.push(Vec3::from(surface.positions[i]).as_dvec3());
            canon_nrm_sum.push(DVec3::ZERO);
            id
        });
        canon_id_of_raw[i] = cid;
        canon_nrm_sum[cid] += Vec3::from(raw_normals[i]).as_dvec3();
    }
    let canon_nrm: Vec<DVec3> = canon_nrm_sum
        .into_iter()
        .map(|s| s.try_normalize().unwrap_or(DVec3::Y))
        .collect();

    let mut quads = Vec::with_capacity(polys.len());
    for (qi, poly) in polys.iter().enumerate() {
        if poly.corners.len() != 4 {
            return Err(format!(
                "strips need all-quad faces, and polygon {qi} has {} corners; without `strips`, any surface gives curves",
                poly.corners.len()
            ));
        }
        let q = [
            canon_id_of_raw[poly.corners[0] as usize],
            canon_id_of_raw[poly.corners[1] as usize],
            canon_id_of_raw[poly.corners[2] as usize],
            canon_id_of_raw[poly.corners[3] as usize],
        ];
        if q[0] == q[1] || q[1] == q[2] || q[2] == q[3] || q[3] == q[0] || q[0] == q[2] || q[1] == q[3] {
            return Err(format!("quad {qi} has repeated vertices"));
        }
        quads.push(q);
    }
    Ok(CanonicalQuads {
        quads,
        vertex_of: canon_id_of_raw,
        pos: canon_pos,
        nrm: canon_nrm,
    })
}

fn boundary_cycles(edge_quads: &BTreeMap<[usize; 2], Vec<(usize, usize)>>) -> Result<Vec<Vec<usize>>, String> {
    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (&[a, b], inc) in edge_quads {
        if inc.len() == 1 {
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
    }
    if adj.is_empty() {
        return Err(
            "strips need an open quad-grid surface with a boundary; without `strips`, any surface gives curves".into(),
        );
    }
    if adj.values().any(|nbs| nbs.len() != 2) {
        return Err("strips need a regular quad grid, and its boundary has non-manifold vertices".into());
    }
    let mut visited = BTreeMap::<usize, bool>::new();
    let mut loops = Vec::new();
    for &start in adj.keys() {
        if *visited.get(&start).unwrap_or(&false) {
            continue;
        }
        let mut ring = vec![start];
        visited.insert(start, true);
        let mut prev = start;
        let mut cur = adj[&start][0];
        while cur != start {
            ring.push(cur);
            visited.insert(cur, true);
            let nbs = &adj[&cur];
            let next = if nbs[0] == prev { nbs[1] } else { nbs[0] };
            prev = cur;
            cur = next;
        }
        loops.push(ring);
    }
    Ok(loops)
}

fn opposite_edge(quad: [usize; 4], u: usize, v: usize) -> Result<(usize, usize), String> {
    for k in 0..4 {
        let a = quad[k];
        let b = quad[(k + 1) % 4];
        if a == u && b == v {
            return Ok((quad[(k + 3) % 4], quad[(k + 2) % 4]));
        }
        if a == v && b == u {
            return Ok((quad[(k + 2) % 4], quad[(k + 3) % 4]));
        }
    }
    Err("edge not found in quad".into())
}

/// Points of a regular quad grid.
pub struct QuadGrid {
    /// Points by row, from the root side to the far one, and by column.
    pub grid: Vec<Vec<usize>>,
    pub periodic: bool,
    pub positions: Vec<DVec3>,
    pub normals: Vec<DVec3>,
    /// The point of every vertex of the mesh.
    pub vertex_of: Vec<usize>,
}

fn choose_root_boundary(
    loops: Vec<Vec<usize>>,
    vert_quad_count: &[usize],
    score: &dyn Fn(&[usize]) -> f64,
) -> Result<(Vec<usize>, bool), String> {
    match loops.len() {
        2 => {
            let best = loops
                .into_iter()
                .min_by(|a, b| score(a).total_cmp(&score(b)))
                .expect("2 loops");
            Ok((best, true))
        }
        1 => {
            let ring = &loops[0];
            let corners: Vec<usize> = ring
                .iter()
                .enumerate()
                .filter_map(|(idx, &v)| (vert_quad_count[v] == 1).then_some(idx))
                .collect();
            if corners.len() != 4 {
                return Err(format!(
                    "strips need a regular quad grid, and this sheet has {} corner(s) instead of 4",
                    corners.len()
                ));
            }
            let mut sides = Vec::with_capacity(4);
            for s in 0..4 {
                let start = corners[s];
                let end = corners[(s + 1) % 4];
                let mut side = Vec::new();
                let mut idx = start;
                loop {
                    side.push(ring[idx]);
                    if idx == end {
                        break;
                    }
                    idx = (idx + 1) % ring.len();
                }
                sides.push(side);
            }
            let best = sides
                .into_iter()
                .min_by(|a, b| score(a).total_cmp(&score(b)))
                .expect("4 sides");
            Ok((best, false))
        }
        n => Err(format!(
            "strips need a regular quad grid with 1 or 2 boundary loops, and this surface has {n}"
        )),
    }
}

impl QuadGrid {
    /// Walks the quads of `surface` from the side whose vertices `score` lowest. It is given the points of one side,
    /// all positions and the point of every mesh vertex.
    #[allow(clippy::too_many_lines)]
    pub fn new(surface: &Mesh, score: impl Fn(&[usize], &[DVec3], &[usize]) -> f64) -> Result<Self, String> {
        let CanonicalQuads {
            quads,
            vertex_of,
            pos,
            nrm,
        } = canonical_quads(surface)?;
        let mut edge_quads: BTreeMap<[usize; 2], Vec<(usize, usize)>> = BTreeMap::new();
        let mut vert_quad_count = vec![0_usize; pos.len()];
        for (qi, &q) in quads.iter().enumerate() {
            for k in 0..4 {
                vert_quad_count[q[k]] += 1;
                let a = q[k];
                let b = q[(k + 1) % 4];
                let key = [a.min(b), a.max(b)];
                let entry = edge_quads.entry(key).or_default();
                entry.push((qi, k));
                if entry.len() > 2 {
                    return Err("quad surface is non-manifold along an edge".into());
                }
            }
        }

        let loops = boundary_cycles(&edge_quads)?;
        let (root_chain, periodic_u) =
            choose_root_boundary(loops, &vert_quad_count, &|chain| score(chain, &pos, &vertex_of))?;
        let n_u = root_chain.len();
        let n_strips = if periodic_u { n_u } else { n_u - 1 };
        let mut visited_quads = vec![false; quads.len()];
        let mut strip_rows: Vec<Vec<(usize, usize)>> = Vec::with_capacity(n_strips);

        for s in 0..n_strips {
            let mut u = root_chain[s];
            let mut v = root_chain[(s + 1) % n_u];
            let mut rows = vec![(u, v)];
            let key = [u.min(v), u.max(v)];
            let mut cur_q = edge_quads
                .get(&key)
                .and_then(|inc| (inc.len() == 1).then_some(inc[0].0))
                .ok_or_else(|| "root boundary edge is not a boundary edge".to_owned())?;
            loop {
                if visited_quads[cur_q] {
                    return Err("strips need a regular quad grid, and a walk along its quads meets itself".into());
                }
                visited_quads[cur_q] = true;
                let (nu, nv) = opposite_edge(quads[cur_q], u, v)?;
                rows.push((nu, nv));
                let next_key = [nu.min(nv), nu.max(nv)];
                let inc = &edge_quads[&next_key];
                if inc.len() == 1 {
                    break;
                }
                cur_q = if inc[0].0 == cur_q { inc[1].0 } else { inc[0].0 };
                u = nu;
                v = nv;
            }
            strip_rows.push(rows);
        }

        if visited_quads.iter().any(|&v| !v) {
            return Err("strips need one regular quad grid, and this surface is not".into());
        }
        let n_v = strip_rows[0].len();
        if strip_rows.iter().any(|r| r.len() != n_v) {
            return Err("strips need a regular quad grid, and its columns differ in length".into());
        }

        // Verify adjacent strips agree along shared lateral seams at every row.
        for r in 0..n_v {
            for s in 0..n_strips {
                if s + 1 < n_strips && strip_rows[s][r].1 != strip_rows[s + 1][r].0 {
                    return Err(
                        "strips need a regular quad grid, and neighboring columns do not share their vertices".into(),
                    );
                }
            }
            if periodic_u && strip_rows[n_strips - 1][r].1 != strip_rows[0][r].0 {
                return Err("strips need a regular quad grid, and this one does not close at its seam".into());
            }
        }

        let mut grid = vec![vec![0_usize; n_u]; n_v];
        for r in 0..n_v {
            for s in 0..n_strips {
                grid[r][s] = strip_rows[s][r].0;
            }
            if !periodic_u {
                grid[r][n_u - 1] = strip_rows[n_strips - 1][r].1;
            }
        }

        Ok(Self {
            grid,
            periodic: periodic_u,
            positions: pos,
            normals: nrm,
            vertex_of,
        })
    }
}
