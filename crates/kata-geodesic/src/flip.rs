//! Caps (inside vertices with three faces, a triangle split at a middle point) opened by geometry-central's edge
//! flip, which rewires two faces without adding or removing any.

use std::collections::HashMap;
use std::ffi::c_char;

#[repr(C)]
struct RawFlips {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn kata_flip_caps(
        xyz: *const f64,
        vertices: usize,
        triangles: *const u32,
        faces: usize,
        out_triangles: *mut u32,
        error: *mut c_char,
        error_length: usize,
    ) -> *mut RawFlips;
    fn kata_flips_data(flips: *const RawFlips, which: i32, count: *mut usize) -> *const u32;
    fn kata_flips_free(flips: *mut RawFlips);
}

/// One flip, by vertex and face number: cap `cap` lost the edge `removed`, which became `added`, with `faces` on
/// either side of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flip {
    pub cap: u32,
    pub removed: [u32; 2],
    pub added: [u32; 2],
    pub faces: [u32; 2],
}

/// The triangles after the flips (same faces in the same order), the flips in order, the caps at the start and the
/// caps left at the end.
pub struct Flipped {
    pub triangles: Vec<[u32; 3]>,
    pub flips: Vec<Flip>,
    pub found: Vec<u32>,
    pub left: Vec<u32>,
}

#[derive(Default)]
struct EdgeFaces {
    fwd_count: usize,
    rev_count: usize,
    fwd_opp: u32,
    rev_opp: u32,
}

impl EdgeFaces {
    const fn total(&self) -> usize {
        self.fwd_count + self.rev_count
    }
}

fn next_out_at_vertex(edges: &HashMap<(u32, u32), EdgeFaces>, incoming: u32, vertex: u32) -> Option<u32> {
    if incoming < vertex {
        let edge = edges.get(&(incoming, vertex))?;
        (edge.fwd_count == 1).then_some(edge.fwd_opp)
    } else {
        let edge = edges.get(&(vertex, incoming))?;
        (edge.rev_count == 1).then_some(edge.rev_opp)
    }
}

fn point_id(point_ids: Option<&[u64]>, row: usize) -> u64 {
    point_ids.and_then(|ids| ids.get(row).copied()).unwrap_or(row as u64)
}

fn face_id(face_ids: Option<&[u64]>, row: usize) -> u64 {
    face_ids.and_then(|ids| ids.get(row).copied()).unwrap_or(row as u64)
}

fn validate_vertex_fans(
    edges: &HashMap<(u32, u32), EdgeFaces>,
    face_count: &[usize],
    triangles: &[[u32; 3]],
    point_ids: Option<&[u64]>,
) -> Result<(), String> {
    // Prefer a boundary incoming half-edge as the fan start; otherwise any incoming half-edge starts the cycle.
    let mut start_in = vec![(0_u32, false); face_count.len()];
    for &[a, b, c] in triangles {
        for (u, v) in [(c, a), (a, b), (b, c)] {
            let slot = &mut start_in[v as usize];
            if !slot.1 {
                let key = if u < v { (u, v) } else { (v, u) };
                let is_boundary = edges.get(&key).is_some_and(|e| e.total() == 1);
                *slot = (u, is_boundary);
            }
        }
    }

    for ((v, &expected), &(start, _)) in (0_u32..=u32::MAX).zip(face_count).zip(&start_in) {
        let mut visited = 0_usize;
        let mut curr = start;
        while let Some(next) = next_out_at_vertex(edges, curr, v) {
            visited += 1;
            if next == start || visited > expected {
                break;
            }
            curr = next;
        }
        if visited != expected {
            let pid = point_id(point_ids, v as usize);
            return Err(format!(
                "flip_caps: non-manifold point {pid} (incident faces do not form a single edge-connected fan: \
                 visited {visited} of {expected} faces); split the pinch or separate loose pieces with \
                 mesh.extract_faces(geometry, pieces=...)"
            ));
        }
    }

    Ok(())
}

fn validate_manifold_mesh(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    point_ids: Option<&[u64]>,
    face_ids: Option<&[u64]>,
) -> Result<(), String> {
    let n_vertices = positions.len();
    for (v, p) in positions.iter().enumerate() {
        if !p.iter().all(|c| c.is_finite()) {
            let pid = point_id(point_ids, v);
            return Err(format!(
                "flip_caps: point {pid} has non-finite position {p:?}; fix NaN/Inf coordinates before calling flip_caps"
            ));
        }
    }

    let mut face_count = vec![0_usize; n_vertices];
    let mut edges: HashMap<(u32, u32), EdgeFaces> = HashMap::with_capacity(triangles.len().saturating_mul(3) / 2);

    for (face, &[a, b, c]) in triangles.iter().enumerate() {
        let fid = face_id(face_ids, face);
        for v in [a, b, c] {
            if (v as usize) >= n_vertices {
                return Err(format!(
                    "flip_caps: face {fid} references out-of-range vertex {v} (mesh has {n_vertices} points); \
                     rebuild valid polygon connectivity"
                ));
            }
        }
        if a == b || b == c || c == a {
            let ids = [a, b, c].map(|v| point_id(point_ids, v as usize));
            return Err(format!(
                "flip_caps: face {fid} is degenerate with repeated point in {ids:?}; \
                 remove degenerate faces with mesh.extract_faces"
            ));
        }
        for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
            face_count[u as usize] += 1;
            if u < v {
                let entry = edges.entry((u, v)).or_default();
                entry.fwd_count += 1;
                entry.fwd_opp = opp;
            } else {
                let entry = edges.entry((v, u)).or_default();
                entry.rev_count += 1;
                entry.rev_opp = opp;
            }
        }
    }

    let mut unreferenced = 0_usize;
    let mut first_unreferenced = None;
    for (v, &count) in face_count.iter().enumerate() {
        if count == 0 {
            unreferenced += 1;
            if first_unreferenced.is_none() {
                first_unreferenced = Some(v);
            }
        }
    }
    if let Some(first) = first_unreferenced {
        let noun = if unreferenced == 1 { "point" } else { "points" };
        let pid = point_id(point_ids, first);
        return Err(format!(
            "flip_caps: {unreferenced} unreferenced {noun} (first: point {pid}); \
             compact unused points with mesh.extract_faces(geometry, faces=geometry.face['id'])"
        ));
    }

    if let Some(((lo, hi), count)) = edges
        .iter()
        .filter_map(|(&edge, info)| (info.total() > 2).then_some((edge, info.total())))
        .min_by_key(|&(edge, _)| edge)
    {
        let p_lo = point_id(point_ids, lo as usize);
        let p_hi = point_id(point_ids, hi as usize);
        return Err(format!(
            "flip_caps: non-manifold edge ({p_lo}, {p_hi}) shared by {count} faces (>2); \
             separate overlapping sheets or remove extra faces with mesh.extract_faces"
        ));
    }

    if let Some((u, v)) = edges
        .iter()
        .filter_map(|(&(lo, hi), info)| {
            if info.fwd_count > 1 {
                Some((lo, hi))
            } else if info.rev_count > 1 {
                Some((hi, lo))
            } else {
                None
            }
        })
        .min()
    {
        let pu = point_id(point_ids, u as usize);
        let pv = point_id(point_ids, v as usize);
        return Err(format!(
            "flip_caps: inconsistent winding or duplicate face on edge ({pu}, {pv}); \
             align face orientations with mesh.flip_faces or remove duplicate faces"
        ));
    }

    validate_vertex_fans(&edges, &face_count, triangles, point_ids)
}

/// Flips outer edges of caps in rounds until none is left or the caps left repeat.
///
/// A cap takes the flip that leaves no inside end with three faces if it can, then the one whose new faces have the largest smallest angle,
/// then the lowest edge number; never a boundary edge, a flip that would repeat an edge, one that turns a new face
/// against the old pair or one that folds the new edge past a right angle. Faces are judged on `positions`. Every
/// vertex must be used by a triangle; the mesh must be manifold.
pub fn flip_caps(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Result<Flipped, String> {
    flip_caps_with_ids(positions, triangles, None, None)
}

/// Same as [`flip_caps`], reporting stable `point_ids` and `face_ids` in validation errors when provided.
pub fn flip_caps_with_ids(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    point_ids: Option<&[u64]>,
    face_ids: Option<&[u64]>,
) -> Result<Flipped, String> {
    if triangles.is_empty() {
        return Ok(Flipped {
            triangles: vec![],
            flips: vec![],
            found: vec![],
            left: vec![],
        });
    }
    validate_manifold_mesh(positions, triangles, point_ids, face_ids)?;
    let mut out = vec![[0_u32; 3]; triangles.len()];
    let mut error = [0 as c_char; 256];
    // SAFETY: every slice outlives the call and its length is passed; `out` holds three values per triangle and the
    // error buffer is written with a terminating zero.
    let raw = unsafe {
        kata_flip_caps(
            positions.as_flattened().as_ptr(),
            positions.len(),
            triangles.as_flattened().as_ptr(),
            triangles.len(),
            out.as_flattened_mut().as_mut_ptr(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if raw.is_null() {
        return Err(crate::message(&error));
    }
    let data = |which: i32| {
        let mut count = 0;
        // SAFETY: `raw` is alive until freed below, and the shim returns `count` values at the pointer.
        unsafe {
            let at = kata_flips_data(raw, which, &raw mut count);
            if count == 0 {
                vec![]
            } else {
                std::slice::from_raw_parts(at, count).to_vec()
            }
        }
    };
    let (flips, found, left) = (data(0), data(1), data(2));
    // SAFETY: `raw` came from kata_flip_caps and is freed once, after its data was copied.
    unsafe { kata_flips_free(raw) };
    let flips = flips
        .as_chunks::<7>()
        .0
        .iter()
        .map(|&[cap, a, b, c, d, e, f]| Flip {
            cap,
            removed: [a, b],
            added: [c, d],
            faces: [e, f],
        })
        .collect();
    Ok(Flipped {
        triangles: out,
        flips,
        found,
        left,
    })
}

#[cfg(test)]
mod tests {
    use super::{flip_caps, flip_caps_with_ids};

    fn sorted<const N: usize>(mut t: [u32; N]) -> [u32; N] {
        t.sort_unstable();
        t
    }

    #[test]
    fn a_split_triangle_flips_one_outer_edge_and_keeps_its_points() {
        // A square of two triangles with the first split at its middle point 4.
        let points = [
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 1., 0.],
            [2. / 3., 1. / 3., 0.],
        ];
        let split = [[0, 1, 4], [1, 2, 4], [2, 0, 4], [0, 2, 3]];
        let flipped = flip_caps(&points, &split).expect("a manifold mesh");
        let [flip] = flipped.flips.as_slice() else {
            panic!("one flip, got {:?}", flipped.flips);
        };
        assert_eq!(flip.cap, 4);
        assert_eq!(sorted(flip.removed), [0, 2], "the only outer edge inside the square");
        assert_eq!(sorted(flip.added), [3, 4]);
        assert_eq!(sorted(flip.faces), [2, 3]);
        assert_eq!((flipped.found, flipped.left), (vec![4], vec![]));
        let mut after: Vec<[u32; 3]> = flipped.triangles.into_iter().map(sorted).collect();
        after[2..].sort_unstable();
        assert_eq!(after, [[0, 1, 4], [1, 2, 4], [0, 3, 4], [2, 3, 4]]);
    }

    #[test]
    fn a_flip_that_would_fold_a_face_over_is_left_undone() {
        // Cap 3 in triangle 0 1 2, whose other sides are boundary; across 0-1, point 4 makes the quad 3 0 4 1 concave.
        let points = [
            [0., 0., 0.],
            [1., 0., 0.],
            [0.5, 1., 0.],
            [0.5, 0.3, 0.],
            [2., -0.1, 0.],
        ];
        let faces = [[0, 1, 3], [1, 2, 3], [2, 0, 3], [1, 0, 4]];
        let flipped = flip_caps(&points, &faces).expect("a manifold mesh");
        assert!(flipped.flips.is_empty(), "{:?}", flipped.flips);
        assert_eq!(flipped.left, [3]);
        let same: Vec<[u32; 3]> = flipped.triangles.into_iter().map(sorted).collect();
        assert_eq!(same, faces.map(sorted));
    }

    fn expect_err(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> String {
        flip_caps(positions, triangles)
            .err()
            .expect("expected validation error")
    }

    #[test]
    fn empty_mesh_is_a_clean_noop() {
        let flipped = flip_caps(&[], &[]).expect("empty mesh succeeds");
        assert_eq!(
            (flipped.triangles, flipped.flips, flipped.found, flipped.left),
            (vec![], vec![], vec![], vec![])
        );
    }

    #[test]
    fn vertices_with_zero_triangles_is_a_clean_noop() {
        let flipped = flip_caps(&[[0., 0., 0.]], &[]).expect("zero triangles succeeds");
        assert_eq!(
            (flipped.triangles, flipped.flips, flipped.found, flipped.left),
            (vec![], vec![], vec![], vec![])
        );
    }

    #[test]
    fn out_of_range_vertex_index_is_rejected() {
        let points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        let err = expect_err(&points, &[[0, 1, 3]]);
        assert!(err.contains("vertex 3") && err.contains("out-of-range"), "{err}");

        let err_empty = expect_err(&[], &[[0, 1, 2]]);
        assert!(err_empty.contains("out-of-range"), "{err_empty}");
    }

    #[test]
    fn degenerate_triangle_is_rejected() {
        let points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        for tri in [[0, 0, 1], [0, 1, 1], [1, 0, 1]] {
            let err = expect_err(&points, &[tri]);
            assert!(err.contains("degenerate"), "{err}");
        }
    }

    #[test]
    fn unreferenced_vertex_is_rejected() {
        // Middle unreferenced vertex (vertex 1).
        let points = [[0., 0., 0.], [9., 9., 9.], [1., 0., 0.], [0., 1., 0.]];
        let err = expect_err(&points, &[[0, 2, 3]]);
        assert!(
            err.contains("1 unreferenced point") && err.contains("point 1") && err.contains("extract_faces"),
            "{err}"
        );

        // Multiple unreferenced vertices (vertices 0 and 4).
        let points5 = [[9., 9., 9.], [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [8., 8., 8.]];
        let err_multi = expect_err(&points5, &[[1, 2, 3]]);
        assert!(
            err_multi.contains("2 unreferenced points") && err_multi.contains("point 0"),
            "{err_multi}"
        );
    }

    #[test]
    fn non_manifold_edge_is_rejected() {
        let points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [0., 0., 1.]];
        // Mixed winding on shared edge (0, 1).
        let err_mixed = expect_err(&points, &[[0, 1, 2], [1, 0, 3], [0, 1, 4]]);
        assert!(
            err_mixed.contains("non-manifold edge (0, 1)") && err_mixed.contains("3 faces"),
            "{err_mixed}"
        );

        // Same winding on all three faces sharing edge (0, 1).
        let err_same = expect_err(&points, &[[0, 1, 2], [0, 1, 3], [0, 1, 4]]);
        assert!(
            err_same.contains("non-manifold edge (0, 1)") && err_same.contains("3 faces"),
            "{err_same}"
        );
    }

    #[test]
    fn inconsistent_winding_and_duplicate_face_are_rejected() {
        let points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.]];
        let err = expect_err(&points, &[[0, 1, 2], [0, 1, 3]]);
        assert!(
            err.contains("inconsistent winding") && err.contains("(0, 1)") && err.contains("flip_faces"),
            "{err}"
        );

        let err_dup = expect_err(&points[..3], &[[0, 1, 2], [0, 1, 2]]);
        assert!(err_dup.contains("inconsistent winding or duplicate face"), "{err_dup}");
    }

    #[test]
    fn bowtie_vertex_is_rejected() {
        let points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0., -1., 0.]];
        let err = expect_err(&points, &[[0, 1, 2], [0, 3, 4]]);
        assert!(err.contains("non-manifold point 0"), "{err}");
    }

    #[test]
    fn hourglass_pinch_vertex_is_rejected() {
        // Two closed tetrahedra sharing only vertex 0.
        let points = [
            [0., 0., 0.],
            [1., 0., 1.],
            [0., 1., 1.],
            [-1., -1., 1.],
            [1., 0., -1.],
            [0., 1., -1.],
            [-1., -1., -1.],
        ];
        let faces = [
            // Upper tetrahedron (consistently wound).
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 1],
            [1, 3, 2],
            // Lower tetrahedron (consistently wound).
            [0, 4, 5],
            [0, 5, 6],
            [0, 6, 4],
            [4, 6, 5],
        ];
        let err = expect_err(&points, &faces);
        assert!(err.contains("non-manifold point 0"), "{err}");

        // Closed tetrahedron plus a separate boundary triangle touching vertex 0.
        let mixed_points = [
            [0., 0., 0.],
            [1., 0., 1.],
            [0., 1., 1.],
            [-1., -1., 1.],
            [1., 0., -1.],
            [0., 1., -1.],
        ];
        let mixed_faces = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2], [0, 4, 5]];
        let err_mixed = expect_err(&mixed_points, &mixed_faces);
        assert!(err_mixed.contains("non-manifold point 0"), "{err_mixed}");
    }

    #[test]
    fn non_finite_position_is_rejected() {
        let base = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut pts = base;
            pts[1][2] = bad;
            let err = expect_err(&pts, &[[0, 1, 2]]);
            assert!(err.contains("point 1") && err.contains("non-finite"), "{err}");
        }
    }

    #[test]
    fn errors_report_stable_ids_when_supplied() {
        let pts = [[0., 0., 0.], [9., 9., 9.], [1., 0., 0.], [0., 1., 0.]];
        let err = flip_caps_with_ids(&pts, &[[0, 2, 3]], Some(&[100, 200, 300, 400]), Some(&[700]))
            .err()
            .expect("unreferenced error");
        assert!(err.contains("point 200"), "{err}");

        let deg = flip_caps_with_ids(&pts[..3], &[[0, 0, 1]], Some(&[100, 200, 300]), Some(&[777]))
            .err()
            .expect("degenerate error");
        assert!(deg.contains("face 777") && deg.contains("[100, 100, 200]"), "{deg}");
    }

    #[test]
    fn closed_manifold_mesh_passes_validation() {
        // Closed octahedron (every vertex has a closed interior fan of degree 4, no caps).
        let points = [
            [1., 0., 0.],
            [-1., 0., 0.],
            [0., 1., 0.],
            [0., -1., 0.],
            [0., 0., 1.],
            [0., 0., -1.],
        ];
        let faces = [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];
        let flipped = flip_caps(&points, &faces).expect("closed octahedron is manifold");
        assert_eq!((flipped.flips, flipped.found, flipped.left), (vec![], vec![], vec![]));
        assert_eq!(flipped.triangles.len(), faces.len());
    }
}
