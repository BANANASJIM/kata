//! Caps (inside vertices with three faces, a triangle split at a middle point) opened by geometry-central's edge
//! flip, which rewires two faces without adding or removing any.

use std::ffi::c_char;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawCap {
    centre: u32,
    outcome: i32,
    removed: [u32; 2],
    added: [u32; 2],
    faces: [u32; 2],
}

unsafe extern "C" {
    fn kata_flip_caps(
        xyz: *const f64,
        vertices: usize,
        triangles: *const u32,
        faces: usize,
        out_triangles: *mut u32,
        caps: *mut RawCap,
        capacity: usize,
        error: *mut c_char,
        error_length: usize,
    ) -> i64;
}

/// What happened to one cap, by vertex and face number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cap {
    /// One of its outer edges was flipped from `removed` to `added`; `faces` now lie on either side of it.
    Flipped {
        centre: u32,
        removed: [u32; 2],
        added: [u32; 2],
        faces: [u32; 2],
    },
    /// An earlier flip already gave it a fourth face.
    Opened { centre: u32 },
    /// Every outer edge is on the boundary or its flip would duplicate an edge.
    Kept { centre: u32 },
}

/// The triangles after the flips (same faces in the same order) and what happened to each cap.
pub struct Flipped {
    pub triangles: Vec<[u32; 3]>,
    pub caps: Vec<Cap>,
}

/// Flips one outer edge of each cap: the one whose new faces have the largest smallest angle, never a boundary
/// edge. Every vertex must be used by a triangle; the mesh must be manifold.
pub fn flip_caps(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Result<Flipped, String> {
    let mut out = vec![[0_u32; 3]; triangles.len()];
    let mut caps = vec![RawCap::default(); positions.len()];
    let mut error = [0 as c_char; 256];
    // SAFETY: every slice outlives the call and its length is passed; `out` holds three values per triangle, `caps`
    // one record per vertex (no more caps than vertices), and the error buffer is written with a terminating zero.
    let found = unsafe {
        kata_flip_caps(
            positions.as_flattened().as_ptr(),
            positions.len(),
            triangles.as_flattened().as_ptr(),
            triangles.len(),
            out.as_flattened_mut().as_mut_ptr(),
            caps.as_mut_ptr(),
            caps.len(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    let found = usize::try_from(found).map_err(|_| crate::message(&error))?;
    let caps = caps[..found]
        .iter()
        .map(|c| match c.outcome {
            1 => Cap::Flipped {
                centre: c.centre,
                removed: c.removed,
                added: c.added,
                faces: c.faces,
            },
            2 => Cap::Opened { centre: c.centre },
            _ => Cap::Kept { centre: c.centre },
        })
        .collect();
    Ok(Flipped { triangles: out, caps })
}

#[cfg(test)]
mod tests {
    use super::{Cap, flip_caps};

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
        let [
            Cap::Flipped {
                centre,
                removed,
                added,
                faces,
            },
        ] = flipped.caps.as_slice()
        else {
            panic!("one flipped cap, got {:?}", flipped.caps);
        };
        assert_eq!(*centre, 4);
        let sorted = |mut e: [u32; 2]| {
            e.sort_unstable();
            e
        };
        assert_eq!(sorted(*removed), [0, 2], "the only outer edge inside the square");
        assert_eq!(sorted(*added), [3, 4]);
        let mut faces = *faces;
        faces.sort_unstable();
        assert_eq!(faces, [2, 3]);
        let set = |t: [u32; 3]| {
            let mut t = t;
            t.sort_unstable();
            t
        };
        let mut after: Vec<[u32; 3]> = flipped.triangles.iter().copied().map(set).collect();
        after[2..].sort_unstable();
        assert_eq!(after, [[0, 1, 4], [1, 2, 4], [0, 3, 4], [2, 3, 4]]);
    }
}
