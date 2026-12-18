//! Caps (inside vertices with three faces, a triangle split at a middle point) opened by geometry-central's edge
//! flip, which rewires two faces without adding or removing any.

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

/// Flips outer edges of caps in rounds until none is left or the caps left repeat.
///
/// A cap takes the flip that leaves no inside end with three faces if it can, then the one whose new faces have the largest smallest angle,
/// then the lowest edge number; never a boundary edge, a flip that would repeat an edge, one that turns a new face
/// against the old pair or one that folds the new edge past a right angle. Faces are judged on `positions`. Every
/// vertex must be used by a triangle; the mesh must be manifold.
pub fn flip_caps(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Result<Flipped, String> {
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
    use super::flip_caps;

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
}
