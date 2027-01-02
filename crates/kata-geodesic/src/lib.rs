//! geometry-central (vendored in `third_party`, built by `build.rs`) for Kata: straightest paths on a
//! triangle mesh from `traceGeodesic`, and edge flips that open caps ([`flip_caps`]). geometry-central
//! needs a manifold mesh; anything else is refused with its reason.
#![allow(unsafe_code)] // The FFI boundary to the C++ shims; every call is wrapped below.

mod curvature;
mod fields;
mod flip;
mod unwrap;
pub use curvature::{CurvatureResult, surface_curvature};
pub use fields::{
    heat_distance, marching_isolines, nearest_sources, stripe_polylines, tufted_fiedler, vector_heat_field,
};
pub use flip::{Flip, Flipped, flip_caps, flip_caps_with_ids};
pub use unwrap::{IslandUnwrap, UnwrapMethod, unwrap_island};

// Links the C++ standard library, by the name it has on this platform.
use link_cplusplus as _;
use std::ffi::{CStr, c_char};

pub(crate) fn message(error: &[c_char]) -> String {
    // SAFETY: the shims write a zero-terminated message into the buffer.
    unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy().into_owned()
}
use std::ptr::NonNull;

#[repr(C)]
struct Raw {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Default)]
struct RawTrace {
    face: u32,
    bary: [f64; 3],
    point: [f64; 3],
    traced: f64,
    hit_boundary: i32,
    folded: i32,
    fold_from: u32,
    fold_to: u32,
    has_exit: i32,
    exit: [f64; 3],
}

unsafe extern "C" {
    fn kata_geodesic_new(
        xyz: *const f64,
        vertices: usize,
        triangles: *const u32,
        faces: usize,
        error: *mut c_char,
        error_length: usize,
    ) -> *mut Raw;
    fn kata_geodesic_free(surface: *mut Raw);
    fn kata_geodesic_trace(
        surface: *const Raw,
        face: u32,
        bary: *const f64,
        step: *const f64,
        out: *mut RawTrace,
    ) -> i32;
}

/// A manifold triangle mesh ready for tracing.
pub struct Surface(NonNull<Raw>);

/// Where a trace ended.
///
/// The face and its weights, the point, how far it went along the surface, whether it stopped at
/// the boundary, the first fold it walked over as (from, to) faces in the order it crossed them,
/// and the unit direction it arrived in, from its last piece of path.
pub struct Trace {
    pub face: u32,
    pub bary: [f64; 3],
    pub point: [f64; 3],
    pub traced: f64,
    pub hit_boundary: bool,
    pub fold: Option<(u32, u32)>,
    pub exit: Option<[f64; 3]>,
}

impl Surface {
    /// Every vertex must be used by a triangle; the mesh must be manifold.
    pub fn new(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Result<Self, String> {
        let mut error = [0 as c_char; 256];
        // SAFETY: both slices outlive the call, their lengths are passed, and the error buffer is
        // written with a terminating zero within its length.
        let raw = unsafe {
            kata_geodesic_new(
                positions.as_flattened().as_ptr(),
                positions.len(),
                triangles.as_flattened().as_ptr(),
                triangles.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        NonNull::new(raw).map(Self).ok_or_else(|| message(&error))
    }

    /// Walks a barycentric displacement (summing to zero) from `bary` in `face`.
    #[must_use]
    pub fn trace(&self, face: u32, bary: [f64; 3], step: [f64; 3]) -> Option<Trace> {
        let mut out = RawTrace::default();
        // SAFETY: the surface is alive, the arrays hold three values each and `out` is a valid target.
        let status = unsafe { kata_geodesic_trace(self.0.as_ptr(), face, bary.as_ptr(), step.as_ptr(), &raw mut out) };
        (status == 0).then(|| Trace {
            face: out.face,
            bary: out.bary,
            point: out.point,
            traced: out.traced,
            hit_boundary: out.hit_boundary != 0,
            fold: (out.folded != 0).then_some((out.fold_from, out.fold_to)),
            exit: (out.has_exit != 0).then_some(out.exit),
        })
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        // SAFETY: the pointer came from kata_geodesic_new and is freed once.
        unsafe { kata_geodesic_free(self.0.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::Surface;

    // Two triangles making a unit square in z = 0.
    fn square() -> Surface {
        let points = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        Surface::new(&points, &[[0, 1, 2], [0, 2, 3]]).expect("a manifold square")
    }

    #[test]
    fn a_trace_crosses_into_the_next_face() {
        let start = [0.4, 0.5, 0.1];
        let trace = square().trace(0, start, [0.3, -0.7, 0.4]).expect("a trace");
        let [x, y, z] = trace.point;
        assert!(
            z.abs() < 1e-12 && (x - 0.3).abs() < 1e-12 && (y - 0.5).abs() < 1e-12,
            "{x} {y} {z}"
        );
        assert_eq!(trace.face, 1);
        assert!(!trace.hit_boundary);
        let [dx, dy, dz] = trace.exit.expect("a direction");
        assert!((dx + 0.6).abs() < 1e-9 && (dy - 0.8).abs() < 1e-9 && dz.abs() < 1e-12);
    }

    // Two faces folded back on each other along the edge from (0, 0, 0) to (0, 1, 0).
    #[test]
    fn a_fold_is_named_in_the_order_it_is_crossed() {
        let points = [[0., 0., 0.], [0., 1., 0.], [1., 0., 0.], [1., 0., 0.1]];
        let folded = Surface::new(&points, &[[0, 2, 1], [0, 1, 3]]).expect("a manifold fold");
        let there = folded.trace(0, [0.4, 0.4, 0.2], [0.4, -0.8, 0.4]).expect("a trace");
        assert_eq!(there.fold, Some((0, 1)));
        let back = folded.trace(1, [0.4, 0.2, 0.4], [0.4, 0.4, -0.8]).expect("a trace");
        assert_eq!(back.fold, Some((1, 0)));
    }

    #[test]
    fn a_non_manifold_mesh_is_refused() {
        let points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [0., 0., 1.]];
        let fins = [[0, 1, 2], [0, 1, 3], [0, 1, 4]];
        assert!(Surface::new(&points, &fins).is_err());
    }
}
