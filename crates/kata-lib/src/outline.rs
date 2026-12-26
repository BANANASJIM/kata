//! Constrained triangulation of an ordered cut. Keep authored notch
//! indices stable and sample only the interior, never across a dart.
use glam::{DVec2, Vec2};
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};

pub struct Tessellation {
    pub points: Vec<Vec2>,
    pub uv: Vec<Vec2>,
    pub faces: Vec<[u32; 3]>,
}

pub fn triangulate(outline: &[[f32; 2]], [rows, cols]: [u16; 2]) -> Result<Tessellation, String> {
    let n = outline.len();
    if n < 3 || rows < 2 || cols < 2 {
        return Err("give at least three outline points and a 2x2 sampling grid".into());
    }
    let mut points: Vec<_> = outline.iter().copied().map(Vec2::from).collect();
    let min = points.iter().copied().reduce(Vec2::min).expect("nonempty");
    let size = points.iter().copied().reduce(Vec2::max).expect("nonempty") - min;
    if size.min_element() <= 0. {
        return Err("zero width or height in outline".into());
    }
    let step = size / Vec2::new(f32::from(cols - 1), f32::from(rows - 1));
    for y in 1..rows - 1 {
        for x in 1..cols - 1 {
            let p = min + step * Vec2::new(x.into(), y.into());
            if inside(&points[..n], p.as_dvec2(), f64::from(step.min_element()) * 0.5) {
                points.push(p);
            }
        }
    }
    let faces = clockwise_faces(&points, n)?;
    let uv = points.iter().map(|&p| (p - min) / size).collect();
    Ok(Tessellation { points, uv, faces })
}

fn inside(outline: &[Vec2], p: DVec2, margin: f64) -> bool {
    let mut odd = false;
    for i in 0..outline.len() {
        let a = outline[i].as_dvec2();
        let b = outline[(i + 1) % outline.len()].as_dvec2();
        let d = b - a;
        let delta = p - a;
        if margin > 0.
            && (delta - d * (delta.dot(d) / d.length_squared()).clamp(0., 1.)).length_squared() <= margin * margin
        {
            return false;
        }
        if (a.y > p.y) != (b.y > p.y) && delta.x < delta.y * d.x / d.y {
            odd = !odd;
        }
    }
    odd
}

/// The first `n` sites bound the polygon. Any remaining sites are interior samples.
pub(crate) fn clockwise_faces(points: &[Vec2], n: usize) -> Result<Vec<[u32; 3]>, String> {
    let edges: Vec<_> = (0..n).map(|i| [i, (i + 1) % n]).collect();
    u32::try_from(points.len()).map_err(|e| e.to_string())?;
    let sites = points
        .iter()
        .map(|p| Point2::new(f64::from(p.x), f64::from(p.y)))
        .collect();
    let mut conflict = false;
    let mesh = ConstrainedDelaunayTriangulation::<_>::try_bulk_load_cdt(sites, edges, |_| conflict = true)
        .map_err(|e| e.to_string())?;
    if conflict || mesh.num_vertices() != points.len() || mesh.num_constraints() != n {
        return Err("give a simple outline without crossings or repeated points, closure is implicit".into());
    }
    let mut faces = Vec::new();
    for face in mesh.inner_faces() {
        let center = face.center();
        if inside(&points[..n], DVec2::new(center.x, center.y), 0.) {
            let [a, b, c] = face
                .vertices()
                .map(|v| u32::try_from(v.index()).expect("checked site count"));
            faces.push([a, c, b]);
        }
    }
    if faces.len() != 2 * points.len() - 2 - n {
        return Err("outline must enclose one disk".into());
    }
    Ok(faces)
}
