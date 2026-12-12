use rayon::prelude::*;

pub const NONE: u32 = u32::MAX;
const BAND_ROWS: usize = 16;
const EDGE_TOLERANCE: f64 = 1e-9;

#[derive(Clone, Copy, Debug)]
pub struct Triangle {
    pub id: u32,
    pub xy: [[f32; 2]; 3],
    pub value: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

pub struct Buffers {
    pub depth: Vec<f32>,
    pub id: Vec<u32>,
}

fn edge(a: [f32; 2], b: [f32; 2], p: [f64; 2]) -> f64 {
    let (a, b) = (a.map(f64::from), b.map(f64::from));
    (b[1] - a[1]).mul_add(-(p[0] - a[0]), (b[0] - a[0]) * (p[1] - a[1]))
}

fn span(low: f32, high: f32, start: u32, count: u32) -> std::ops::Range<u32> {
    let first = (f64::from(low) - 0.5).ceil().max(f64::from(start));
    let last = (f64::from(high) - 0.5).floor().min(f64::from(start + count) - 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    if first > last {
        0..0
    } else {
        first as u32..last as u32 + 1
    }
}

pub fn rasterize(triangles: &[Triangle], window: Window, perspective: bool) -> Buffers {
    let width = window.width as usize;
    let total = width * window.height as usize;
    let mut buffers = Buffers {
        depth: vec![f32::INFINITY; total],
        id: vec![NONE; total],
    };
    buffers
        .depth
        .par_chunks_mut(width * BAND_ROWS)
        .zip(buffers.id.par_chunks_mut(width * BAND_ROWS))
        .enumerate()
        .for_each(|(band, (depth, id))| {
            let top = window.y + u32::try_from(band * BAND_ROWS).expect("rows fit");
            let rows = u32::try_from(depth.len() / width).expect("rows fit");
            for triangle in triangles {
                let [a, b, c] = triangle.xy;
                let area = edge(a, b, c.map(f64::from));
                if area == 0.0 {
                    continue;
                }
                let ys = span(a[1].min(b[1]).min(c[1]), a[1].max(b[1]).max(c[1]), top, rows);
                let xs = span(
                    a[0].min(b[0]).min(c[0]),
                    a[0].max(b[0]).max(c[0]),
                    window.x,
                    window.width,
                );
                for y in ys {
                    for x in xs.clone() {
                        let p = [f64::from(x) + 0.5, f64::from(y) + 0.5];
                        let weights = [edge(b, c, p) / area, edge(c, a, p) / area, edge(a, b, p) / area];
                        if weights.iter().any(|&weight| weight < -EDGE_TOLERANCE) {
                            continue;
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let blended: f32 = weights
                            .iter()
                            .zip(triangle.value)
                            .map(|(&weight, depth)| weight as f32 * depth)
                            .sum();
                        let depth_here = if perspective { blended.recip() } else { blended };
                        let slot = (y - top) as usize * width + (x - window.x) as usize;
                        if depth_here < depth[slot] {
                            depth[slot] = depth_here;
                            id[slot] = triangle.id;
                        }
                    }
                }
            }
        });
    buffers
}
