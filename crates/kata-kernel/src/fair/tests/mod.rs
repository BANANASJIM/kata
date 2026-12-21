mod cotangent;
mod uniform;

use std::collections::BTreeMap;

use glam::DVec3;

fn is_zero(delta: [f32; 3]) -> bool {
    delta.iter().all(|&v| v.abs() <= 0.0)
}

fn identity_twins(count: usize) -> Vec<u32> {
    (0..count)
        .map(|i| u32::try_from(i).expect("vertex index fits u32"))
        .collect()
}

fn make_grid(side: u32, spacing: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut positions = Vec::new();
    for y in 0..side {
        for x in 0..side {
            let xf = f32::from(u16::try_from(x).expect("small grid")) * spacing;
            let yf = f32::from(u16::try_from(y).expect("small grid")) * spacing;
            positions.push([xf, yf, 0.0]);
        }
    }
    let mut faces = Vec::new();
    for y in 0..(side - 1) {
        for x in 0..(side - 1) {
            let a = y * side + x;
            faces.push([a, a + 1, a + side + 1]);
            faces.push([a, a + side + 1, a + side]);
        }
    }
    (positions, faces)
}

fn make_quad_edges(side: u32) -> Vec<[u32; 2]> {
    let mut edges = Vec::new();
    for y in 0..(side - 1) {
        for x in 0..(side - 1) {
            let a = y * side + x;
            let b = a + 1;
            let c = a + side + 1;
            let d = a + side;
            edges.push([a, b]);
            edges.push([b, c]);
            edges.push([c, d]);
            edges.push([d, a]);
        }
    }
    edges
}

fn make_icosphere(subdivisions: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let phi = f64::midpoint(1.0, 5.0_f64.sqrt());
    let raw = [
        [-1.0, phi, 0.0],
        [1.0, phi, 0.0],
        [-1.0, -phi, 0.0],
        [1.0, -phi, 0.0],
        [0.0, -1.0, phi],
        [0.0, 1.0, phi],
        [0.0, -1.0, -phi],
        [0.0, 1.0, -phi],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
    ];
    let mut verts: Vec<DVec3> = raw.iter().map(|&p| DVec3::from_array(p).normalize()).collect();
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for face in &mut tris {
        let [a, b, c] = face.map(|i| verts[i as usize]);
        if (a + b + c).dot((b - a).cross(c - a)) < 0.0 {
            face.swap(1, 2);
        }
    }
    for _ in 0..subdivisions {
        let mut midpoints: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut next_tris = Vec::with_capacity(tris.len() * 4);
        let mut split = |u: u32, v: u32, verts: &mut Vec<DVec3>| -> u32 {
            *midpoints.entry((u.min(v), u.max(v))).or_insert_with(|| {
                let mid = (verts[u as usize] + verts[v as usize]).normalize();
                let idx = u32::try_from(verts.len()).expect("sphere vertex fits u32");
                verts.push(mid);
                idx
            })
        };
        for [a, b, c] in tris {
            let ab = split(a, b, &mut verts);
            let bc = split(b, c, &mut verts);
            let ca = split(c, a, &mut verts);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }
    let positions = verts.into_iter().map(|v| v.as_vec3().to_array()).collect();
    (positions, tris)
}
