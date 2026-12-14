use super::super::{Cage, Surface};
use super::Wire;
use glam::DVec3;
use kata_model::MM_PER_M;
use serde_json::{Value, json};

// The first refinement has a child quad per polygon corner, in parent order.
// Place its old point, next edge and center at even, half-edge and half-cell stations.
pub(super) fn layout(cage: &Cage, surface: &Surface, width: usize, height: usize) -> Vec<usize> {
    let mut points = vec![0; width * height];
    let cols = width.div_ceil(2);
    for (face, children) in cage.faces.iter().zip(surface.faces.as_chunks::<4>().0) {
        let i = 2 * (face[0] % cols);
        let j = 2 * (face[0] / cols);
        for (k, child) in children.iter().enumerate() {
            let x = (i + [0, 2, 2, 0][k]) % width;
            let y = (j + [0, 0, 2, 2][k]) % height;
            points[y * width + x] = child[0];
            let mid = [(i + 1, j), (x, j + 1), (i + 1, y), (i, j + 1)][k];
            points[mid.1 * width + mid.0] = child[1];
        }
        points[(j + 1) * width + i + 1] = children[0][2];
    }
    points
}

fn summary(values: &[(usize, f64)], u: &[f64], v: &[f64]) -> Value {
    let Some(&(i, max)) = values.iter().max_by(|a, b| a.1.total_cmp(&b.1)) else {
        return Value::Null;
    };
    let series: Vec<_> = values.iter().map(|p| p.1).collect();
    json!({"samples":values.len(),"max":max,"p95":kata_model::interpolated_percentile(&series,95.),"worst_uv":[u[i%u.len()],v[i/u.len()]]})
}

fn neighbors(i: usize, n: usize, closed: bool) -> Option<[usize; 2]> {
    (closed || i > 0 && i + 1 < n).then_some([(i + n - 1) % n, (i + 1) % n])
}

fn bending(points: &[DVec3], u: &[f64], v: &[f64], axis: usize, closed: bool) -> Value {
    let mut values = Vec::new();
    let mut undefined = 0;
    let mut curvature = vec![None; points.len()];
    let width = u.len();
    for (i, &p) in points.iter().enumerate() {
        let j = if axis == 0 { i % width } else { i / width };
        if let Some(pair) = neighbors(j, [width, v.len()][axis], closed) {
            let [a, b] = pair.map(|k| {
                points[if axis == 0 {
                    i / width * width + k
                } else {
                    k * width + i % width
                }] - p
            });
            let denom = a.length() * b.length() * a.distance(b);
            if denom > 0. {
                let k = 2. * b.cross(a) / denom / f64::from(MM_PER_M);
                values.push((i, k.length()));
                curvature[i] = Some(k);
            } else {
                undefined += 1;
            }
        }
    }
    // Oriented curvature vectors distinguish a smooth arc from alternating bends of equal magnitude.
    let mut variation = Vec::new();
    for (i, k) in curvature.iter().enumerate() {
        let j = if axis == 0 { i % width } else { i / width };
        let n = [width, v.len()][axis];
        if j + 1 < n || closed {
            let next = i - j * [1, width][axis] + ((j + 1) % n) * [1, width][axis];
            if let (Some(a), Some(b)) = (k, curvature[next]) {
                let mm = points[i].distance(points[next]) * f64::from(MM_PER_M);
                variation.push((i, a.distance(b) / mm));
            }
        }
    }
    json!({"per_mm":summary(&values,u,v),"variation_per_mm2":summary(&variation,u,v),"undefined":undefined})
}

pub(super) fn audit(actual: &[DVec3], target: &[DVec3], u: &[f64], v: &[f64], closed: [bool; 2], report: &mut Value) {
    let mut errors = Vec::new();
    let mut stations = Vec::new();
    for (i, (p, q)) in actual.iter().zip(target).enumerate() {
        let e = p.distance(*q) * f64::from(MM_PER_M);
        errors.push((i, e));
        if (i % u.len()).is_multiple_of(2) && (i / u.len()).is_multiple_of(2) {
            stations.push((i, e));
        }
    }
    report["limit"] = json!({"level":1,"stations_mm":summary(&stations,u,v),"all_mm":summary(&errors,u,v),
        "section_curvature":{"u":bending(actual,u,v,0,closed[0]),"v":bending(actual,u,v,1,closed[1])}});
    let mut boundaries = json!({});
    for (side, indices) in [
        ("bottom", (0..u.len()).collect::<Vec<_>>()),
        ("left", (0..v.len()).map(|i| i * u.len()).collect()),
    ] {
        let horizontal = side == "bottom";
        if closed[usize::from(horizontal)] {
            continue;
        }
        let opposite = if horizontal { "top" } else { "right" };
        let offset = if horizontal {
            u.len() * (v.len() - 1)
        } else {
            u.len() - 1
        };
        for (label, start) in [(side, 0), (opposite, offset)] {
            let edge = indices.iter().map(|&i| errors[start + i]).collect::<Vec<_>>();
            boundaries[label] = summary(&edge, u, v);
        }
    }
    report["limit"]["boundary_mm"] = boundaries;
}

pub(super) fn join(
    points: &[DVec3],
    target: &[DVec3],
    u: &[f64],
    v: &[f64],
    closed: bool,
    supports: [&Wire<'_>; 2],
) -> Value {
    let mut result = json!({});
    for (side, support) in supports.into_iter().enumerate() {
        let mut angles = Vec::new();
        let mut gaps = Vec::new();
        let row = side * (v.len() - 1);
        let inner = if side == 0 { 1 } else { row - 1 };
        for (i, &x) in u.iter().enumerate() {
            let at = row * u.len() + i;
            let p = points[at];
            let [a, b] =
                neighbors(i, u.len(), closed).unwrap_or_else(|| [i.saturating_sub(1), (i + 1).min(u.len() - 1)]);
            let along = points[row * u.len() + b] - points[row * u.len() + a];
            let desired = target[row * u.len() + b] - target[row * u.len() + a];
            let from = desired.cross(target[at] - support.at(x));
            let to = along.cross(points[inner * u.len() + i] - p);
            if from.length_squared() > 0. && to.length_squared() > 0. {
                angles.push((at, from.cross(to).length().atan2(from.dot(to)).to_degrees()));
            }
            gaps.push((at, p.distance(target[at]) * f64::from(MM_PER_M)));
        }
        result[["start", "end"][side]] = json!({"normal_angle_deg":summary(&angles,u,v),"undefined":u.len()-angles.len(),
            "gap_mm":summary(&gaps,u,v)});
    }
    result
}

pub(super) fn budget(report: &mut Value, max_error_m: f64) {
    let budget = max_error_m * f64::from(MM_PER_M);
    report["limit"]["budget_mm"] = json!(budget);
    report["limit"]["within_budget"] = json!(report["limit"]["all_mm"]["max"].as_f64().is_some_and(|e| e <= budget));
}
