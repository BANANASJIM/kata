use super::plan::{Edge, Plan, sides};
use serde_json::json;

fn pair(plan: &Plan<'_>, edge: Edge) -> Result<([usize; 2], Vec<u32>), String> {
    let &[i, j] = plan.incident(edge)? else {
        return Err("rotate an interior edge".into());
    };
    plan.check_seam(edge)?;
    let mut border = Vec::new();
    for k in [i, j] {
        let mut q = plan.faces[k].corners.clone();
        if q.len() != plan.faces[i].corners.len() || !matches!(q.len(), 3 | 4) {
            return Err("use two triangles or two quads".into());
        }
        let t = sides(&q)
            .position(|e| plan.key(e) == plan.key(edge))
            .expect("shared edge");
        q.rotate_left(t);
        if !edge.contains(&q[0]) || !edge.contains(&q[1]) {
            return Err("cannot rotate across a seam".into());
        }
        border.extend(&q[1..]);
    }
    Ok(([i, j], border))
}

pub fn reroute(plan: &mut Plan<'_>, edge: Edge, to: u32) -> Result<(), String> {
    let (faces, mut border) = pair(plan, edge)?;
    let k = border
        .iter()
        .position(|&v| v == to && !edge.contains(&v))
        .ok_or("choose a new diagonal endpoint on the pair")?;
    border.rotate_left(k);
    let n = border.len() / 2;
    let diagonal = [to, border[n]];
    if plan.incident(diagonal).is_ok() {
        return Err("diagonal already exists".into());
    }
    for i in faces {
        plan.remove(i)?;
    }
    for _ in 0..2 {
        let mut face = border[..=n].to_vec();
        // Fan from the old edge to avoid a collinear triangle on a regular grid.
        if n == 3 && edge.contains(&face[1]) {
            face.rotate_left(1);
        }
        plan.add(face, &faces);
        border.rotate_left(n);
    }
    plan.details =
        json!({"removed_edge":edge.map(|i|plan.ids[i as usize]),"new_edge":diagonal.map(|i|plan.ids[i as usize])});
    Ok(())
}

pub fn move_pole(plan: &mut Plan<'_>, pole: u32, toward: u32) -> Result<(), String> {
    plan.incident([pole, toward])?;
    if plan
        .around
        .iter()
        .any(|(edge, faces)| faces.len() == 1 && [pole, toward].iter().any(|&v| edge.contains(&plan.ids[v as usize])))
    {
        return Err("move poles between interior vertices".into());
    }
    let degree = |i: u32| plan.around.keys().filter(|e| e.contains(&plan.ids[i as usize])).count();
    let (lose, gain) = match (degree(pole), degree(toward)) {
        (5, 4) => (pole, toward),
        (3, 4) => (toward, pole),
        _ => return Err("move a 3- or 5-pole to an adjacent regular vertex".into()),
    };
    let mut options = Vec::new();
    for f in &plan.faces {
        if !f.corners.contains(&lose) {
            continue;
        }
        for edge in sides(&f.corners).filter(|e| e.contains(&lose)) {
            if let Ok((_, p)) = pair(plan, edge)
                && p.len() == 6
                && !edge.contains(&gain)
                && let Some(k) = p.iter().position(|&i| i == gain)
            {
                let other = p[(k + 3) % 6];
                let old = edge[usize::from(edge[0] == lose)];
                if degree(old) >= 4 && degree(other) <= 4 && plan.incident([gain, other]).is_err() {
                    options.push(((degree(other), std::cmp::Reverse(degree(old))), edge));
                }
            }
        }
    }
    let (_, edge) = options.into_iter().min().ok_or("no legal neighboring quad rotation")?;
    reroute(plan, edge, gain)
}
