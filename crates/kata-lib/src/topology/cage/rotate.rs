use super::plan::{Edge, Plan, sides};
use super::symmetry;
use serde_json::json;

fn pair(plan: &Plan<'_>, edge: Edge) -> Result<([usize; 2], Vec<u32>), String> {
    let &[i, j] = plan.incident(edge)? else {
        return Err("rotate an interior edge".into());
    };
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
        border.extend(&q[1..]);
    }
    Ok(([i, j], border))
}

fn reroute_one(plan: &mut Plan<'_>, edge: Edge, to: u32) -> Result<Edge, String> {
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
    plan.note_seam_crossing(edge);
    for i in faces {
        plan.remove(i)?;
    }
    let [fa, fb] = faces;
    for _ in 0..2 {
        let mut face = border[..=n].to_vec();
        // Fan from the old edge to avoid a collinear triangle on a regular grid.
        if n == 3 && edge.contains(&face[1]) {
            face.rotate_left(1);
        }
        let shared_a = face.iter().filter(|v| plan.faces[fa].corners.contains(v)).count();
        let shared_b = face.iter().filter(|v| plan.faces[fb].corners.contains(v)).count();
        let ordered_parents = if shared_b > shared_a { [fb, fa] } else { [fa, fb] };
        plan.add(face, &ordered_parents);
        border.rotate_left(n);
    }
    Ok(diagonal)
}

pub fn reroute(plan: &mut Plan<'_>, edge: Edge, to: u32) -> Result<(), String> {
    let diagonal = reroute_one(plan, edge, to)?;
    plan.details =
        json!({"removed_edge":edge.map(|i|plan.ids[i as usize]),"new_edge":diagonal.map(|i|plan.ids[i as usize])});
    Ok(())
}

pub fn reroute_mirrored(plan: &mut Plan<'_>, edge: Edge, to: u32) -> Result<(), String> {
    let sym = symmetry::require_x_symmetry(plan)?;
    let m_edge = sym.mirror_edge(edge);
    let m_to = sym.mirror_vert[to as usize];
    if plan.key(m_edge) == plan.key(edge) {
        let (_, mut border) = pair(plan, edge)?;
        let k = border
            .iter()
            .position(|&v| v == to && !edge.contains(&v))
            .ok_or("choose a new diagonal endpoint on the pair")?;
        border.rotate_left(k);
        let n = border.len() / 2;
        let opp = border[n];
        if sym.mirror_vert[to as usize] != opp {
            return Err(format!(
                "mirror=true: rotating self-symmetric edge {:?} to {} would break X=0 symmetry",
                plan.stable(&edge),
                plan.ids[to as usize]
            ));
        }
        return reroute(plan, edge, to);
    }
    let (faces_a, _) = pair(plan, edge)?;
    let (faces_b, _) = pair(plan, m_edge)?;
    if faces_a.iter().any(|f| faces_b.contains(f)) {
        return Err("mirror=true: reroute face pair overlaps its mirror across X=0".into());
    }
    let diag_a = reroute_one(plan, edge, to)?;
    let diag_b = reroute_one(plan, m_edge, m_to)?;
    plan.details = json!({
        "removed_edge": edge.map(|i| plan.ids[i as usize]),
        "new_edge": diag_a.map(|i| plan.ids[i as usize]),
        "mirror_removed_edge": m_edge.map(|i| plan.ids[i as usize]),
        "mirror_new_edge": diag_b.map(|i| plan.ids[i as usize]),
    });
    Ok(())
}

fn find_pole_move_edge(plan: &Plan<'_>, pole: u32, toward: u32) -> Result<(Edge, u32), String> {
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
    Ok((edge, gain))
}

pub fn move_pole(plan: &mut Plan<'_>, pole: u32, toward: u32) -> Result<(), String> {
    let (edge, gain) = find_pole_move_edge(plan, pole, toward)?;
    reroute(plan, edge, gain)
}

pub fn move_pole_mirrored(plan: &mut Plan<'_>, pole: u32, toward: u32) -> Result<(), String> {
    let sym = symmetry::require_x_symmetry(plan)?;
    if sym.is_midline_vertex(pole) || sym.is_midline_vertex(toward) {
        return Err("mirror=true: cannot symmetrically move a pole involving a midline vertex".into());
    }
    let (edge, gain) = find_pole_move_edge(plan, pole, toward)?;
    reroute_mirrored(plan, edge, gain)
}
