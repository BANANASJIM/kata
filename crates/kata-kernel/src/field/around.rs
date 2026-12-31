//! The places that a surface leads to, when it moves.
use glam::Vec3;
use kata_model::Mesh;

use super::similarity::Similarity;

/// Places this much closer to each other than to their vertices are one.
const SAME_CENTRE: f32 = 0.01;

/// Shifts of places that several vertices lead to, such as the centre that both lids of an eye go round.
///
/// All of these take it along together, as well as one turn, scale and shift fits them. One or two points do not tell
/// a turn, and take it along as they shift.
pub(super) fn centres(mesh: &Mesh, shifts: &[Vec3], places: &[(usize, Vec3)]) -> Vec<Vec3> {
    let mut groups: Vec<(Vec3, Vec<usize>)> = Vec::new();
    for (row, &(v, p)) in places.iter().enumerate() {
        let near = SAME_CENTRE * p.distance(mesh.positions[v].into());
        match groups.iter_mut().find(|(centre, _)| centre.distance(p) <= near) {
            Some((_, rows)) => rows.push(row),
            None => groups.push((p, vec![row])),
        }
    }
    let mut out: Vec<Vec3> = places.iter().map(|&(v, _)| shifts[v]).collect();
    for (_, rows) in groups {
        let samples: Vec<_> = rows
            .iter()
            .map(|&row| places[row].0)
            .map(|v| (mesh.positions[v].into(), shifts[v]))
            .collect();
        if rows.len() > 2
            && let Ok(motion) = Similarity::fit(&samples)
        {
            for row in rows {
                out[row] = motion.shift(places[row].1);
            }
        }
    }
    out
}
