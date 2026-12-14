use glam::{DMat3, DVec3};
use kata_model::Mesh;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    Cage, Settings, Term, apply, crossings, double, fair_strips, float, hinge::Hinges, preserves_faces, solve,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Smoothing {
    vertices: Vec<usize>,
    #[serde(default)]
    keep: Vec<Vec<usize>>,
    fair: f64,
    hinge: f64,
    max_move_m: f64,
}

pub fn fair(mesh: &Mesh, request: &Smoothing, level: u32) -> Result<(Mesh, Value), String> {
    if request.vertices.is_empty() || request.fair < 0. || request.hinge < 0. || request.max_move_m <= 0. {
        return Err("give movable vertices, nonnegative fair and hinge, and positive max_move_m".into());
    }
    let cage = Cage::new(mesh)?;
    let chains = request
        .keep
        .iter()
        .map(|row| {
            if row.len() < 2 {
                return Err("protect chains of at least two vertices".to_string());
            }
            cage.controls(row)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let surface = cage.surface(level, chains.clone(), false)?;
    let mut free = vec![DMat3::ZERO; cage.first.len()];
    for i in cage.controls(&request.vertices)? {
        free[i] = DMat3::IDENTITY;
    }
    // Fix the complete support so even limit samples between marked controls stay put.
    for &i in surface.chains.iter().flatten() {
        for &(j, w) in &surface.rows[i] {
            if w != 0. {
                free[j] = DMat3::ZERO;
            }
        }
    }
    let x = &cage.positions;
    let hinges = Hinges::new(&cage, &chains);
    let strips = fair_strips(&cage, &chains);
    let slopes = hinges.slopes(x);
    let identity: Vec<_> = (0..x.len()).map(|i| vec![(i, 1.)]).collect();
    let mut terms: Vec<_> = identity
        .iter()
        .zip(x)
        .map(|(row, &goal)| Term {
            row,
            goal,
            metric: DMat3::IDENTITY,
        })
        .collect();
    for (rows, w) in [(&strips, request.fair), (&slopes, request.hinge)] {
        terms.extend(rows.iter().map(|row| Term {
            row,
            goal: DVec3::ZERO,
            metric: DMat3::IDENTITY * w,
        }));
    }
    let dx = solve::step(&terms, &free, x, Settings::default().cg_iterations);
    let max = dx.iter().map(|v| v.length()).fold(0., f64::max);
    let mut scale = (request.max_move_m / max).min(1.);
    let before = surface.positions(x);
    let (out, after) = loop {
        let y: Vec<_> = x.iter().zip(&dx).map(|(&p, &d)| double(float(p + d * scale))).collect();
        let pos = surface.positions(&y);
        if preserves_faces(&cage.faces, x, &y) && preserves_faces(&surface.faces, &before, &pos) {
            break (y, pos);
        }
        scale *= 0.5;
        if scale < f64::EPSILON {
            return Err("cannot smooth without folding triangles".into());
        }
    };
    let energy = |p: &[DVec3]| strips.iter().map(|row| apply(row, p).length_squared()).sum::<f64>();
    let drift = surface
        .chains
        .iter()
        .flatten()
        .map(|&i| before[i].distance(after[i]))
        .fold(0., f64::max);
    let mut result = mesh.clone();
    result.positions = cage.column.iter().map(|&i| float(out[i])).collect();
    result.normals = Some(crate::mesh::vertex_normals(&result.positions, &result.indices));
    let samples: Vec<_> = after.into_iter().map(float).collect();
    let report = json!({"before":hinges.inspect(&cage,x),"after":hinges.inspect(&cage,&out),
        "strip_energy_m2":[energy(x),energy(&out)],"structure_drift_m":drift,
        "max_move_m":x.iter().zip(&out).map(|(a,b)|a.distance(*b)).fold(0.,f64::max),
        "crossings":{"cage":crossings(&result.positions,&result.indices),"surface":crossings(&samples,&surface.triangles()?)}
    });
    Ok((result, report))
}
