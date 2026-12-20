use super::{
    Body, Material, Object, Start, material,
    volume::{Cell, boundary},
    weld,
};
use glam::{DVec3, Vec3};
use kata_model::Mesh;
use kata_stark::Kind;
use std::collections::{BTreeMap, BTreeSet};

/// The body as Kata audits it, the body as Stark solves it, and a note for the receipt.
pub(super) fn body(
    mesh: &Mesh,
    body: &Body,
    touches: bool,
    needs_faces: bool,
    given: Option<&Start>,
) -> Result<(Object, kata_stark::Body, Option<String>), String> {
    let mat = Material::read(mesh)?;
    let rigid = matches!(mat, Material::Rigid);
    check_layers(mat, body)?;
    forces(body, rigid, touches)?;
    let positions: Vec<DVec3> = mesh.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    if positions.is_empty() || mesh.indices.is_empty() {
        return Err("supply a triangle surface".into());
    }
    let surface = positions.len();
    let mut target = positions.clone();
    let (kind, rest, cells, moduli) = model(mesh, mat, body, positions, &mut target)?;
    let start = given.map_or_else(|| Ok(target.clone()), |g| g.positions(surface, target.len()))?;
    if kind == Kind::Membrane || body.surface_moduli_n_m.is_some() {
        check_triangles(mesh, &rest, &target, &start)?;
    }
    let ids: BTreeMap<_, _> = mesh.point_keys().iter().copied().zip(0..surface).collect();
    if !rigid && ids.len() != surface {
        return Err("weld seam copies to a single simulation point per point ID".into());
    }
    let index = |id: &u64| ids.get(id).copied().ok_or_else(|| format!("unknown point ID {id}"));
    let mut fixed = vec![rigid; target.len()];
    for id in &body.fixed {
        fixed[index(id)?] = true;
    }
    let pinned = fixed.iter().all(|f| *f);
    bending(mesh, body, kind, pinned)?;
    let mut loads = vec![];
    for (id, load) in &body.loads_n {
        loads.push((u32_index(index(id)?), *load));
    }
    check_connected(mesh, &cells, &fixed)?;
    let to_array = |x: &[DVec3]| x.iter().map(DVec3::to_array).collect::<Vec<_>>();
    // A part with every point fixed only takes part in contact, whatever its material.
    let mut solver_points: Vec<Option<usize>> = (0..start.len()).map(Some).collect();
    let mut pinned_target = None;
    let mut faces = mesh.indices.to_vec();
    let mut face_ids: Vec<u32> = (0..).take(faces.len()).collect();
    let (solver, note) = if pinned {
        let (pinned, note, welded) = pinned_body(mesh, (&start[..surface], &target[..surface]), body, needs_faces)?;
        solver_points = (0..start.len())
            .map(|i| welded.renumber.get(i).copied().flatten().map(|k| k as usize))
            .collect();
        faces = welded
            .faces
            .iter()
            .map(|f| f.map(|i| welded.point_ids[i as usize]))
            .collect();
        face_ids = welded.face_ids;
        pinned_target = Some(pinned.target.iter().map(|p| DVec3::from(*p)).collect());
        (pinned, note)
    } else {
        let soft = kata_stark::Body {
            kind,
            tri_rest: body.tri_rest.clone(),
            segments: body.segments.clone(),
            hinges: body.hinges.clone(),
            rest: to_array(&rest),
            start: to_array(&start),
            target: to_array(&target),
            triangles: faces.clone(),
            surface_points: u32_index(surface),
            thickness_m: body.thickness_m,
            moduli,
            surface_moduli: body.surface_moduli_n_m.map_or([0.; 2], super::SurfaceModuli::pair),
            bending_nm: body.bending_nm,
            tets: cells.iter().map(|c| c.ids.map(u32_index)).collect(),
            shape: cells.iter().map(Cell::row_major).collect(),
            volume: cells.iter().map(|c| c.volume).collect(),
            cell_moduli: body.volume.as_ref().map_or_else(Vec::new, |v| v.cell_moduli_pa.clone()),
            fixed: (0..start.len()).filter(|i| fixed[*i]).map(u32_index).collect(),
            guide_n_m: body.guide_n_m,
            loads,
        };
        (soft, None)
    };
    let object = Object {
        mesh: mesh.clone(),
        surface,
        start,
        target,
        fixed,
        cells,
        solver_points,
        pinned_target,
        faces,
        face_ids,
        rest_digest: material::rest_digest(mesh, body),
    };
    Ok((object, solver, note))
}

fn check_connected(mesh: &Mesh, cells: &[Cell], fixed: &[bool]) -> Result<(), String> {
    let used: BTreeSet<usize> = if cells.is_empty() {
        mesh.indices.iter().flatten().map(|&i| i as usize).collect()
    } else {
        cells.iter().flat_map(|c| c.ids).collect()
    };
    if let Some(i) = (0..fixed.len()).find(|i| !fixed[*i] && !used.contains(i)) {
        return Err(format!("unconnected node {i}"));
    }
    Ok(())
}

fn check_layers(mat: Material, body: &Body) -> Result<(), String> {
    if matches!(mat, Material::Rigid)
        && (body.surface_moduli_n_m.is_some()
            || !body.tri_rest.is_empty()
            || !body.segments.is_empty()
            || !body.hinges.is_empty())
    {
        return Err("surface_moduli_n_m, tri_rest, segments and hinges require a soft body".into());
    }
    if let Some(moduli) = body.surface_moduli_n_m {
        if !matches!(mat, Material::Solid { .. }) {
            return Err("surface_moduli_n_m requires a solid body".into());
        }
        for (key, value) in [("tension_n_m", moduli.tension_n_m), ("area_n_m", moduli.area_n_m)] {
            if !value.is_finite() || value <= 0. {
                return Err(format!(
                    "surface_moduli_n_m.{key} must be positive and finite, got {value}"
                ));
            }
        }
    } else if matches!(mat, Material::Solid { .. }) && !body.tri_rest.is_empty() {
        return Err("tri_rest requires a membrane or solid surface_moduli_n_m".into());
    }
    Ok(())
}

fn check_triangles(mesh: &Mesh, rest: &[DVec3], target: &[DVec3], start: &[DVec3]) -> Result<(), String> {
    for tri in &mesh.indices[..] {
        for (state, x) in [("rest", rest), ("target", target), ("start", start)] {
            let [a, b, c] = tri.map(|i| x[i as usize]);
            if (b - a).cross(c - a).length() == 0. {
                return Err(format!("degenerate membrane triangle {tri:?} at the {state}"));
            }
        }
    }
    Ok(())
}

/// The guide, loads and contact thickness a body asks for, against its material.
fn forces(body: &Body, rigid: bool, touches: bool) -> Result<(), String> {
    if body.guide_n_m.is_nan() || body.guide_n_m < 0. {
        return Err(format!("guide_n_m must be nonnegative, got {}", body.guide_n_m));
    }
    if rigid && body.guide_n_m > 0. {
        return Err("guide_n_m requires a soft object".into());
    }
    if rigid && !body.loads_n.is_empty() {
        return Err("loads_n requires a soft object".into());
    }
    if touches && (body.thickness_m.is_nan() || body.thickness_m <= 0.) {
        return Err(format!(
            "a body in contacts needs a positive thickness_m, got {}",
            body.thickness_m
        ));
    }
    Ok(())
}

fn bending(mesh: &Mesh, body: &Body, kind: Kind, pinned: bool) -> Result<(), String> {
    let bending_nm = body.bending_nm;
    if !bending_nm.is_finite() || bending_nm < 0. {
        return Err(format!("bending_nm must be nonnegative, got {bending_nm}"));
    }
    if bending_nm == 0. {
        return Ok(());
    }
    if kind == Kind::Pinned {
        return Err("bending_nm requires a soft body".into());
    }
    if pinned || !body.hinges.is_empty() {
        Ok(())
    } else {
        hinges(mesh)
    }
}

/// Refuses a surface whose edges Stark's discrete-shell bending cannot hinge, naming the edges and any points with
/// three faces inside the surface, which cause it.
fn hinges(mesh: &Mesh) -> Result<(), String> {
    let faults = kata_lib::topology::hinge_faults(&mesh.indices);
    let Some(first) = faults.first() else {
        return Ok(());
    };
    let ids = mesh.point_keys();
    let id = |i: &u32| ids[*i as usize];
    let caps: BTreeSet<u32> = kata_lib::topology::caps(&mesh.indices).into_iter().collect();
    let (by_caps, other): (Vec<_>, Vec<_>) = faults.iter().partition(|f| f.shared.iter().any(|i| caps.contains(i)));
    let mut causes = vec![];
    if !by_caps.is_empty() {
        let named: Vec<u64> = by_caps
            .iter()
            .flat_map(|f| f.shared.iter().filter(|i| caps.contains(i)).map(id))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        causes.push(format!(
            "Points inside the surface with three faces (a triangle split at a middle point) cause this: point IDs \
             {named:?}; flip_caps flips one edge of each"
        ));
    }
    if other.iter().any(|f| f.faces == 1) {
        causes.push(
            "Boundary edges whose ends share another point, as around a hole of three edges or beside a split \
             triangle: fill the hole, or split those edges"
                .into(),
        );
    }
    if other.iter().any(|f| f.faces > 2) {
        causes.push("Edges with more than two faces: make the surface manifold".into());
    }
    if other.iter().any(|f| f.faces == 2) {
        causes.push(
            "Inside edges whose ends share a point that is not a corner of their faces: flip or split edges there"
                .into(),
        );
    }
    let (a, b) = first.edge;
    Err(format!(
        "bending_nm: {} edges have ends that share more points than the far corners of their faces, so Stark's \
         bending cannot hinge them; for example the edge between point IDs {} and {} shares {:?}. {}",
        faults.len(),
        id(&a),
        id(&b),
        first.shared.iter().map(id).collect::<Vec<_>>(),
        causes.join(". ")
    ))
}

/// A fully fixed part as Stark sees it: seam copies (coincident at the target) merged, faces without area and the
/// points only they use left out, every point pinned.
fn pinned_body(
    mesh: &Mesh,
    (start, surface): (&[DVec3], &[DVec3]),
    body: &Body,
    needs_faces: bool,
) -> Result<(kata_stark::Body, Option<String>, weld::Welded), String> {
    let welded = weld::seams(surface, &mesh.indices);
    if needs_faces && welded.faces.is_empty() {
        return Err(
            "this part has no face with area left for contact once coincident points are merged; \
             fix its degenerate faces or leave it out of contacts and audit_contacts"
                .into(),
        );
    }
    let n = u32_index(welded.point_ids.len());
    let dropped = mesh.indices.len() - welded.faces.len();
    let merged = surface.len() - welded.point_ids.len();
    let note = (merged > 0 || dropped > 0)
        .then(|| format!("{merged} points merged or left out and {dropped} faces without area left out for contact"));
    let gather = |x: &[DVec3]| {
        welded
            .point_ids
            .iter()
            .map(|&i| x[i as usize].to_array())
            .collect::<Vec<_>>()
    };
    let points = gather(surface);
    let pinned = kata_stark::Body {
        kind: Kind::Pinned,
        tri_rest: vec![],
        segments: vec![],
        hinges: vec![],
        rest: points.clone(),
        start: gather(start),
        target: points,
        triangles: welded.faces.clone(),
        surface_points: n,
        thickness_m: body.thickness_m,
        moduli: [0., 0.],
        surface_moduli: [0., 0.],
        bending_nm: 0.,
        tets: vec![],
        shape: vec![],
        volume: vec![],
        cell_moduli: vec![],
        fixed: (0..n).collect(),
        guide_n_m: 0.,
        loads: vec![],
    };
    Ok((pinned, note, welded))
}

type Model = (Kind, Vec<DVec3>, Vec<Cell>, [f64; 2]);

/// The solver's kind, rest positions, cells and moduli; solids append their interior nodes to `target`.
fn model(
    mesh: &Mesh,
    mat: Material,
    body: &Body,
    positions: Vec<DVec3>,
    target: &mut Vec<DVec3>,
) -> Result<Model, String> {
    Ok(match (mat, &body.volume) {
        (Material::Rigid, None) => (Kind::Pinned, positions, vec![], [0., 0.]),
        (Material::Solid { mu_pa, kappa_pa }, Some(volume)) => {
            let mut rest = material::rest(mesh)?;
            for &[r, p] in &volume.interior {
                rest.push(DVec3::from(r));
                target.push(DVec3::from(p));
            }
            let cells = volume.build(&rest)?;
            check_surface(mesh, &cells)?;
            (Kind::Solid, rest, cells, [mu_pa.into(), kappa_pa.into()])
        }
        (Material::Membrane { tension_n_m, area_n_m }, None) => (
            Kind::Membrane,
            material::rest(mesh)?,
            vec![],
            [tension_n_m.into(), area_n_m.into()],
        ),
        _ => return Err("supply volume exactly for solid parts".into()),
    })
}

fn u32_index(i: usize) -> u32 {
    u32::try_from(i).expect("point counts fit in u32")
}

fn check_surface(mesh: &Mesh, cells: &[Cell]) -> Result<(), String> {
    let mut faces = boundary(cells.iter().map(|c| c.ids))?;
    let mut supplied: Vec<_> = mesh.indices.iter().map(|f| f.map(|i| i as usize)).collect();
    for tris in [&mut faces, &mut supplied] {
        for t in tris.iter_mut() {
            t.sort_unstable();
        }
        tris.sort_unstable();
    }
    if faces != supplied {
        return Err("cell boundary must match the part triangles".into());
    }
    Ok(())
}
