use super::{Body, BodyVolume, InteriorRef, Material, NodeRef, Object, Start, material, volume::Cell, weld};
use glam::{DVec3, Vec3};
use kata_kernel::tet::tet_boundary;
use kata_model::{Level, Mesh};
use kata_physics::{Hinge, Kind, PinGroup, Segment};
use std::collections::{BTreeMap, BTreeSet};

/// The body as Kata audits it, the body as the solver sees it, and a note for the receipt.
pub fn body(
    mesh: &Mesh,
    body: &Body,
    volume: Option<&BodyVolume>,
    touches: bool,
    needs_faces: bool,
    given: Option<&Start>,
    default_pin: (f64, f64),
) -> Result<(Object, kata_physics::Body, Option<String>), String> {
    let mat = Material::read(mesh)?;
    let rigid = matches!(mat, Material::Rigid);
    check_layers(mat, body)?;
    let densities = forces(body, mat, touches)?;
    let positions: Vec<DVec3> = mesh.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    if positions.is_empty() || mesh.indices.is_empty() {
        return Err("supply a triangle surface".into());
    }
    let contact_set = resolve_contact_faces(mesh, body, needs_faces)?;
    let surface = positions.len();
    let mut target = positions.clone();
    let (kind, rest, cells, solid_moduli, membrane_moduli, cell_moduli) =
        model(mesh, mat, body, volume, positions, &mut target)?;
    let start = given.map_or_else(|| Ok(target.clone()), |g| g.positions(surface, target.len()))?;
    if membrane_moduli.iter().any(|&v| v > 0.) {
        check_triangles(mesh, &rest, &target, &start)?;
    }
    let ids: BTreeMap<_, _> = mesh.point_keys().iter().copied().zip(0..surface).collect();
    if !rigid && ids.len() != surface {
        return Err("weld seam copies to a single simulation point per point ID".into());
    }
    let (fixed, pin_tolerance, pin_groups, anchored) =
        build_pins(body, rigid, surface, &ids, &mut target, default_pin)?;
    let pinned = fixed.iter().all(|f| *f);
    let bending = bending(mesh, body, kind, pinned)?;
    let mut loads = vec![];
    for (id, load) in &body.loads_n {
        let idx = ids.get(id).copied().ok_or_else(|| format!("unknown point ID {id}"))?;
        loads.push((u32_index(idx), *load));
    }
    let interior_count = target.len() - surface;
    let segments = resolve_segments(body, surface, interior_count, &ids)?;
    let hinges = resolve_hinges(body, &ids)?;
    check_connected(mesh, &cells, &anchored)?;
    // A part with every point hard-pinned only takes part in contact and attachments, whatever its material.
    let mut solver_points: Vec<Option<usize>> = (0..start.len()).map(Some).collect();
    let mut pinned_target = None;
    let mut triangles: Vec<u32> = contact_set.iter().copied().collect();
    let mut faces: Vec<[u32; 3]> = triangles.iter().map(|&f| mesh.indices[f as usize]).collect();
    let (solver, note) = if pinned {
        let (pinned_solver, note, welded, contact_faces, contact_ids) = pinned_body(
            mesh,
            (&start[..surface], &target[..surface]),
            body,
            &contact_set,
            needs_faces,
            effective_pinned_pin(&pin_groups, default_pin),
        )?;
        solver_points = (0..start.len())
            .map(|i| welded.renumber.get(i).copied().flatten().map(|k| k as usize))
            .collect();
        faces = contact_faces
            .iter()
            .map(|f| f.map(|i| welded.point_ids[i as usize]))
            .collect();
        triangles = contact_ids;
        pinned_target = Some(pinned_solver.target.iter().map(|p| DVec3::from(*p)).collect());
        (pinned_solver, note)
    } else {
        let contact_triangles = if faces.len() == mesh.indices.len() {
            vec![]
        } else {
            faces.clone()
        };
        (
            soft_body(
                mesh,
                body,
                kind,
                (&rest, &start, &target),
                contact_triangles,
                surface,
                densities,
                (solid_moduli, membrane_moduli),
                &cells,
                cell_moduli,
                pin_groups,
                loads,
                segments,
                hinges,
                bending,
            ),
            None,
        )
    };
    let object = Object {
        point_rows: ids,
        mesh: mesh.clone(),
        surface,
        start,
        target,
        fixed,
        pin_tolerance,
        cells,
        solver_points,
        pinned_target,
        faces,
        face_keys: polygon_keys(mesh, &triangles),
        rest_digest: material::rest_digest(mesh, body, volume),
    };
    Ok((object, solver, note))
}

fn polygon_keys(mesh: &Mesh, triangles: &[u32]) -> Vec<u64> {
    let tri_to_poly = mesh.triangle_polygons();
    let keys = mesh.face_keys();
    triangles
        .iter()
        .map(|&i| keys[tri_to_poly[i as usize] as usize])
        .collect()
}

fn effective_pinned_pin(pin_groups: &[PinGroup], default_pin: (f64, f64)) -> (f64, f64) {
    if pin_groups.is_empty() {
        return default_pin;
    }
    let stiffness = pin_groups.iter().map(|g| g.stiffness_n_m).fold(0.0_f64, f64::max);
    let tolerance = pin_groups
        .iter()
        .filter(|g| g.tolerance_m > 0.0)
        .map(|g| g.tolerance_m)
        .fold(f64::INFINITY, f64::min);
    (stiffness, tolerance)
}

#[allow(clippy::too_many_arguments)]
fn soft_body(
    mesh: &Mesh,
    body: &Body,
    kind: Kind,
    (rest, start, target): (&[DVec3], &[DVec3], &[DVec3]),
    contact_triangles: Vec<[u32; 3]>,
    surface: usize,
    (volume_density, surface_density): (f64, f64),
    (solid_moduli, membrane_moduli): ([f64; 2], [f64; 2]),
    cells: &[Cell],
    cell_moduli: Vec<[f64; 2]>,
    pin_groups: Vec<PinGroup>,
    loads: Vec<(u32, [f64; 3])>,
    segments: Vec<Segment>,
    hinges: Vec<Hinge>,
    (bending_nm, bending_scale): (f64, Vec<f64>),
) -> kata_physics::Body {
    let to_array = |x: &[DVec3]| x.iter().map(DVec3::to_array).collect::<Vec<_>>();
    kata_physics::Body {
        kind,
        tri_rest: body.tri_rest.clone(),
        segments,
        hinges,
        rest: to_array(rest),
        start: to_array(start),
        target: to_array(target),
        triangles: mesh.indices.to_vec(),
        contact_triangles,
        surface_points: u32_index(surface),
        thickness_m: body.thickness_m,
        volume_density,
        surface_density,
        solid_moduli,
        membrane_moduli,
        bending_nm,
        bending_scale,
        tets: cells.iter().map(|c| c.ids.map(u32_index)).collect(),
        shape: cells.iter().map(Cell::row_major).collect(),
        volume: cells.iter().map(|c| c.volume).collect(),
        cell_moduli,
        pin_groups,
        guide_n_m: body.guide_n_m,
        proximal_n_m: body.proximal_n_m,
        loads,
    }
}

fn resolve_contact_faces(mesh: &Mesh, body: &Body, needs_faces: bool) -> Result<BTreeSet<u32>, String> {
    let total = mesh.indices.len();
    let check_face = |f: u32, label: &str| -> Result<u32, String> {
        if f as usize >= total {
            return Err(format!("{label}: face {f} out of range for {total} triangles"));
        }
        Ok(f)
    };
    let region_faces = |name: &str, label: &str| -> Result<&[u32], String> {
        mesh.regions.get(name).map(AsRef::as_ref).ok_or_else(|| {
            let known: Vec<_> = mesh.regions.keys().cloned().collect();
            format!("{label}: unknown region {name:?}; regions: {known:?}")
        })
    };

    let mut included: BTreeSet<u32> = if body.contact_faces.is_none() && body.contact_regions.is_none() {
        (0..u32_index(total)).collect()
    } else {
        let mut set = BTreeSet::new();
        if let Some(faces) = &body.contact_faces {
            for &f in faces {
                set.insert(check_face(f, "contact_faces")?);
            }
        }
        if let Some(regions) = &body.contact_regions {
            for name in regions {
                for &f in region_faces(name, "contact_regions")? {
                    set.insert(check_face(f, "contact_regions")?);
                }
            }
        }
        set
    };
    for &f in &body.exclude_contact_faces {
        included.remove(&check_face(f, "exclude_contact_faces")?);
    }
    for name in &body.exclude_contact_regions {
        for &f in region_faces(name, "exclude_contact_regions")? {
            included.remove(&check_face(f, "exclude_contact_regions")?);
        }
    }
    if needs_faces && included.is_empty() {
        return Err("no contact faces remain after contact_faces / contact_regions filtering".into());
    }
    Ok(included)
}

type BuiltPins = (Vec<bool>, Vec<Option<f64>>, Vec<PinGroup>, Vec<bool>);

fn validate_pin_spec(g_idx: usize, spec: &super::PinSpec) -> Result<usize, String> {
    if !spec.stiffness_n_m.is_finite() || spec.stiffness_n_m <= 0.0 {
        return Err(format!(
            "pins[{g_idx}].stiffness_n_m must be positive and finite, got {}",
            spec.stiffness_n_m
        ));
    }
    if let Some(tol) = spec.tolerance_m
        && (!tol.is_finite() || tol < 0.0)
    {
        return Err(format!(
            "pins[{g_idx}].tolerance_m must be nonnegative and finite, got {tol}"
        ));
    }
    let count = spec.points.len() + spec.interior.len();
    if count == 0 {
        return Err(format!("pins[{g_idx}] must name at least one point or interior node"));
    }
    if !spec.targets.is_empty() && spec.targets.len() != count {
        return Err(format!(
            "pins[{g_idx}].targets has {} entries for {count} pinned nodes",
            spec.targets.len()
        ));
    }
    if spec.targets.iter().flatten().any(|v| !v.is_finite()) {
        return Err(format!("pins[{g_idx}].targets must be finite"));
    }
    Ok(count)
}

fn build_pins(
    body: &Body,
    rigid: bool,
    surface: usize,
    ids: &BTreeMap<u64, usize>,
    target: &mut [DVec3],
    (default_stiffness, default_tolerance): (f64, f64),
) -> Result<BuiltPins, String> {
    let total = target.len();
    let interior_count = total - surface;
    if rigid {
        if !body.fixed_interior.is_empty() || !body.pins.is_empty() {
            return Err("fixed_interior and pins require a soft body".into());
        }
        // The solver constrains the entire obstacle. Audit only the pins the caller requested.
        let mut pin_tolerance = vec![None; total];
        for id in &body.fixed {
            let &idx = ids.get(id).ok_or_else(|| format!("unknown point ID {id}"))?;
            pin_tolerance[idx] = Some(default_tolerance);
        }
        let fixed = vec![true; total];
        return Ok((fixed.clone(), pin_tolerance, vec![], fixed));
    }

    let mut fixed = vec![false; total];
    let mut pin_tolerance = vec![None; total];
    let mut assigned = vec![false; total];
    let mut groups = vec![];

    let surface_idx =
        |id: u64| -> Result<usize, String> { ids.get(&id).copied().ok_or_else(|| format!("unknown point ID {id}")) };
    let interior_idx = |idx: u32| -> Result<usize, String> {
        let local = idx as usize;
        if local >= interior_count {
            return Err(format!(
                "interior node {idx} out of range (body has {interior_count} interior nodes)"
            ));
        }
        Ok(surface + local)
    };
    let mut claim = |idx: usize, label: &str| -> Result<u32, String> {
        if assigned[idx] {
            return Err(format!("duplicate or overlapping pin assignment on {label}"));
        }
        assigned[idx] = true;
        Ok(u32_index(idx))
    };

    let mut default_points = Vec::with_capacity(body.fixed.len() + body.fixed_interior.len());
    for &id in &body.fixed {
        let idx = surface_idx(id)?;
        default_points.push(claim(idx, &format!("point ID {id}"))?);
        fixed[idx] = true;
        pin_tolerance[idx] = Some(default_tolerance);
    }
    for &local in &body.fixed_interior {
        let idx = interior_idx(local)?;
        default_points.push(claim(idx, &format!("interior node {local}"))?);
        fixed[idx] = true;
        pin_tolerance[idx] = Some(default_tolerance);
    }
    if !default_points.is_empty() {
        groups.push(PinGroup {
            points: default_points,
            targets: vec![],
            stiffness_n_m: default_stiffness,
            tolerance_m: default_tolerance,
        });
    }

    for (g_idx, spec) in body.pins.iter().enumerate() {
        let count = validate_pin_spec(g_idx, spec)?;
        let mut pts = Vec::with_capacity(count);
        for &id in &spec.points {
            pts.push(claim(surface_idx(id)?, &format!("point ID {id}"))?);
        }
        for &local in &spec.interior {
            pts.push(claim(interior_idx(local)?, &format!("interior node {local}"))?);
        }
        let tolerance_m = spec.tolerance_m.unwrap_or(0.0);
        if tolerance_m > 0.0 {
            for (j, &p) in pts.iter().enumerate() {
                let idx = p as usize;
                fixed[idx] = true;
                pin_tolerance[idx] = Some(tolerance_m);
                if let Some(&dst) = spec.targets.get(j) {
                    target[idx] = DVec3::from(dst);
                }
            }
        }
        groups.push(PinGroup {
            points: pts,
            targets: spec.targets.clone(),
            stiffness_n_m: spec.stiffness_n_m,
            tolerance_m,
        });
    }

    Ok((fixed, pin_tolerance, groups, assigned))
}

fn check_connected(mesh: &Mesh, cells: &[Cell], anchored: &[bool]) -> Result<(), String> {
    let used: BTreeSet<usize> = if cells.is_empty() {
        mesh.indices.iter().flatten().map(|&i| i as usize).collect()
    } else {
        cells.iter().flat_map(|c| c.ids).collect()
    };
    if let Some(i) = (0..anchored.len()).find(|i| !anchored[*i] && !used.contains(i)) {
        return Err(format!("unconnected node {i}"));
    }
    Ok(())
}

fn check_layers(mat: Material, body: &Body) -> Result<(), String> {
    if !matches!(mat, Material::Solid { .. })
        && (body.fiber.is_some() || body.stretch.is_some() || body.cell_moduli_pa.is_some())
    {
        return Err("fiber, stretch and cell_moduli_pa require a solid body".into());
    }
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

/// The guide, proximal, density, loads and contact thickness a body asks for, against its material.
fn forces(body: &Body, mat: Material, touches: bool) -> Result<(f64, f64), String> {
    let rigid = matches!(mat, Material::Rigid);
    if !body.guide_n_m.is_finite() || body.guide_n_m < 0. {
        return Err(format!("guide_n_m must be nonnegative, got {}", body.guide_n_m));
    }
    if !body.proximal_n_m.is_finite() || body.proximal_n_m < 0. {
        return Err(format!("proximal_n_m must be nonnegative, got {}", body.proximal_n_m));
    }
    if !body.density_kg_m3.is_finite() || body.density_kg_m3 < 0. {
        return Err(format!("density_kg_m3 must be nonnegative, got {}", body.density_kg_m3));
    }
    if !body.density_kg_m2.is_finite() || body.density_kg_m2 < 0. {
        return Err(format!("density_kg_m2 must be nonnegative, got {}", body.density_kg_m2));
    }
    if rigid && body.guide_n_m > 0. {
        return Err("guide_n_m requires a soft object".into());
    }
    if rigid && body.proximal_n_m > 0. {
        return Err("proximal_n_m requires a soft object".into());
    }
    if rigid && !body.loads_n.is_empty() {
        return Err("loads_n requires a soft object".into());
    }
    let densities = match mat {
        Material::Solid { .. } => {
            if body.density_kg_m2 > 0. && body.surface_moduli_n_m.is_none() {
                return Err(
                    "density_kg_m2 requires a membrane or solid surface_moduli_n_m; use density_kg_m3 on plain solids"
                        .into(),
                );
            }
            (body.density_kg_m3, body.density_kg_m2)
        }
        Material::Membrane { .. } => {
            if body.density_kg_m3 > 0. {
                return Err("density_kg_m3 requires a solid body; use density_kg_m2 on membranes".into());
            }
            (0.0, body.density_kg_m2)
        }
        Material::Rigid => {
            if body.density_kg_m3 > 0. || body.density_kg_m2 > 0. {
                return Err("density requires a soft body".into());
            }
            (0.0, 0.0)
        }
    };
    if touches && (!body.thickness_m.is_finite() || body.thickness_m <= 0.) {
        return Err(format!(
            "a body in contacts needs a positive thickness_m, got {}",
            body.thickness_m
        ));
    }
    Ok(densities)
}

pub fn bending_scales(mesh: &Mesh, regions: &BTreeMap<String, f64>) -> Result<Vec<f64>, String> {
    let column = mesh.column(Level::Point, "bending_scale");
    if column.is_none() && regions.is_empty() {
        return Ok(vec![]);
    }
    let mut scales: Vec<f64> = if let Some(attr) = column {
        let values = attr
            .as_floats()
            .filter(|v| attr.width == 1 && v.len() == mesh.positions.len())
            .ok_or("bending_scale needs one float per surface point")?;
        if values.iter().any(|&v| !v.is_finite() || v < 0.) {
            return Err("bending_scale must be finite and nonnegative".into());
        }
        values.iter().map(|&v| f64::from(v)).collect()
    } else {
        let default = kata_model::standard::core_standard().geometry.point["bending_scale"]
            .default
            .expect("scale default");
        vec![f64::from(default); mesh.positions.len()]
    };
    for (name, &factor) in regions {
        if !factor.is_finite() || factor < 0. {
            return Err(format!("bending_regions.{name} must be finite and nonnegative"));
        }
        let faces = mesh
            .regions
            .get(name)
            .ok_or_else(|| format!("bending_regions: unknown region {name:?}"))?;
        let points: BTreeSet<_> = faces.iter().flat_map(|&f| mesh.indices[f as usize]).collect();
        for point in points {
            scales[point as usize] *= factor;
        }
    }
    if !scales.iter().all(|v| v.is_finite()) {
        return Err("combined bending_scale must be finite".into());
    }
    Ok(scales)
}

fn bending(mesh: &Mesh, body: &Body, kind: Kind, pinned: bool) -> Result<(f64, Vec<f64>), String> {
    let bending_nm = body.bending_nm;
    if !bending_nm.is_finite() || bending_nm < 0. {
        return Err(format!("bending_nm must be nonnegative, got {bending_nm}"));
    }
    let scales = bending_scales(mesh, &body.bending_regions)?;
    if bending_nm == 0. {
        return Ok((0., vec![]));
    }
    if kind == Kind::Pinned {
        return Err("bending_nm requires a soft body".into());
    }
    if pinned || !body.hinges.is_empty() {
        return Ok((0., vec![]));
    }
    // Keep uniform materials on the scalar path, including backends without spatial bending.
    if let Some(&first) = scales.first()
        && scales.iter().all(|v| v.to_bits() == first.to_bits())
    {
        if first == 0. {
            return Ok((0., vec![]));
        }
        let uniform = bending_nm * first;
        if !uniform.is_finite() || uniform == 0. {
            return Err("unrepresentable scaled bending_nm".into());
        }
        hinges(mesh)?;
        return Ok((uniform, vec![]));
    }
    hinges(mesh)?;
    Ok((bending_nm, scales))
}

/// Refuses a surface whose edges discrete-shell bending cannot hinge, naming the edges and any points with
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
        "bending_nm: {} edges have ends that share more points than the far corners of their faces, so discrete-shell \
         bending cannot hinge them; for example the edge between point IDs {} and {} shares {:?}. {}",
        faults.len(),
        id(&a),
        id(&b),
        first.shared.iter().map(id).collect::<Vec<_>>(),
        causes.join(". ")
    ))
}

type PinnedPrepared = (
    kata_physics::Body,
    Option<String>,
    weld::Welded,
    Vec<[u32; 3]>,
    Vec<u32>,
);

/// A fully fixed part as the solver sees it: seam copies (coincident at the target) merged over ALL triangles
/// so attachments can still target non-contact triangles, while contact triangles reflect the subset filter.
fn pinned_body(
    mesh: &Mesh,
    (start, surface): (&[DVec3], &[DVec3]),
    body: &Body,
    contact_set: &BTreeSet<u32>,
    needs_faces: bool,
    (pin_stiffness_n_m, pin_tolerance_m): (f64, f64),
) -> Result<PinnedPrepared, String> {
    let welded = weld::seams(surface, &mesh.indices);
    let mut contact_faces = Vec::new();
    let mut contact_ids = Vec::new();
    for (&face, &orig_id) in welded.faces.iter().zip(&welded.face_ids) {
        if contact_set.contains(&orig_id) {
            contact_faces.push(face);
            contact_ids.push(orig_id);
        }
    }
    if needs_faces && contact_faces.is_empty() {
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
    let contact_triangles = if contact_faces.len() == welded.faces.len() {
        vec![]
    } else {
        contact_faces.clone()
    };
    let pin_groups = if n > 0 {
        vec![PinGroup {
            points: (0..n).collect(),
            targets: vec![],
            stiffness_n_m: pin_stiffness_n_m,
            tolerance_m: pin_tolerance_m,
        }]
    } else {
        vec![]
    };
    let pinned = kata_physics::Body {
        kind: Kind::Pinned,
        tri_rest: vec![],
        segments: vec![],
        hinges: vec![],
        rest: points.clone(),
        start: gather(start),
        target: points,
        triangles: welded.faces.clone(),
        contact_triangles,
        surface_points: n,
        thickness_m: body.thickness_m,
        volume_density: 0.0,
        surface_density: 0.0,
        solid_moduli: [0., 0.],
        membrane_moduli: [0., 0.],
        bending_nm: 0.,
        bending_scale: vec![],
        tets: vec![],
        shape: vec![],
        volume: vec![],
        cell_moduli: vec![],
        pin_groups,
        guide_n_m: 0.,
        proximal_n_m: 0.,
        loads: vec![],
    };
    Ok((pinned, note, welded, contact_faces, contact_ids))
}

type Model = (Kind, Vec<DVec3>, Vec<Cell>, [f64; 2], [f64; 2], Vec<[f64; 2]>);

/// The solver's kind, rest positions, cells, solid/membrane moduli and per-cell moduli; solids append their
/// interior nodes to `target`.
fn model(
    mesh: &Mesh,
    mat: Material,
    body: &Body,
    volume: Option<&BodyVolume>,
    positions: Vec<DVec3>,
    target: &mut Vec<DVec3>,
) -> Result<Model, String> {
    Ok(match (mat, volume) {
        (Material::Rigid, None) => (Kind::Pinned, positions, vec![], [0., 0.], [0., 0.], vec![]),
        (Material::Solid { mu_pa, kappa_pa }, Some(vol)) => {
            if vol.interior_rest.len() != vol.interior_position.len() {
                return Err(format!(
                    "volume interior_rest ({}) and interior_position ({}) must have the same length",
                    vol.interior_rest.len(),
                    vol.interior_position.len()
                ));
            }
            let mut rest = material::rest(mesh)?;
            for (&r, &p) in vol.interior_rest.iter().zip(&vol.interior_position) {
                rest.push(DVec3::from(r));
                target.push(DVec3::from(p));
            }
            let fiber = body.fiber.as_ref().unwrap_or(&vol.fiber);
            let stretch = body.stretch.unwrap_or(vol.stretch);
            let cell_moduli = body.cell_moduli_pa.as_deref().unwrap_or(&vol.cell_moduli_pa);
            let cells = vol.build(&rest, fiber, stretch, cell_moduli)?;
            check_surface(mesh, &vol.cells)?;
            let membrane_moduli = body.surface_moduli_n_m.map_or([0.; 2], super::SurfaceModuli::pair);
            (
                Kind::Soft,
                rest,
                cells,
                [mu_pa.into(), kappa_pa.into()],
                membrane_moduli,
                cell_moduli.to_vec(),
            )
        }
        (Material::Membrane { tension_n_m, area_n_m }, None) => (
            Kind::Soft,
            material::rest(mesh)?,
            vec![],
            [0., 0.],
            [tension_n_m.into(), area_n_m.into()],
            vec![],
        ),
        (Material::Solid { .. }, None) => return Err("supply a volume via volumes= for solid parts".into()),
        (_, Some(_)) => return Err("supply volumes only for solid parts".into()),
    })
}

fn resolve_body_node(
    node: NodeRef,
    surface: usize,
    interior_count: usize,
    ids: &BTreeMap<u64, usize>,
) -> Result<u32, String> {
    let idx = match node {
        NodeRef::Surface(id) => ids.get(&id).copied().ok_or_else(|| format!("unknown point ID {id}"))?,
        NodeRef::Interior(InteriorRef { interior }) => {
            let local = interior as usize;
            if local >= interior_count {
                return Err(format!(
                    "interior node {interior} out of range (body has {interior_count} interior nodes)"
                ));
            }
            surface + local
        }
    };
    Ok(u32_index(idx))
}

fn resolve_segments(
    body: &Body,
    surface: usize,
    interior_count: usize,
    ids: &BTreeMap<u64, usize>,
) -> Result<Vec<Segment>, String> {
    body.segments
        .iter()
        .map(|s| {
            Ok(Segment {
                a: resolve_body_node(s.a, surface, interior_count, ids)?,
                b: resolve_body_node(s.b, surface, interior_count, ids)?,
                rest_m: s.rest_m,
                stiffness_n_m: s.stiffness_n_m,
                tension_only: s.tension_only,
            })
        })
        .collect()
}

fn resolve_hinges(body: &Body, ids: &BTreeMap<u64, usize>) -> Result<Vec<Hinge>, String> {
    body.hinges
        .iter()
        .map(|h| {
            let mut verts = [0u32; 4];
            for (slot, &id) in verts.iter_mut().zip(&h.verts) {
                let idx = ids.get(&id).copied().ok_or_else(|| format!("unknown point ID {id}"))?;
                *slot = u32_index(idx);
            }
            Ok(Hinge {
                verts,
                rest_angle: h.rest_angle,
                edge_over_height: h.edge_over_height,
                stiffness: h.stiffness,
            })
        })
        .collect()
}

fn u32_index(i: usize) -> u32 {
    u32::try_from(i).expect("point counts fit in u32")
}

fn check_surface(mesh: &Mesh, cells: &[[u32; 4]]) -> Result<(), String> {
    let mut faces = tet_boundary(cells)?;
    let mut supplied: Vec<[u32; 3]> = mesh.indices.to_vec();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PinSpec;

    #[test]
    fn bending_scales_compose_once_per_region_and_surface_point() {
        let mut mesh = Mesh {
            positions: [[0.; 3]; 4].into(),
            indices: [[0, 1, 2], [1, 0, 3]].into(),
            regions: BTreeMap::from([("all".into(), [0, 1].into()), ("one".into(), [1].into())]),
            ..Mesh::default()
        };
        let body: Body =
            serde_json::from_str(r#"{"bending_nm":0.01,"bending_regions":{"all":2,"one":3}}"#).expect("body");
        let column = |rows| kata_model::Attribute::floats(1, rows);
        mesh.attributes
            .insert("bending_scale".into(), column([1., 0.5, 1., 0.]));
        let (_, scales) = bending(&mesh, &body, Kind::Soft, false).expect("scales");
        assert_eq!(scales, [6., 3., 2., 0.]);
        for invalid in [-1., f32::NAN, f32::INFINITY] {
            mesh.attributes
                .insert("bending_scale".into(), column([1., invalid, 1., 1.]));
            assert!(bending(&mesh, &body, Kind::Soft, false).is_err());
        }
    }

    #[test]
    fn zero_pin_tolerance_is_soft_elastic_pin() {
        let mut body: Body = serde_json::from_str("{}").expect("empty body");
        body.pins.push(PinSpec {
            points: vec![0],
            interior: vec![],
            targets: vec![[0.0, 0.0, 1.0]],
            stiffness_n_m: 100.0,
            tolerance_m: Some(0.0),
        });
        let ids = BTreeMap::from([(0_u64, 0_usize), (1, 1)]);
        let mut target = vec![DVec3::ZERO, DVec3::X];
        let (fixed, pin_tol, groups, anchored) =
            build_pins(&body, false, 2, &ids, &mut target, (1e6, 1e-4)).expect("zero tolerance accepted");
        assert!(!fixed[0]);
        assert_eq!(pin_tol[0], None);
        assert!(anchored[0]);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].tolerance_m.to_bits(), 0.0_f64.to_bits());

        body.pins[0].tolerance_m = Some(-1e-4);
        assert!(build_pins(&body, false, 2, &ids, &mut target, (1e6, 1e-4)).is_err());
    }
}
