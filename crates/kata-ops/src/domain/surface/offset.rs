use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use kata_kernel::resample::{Placement, Stencil, resample};
use kata_lib::{mesh::vertex_normals, panels::face_range, project::Projector, subd, topology::edge_key};
use kata_model::{EDIT_TY, Level, MM_PER_M, Mesh, OpSpec, Param, PartTree, SemanticPath, Step, Ty, Values, element_id};
use serde_json::{Value, json};

use crate::core::patch;
use crate::recipe::replay::{self, Parameter, Ran};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input};
use kata_lib::subd::patch::{crossings, lining};

const SCALE: Param = param("scale", "Name of a scalar point attribute multiplying the distance.")
    .of(Ty::Str)
    .keyword()
    .optional();
const CHANGES: &[&str] = &["<path>/*", "<parts reading path>/*"];
const ERRORS: &[&str] = &["invalid_input", "unknown_part"];

pub(super) const OFFSET: OpSpec = op(
    patch::OFFSET,
    "Apply a signed normal offset to a polygon cage. Inspect replay.notes for closest separation, flipped triangles and crossings.",
    &[CHARACTER,PATH,param("distance_m","Signed distance along the normal, positive outward.").of(Ty::Float).unit("m"), SCALE],
    CHANGES,
).returns(EDIT_TY).errors(ERRORS);

pub(super) const SHELL: OpSpec = op(
    patch::SHELL,
    "Keep the front, add an inward lining and connect the boundary with rim quads. Inspect replay.notes for closest separation, flipped triangles, crossings, omitted attributes and level-one limit separation.",
    &[CHARACTER,PATH,param("thickness_m","Positive distance inward.").of(Ty::Float).unit("m"), SCALE,
    param("rim","Boundary edges to close as stable point ID pairs. Omit to close all borders.").of(Ty::List(&Ty::Tuple(&[Ty::Int,Ty::Int]))).keyword().optional().unit("point IDs")],
    CHANGES,
).returns(EDIT_TY).errors(ERRORS);

pub(super) fn run_offset(args: &Args<'_>) -> Result<Out, Error> {
    apply(args, OFFSET.name, json!({"distance_m":args.json::<f64>("distance_m")?}))
}

pub(super) fn run_shell(args: &Args<'_>) -> Result<Out, Error> {
    apply(
        args,
        SHELL.name,
        json!({"thickness_m":args.json::<f64>("thickness_m")?,"rim":args.json_opt::<Vec<[u64;2]>>("rim")?}),
    )
}

fn apply(args: &Args<'_>, op: &'static str, mut params: Value) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    crate::part(tree, path)?;
    let key = crate::parse(path)?;
    params["scale"] = json!(args.str_opt("scale")?);
    let (value, report) = replay::append_step(tree, &key, Step::new(op, params))?;
    let recipe = &value.parts[&key].recipe;
    let index = recipe.len() - 1;
    let mut receipt = Receipt::new(op, tree, &value).with("step", recipe[index].name(index));
    report.annotate(&mut receipt);
    let step = &recipe[index];
    let mut args = step.params.clone();
    args["path"] = json!(path);
    receipt.repeat_with(args);
    Ok(Out::edit(receipt.into_edit(value)))
}

fn readings(note: &Value) -> crate::receipt::Readings {
    let mut rows = crate::receipt::Readings::default();
    let gap = &note["front_to_offset"]["worst"];
    rows.effect("worst front separation", &gap["requested_mm"], &gap["actual_mm"], "mm");
    for field in ["flipped", "collapsed"] {
        let count = note[field].as_array().expect("triangle indices").len();
        rows.check(field, crate::receipt::Status::tested(count == 0), 0, count, "triangles");
    }
    let crossings = &note["crossings"]["count"];
    rows.check(
        "crossings",
        crate::receipt::Status::tested(crossings == 0),
        0,
        crossings,
        "pairs",
    );
    rows
}

fn normal(points: &[[f32; 3]], tri: [u32; 3]) -> DVec3 {
    let [a, b, c] = tri.map(|i| DVec3::from(points[i as usize].map(f64::from)));
    (b - a).cross(c - a)
}

fn displaced(mesh: &Mesh, distance: f64, field: Option<&str>) -> Result<(Mesh, Vec<f64>), String> {
    let mut offsets = vec![distance; mesh.positions.len()];
    if let Some(name) = field {
        let attr = mesh
            .attributes
            .get(name)
            .ok_or_else(|| format!("no scale attribute {name}"))?;
        let Values::F32(values) = &attr.values else {
            return Err("expected floating point scale".into());
        };
        if attr.level != Level::Point || attr.width != 1 {
            return Err("scale must be a scalar point attribute".into());
        }
        for (d, &k) in offsets.iter_mut().zip(values.iter()) {
            *d *= f64::from(k);
        }
    }
    let ids = mesh.point_keys();
    let mut normals = BTreeMap::<u64, DVec3>::new();
    for &tri in mesh.indices.iter() {
        let n = normal(&mesh.positions, tri);
        for v in tri {
            *normals.entry(ids[v as usize]).or_default() += n;
        }
    }
    let mut updated = mesh.clone();
    let mut points = Vec::new();
    for (v, &id) in ids.iter().enumerate() {
        let n = normals
            .get(&id)
            .and_then(|n| n.try_normalize())
            .ok_or_else(|| format!("undefined normal at point {id}"))?;
        points.push(
            (DVec3::from(mesh.positions[v].map(f64::from)) + offsets[v] * n)
                .as_vec3()
                .to_array(),
        );
    }
    updated.positions = points.into();
    Ok((updated, offsets))
}

fn shell(front: &Mesh, back: &Mesh, rim: Option<Vec<[u64; 2]>>) -> Result<(Mesh, Vec<String>), String> {
    let ids = front.point_keys();
    let n = u32::try_from(ids.len()).map_err(|e| e.to_string())?;
    let count = front.indices.len();
    let mut edges = BTreeMap::new();
    let mut triangles = front.indices.to_vec();
    let mut parents: Vec<_> = (0u32..).take(count).map(Some).collect();
    let polys = front.polygons();
    let mut sizes: Vec<_> = polys
        .iter()
        .map(|p| u32::try_from(p.corners.len()).expect("polygon"))
        .collect();
    sizes.extend_from_within(..);
    let mut faces = front.face_keys().into_owned();
    faces.extend(front.face_keys().iter().copied().map(lining));
    for poly in &polys {
        for i in poly.triangles.clone().rev() {
            let [a, b, c] = front.indices[i];
            triangles.push([a + n, c + n, b + n]);
            parents.push(u32::try_from(i).ok());
            for (u, v) in [(a, b), (b, c), (c, a)] {
                edges
                    .entry(edge_key(ids[u as usize], ids[v as usize]))
                    .and_modify(|e| *e = None)
                    .or_insert(Some((u, v, i)));
            }
        }
    }
    let mut selected = rim.map(|pairs| pairs.into_iter().map(|[a, b]| edge_key(a, b)).collect::<BTreeSet<_>>());
    for ((a, b), edge) in edges {
        if let Some((u, v, i)) = edge
            && selected.as_mut().is_none_or(|ids| ids.remove(&(a, b)))
        {
            triangles.extend([[v, u, u + n], [v, u + n, v + n]]);
            parents.extend([u32::try_from(i).ok(); 2]);
            sizes.push(4);
            faces.push(element_id(&[a, b, lining(a), lining(b)]));
        }
    }
    if let Some(edge) = selected.and_then(|s| s.into_iter().next()) {
        return Err(format!("missing boundary edge {edge:?}"));
    }
    let placement = Placement {
        point_ids: ids.iter().copied().chain(ids.iter().copied().map(lining)).collect(),
        positions: front.positions.iter().chain(back.positions.iter()).copied().collect(),
    };
    let stencil = Stencil {
        step: u64::from_le_bytes(*b"shell_in"),
        rows: (0..n).chain(0..n).map(|i| vec![(i, 1.)]).collect(),
        indices: triangles.into(),
        parents,
        placement: Some(placement),
        polygon_sizes: Some(sizes.into()),
        ..Stencil::default()
    };
    let sampled = resample(front, &stencil)?;
    let mut mesh = sampled.mesh;
    mesh.face_ids = Some(faces.into());
    for (label, begin, end) in [
        ("front", 0, count),
        ("lining", count, 2 * count),
        ("rim", 2 * count, mesh.indices.len()),
    ] {
        if mesh.regions.insert(label.into(), face_range(begin, end)?).is_some() {
            return Err(format!("shell needs a free region named {label}"));
        }
    }
    Ok((mesh, sampled.dropped))
}

fn separation(from: &Mesh, to: &Mesh, offsets: &[f64]) -> Result<Value, String> {
    let project = Projector::new(to, None)?;
    let mut worst = Value::Null;
    let mut min = f64::INFINITY;
    let mut max = -1.;
    let keys = from.point_keys();
    let mm = f64::from(MM_PER_M);
    for (i, &p) in from.positions.iter().enumerate() {
        let hit = project.closest(p);
        let actual = f64::from(hit.distance);
        min = min.min(actual);
        let error = (actual - offsets[i].abs()).abs();
        if error > max {
            max = error;
            worst = json!({"vertex":i,"point_id":keys[i],"opposite":hit.anchor,"requested_mm":offsets[i].abs()*mm,"actual_mm":actual*mm});
        }
    }
    Ok(json!({"min_mm":min*mm,"max_abs_error_mm":max*mm,"worst":worst}))
}

fn limit_thickness(mesh: &Mesh) -> Result<Value, String> {
    let skin = subd::evaluate(mesh, 1)?;
    let view = Mesh {
        positions: skin.positions,
        indices: skin.indices,
        regions: skin.regions,
        ..Mesh::default()
    };
    let mut report = json!({"level":1,"crossings":crossings(&view)?});
    for (from, to) in [("front", "lining"), ("lining", "front")] {
        let vertices: BTreeSet<_> = view.regions[from]
            .iter()
            .flat_map(|&f| view.indices[f as usize])
            .collect();
        let projector = Projector::new(&view, Some(to))?;
        let mut distances = Vec::with_capacity(vertices.len());
        let mut min = f64::INFINITY;
        let mut worst = Value::Null;
        for v in vertices {
            let hit = projector.closest(view.positions[v as usize]);
            let mm = f64::from(hit.distance) * f64::from(MM_PER_M);
            distances.push(mm);
            if mm < min {
                min = mm;
                worst = json!({"vertex":v,"opposite":hit.anchor});
            }
        }
        report[from] = json!({"min_mm":min,"median_mm":kata_model::interpolated_percentile(&distances,50.),"samples":distances.len(),"worst":worst});
    }
    Ok(report)
}

pub(super) fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let front = &tree.parts[path];
    subd::validate_cage(front).map_err(input)?;
    let (settings, distance) = patch::offset(step)?;
    let solid = step.op == SHELL.name;
    let (back, offsets) = displaced(front, distance, settings.scale.as_deref()).map_err(input)?;
    if solid && offsets.iter().any(|&d| d >= 0.) {
        return Err(input("shell thickness must be positive at every point"));
    }
    let mut flips = Vec::new();
    let mut collapsed = Vec::new();
    for (i, &tri) in front.indices.iter().enumerate() {
        let n = normal(&back.positions, tri);
        if n.length_squared() == 0. {
            collapsed.push(i);
        } else if n.dot(normal(&front.positions, tri)) <= 0. {
            flips.push(i);
        }
    }
    let outward = separation(front, &back, &offsets).map_err(input)?;
    let inward = separation(&back, front, &offsets).map_err(input)?;
    let (mut mesh, dropped) = if solid {
        shell(front, &back, settings.rim).map_err(input)?
    } else {
        (back, vec![])
    };
    mesh.normals = Some(vertex_normals(&mesh.positions, &mesh.indices));
    subd::validate_cage(&mesh).map_err(input)?;
    let mut notes = json!({"front_to_offset":outward,"offset_to_front":inward,"flipped":flips,"collapsed":collapsed,
        "crossings":crossings(&mesh).map_err(input)?,"omitted_attributes":dropped});
    if solid {
        notes["limit"] = limit_thickness(&mesh).map_err(input)?;
    }
    notes["readings"] = json!(readings(&notes));
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

pub(super) const fn layer(op: &'static str) -> replay::Replay {
    replay::Replay::new(op, rebuild).parameters(|step, _, _| {
        let pointer = if step.op == SHELL.name {
            "/thickness_m"
        } else {
            "/distance_m"
        };
        Ok(vec![Parameter {
            pointer: pointer.into(),
            unit: "m",
        }])
    })
}
