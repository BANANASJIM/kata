use super::{design::Layout, layout::Net};
use glam::{DVec2, DVec3};
use kata_model::{Anchor, Mesh};
use std::collections::BTreeMap;

fn index(i: usize) -> u32 {
    u32::try_from(i).expect("head indices fit u32")
}

fn mark(mesh: &mut Mesh, name: &str, id: usize) {
    let (face, corner) = mesh
        .indices
        .iter()
        .enumerate()
        .find_map(|(i, q)| q.iter().position(|&x| x == index(id)).map(|j| (i, j)))
        .expect("connected net");
    let mut barycentric = [0.; 3];
    barycentric[corner] = 1.;
    mesh.landmarks.insert(
        name.to_string(),
        Anchor {
            face: index(face),
            barycentric,
        },
    );
}

fn region(layout: &Layout, p: DVec2) -> &'static str {
    let [wide, low, high] = layout.nose;
    if p.x.abs() < wide && (low..high).contains(&p.y) {
        "nose"
    } else if p.y >= layout.dome[0] {
        "scalp"
    } else if p.y < layout.fade[1] {
        "neck"
    } else if p.y < layout.mouth[2] {
        "jaw"
    } else if p.y >= layout.eye[3] {
        "forehead"
    } else {
        "cheek"
    }
}

fn preserve_ids(mesh: &mut Mesh, net: &Net) {
    let mut ids = mesh.point_keys().into_owned();
    for (i, &src) in net.points.iter().enumerate() {
        ids[i] = ids[src];
    }
    for (i, id) in ids[net.points.len()..].iter_mut().enumerate() {
        *id = kata_model::element_id(&[net.mounts["ear.L"][0] as u64, i as u64]);
    }
    mesh.point_ids = Some(ids.into());
    let mut faces = mesh.face_keys().into_owned();
    for (i, &src) in net.faces.iter().enumerate() {
        faces[i] = faces[src];
    }
    for (id, q) in faces[net.faces.len()..].iter_mut().zip(&net.quads[net.faces.len()..]) {
        *id = kata_model::element_id(&q.map(|v| v as u64));
    }
    mesh.face_ids = Some(faces.into());
}

pub(super) fn build(l: &Layout, net: &Net, points: &[DVec3], scale: f64) -> Mesh {
    let mut labels = vec![None; points.len()];
    for (&name, rings) in &net.rings {
        for &v in rings.iter().skip(1).flatten() {
            labels[v] = Some(name);
        }
    }
    if !net.mounts.is_empty() {
        let first = net.uv.len();
        let half = (labels.len() - first) / 2;
        labels[first..first + half].fill(Some("ear.L"));
        labels[first + half..].fill(Some("ear.R"));
    }
    let mut regions = BTreeMap::<_, Vec<_>>::new();
    let mut triangles = Vec::new();
    for &q in &net.quads {
        let name = q
            .iter()
            .find_map(|&i| labels[i])
            .unwrap_or_else(|| region(l, q.iter().map(|&i| net.uv[i]).sum::<DVec2>() / 4.));
        let i = index(triangles.len());
        regions.entry(name).or_default().extend([i, i + 1]);
        let [a, b, c, d] = q.map(index);
        triangles.extend([[a, b, c], [a, c, d]]);
    }
    let mut mesh = Mesh {
        positions: points
            .iter()
            .map(|p| (*p * scale).as_vec3().to_array())
            .collect::<Vec<_>>()
            .into(),
        polygon_sizes: Some(vec![4; net.quads.len()].into()),
        indices: triangles.into(),
        regions: regions.into_iter().map(|(k, v)| (k.to_string(), v.into())).collect(),
        ..Mesh::default()
    };
    if !net.mounts.is_empty() {
        preserve_ids(&mut mesh, net);
        for (name, &id) in &net.ear_marks {
            mark(&mut mesh, name, id);
        }
    }
    for (name, uv) in [("chin.bottom", l.chin), ("nose.tip", l.tip)] {
        let i = net
            .uv
            .iter()
            .position(|&p| p == DVec2::from_array(uv))
            .expect("profile station");
        mark(&mut mesh, name, i);
    }
    mark(&mut mesh, "crown", net.crown);
    openings(&mut mesh, net);
    mesh
}

fn openings(mesh: &mut Mesh, net: &Net) {
    for (&name, rings) in &net.rings {
        if net.mounts.contains_key(name) {
            continue;
        }
        let ids = rings.last().expect("rim");
        let half = ids.len() / 2;
        let corners = match name {
            "mouth" => ["R", "L"],
            "eye.L" => ["inner", "outer"],
            _ => ["outer", "inner"],
        };
        for (i, key) in corners.iter().enumerate() {
            mark(mesh, &format!("{name}.{key}"), ids[i * half]);
        }
        for i in 0..=half {
            let j = if name == "eye.R" { half - i } else { i };
            mark(mesh, &format!("{name}.upper.{i:02}"), ids[j]);
            mark(mesh, &format!("{name}.lower.{i:02}"), ids[(ids.len() - j) % ids.len()]);
        }
    }
}

pub(super) fn landmarks(mesh: &Mesh) -> BTreeMap<String, [f32; 3]> {
    mesh.landmarks
        .iter()
        .map(|(name, &anchor)| {
            let p = kata_kernel::spec::point(mesh, &mesh.positions, anchor);
            (name.clone(), (p * kata_model::MM_PER_M).to_array())
        })
        .collect()
}
