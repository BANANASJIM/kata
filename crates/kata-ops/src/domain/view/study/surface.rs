use kata_lib::project::{Projector, Sample, area_samples};
use kata_model::{Anchor, MM_PER_M, Mesh, PartTree, SemanticPath, nearest_rank_quantile};
use serde_json::{Value, json};

use super::super::address::Address;
use super::Study;
use super::plan::{Plan, Region, Role, Sampling};
use crate::{Error, input};

struct Surface<'a> {
    tree: &'a PartTree,
    role: Role,
    levels: Option<&'a crate::core::subdivision::Levels>,
    mesh: Mesh,
    source: Vec<(&'a SemanticPath, u32)>,
}

impl<'a> Surface<'a> {
    fn new(tree: &'a PartTree, role: Role, plan: &'a Plan, region: Option<&Region>) -> Result<Self, Error> {
        let evaluated = plan.registration[&role].positions(tree)?;
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        let mut source = Vec::new();
        for (path, part) in &tree.parts {
            if !plan.includes(path) {
                continue;
            }
            let offset = u32::try_from(positions.len()).map_err(|_| input("too many points in review selection"))?;
            positions.extend_from_slice(&evaluated[path]);
            let select = region.map_or(&plan.parts, |r| &r.select);
            let selected = kata_view::selected_faces(path, &part.regions, part.indices.len(), select);
            for ((face, tri), on) in (0u32..).zip(part.indices.iter()).zip(selected) {
                if on {
                    indices.push(tri.map(|v| v + offset));
                    source.push((path, face));
                }
            }
        }
        Ok(Self {
            tree,
            role,
            levels: plan.subdivision.get(&role),
            mesh: Mesh {
                positions: positions.into(),
                indices: indices.into(),
                ..Mesh::default()
            },
            source,
        })
    }

    fn sample(
        &self,
        region: &Region,
        sampling: Sampling,
        images: &[kata_view::Render],
        index: usize,
    ) -> Result<Vec<Sample>, Error> {
        let Sampling::Area(count) = sampling else {
            let image = &images[index];
            return Ok(image
                .id
                .iter()
                .enumerate()
                .filter_map(|(i, _)| {
                    let hit = image.surface_hit(image.pixel(i))?;
                    let face = self.source.binary_search(&(hit.path, hit.anchor.face)).ok()?;
                    region.contains(hit.point).then_some(Sample {
                        face,
                        point: hit.point,
                        barycentric: hit.anchor.barycentric,
                    })
                })
                .collect());
        };
        let mesh = &self.mesh;
        let faces: Vec<_> = mesh
            .indices
            .iter()
            .enumerate()
            .filter_map(|(face, tri)| {
                let overlaps = region.bounds.is_none_or(|[lo, hi]| {
                    let points = tri.map(|v| mesh.positions[v as usize]);
                    (0..3).all(|k| points.iter().any(|p| p[k] >= lo[k]) && points.iter().any(|p| p[k] <= hi[k]))
                });
                overlaps.then_some(face)
            })
            .collect();
        if faces.is_empty() {
            return Ok(Vec::new());
        }
        let mut samples = area_samples(mesh, &faces, count).map_err(input)?;
        samples.retain(|s| region.contains(s.point));
        Ok(samples)
    }

    fn address(&self, triangle: usize, barycentric: [f32; 3], point: [f32; 3]) -> Value {
        let (path, face) = self.source[triangle];
        let part = &self.tree.parts[path];
        let mut sample = json!(Address::new(path, part, Anchor { face, barycentric }));
        if let Some(level) = self.levels.and_then(|levels| levels.get(path)) {
            sample["level"] = json!(level);
            sample["role"] = json!(self.role);
        }
        sample["point"] = json!(point);
        sample
    }

    fn project(&self) -> Result<Option<Projector>, Error> {
        if self.source.is_empty() {
            return Ok(None);
        }
        Projector::new(&self.mesh, None).map(Some).map_err(input)
    }
}

pub(super) fn reference(study: &Study) -> Result<Projector, Error> {
    Surface::new(&study.inputs[0].1, Role::Reference, &study.plan, None)?
        .project()?
        .ok_or_else(|| input("error needs reference triangles"))
}

fn distances(
    from: &Surface,
    to: &Surface,
    samples: &[Sample],
    projector: Option<&Projector>,
    region: &Region,
    reverse: bool,
) -> Value {
    let Some(target) = projector.filter(|_| !samples.is_empty()) else {
        return json!({"status":"unknown","count":samples.len(),"reason":if projector.is_none(){"no destination triangles"}else{"no source samples in region"}});
    };
    let mut errors: Vec<_> = samples
        .iter()
        .map(|s| target.closest(s.point).distance * MM_PER_M)
        .collect();
    let (index, _) = errors
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("nonempty samples");
    let s = samples[index];
    let hit = target.closest(s.point);
    let a = from.address(s.face, s.barycentric, s.point);
    let b = to.address(hit.anchor.face as usize, hit.anchor.barycentric, hit.point);
    let (reference, fit) = if reverse { (a, b) } else { (b, a) };
    errors.sort_by(f32::total_cmp);
    let n = errors.len();
    #[allow(clippy::cast_precision_loss)]
    let mean = errors.iter().copied().map(f64::from).sum::<f64>() / n as f64;
    json!({"status":"known","count":n,"mean_mm":mean,"p95_mm":nearest_rank_quantile(&errors,0.95),
        "p99_mm":nearest_rank_quantile(&errors,0.99),"max_mm":errors[n-1],
        "over_tolerance":errors.iter().filter(|&&d|f64::from(d)>region.tolerance_mm).count(),
        "worst":{"reference":reference,"fit":fit}})
}

pub(super) fn compare(study: &Study, images: &[kata_view::Render]) -> Result<Value, Error> {
    let plan = &study.plan;
    let mut report = json!({});
    for (name, region) in &plan.regions {
        let reference = Surface::new(&study.inputs[0].1, Role::Reference, plan, Some(region))?;
        let target = reference.project()?;
        let probes = reference.sample(region, plan.samples, images, 0)?;
        let mut row = json!({"tolerance_mm":region.tolerance_mm});
        for (index, (role, tree)) in study.inputs.iter().enumerate().skip(1) {
            let fit = Surface::new(tree, *role, plan, Some(region))?;
            let forward = distances(
                &fit,
                &reference,
                &fit.sample(region, plan.samples, images, index)?,
                target.as_ref(),
                region,
                false,
            );
            let reverse = distances(&reference, &fit, &probes, fit.project()?.as_ref(), region, true);
            row[role.name()] = json!({"to_reference":forward,"from_reference":reverse});
        }
        if row.get("baseline").is_some() {
            for direction in ["to_reference", "from_reference"] {
                row["delta"][direction] = super::metrics::delta(
                    &row["candidate"][direction],
                    &row["baseline"][direction],
                    &["mean_mm", "p95_mm", "p99_mm", "max_mm"],
                );
            }
        }
        report[name] = row;
    }
    Ok(report)
}
