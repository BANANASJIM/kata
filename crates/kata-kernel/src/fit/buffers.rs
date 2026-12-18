use super::{
    Sample, Training,
    strain::Strain,
    topology::{Topology, supports},
};
use crate::gpu::{self, Buffer, Dispatch, Program, index};
use std::sync::OnceLock;

pub(super) struct Scene {
    program: &'static Program,
    buffers: Vec<Buffer>,
}

fn program() -> Result<&'static Program, String> {
    static CACHE: OnceLock<Result<Program, String>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            Program::new(
                &source(),
                &["metric", "form", "search", "residual", "adapt", "movement"],
            )
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn source() -> String {
    gpu::wgsl(&[
        include_str!("state.wgsl"),
        super::SURFACE_GRADIENT,
        include_str!("strain.wgsl"),
        include_str!("simplex.wgsl"),
    ])
}

fn config(data: &Training<'_>, points: usize, spec: Option<&Strain>) -> [u32; 12] {
    let mut words = [0; 12];
    words[..4].copy_from_slice(
        &[
            data.samples.len(),
            points,
            data.samples[0].transforms.len(),
            data.candidates.len(),
        ]
        .map(index),
    );
    if let Some(s) = spec {
        words[4..9].copy_from_slice(
            &[
                s.length_m * s.length_m,
                s.ceiling_m * s.ceiling_m,
                s.target,
                s.ratio[0],
                s.ratio[1],
            ]
            .map(f32::to_bits),
        );
        if let Some(b) = &s.bending {
            words[9] = b.normal_weight.to_bits();
            words[10] = (b.length_m * b.length_m).to_bits();
        }
    }
    words[11] = (data.prior_m * data.prior_m).to_bits();
    words
}

fn observations(samples: &[Sample<'_>]) -> Vec<[f32; 4]> {
    samples
        .iter()
        .flat_map(|s| {
            s.positions
                .iter()
                .enumerate()
                .map(|(i, &[x, y, z])| [x, y, z, s.importance.map_or(1., |v| v[i])])
        })
        .collect()
}

impl Scene {
    pub fn new(data: &Training<'_>, mesh: &Topology, spec: Option<&Strain>, selected: usize) -> Result<Self, String> {
        let ctx = gpu::context()?;
        let n = mesh.vertices.len();
        let samples = data.samples.len();
        let cols = data.candidates.len();
        let motions: Vec<_> = data
            .samples
            .iter()
            .flat_map(|s| s.transforms.iter().map(glam::Mat4::to_cols_array))
            .collect();
        let rows: Vec<_> = mesh.vertices.iter().map(super::topology::Vertex::row).collect();
        let joints: Vec<_> = data.candidates.iter().copied().map(u32::from).collect();
        let cfg = config(data, n, spec);
        let input = ctx.upload(&observations(&data.samples))?;
        let order = ctx.upload(&(0..=index(n)).map(|i| i.saturating_sub(1)).collect::<Vec<_>>())?;
        let buffers = vec![
            ctx.upload(&cfg)?,
            ctx.upload(&mesh.vertices)?,
            ctx.upload(&rows)?,
            input,
            ctx.upload(&motions)?,
            ctx.upload(&joints)?,
            ctx.upload(&mesh.links)?,
            ctx.upload(&mesh.faces)?,
            ctx.array::<f32>(mesh.faces.len() * samples)?,
            order,
            ctx.upload(&supports(data.candidates, None, data.limit))?,
            ctx.array::<[f32; 4]>(samples * n)?,
            ctx.array::<[f32; 12]>(samples * selected)?,
            ctx.array::<f32>(cols * cols * selected)?,
            ctx.array::<u32>(3)?,
            ctx.array::<[f32; 4]>(if spec.is_some() { samples * n } else { 0 })?,
        ];
        Ok(Self {
            program: program()?,
            buffers,
        })
    }

    pub fn bind(&self, name: &str, count: usize, slots: &[usize]) -> Dispatch {
        self.program.bind(
            name,
            count,
            &slots.iter().map(|&s| (index(s), &self.buffers[s])).collect::<Vec<_>>(),
        )
    }

    pub fn sweep(
        &mut self,
        data: &Training<'_>,
        groups: &[Vec<usize>],
        initial: bool,
    ) -> Result<Vec<Dispatch>, String> {
        let ctx = gpu::context()?;
        let mut jobs = Vec::new();
        let supports = if initial && data.seed.is_some() {
            Some(ctx.upload(&supports(data.candidates, data.seed, data.limit))?)
        } else {
            None
        };
        for ids in groups {
            let job = ctx.upload(
                &std::iter::once(u32::from(initial))
                    .chain(ids.iter().copied().map(index))
                    .collect::<Vec<_>>(),
            )?;
            let old = std::mem::replace(&mut self.buffers[9], job);
            let count = ids.len() * data.samples.len();
            jobs.push(self.bind("metric", count, &[0, 1, 3, 6, 8, 9, 11, 12, 14]));
            jobs.push(self.bind(
                "form",
                ids.len() * data.candidates.len().pow(2),
                &[0, 1, 3, 4, 5, 9, 12, 13],
            ));
            let active = supports.as_ref().unwrap_or(&self.buffers[10]);
            jobs.push(self.program.bind(
                "search",
                ids.len() * gpu::LANES as usize,
                &[
                    (0, &self.buffers[0]),
                    (2, &self.buffers[2]),
                    (5, &self.buffers[5]),
                    (9, &self.buffers[9]),
                    (10, active),
                    (13, &self.buffers[13]),
                    (14, &self.buffers[14]),
                ],
            ));
            if !initial {
                jobs.push(self.bind("residual", count, &[0, 1, 2, 3, 4, 9, 11]));
            }
            self.buffers[9] = old;
        }
        Ok(jobs)
    }

    pub fn movement(&self, ids: &[usize], samples: usize) -> Result<Dispatch, String> {
        let task = gpu::context()?.upload(
            &std::iter::once(0)
                .chain(ids.iter().copied().map(index))
                .collect::<Vec<_>>(),
        )?;
        let b = &self.buffers;
        Ok(self.program.bind(
            "movement",
            samples * gpu::LANES as usize,
            &[(0, &b[0]), (9, &task), (11, &b[11]), (14, &b[14]), (15, &b[15])],
        ))
    }

    pub fn motion(&self, job: &Dispatch) -> Result<[f32; 2], String> {
        let ctx = gpu::context()?;
        ctx.write(&self.buffers[14], &[0u32; 3]);
        ctx.run(std::slice::from_ref(job), 1);
        let status = ctx.read::<u32>(&self.buffers[14])?;
        Ok([status[1], status[2]].map(f32::from_bits))
    }

    pub fn check(&self) -> Result<(), String> {
        match gpu::context()?.read::<u32>(&self.buffers[14])?[0] {
            0 => Ok(()),
            1 => Err("strain fitting needs nondegenerate solved triangles".into()),
            _ => Err("invalid fit, check pose scale and target geometry".into()),
        }
    }

    pub fn read<T: bytemuck::Pod>(&self, id: usize) -> Result<Vec<T>, String> {
        gpu::context()?.read(&self.buffers[id])
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn wgsl_is_valid() {
        crate::gpu::validate(&super::source()).expect("WGSL validates");
    }
}
