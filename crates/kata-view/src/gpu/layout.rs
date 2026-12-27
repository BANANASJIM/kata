use std::collections::{BTreeMap, BTreeSet};

use super::shadows;
use super::textures::{SamplerKey, sampler_key};
use crate::Error;
use crate::material::{StructuredMaterial, bind};
use crate::program::Program;

/// Active textured inputs and their deduplicated shared sampler pool for one render pass.
pub(super) struct InputPlan {
    pub(super) active: BTreeSet<String>,
    pub(super) pool: Vec<SamplerKey>,
    pub(super) input_samplers: BTreeMap<String, Vec<usize>>,
}

impl InputPlan {
    pub(super) fn slot_of(&self, key: SamplerKey) -> Option<usize> {
        self.pool.iter().position(|entry| *entry == key)
    }
}

pub(super) fn plan_inputs(program: &Program, materials: &[Option<&StructuredMaterial>]) -> InputPlan {
    let mut active = BTreeSet::new();
    let mut pool: Vec<SamplerKey> = Vec::new();
    let mut input_samplers: BTreeMap<String, Vec<usize>> = BTreeMap::new();

    for (name, input) in &program.manifest.inputs {
        let encoding = Program::encoding(input);
        let mut used_slots = Vec::new();
        for material in materials {
            let Some(texture) = bind(input, *material).texture else {
                continue;
            };
            let key = sampler_key(Some(texture), encoding);
            let slot = pool.iter().position(|entry| *entry == key).unwrap_or_else(|| {
                pool.push(key);
                pool.len() - 1
            });
            if !used_slots.contains(&slot) {
                used_slots.push(slot);
            }
        }
        if !used_slots.is_empty() {
            used_slots.sort_unstable();
            active.insert(name.clone());
            input_samplers.insert(name.clone(), used_slots);
        }
    }
    InputPlan {
        active,
        pool,
        input_samplers,
    }
}

pub(super) fn input_layout(
    device: &wgpu::Device,
    program: &Program,
    materials: &[Option<&StructuredMaterial>],
) -> Result<(InputPlan, Layouts), Error> {
    let plan = plan_inputs(program, materials);
    let count = plan.active.len();
    let pool_count = plan.pool.len();
    let limits = device.limits();
    let shadows = program.reads.material.contains("shadows");
    let total_textures = count + 3 + usize::from(shadows);
    let total_samplers = pool_count + 2 + usize::from(shadows);
    if total_textures > limits.max_sampled_textures_per_shader_stage as usize
        || total_samplers > limits.max_samplers_per_shader_stage as usize
    {
        return Err(Error::Pipeline(format!(
            "{total_textures} textures and {total_samplers} samplers exceed device limits ({} textures, {} samplers)",
            limits.max_sampled_textures_per_shader_stage, limits.max_samplers_per_shader_stage
        )));
    }
    let layouts = Layouts::new(device, pool_count, count, shadows);
    Ok((plan, layouts))
}

pub(super) struct Layouts {
    pub(super) camera: wgpu::BindGroupLayout,
    pub(super) material: wgpu::BindGroupLayout,
    pub(super) inputs: wgpu::BindGroupLayout,
    pub(super) shadows: Option<wgpu::BindGroupLayout>,
}

impl Layouts {
    pub(super) fn new(device: &wgpu::Device, pool_samplers: usize, inputs: usize, shadows: bool) -> Self {
        let uniform = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries })
        };
        let pool_u32 = u32::try_from(pool_samplers).expect("sampler pool fits");
        let mut own = vec![uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT)];
        for slot in 0..pool_u32 {
            own.push(sampler(1 + slot));
        }
        for index in 0..u32::try_from(inputs).expect("inputs fit") {
            own.push(texture(1 + pool_u32 + index));
        }
        Self {
            camera: layout(&[
                uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ]),
            material: layout(&[
                uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                texture(1),
                sampler(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture(4),
                sampler(5),
            ]),
            inputs: layout(&own),
            shadows: shadows.then(|| shadows::layout(device)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use kata_model::{ColorSpace, Mesh};
    use serde_json::json;

    use super::plan_inputs;
    use crate::material;
    use crate::program::Program;
    use crate::recipe::Recipe;
    use crate::scene::{PartInput, Scene};
    use crate::{SceneInput, TextureData};

    #[test]
    fn sampler_pool_deduplicates_20_active_inputs_into_minimal_slots() {
        let mesh = Mesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
            indices: vec![[0, 1, 2]].into(),
            uvs: Some(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].into()),
            ..Mesh::default()
        };
        let slots = ["material/m".to_owned()];
        let img = TextureData::Rgba8 {
            size: [1, 1],
            pixels: vec![255, 255, 255, 255],
            color_space: ColorSpace::Linear,
        };
        let mut images = BTreeMap::new();
        for i in 0..20 {
            images.insert(format!("image/t{i}"), img.clone());
        }
        let materials = BTreeMap::from([(
            "material/m".to_owned(),
            json!({
                "open_pbr": {
                    "specular_roughness": {"image": "image/t0"},
                    "base_metalness": {"image": "image/t1"},
                    "geometry_normal": {"image": "image/t2"},
                    "emission_color": {"image": "image/t3"}
                },
                "kata_toon": {
                    "shade_color": {"image": "image/t4"},
                    "mid_color": {"image": "image/t5"},
                    "ramp_id": {"image": "image/t6"},
                    "ramp_texture": {"image": "image/t7"},
                    "occlusion": {"image": "image/t8"},
                    "occlusion_shadow_bias": {"image": "image/t9"},
                    "shading_shift": {"image": "image/t10"},
                    "matcap": {"image": "image/t11"},
                    "matcap_mask": {"image": "image/t12"},
                    "rim": {"color": {"image": "image/t13"}},
                    "outline": {"width_texture": {"image": "image/t14"}, "color": {"image": "image/t15"}},
                    "shadow_threshold": {"image": "image/t16"},
                    "shadow_threshold_mask": {"image": "image/t17"},
                    "specular_band": {"strength": {"image": "image/t18"}, "color": {"image": "image/t19"}}
                }
            }),
        )]);
        let parts = vec![PartInput {
            name: "tri",
            slots: &slots,
            assignments: &[0],
            mesh: &mesh,
            positions: &mesh.positions,
            normals: None,
            edges: &[],
            triangle_colors: &[],
            edge_colors: &[],
        }];
        let scene = Scene::from_parts(&parts, &Recipe::default())
            .expect("scene")
            .batches()
            .expect("batches");
        let input = SceneInput {
            parts,
            materials: &materials,
            images: &images,
        };
        let prepared = material::prepare(&input, &scene, [0.5; 3]).expect("prepare");
        let program = Program::builtin("hybrid").expect("hybrid");
        let mats = [Some(&prepared.materials["material/m"])];

        let plan = plan_inputs(&program, &mats);
        assert_eq!(plan.active.len(), 20, "expected 20 active group-2 textures");
        // 20 distinct textures collapse into just 3 samplers: linear-repeat, nearest-repeat (ramp_id), linear-clamp-nomip (ramp_texture).
        assert_eq!(
            plan.pool.len(),
            3,
            "expected 3 deduplicated samplers, got {:?}",
            plan.pool
        );
    }
}
