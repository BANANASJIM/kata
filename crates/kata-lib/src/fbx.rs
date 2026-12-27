use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use glam::{DAffine3, DMat3, DMat4, DVec3, Mat4};
use kata_image::{DecodedPixels, decode_rgba, encode_image};
use kata_model::{
    AlphaMode, Attribute, Carry, Column, Image, Level, Material, Mesh, Morph, PartTree, Pbr, Report, Skeleton,
    TextureRef, decompose_local,
};
use ufbx::{Matrix, Vec3};

use crate::import::{
    Error, FULL_ROUGH, NO_METAL, Names, SkinTally, Textures, check_joints, count_loss, input, translucent, unique_path,
};

const FORMAT: &str = "FBX";
const BIND_TOLERANCE: f64 = 1e-4;
const DIFFUSE_PROP: &str = "diffuse";
const TARGET_UNIT_METERS: f64 = 1.0;

const fn dmat(matrix: &Matrix) -> DMat4 {
    DMat4::from_cols_array(&[
        matrix.m00, matrix.m10, matrix.m20, 0.0, matrix.m01, matrix.m11, matrix.m21, 0.0, matrix.m02, matrix.m12,
        matrix.m22, 0.0, matrix.m03, matrix.m13, matrix.m23, 1.0,
    ])
}

const fn dvec(vector: Vec3) -> DVec3 {
    DVec3::new(vector.x, vector.y, vector.z)
}

#[allow(clippy::cast_possible_truncation)]
const fn single(vector: DVec3) -> [f32; 3] {
    [vector.x as f32, vector.y as f32, vector.z as f32]
}

fn invertible_mat4(matrix: DMat4) -> Option<DMat4> {
    if !matrix.is_finite() {
        return None;
    }
    let det = DMat3::from_mat4(matrix).determinant();
    if !det.is_finite() || det.abs() <= 1e-30 {
        return None;
    }
    let inverse = matrix.inverse();
    inverse.is_finite().then_some(inverse)
}

const UFBX_NO_INDEX: u32 = u32::MAX;

fn guarded_normal(normal_matrix: DMat4, indices: &[u32], values: &[Vec3], ix: usize) -> Option<[f32; 3]> {
    let idx = *indices.get(ix)?;
    if idx == UFBX_NO_INDEX {
        return None;
    }
    let &raw = values.get(idx as usize)?;
    Some(single(normal_matrix.transform_vector3(dvec(raw)).normalize_or_zero()))
}

fn guarded_uv(indices: &[u32], values: &[ufbx::Vec2], ix: usize) -> Option<[f32; 2]> {
    let idx = *indices.get(ix)?;
    if idx == UFBX_NO_INDEX {
        return None;
    }
    let &uv = values.get(idx as usize)?;
    #[allow(clippy::cast_possible_truncation)]
    Some([uv.x as f32, (1.0 - uv.y) as f32])
}

fn guarded_color(indices: &[u32], values: &[ufbx::Vec4], ix: usize) -> Option<[f32; 4]> {
    let idx = *indices.get(ix)?;
    if idx == UFBX_NO_INDEX {
        return None;
    }
    let &c = values.get(idx as usize)?;
    #[allow(clippy::cast_possible_truncation)]
    Some([c.x as f32, c.y as f32, c.z as f32, c.w as f32])
}

fn guarded_tangent(
    to_world: DMat4,
    normal_matrix: DMat4,
    mesh: &ufbx::Mesh,
    ix: usize,
    neg_det: bool,
) -> Option<[f32; 4]> {
    let t_idx = *mesh.vertex_tangent.indices.get(ix)?;
    if t_idx == UFBX_NO_INDEX {
        return None;
    }
    let &raw_t = mesh.vertex_tangent.values.get(t_idx as usize)?;
    let t = to_world.transform_vector3(dvec(raw_t)).normalize_or_zero();
    let sign = if mesh.vertex_bitangent.exists && mesh.vertex_normal.exists {
        let b_idx = mesh.vertex_bitangent.indices.get(ix).copied().unwrap_or(UFBX_NO_INDEX);
        let n_idx = mesh.vertex_normal.indices.get(ix).copied().unwrap_or(UFBX_NO_INDEX);
        if b_idx != UFBX_NO_INDEX
            && n_idx != UFBX_NO_INDEX
            && let (Some(&raw_b), Some(&raw_n)) = (
                mesh.vertex_bitangent.values.get(b_idx as usize),
                mesh.vertex_normal.values.get(n_idx as usize),
            )
        {
            let b = to_world.transform_vector3(dvec(raw_b)).normalize_or_zero();
            let n = normal_matrix.transform_vector3(dvec(raw_n)).normalize_or_zero();
            if n.cross(t).dot(b) < 0.0 { -1.0_f32 } else { 1.0_f32 }
        } else if neg_det {
            -1.0_f32
        } else {
            1.0_f32
        }
    } else if neg_det {
        -1.0_f32
    } else {
        1.0_f32
    };
    let xyz = single(t);
    Some([xyz[0], xyz[1], xyz[2], sign])
}

fn single_matrix(matrix: DMat4) -> Mat4 {
    Mat4::from_cols_array(&matrix.to_cols_array().map(
        #[allow(clippy::cast_possible_truncation)]
        |value| value as f32,
    ))
}

pub fn read(bytes: &[u8], base: Option<&Path>) -> Result<(PartTree, Report), Error> {
    let options = ufbx::LoadOpts {
        target_axes: ufbx::CoordinateAxes::right_handed_y_up(),
        target_unit_meters: TARGET_UNIT_METERS,
        space_conversion: ufbx::SpaceConversion::ModifyGeometry,
        geometry_transform_handling: ufbx::GeometryTransformHandling::ModifyGeometry,
        inherit_mode_handling: ufbx::InheritModeHandling::Compensate,
        pivot_handling: ufbx::PivotHandling::AdjustToPivot,
        handedness_conversion_axis: ufbx::MirrorAxis::X,
        handedness_conversion_retain_winding: true,
        ..ufbx::LoadOpts::default()
    };
    let scene = ufbx::load_memory(bytes, options).map_err(|error| input(FORMAT, format!("{error:?}")))?;
    let mut report = Report::default();
    let axes = scene.settings.axes;
    report.defaults.push(format!(
        "FBX {}: converted to meters (the file's unit is {} m), +Y up, +Z forward, right-handed (the file's right, \
         up, front are {:?}, {:?}, {:?}); joint rotations keep the file's own axes",
        scene.metadata.version, scene.settings.original_unit_meters, axes.right, axes.up, axes.front,
    ));
    let mut tree = PartTree::default();
    let joints = Joints::new(&scene, &mut report)?;
    tree.skeleton = joints.skeleton(&mut report);
    let materials = read_materials(&scene, base, &mut tree, &mut report);
    let mut tally = SkinTally::default();
    for node in &scene.nodes {
        if let Some(mesh) = node.mesh.as_ref() {
            read_mesh(node, mesh, &joints, &materials, &mut tree, &mut tally, &mut report)?;
        }
    }
    tally.report("FBX", &mut report);
    report_dropped(&scene, &joints, &mut report);
    Ok((tree, report))
}

fn apart(a: &DMat4, b: &DMat4) -> bool {
    a.to_cols_array()
        .iter()
        .zip(b.to_cols_array())
        .any(|(x, y)| (x - y).abs() > BIND_TOLERANCE)
}

struct Joints {
    order: Vec<u32>,
    names: Vec<String>,
    parents: Vec<i32>,
    world: Vec<DMat4>,
    rest: Vec<DMat4>,
    index: HashMap<u32, usize>,
}

impl Joints {
    fn new(scene: &ufbx::Scene, report: &mut Report) -> Result<Self, Error> {
        let mut marked: HashSet<u32> = HashSet::new();
        let mut mark = |node: &ufbx::Node| {
            let mut at = Some(node);
            while let Some(node) = at.filter(|node| !node.is_root) {
                if !marked.insert(node.element.element_id) {
                    break;
                }
                at = node.parent.as_deref();
            }
        };
        for node in scene.nodes.iter().filter(|node| node.bone.is_some()) {
            mark(node);
        }
        for cluster in &scene.skin_clusters {
            if let Some(node) = cluster.bone_node.as_deref() {
                mark(node);
            }
        }
        check_joints(FORMAT, marked.len())?;
        let mut joints = Self {
            order: Vec::new(),
            names: Vec::new(),
            parents: Vec::new(),
            world: Vec::new(),
            rest: Vec::new(),
            index: HashMap::new(),
        };
        let mut taken = Names::default();
        let mut bound: HashMap<u32, DMat4> = HashMap::new();
        let mut disagreeing: HashSet<u32> = HashSet::new();
        for cluster in &scene.skin_clusters {
            if let Some(node) = cluster.bone_node.as_deref() {
                let bind = dmat(&cluster.bind_to_world);
                let first = *bound.entry(node.element.element_id).or_insert(bind);
                if apart(&first, &bind) {
                    disagreeing.insert(node.element.element_id);
                }
            }
        }
        for pose in scene.poses.iter().filter(|pose| pose.is_bind_pose) {
            for bone in &pose.bone_poses {
                bound
                    .entry(bone.bone_node.element.element_id)
                    .or_insert_with(|| dmat(&bone.bone_to_world));
            }
        }
        for node in scene
            .nodes
            .iter()
            .filter(|node| marked.contains(&node.element.element_id))
        {
            let id = node.element.element_id;
            joints.index.insert(id, joints.order.len());
            joints.order.push(id);
            joints
                .names
                .push(taken.unique(&node.element.name, "joint", joints.order.len() - 1, report));
            let rest = dmat(&node.node_to_world);
            joints.world.push(bound.get(&id).copied().unwrap_or(rest));
            joints.rest.push(rest);
            joints.parents.push(-1);
        }
        let posed = joints
            .world
            .iter()
            .zip(&joints.rest)
            .filter(|(world, rest)| apart(world, rest))
            .count();
        count_loss(
            report,
            posed,
            "joints posed away from the bind pose in the file (the skeleton is the bind pose; unskinned parts follow it)",
        );
        count_loss(
            report,
            disagreeing.len(),
            "joints bound with different bind matrices by different meshes (kept the first; the other meshes deform \
             wrongly at them)",
        );
        for node in scene
            .nodes
            .iter()
            .filter(|node| marked.contains(&node.element.element_id))
        {
            if let Some(parent) = node.parent.as_deref().filter(|parent| !parent.is_root) {
                let slot = joints.index[&node.element.element_id];
                joints.parents[slot] = i32::try_from(joints.index[&parent.element.element_id])
                    .map_err(|_| input(FORMAT, "joint count exceeds i32"))?;
            }
        }
        Ok(joints)
    }

    fn skeleton(&self, report: &mut Report) -> Option<Skeleton> {
        if self.order.is_empty() {
            return None;
        }
        let mut translations = Vec::new();
        let mut rotations = Vec::new();
        let mut scales = Vec::new();
        let mut non_trs = 0usize;
        for (slot, world) in self.world.iter().enumerate() {
            let (local, bad_parent) = usize::try_from(self.parents[slot]).map_or((*world, false), |parent| {
                invertible_mat4(self.world[parent]).map_or((*world, true), |inv| (inv * *world, false))
            });
            let (translation, rotation, scale, approximate) = decompose_local(local);
            if bad_parent || approximate {
                non_trs += 1;
            }
            translations.push(translation);
            rotations.push(rotation);
            scales.push(scale);
        }
        count_loss(
            report,
            non_trs,
            "joints with singular or sheared bind transforms (approximated local TRS)",
        );
        report.defaults.push(
            "skeleton: rest transforms are the bind pose (cluster bind matrices, else the bind pose, else the nodes)"
                .into(),
        );
        let mut singular_binds = 0usize;
        let inverse_binds = self
            .world
            .iter()
            .map(|world| {
                let inverse = if invertible_mat4(*world).is_some() {
                    DMat4::from(DAffine3::from_mat4(*world).inverse())
                } else {
                    singular_binds += 1;
                    DMat4::IDENTITY
                };
                kata_model::transpose(single_matrix(inverse).to_cols_array_2d())
            })
            .collect();
        count_loss(
            report,
            singular_binds,
            "joints with singular bind matrices (replaced inverse bind with identity)",
        );
        Some(Skeleton {
            names: self.names.clone().into(),
            parents: self.parents.clone().into(),
            translations: translations.into(),
            rotations: rotations.into(),
            scales: scales.into(),
            bind_reference: None,
            inverse_binds,
        })
    }
}

fn read_one_material(
    material: &ufbx::Material,
    name: &str,
    base: Option<&Path>,
    tree: &mut PartTree,
    loaded: &mut Textures,
    report: &mut Report,
) -> (Material, usize) {
    let pbr = &material.pbr;
    let color = pbr.base_color.value_vec4;
    let opacity = if pbr.opacity.has_value {
        pbr.opacity.value_vec4.x
    } else {
        1.0
    };
    let factor = if pbr.base_factor.has_value {
        pbr.base_factor.value_vec4.x
    } else {
        1.0
    };
    let emission = &pbr.emission_color;
    let diffuse = pbr.base_color.texture.as_deref().or_else(|| {
        let binding = material
            .textures
            .iter()
            .find(|binding| binding.material_prop.to_lowercase().contains(DIFFUSE_PROP))?;
        report.defaults.push(format!(
            "material {name:?}: no base color texture; used the one bound to {:?}",
            &*binding.material_prop
        ));
        Some(&*binding.texture)
    });
    let rough_tex = pbr.roughness.texture.as_deref();
    let metal_tex = pbr.metalness.texture.as_deref();
    let opacity_tex = pbr.opacity.texture.as_deref();
    let used = [
        diffuse,
        pbr.normal_map.texture.as_deref(),
        emission.texture.as_deref(),
        rough_tex,
        metal_tex,
        opacity_tex,
    ];
    let dropped = material
        .textures
        .iter()
        .filter(|binding| {
            !used
                .iter()
                .flatten()
                .any(|texture| texture.element.element_id == binding.texture.element.element_id)
        })
        .count();
    #[allow(clippy::cast_possible_truncation)]
    let channel = |value: f64| value as f32;
    let diffuse_key = diffuse.and_then(|t| texture_image(t, base, tree, loaded));
    let opacity_key = opacity_tex.and_then(|t| texture_image(t, base, tree, loaded));
    let (base_color_texture, alpha_mode) = pack_opacity(name, diffuse_key, opacity_key, opacity, tree, report);
    let rough_key = rough_tex.and_then(|t| texture_image(t, base, tree, loaded));
    let metal_key = metal_tex.and_then(|t| texture_image(t, base, tree, loaded));
    let (metallic_roughness_texture, has_rough, has_metal) =
        pack_metallic_roughness(name, rough_key.as_deref(), metal_key.as_deref(), tree, report);
    let normal_texture = reference(used[1], base, tree, loaded);
    let emissive_texture = reference(used[2], base, tree, loaded);
    let mat = Material {
        pbr_metallic_roughness: Some(Pbr {
            base_color_factor: Some([
                channel(color.x * factor),
                channel(color.y * factor),
                channel(color.z * factor),
                channel(opacity),
            ]),
            base_color_texture,
            metallic_factor: Some(if pbr.metalness.has_value {
                channel(pbr.metalness.value_vec4.x)
            } else if has_metal {
                1.0
            } else {
                NO_METAL
            }),
            roughness_factor: Some(if pbr.roughness.has_value {
                channel(pbr.roughness.value_vec4.x)
            } else if has_rough {
                1.0
            } else {
                FULL_ROUGH
            }),
            metallic_roughness_texture,
        }),
        normal_texture,
        emissive_texture,
        emissive_factor: emission.has_value.then(|| {
            [
                channel(emission.value_vec4.x),
                channel(emission.value_vec4.y),
                channel(emission.value_vec4.z),
            ]
        }),
        alpha_mode,
        ..Material::default()
    };
    (mat, dropped)
}

fn read_materials(scene: &ufbx::Scene, base: Option<&Path>, tree: &mut PartTree, report: &mut Report) -> Vec<String> {
    let mut taken = Names::default();
    let mut names: Vec<String> = Vec::new();
    let mut loaded = Textures::default();
    let mut dropped_textures = 0;
    for (index, material) in scene.materials.iter().enumerate() {
        let name = taken.unique(&material.element.name, "material", index, report);
        let (mat, dropped) = read_one_material(material, &name, base, tree, &mut loaded, report);
        dropped_textures += dropped;
        tree.materials.insert(name.clone(), mat);
        names.push(name);
    }
    count_loss(
        report,
        dropped_textures,
        "textures on material slots Kata does not model (specular, bump, ...)",
    );
    loaded.report(report);
    names
}

fn unique_image_key(tree: &PartTree, base: &str) -> String {
    if !tree.images.contains_key(base) {
        return base.to_owned();
    }
    let mut suffix = 2;
    loop {
        let candidate = format!("{base}_{suffix}");
        if !tree.images.contains_key(&candidate) {
            return candidate;
        }
        suffix += 1;
    }
}

fn insert_png(tree: &mut PartTree, base: &str, width: u32, height: u32, rgba: Vec<u8>) -> Option<String> {
    let png = encode_image(width, height, 4, &DecodedPixels::U8(rgba), "png").ok()?;
    let key = unique_image_key(tree, base);
    tree.images.insert(
        key.clone(),
        Image {
            mime_type: "image/png".into(),
            data: png.into(),
        },
    );
    Some(key)
}

fn pack_opacity(
    mat_name: &str,
    diffuse_key: Option<String>,
    opacity_key: Option<String>,
    opacity: f64,
    tree: &mut PartTree,
    report: &mut Report,
) -> (Option<TextureRef>, Option<AlphaMode>) {
    let Some(op_key) = opacity_key else {
        return (diffuse_key.map(TextureRef::new), translucent(opacity));
    };
    if diffuse_key.as_deref() == Some(op_key.as_str()) {
        return (Some(TextureRef::new(op_key)), Some(AlphaMode::Blend));
    }
    let Ok(op_img) = tree
        .images
        .get(&op_key)
        .ok_or(())
        .and_then(|img| decode_rgba(&img.data).map_err(|_| ()))
    else {
        return (diffuse_key.map(TextureRef::new), translucent(opacity));
    };
    let (width, height, mut rgba) = if let Some(ref diff_key) = diffuse_key {
        let Ok(diff_img) = tree
            .images
            .get(diff_key)
            .ok_or(())
            .and_then(|img| decode_rgba(&img.data).map_err(|_| ()))
        else {
            return (diffuse_key.map(TextureRef::new), translucent(opacity));
        };
        if diff_img.width != op_img.width || diff_img.height != op_img.height {
            report.losses.push(format!(
                "material {mat_name:?}: dropped opacity texture {op_key:?} (size {}x{} disagrees with base color {}x{})",
                op_img.width, op_img.height, diff_img.width, diff_img.height
            ));
            return (diffuse_key.map(TextureRef::new), translucent(opacity));
        }
        (diff_img.width, diff_img.height, diff_img.rgba)
    } else {
        (op_img.width, op_img.height, vec![255; op_img.rgba.len()])
    };
    for (dst, src) in rgba
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(op_img.rgba.as_chunks::<4>().0.iter())
    {
        dst[3] = src[0];
    }
    insert_png(tree, &format!("packed_albedo_{mat_name}"), width, height, rgba).map_or_else(
        || (diffuse_key.map(TextureRef::new), translucent(opacity)),
        |key| (Some(TextureRef::new(key)), Some(AlphaMode::Blend)),
    )
}

fn pack_metallic_roughness(
    mat_name: &str,
    rough_key: Option<&str>,
    metal_key: Option<&str>,
    tree: &mut PartTree,
    report: &mut Report,
) -> (Option<TextureRef>, bool, bool) {
    if let (Some(r), Some(m)) = (rough_key, metal_key)
        && r == m
    {
        return (Some(TextureRef::new(r.to_owned())), true, true);
    }
    let r_img = rough_key
        .and_then(|k| tree.images.get(k))
        .and_then(|img| decode_rgba(&img.data).ok());
    let mut m_img = metal_key
        .and_then(|k| tree.images.get(k))
        .and_then(|img| decode_rgba(&img.data).ok());
    if let (Some(r), Some(m)) = (&r_img, &m_img)
        && (r.width != m.width || r.height != m.height)
    {
        report.losses.push(format!(
            "material {mat_name:?}: dropped metalness texture (size {}x{} disagrees with roughness {}x{})",
            m.width, m.height, r.width, r.height
        ));
        m_img = None;
    }
    let (width, height) = match (&r_img, &m_img) {
        (Some(r), _) => (r.width, r.height),
        (None, Some(m)) => (m.width, m.height),
        (None, None) => return (None, false, false),
    };
    let count = (width as usize) * (height as usize);
    let mut rgba = vec![255_u8; count * 4];
    if let Some(r) = &r_img {
        for (dst, src) in rgba
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(r.rgba.as_chunks::<4>().0.iter())
        {
            dst[1] = src[0];
        }
    }
    if let Some(m) = &m_img {
        for (dst, src) in rgba
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(m.rgba.as_chunks::<4>().0.iter())
        {
            dst[2] = src[0];
        }
    }
    let used_rough = r_img.is_some();
    let used_metal = m_img.is_some();
    insert_png(tree, &format!("packed_mr_{mat_name}"), width, height, rgba).map_or((None, false, false), |key| {
        (Some(TextureRef::new(key)), used_rough, used_metal)
    })
}

fn reference(
    texture: Option<&ufbx::Texture>,
    base: Option<&Path>,
    tree: &mut PartTree,
    loaded: &mut Textures,
) -> Option<TextureRef> {
    let image = texture_image(texture?, base, tree, loaded)?;
    Some(TextureRef::new(image))
}

fn texture_image(
    texture: &ufbx::Texture,
    base: Option<&Path>,
    tree: &mut PartTree,
    loaded: &mut Textures,
) -> Option<String> {
    let name = texture
        .filename
        .rsplit(['/', '\\'])
        .next()
        .filter(|name| !name.is_empty())
        .map_or_else(|| texture.element.name.to_string(), str::to_owned);
    let relative = texture
        .relative_filename
        .split(['/', '\\'])
        .filter(|part| !part.is_empty() && *part != ".")
        .collect::<Vec<_>>()
        .join("/");
    let key = if relative.is_empty() { name.clone() } else { relative };
    let present = tree.images.contains_key(&key)
        || if texture.content.is_empty() {
            loaded.load_file(
                tree,
                &key,
                base,
                &[&texture.relative_filename, &texture.filename, &name],
            )
        } else {
            loaded.load_bytes(tree, &key, &texture.content)
        };
    present.then_some(key)
}

struct Corners {
    keys: Vec<(u32, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct CornerKey {
    point: u32,
    normal: u32,
    uv0: u32,
    tangent: u32,
    extra: Vec<u32>,
}

fn corner_key(mesh: &ufbx::Mesh, ix: usize) -> CornerKey {
    let extra_uvs = mesh.uv_sets.len().saturating_sub(1);
    let color_sets = if mesh.color_sets.is_empty() {
        usize::from(mesh.vertex_color.exists)
    } else {
        mesh.color_sets.len()
    };
    let mut extra = Vec::with_capacity(extra_uvs + color_sets);
    for uv_set in mesh.uv_sets.iter().skip(1) {
        extra.push(if uv_set.vertex_uv.exists {
            uv_set.vertex_uv.indices.get(ix).copied().unwrap_or(0)
        } else {
            0
        });
    }
    if mesh.color_sets.is_empty() {
        if mesh.vertex_color.exists {
            extra.push(mesh.vertex_color.indices.get(ix).copied().unwrap_or(0));
        }
    } else {
        for color_set in &mesh.color_sets {
            extra.push(if color_set.vertex_color.exists {
                color_set.vertex_color.indices.get(ix).copied().unwrap_or(0)
            } else {
                0
            });
        }
    }
    CornerKey {
        point: mesh.vertex_indices[ix],
        normal: if mesh.vertex_normal.exists {
            mesh.vertex_normal.indices[ix]
        } else {
            0
        },
        uv0: if mesh.vertex_uv.exists {
            mesh.vertex_uv.indices[ix]
        } else {
            0
        },
        tangent: if mesh.vertex_tangent.exists {
            mesh.vertex_tangent.indices.get(ix).copied().unwrap_or(0)
        } else {
            0
        },
        extra,
    }
}

struct PolygonMesh {
    corners: Corners,
    indices: Vec<[u32; 3]>,
    polygon_sizes: Option<Column<u32>>,
}

fn build_polygons(mesh: &ufbx::Mesh, faces: &[ufbx::Face], flipped: bool) -> Result<PolygonMesh, Error> {
    let mut found: BTreeMap<CornerKey, usize> = BTreeMap::new();
    let mut polygons: Vec<Vec<CornerKey>> = Vec::with_capacity(faces.len());
    let mut sizes: Vec<u32> = Vec::with_capacity(faces.len());
    for &face in faces {
        let begin = face.index_begin as usize;
        let len = face.num_indices as usize;
        if len < 3 {
            continue;
        }
        let end = begin
            .checked_add(len)
            .filter(|&end| end <= mesh.vertex_indices.len())
            .ok_or_else(|| input(FORMAT, "face corner range exceeds vertex_indices"))?;
        let mut poly: Vec<CornerKey> = Vec::with_capacity(len);
        for ix in begin..end {
            let key = corner_key(mesh, ix);
            found.entry(key.clone()).or_insert(ix);
            poly.push(key);
        }
        if flipped {
            poly[1..].reverse();
        }
        sizes.push(u32::try_from(len).map_err(|_| input(FORMAT, "polygon size exceeds u32"))?);
        polygons.push(poly);
    }
    let order: Vec<(CornerKey, usize)> = found.into_iter().collect();
    let slots: HashMap<CornerKey, u32> = order
        .iter()
        .enumerate()
        .map(|(slot, (key, _))| u32::try_from(slot).map(|slot| (key.clone(), slot)))
        .collect::<Result<_, _>>()
        .map_err(|_| input(FORMAT, "mesh has over 2^32 vertices"))?;
    let mut indices = Vec::with_capacity(sizes.iter().map(|&size| size as usize - 2).sum());
    for poly in &polygons {
        let first = slots[&poly[0]];
        for pair in poly[1..].windows(2) {
            indices.push([first, slots[&pair[0]], slots[&pair[1]]]);
        }
    }
    let polygon_sizes = sizes.iter().any(|&size| size != 3).then(|| sizes.into());
    let keys = order.into_iter().map(|(key, ix)| (key.point, ix)).collect();
    Ok(PolygonMesh {
        corners: Corners { keys },
        indices,
        polygon_sizes,
    })
}

fn rigid_joint(node: &ufbx::Node, joints: &Joints, report: &mut Report) -> Option<u16> {
    let mut at = node.parent.as_deref();
    while let Some(parent) = at.filter(|parent| !parent.is_root) {
        if let Some(&joint) = joints.index.get(&parent.element.element_id) {
            report.defaults.push(format!(
                "node {:?} has no skin; bound it rigidly to its parent joint {:?}",
                node.element.name, joints.names[joint]
            ));
            return u16::try_from(joint).ok();
        }
        at = parent.parent.as_deref();
    }
    if !joints.order.is_empty() {
        report.defaults.push(format!(
            "node {:?} has no skin and no joint above it; kept it static at its rest position",
            node.element.name
        ));
    }
    None
}

fn rigid_columns(joint: u16, count: usize) -> kata_model::SkinColumns {
    (
        vec![[joint, 0, 0, 0]; count].into(),
        vec![[1.0, 0.0, 0.0, 0.0]; count].into(),
    )
}

fn skin_columns(
    skin: &ufbx::SkinDeformer,
    corners: &Corners,
    joints: &Joints,
    tally: &mut SkinTally,
) -> kata_model::SkinColumns {
    let all_weights: &[ufbx::SkinWeight] = &skin.weights;
    let rows = corners
        .keys
        .iter()
        .map(|&(point, _)| {
            let vertex = skin.vertices[point as usize];
            let begin = vertex.weight_begin as usize;
            let influences = all_weights[begin..begin + vertex.num_weights as usize]
                .iter()
                .filter_map(|weight| {
                    let bone = skin.clusters[weight.cluster_index as usize].bone_node.as_deref()?;
                    let joint = u16::try_from(joints.index[&bone.element.element_id]).ok()?;
                    #[allow(clippy::cast_possible_truncation)]
                    Some((joint, weight.weight as f32))
                })
                .collect();
            tally.push(influences)
        })
        .collect();
    kata_model::skin_columns(rows, 4)
}

fn read_corner_normals(
    mesh: &ufbx::Mesh,
    corners: &Corners,
    normal_matrix: DMat4,
    path: &kata_model::SemanticPath,
    report: &mut Report,
) -> Option<Column<[f32; 3]>> {
    if !mesh.vertex_normal.exists {
        return None;
    }
    let mut missing = 0usize;
    let normals = corners
        .keys
        .iter()
        .map(|&(_, ix)| {
            guarded_normal(
                normal_matrix,
                &mesh.vertex_normal.indices,
                &mesh.vertex_normal.values,
                ix,
            )
            .unwrap_or_else(|| {
                missing += 1;
                [0.0; 3]
            })
        })
        .collect();
    count_loss(
        report,
        missing,
        &format!("missing or unindexed corner normals on part {path} (zeroed)"),
    );
    Some(normals)
}

fn read_corner_uvs(
    mesh: &ufbx::Mesh,
    corners: &Corners,
    path: &kata_model::SemanticPath,
    report: &mut Report,
) -> Option<Column<[f32; 2]>> {
    if !mesh.vertex_uv.exists {
        return None;
    }
    let mut missing = 0usize;
    let uvs = corners
        .keys
        .iter()
        .map(|&(_, ix)| {
            guarded_uv(&mesh.vertex_uv.indices, &mesh.vertex_uv.values, ix).unwrap_or_else(|| {
                missing += 1;
                [0.0; 2]
            })
        })
        .collect();
    count_loss(
        report,
        missing,
        &format!("missing or unindexed corner UVs on part {path} (zeroed)"),
    );
    Some(uvs)
}

fn read_extra_attributes(
    mesh: &ufbx::Mesh,
    corners: &Corners,
    to_world: DMat4,
    normal_matrix: DMat4,
    neg_det: bool,
) -> BTreeMap<String, Attribute> {
    let mut attributes = BTreeMap::new();
    for (i, uv_set) in mesh.uv_sets.iter().skip(1).enumerate() {
        if !uv_set.vertex_uv.exists {
            continue;
        }
        let values: Vec<f32> = corners
            .keys
            .iter()
            .flat_map(|&(_, ix)| {
                guarded_uv(&uv_set.vertex_uv.indices, &uv_set.vertex_uv.values, ix).unwrap_or([0.0; 2])
            })
            .collect();
        let mut attr = Attribute::floats(2, values);
        attr.level = Level::Corner;
        attr.carry = Carry::LinearInIsland;
        attributes.insert(format!("uv{}", i + 1), attr);
    }
    let color_layers: Vec<&ufbx::VertexVec4> = if mesh.color_sets.is_empty() {
        mesh.vertex_color
            .exists
            .then_some(&mesh.vertex_color)
            .into_iter()
            .collect()
    } else {
        mesh.color_sets
            .iter()
            .filter(|set| set.vertex_color.exists)
            .map(|set| &set.vertex_color)
            .collect()
    };
    for (i, layer) in color_layers.into_iter().enumerate() {
        let values: Vec<f32> = corners
            .keys
            .iter()
            .flat_map(|&(_, ix)| guarded_color(&layer.indices, &layer.values, ix).unwrap_or([0.0, 0.0, 0.0, 1.0]))
            .collect();
        let mut attr = Attribute::floats(4, values);
        attr.level = Level::Corner;
        attr.carry = Carry::Linear;
        let key = if i == 0 { "color".into() } else { format!("color{i}") };
        attributes.insert(key, attr);
    }
    if mesh.vertex_tangent.exists {
        let values: Vec<f32> = corners
            .keys
            .iter()
            .flat_map(|&(_, ix)| {
                guarded_tangent(to_world, normal_matrix, mesh, ix, neg_det).unwrap_or([1.0, 0.0, 0.0, 1.0])
            })
            .collect();
        let mut attr = Attribute::floats(4, values);
        attr.level = Level::Corner;
        attr.carry = Carry::Linear;
        attributes.insert("tangent".into(), attr);
    }
    attributes
}

fn read_mesh(
    node: &ufbx::Node,
    mesh: &ufbx::Mesh,
    joints: &Joints,
    materials: &[String],
    tree: &mut PartTree,
    tally: &mut SkinTally,
    report: &mut Report,
) -> Result<(), Error> {
    let skin = mesh.skin_deformers.first();
    let cluster = skin.and_then(|skin| skin.clusters.iter().find(|cluster| cluster.bone_node.is_some()));
    let to_world = cluster.map_or_else(
        || dmat(&node.geometry_to_world),
        |cluster| dmat(&cluster.bind_to_world) * dmat(&cluster.geometry_to_bone),
    );
    let rigid = skin.is_none().then(|| rigid_joint(node, joints, report)).flatten();
    let to_world = rigid.map_or(to_world, |joint| {
        let joint = usize::from(joint);
        joints.world[joint] * joints.rest[joint].inverse() * to_world
    });
    let normal_matrix = to_world.inverse().transpose();
    let mut groups: BTreeMap<u32, Vec<ufbx::Face>> = BTreeMap::new();
    for (face, &range) in mesh.faces.iter().enumerate() {
        if range.num_indices >= 3 {
            groups
                .entry(mesh.face_material.get(face).copied().unwrap_or(0))
                .or_default()
                .push(range);
        }
    }
    let many = groups.len() > 1;
    for (slot, faces) in groups {
        let material = mesh
            .materials
            .get(slot as usize)
            .map(|material| materials[material.element.typed_id as usize].clone());
        let name = match (&material, many) {
            (Some(material), true) => format!("{}.{material}", node.element.name),
            _ => node.element.name.to_string(),
        };
        let neg_det = to_world.determinant() < 0.0;
        let PolygonMesh {
            corners,
            indices,
            polygon_sizes,
        } = build_polygons(mesh, &faces, neg_det)?;
        let path = unique_path(tree, &name, &format!("mesh{}", tree.parts.len()), report)?;
        let positions: Column<[f32; 3]> = corners
            .keys
            .iter()
            .map(|&(point, _)| single(to_world.transform_point3(dvec(mesh.vertices[point as usize]))))
            .collect();
        let point_ids: Column<u64> = corners.keys.iter().map(|&(point, _)| u64::from(point)).collect();
        let normals = read_corner_normals(mesh, &corners, normal_matrix, &path, report);
        let uvs = read_corner_uvs(mesh, &corners, &path, report);
        let attributes = read_extra_attributes(mesh, &corners, to_world, normal_matrix, neg_det);
        let skinned = skin
            .map(|skin| skin_columns(skin, &corners, joints, tally))
            .or_else(|| rigid.map(|joint| rigid_columns(joint, corners.keys.len())));
        let morphs = read_morphs(mesh, &corners, to_world, path.as_str(), report);
        let (joint_slots, weight_slots) = skinned.unzip();
        tree.parts.insert(
            path,
            Mesh {
                positions,
                indices: indices.into(),
                polygon_sizes,
                point_ids: Some(point_ids),
                normals,
                uvs,
                joints: joint_slots,
                weights: weight_slots,
                attributes,
                morphs,
                material,
                ..Mesh::default()
            },
        );
    }
    Ok(())
}

fn read_morphs(
    mesh: &ufbx::Mesh,
    corners: &Corners,
    to_world: DMat4,
    owner: &str,
    report: &mut Report,
) -> Vec<(String, Morph)> {
    let mut taken = Names::default();
    let mut morphs = Vec::new();
    let mut inbetweens = 0;
    for channel in mesh
        .blend_deformers
        .iter()
        .flat_map(|deformer| deformer.channels.iter())
    {
        let Some(shape) = channel.target_shape.as_deref() else {
            continue;
        };
        inbetweens += channel.keyframes.len().saturating_sub(1);
        let deltas: HashMap<u32, DVec3> = shape
            .offset_vertices
            .iter()
            .zip(shape.position_offsets.iter())
            .map(|(&point, &delta)| (point, dvec(delta)))
            .collect();
        let positions: Vec<[f32; 3]> = corners
            .keys
            .iter()
            .map(|&(point, _)| {
                deltas
                    .get(&point)
                    .map_or([0.0; 3], |&delta| single(to_world.transform_vector3(delta)))
            })
            .collect();
        if !corners.keys.iter().any(|(point, _)| deltas.contains_key(point)) {
            continue;
        }
        let name = if channel.element.name.is_empty() {
            &shape.element.name
        } else {
            &channel.element.name
        };
        let name = taken.unique(name, "morph", morphs.len(), report);
        morphs.push((
            name,
            Morph {
                positions: positions.into(),
                normals: None,
            },
        ));
    }
    count_loss(
        report,
        inbetweens,
        &format!("in-between blend shape keyframes of part {owner} (kept each channel's final shape)"),
    );
    morphs
}

fn report_dropped(scene: &ufbx::Scene, joints: &Joints, report: &mut Report) {
    let others = scene
        .nodes
        .iter()
        .filter(|node| !node.is_root && node.mesh.is_none() && !joints.index.contains_key(&node.element.element_id))
        .count();
    let multi_skin = scene
        .meshes
        .iter()
        .map(|mesh| mesh.skin_deformers.len().saturating_sub(1))
        .sum();
    let non_triangles = scene
        .meshes
        .iter()
        .map(|mesh| mesh.num_line_faces + mesh.num_point_faces)
        .sum();
    let dual = scene
        .skin_deformers
        .iter()
        .filter(|skin| {
            skin.skinning_method != ufbx::SkinningMethod::Linear && skin.skinning_method != ufbx::SkinningMethod::Rigid
        })
        .count();
    for (count, what) in [
        (scene.anim_stacks.len(), "animation stacks"),
        (scene.lights.len(), "lights"),
        (scene.cameras.len(), "cameras"),
        (
            others,
            "nodes that are neither meshes nor joints (empties, lights, cameras, curves)",
        ),
        (
            scene.nurbs_surfaces.len() + scene.nurbs_curves.len() + scene.line_curves.len(),
            "NURBS and curve geometries",
        ),
        (multi_skin, "skin deformers beyond the first of a mesh"),
        (dual, "dual-quaternion or blended skin deformers (skinned linearly)"),
        (non_triangles, "point and line faces"),
        (scene.cache_deformers.len(), "geometry cache deformers"),
        (scene.constraints.len(), "constraints"),
    ] {
        count_loss(report, count, what);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use glam::{DMat4, DQuat, DVec3, Mat4, Quat, Vec3};
    use kata_model::Report;

    use super::{Joints, decompose_local, guarded_normal, guarded_uv};

    #[test]
    fn decompose_local_handles_mirrored_sheared_and_singular_matrices() {
        let mirrored = DMat4::from_scale_rotation_translation(
            DVec3::new(-1.0, 2.0, 3.0),
            DQuat::from_rotation_y(0.5),
            DVec3::new(1.0, 2.0, 3.0),
        );
        let (t, r, s, approx) = decompose_local(mirrored);
        assert!(!approx);
        let rebuilt = Mat4::from_scale_rotation_translation(Vec3::from(s), Quat::from_array(r), Vec3::from(t));
        for (a, b) in rebuilt
            .to_cols_array()
            .into_iter()
            .zip(mirrored.as_mat4().to_cols_array())
        {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }

        let singular = DMat4::from_scale(DVec3::new(0.0, 1.0, 1.0));
        let (t, r, s, approx) = decompose_local(singular);
        assert!(approx);
        assert!(t.into_iter().chain(r).chain(s).all(f32::is_finite));
        assert!((Quat::from_array(r).length() - 1.0).abs() < 1e-5);

        let sheared = DMat4::from_cols_array(&[
            1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        let (_, r, s, approx) = decompose_local(sheared);
        assert!(approx);
        assert!(r.into_iter().chain(s).all(f32::is_finite));
    }

    #[test]
    fn skeleton_handles_singular_parent_and_mirrored_child_without_panicking() {
        let joints = Joints {
            order: vec![0, 1],
            names: vec!["root".into(), "child".into()],
            parents: vec![-1, 0],
            world: vec![
                DMat4::from_scale(DVec3::new(0.0, 1.0, 1.0)),
                DMat4::from_scale(DVec3::new(-1.0, 1.0, 1.0)),
            ],
            rest: vec![DMat4::IDENTITY, DMat4::IDENTITY],
            index: HashMap::from([(0, 0), (1, 1)]),
        };
        let mut report = Report::default();
        let skeleton = joints.skeleton(&mut report).expect("skeleton built");
        assert!(skeleton.translations.as_flattened().iter().all(|v| v.is_finite()));
        assert!(skeleton.rotations.as_flattened().iter().all(|v| v.is_finite()));
        assert!(skeleton.scales.as_flattened().iter().all(|v| v.is_finite()));
        assert!(skeleton.inverse_binds.iter().flatten().flatten().all(|v| v.is_finite()));
        assert!(report.losses.iter().any(|loss| loss.contains("singular")));
    }

    #[test]
    fn guarded_corner_lookups_handle_no_index_and_oob() {
        let normals = [ufbx::Vec3 { x: 0.0, y: 1.0, z: 0.0 }];
        let uvs = [ufbx::Vec2 { x: 0.25, y: 0.75 }];
        let indices = [0_u32, super::UFBX_NO_INDEX, 9];
        let n0 = guarded_normal(DMat4::IDENTITY, &indices, &normals, 0).expect("valid normal");
        assert!((n0[0]).abs() < 1e-6 && (n0[1] - 1.0).abs() < 1e-6 && (n0[2]).abs() < 1e-6);
        assert!(guarded_normal(DMat4::IDENTITY, &indices, &normals, 1).is_none());
        assert!(guarded_normal(DMat4::IDENTITY, &indices, &normals, 2).is_none());
        let uv0 = guarded_uv(&indices, &uvs, 0).expect("valid uv");
        assert!((uv0[0] - 0.25).abs() < 1e-6 && (uv0[1] - 0.25).abs() < 1e-6);
        assert!(guarded_uv(&indices, &uvs, 1).is_none());
        assert!(guarded_uv(&indices, &uvs, 2).is_none());
    }

    #[test]
    fn quad_fbx_preserves_polygons_normals_uvs_and_skinning() {
        let fbx = r#"; FBX 7.4.0 project file
FBXHeaderExtension: {
    FBXHeaderVersion: 1003
    FBXVersion: 7400
}
GlobalSettings: {
    Version: 1000
    Properties70: {
        P: "UnitScaleFactor", "double", "Number", "", 100
    }
}
Objects: {
    Geometry: 100, "Geometry::quad_strip", "Mesh" {
        Vertices: *18 { a: 0,0,0, 1,0,0, 1,1,0, 0,1,0, 2,0,0, 2,1,0 }
        PolygonVertexIndex: *8 { a: 0,1,2,-4, 1,4,5,-3 }
        LayerElementNormal: 0 {
            Version: 101
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "Direct"
            Normals: *24 {
                a: 0,0,1, 0,0,1, 0,0,1, 0,0,1,
                   0,1,0, 0,1,0, 0,1,0, 0,1,0
            }
        }
        LayerElementUV: 0 {
            Version: 101
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "IndexToDirect"
            UV: *12 { a: 0,0, 0.5,0, 0.5,1, 0,1, 1,0, 1,1 }
            UVIndex: *8 { a: 0,1,2,3, 1,4,5,2 }
        }
        Layer: 0 {
            Version: 100
            LayerElement: { Type: "LayerElementNormal", TypedIndex: 0 }
            LayerElement: { Type: "LayerElementUV", TypedIndex: 0 }
        }
    }
    Model: 200, "Model::quad_strip", "Mesh" {
        Version: 232
        Properties70: {}
    }
    NodeAttribute: 300, "NodeAttribute::root", "LimbNode" {}
    Model: 301, "Model::root", "LimbNode" {
        Version: 232
        Properties70: {}
    }
    Deformer: 400, "Deformer::skin", "Skin" {
        Version: 101
    }
    Deformer: 401, "SubDeformer::cluster", "Cluster" {
        Version: 100
        Indexes: *6 { a: 0,1,2,3,4,5 }
        Weights: *6 { a: 1,1,1,1,1,1 }
        Transform: *16 { a: 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 }
        TransformLink: *16 { a: 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 }
    }
}
Connections: {
    C: "OO", 100, 200
    C: "OO", 200, 0
    C: "OO", 300, 301
    C: "OO", 301, 0
    C: "OO", 400, 100
    C: "OO", 401, 400
    C: "OO", 301, 401
}
"#;
        let (tree, _report) = super::read(fbx.as_bytes(), None).expect("read quad fbx");
        let mesh = tree.parts.values().next().expect("quad_strip part");
        assert_eq!(mesh.validate(), Ok(()));
        assert_eq!(mesh.polygon_sizes.as_deref(), Some(&[4, 4][..]));
        assert_eq!(mesh.polygons().len(), 2);
        assert_eq!(mesh.polygons()[0].corners.len(), 4);
        assert_eq!(mesh.polygons()[1].corners.len(), 4);

        let normals = mesh.normals.as_ref().expect("normals");
        let uvs = mesh.uvs.as_ref().expect("uvs");
        let joints = mesh.joints.as_ref().expect("skin joints");
        let weights = mesh.weights.as_ref().expect("skin weights");
        for &c in &mesh.polygons()[0].corners {
            assert!((normals[c as usize][2] - 1.0).abs() < 1e-5);
            assert_eq!(joints.quartet(c as usize, 0)[0], 0);
            assert!((weights.quartet(c as usize, 0)[0] - 1.0).abs() < 1e-5);
        }
        for &c in &mesh.polygons()[1].corners {
            assert!((normals[c as usize][1] - 1.0).abs() < 1e-5);
        }
        // Corner 3 of quad 0 has FBX UV (0, 1) -> V-flipped to (0, 0).
        let c3 = mesh.polygons()[0].corners[3] as usize;
        assert!((uvs[c3][0] - 0.0).abs() < 1e-5 && (uvs[c3][1] - 0.0).abs() < 1e-5);
        // Corner 1 of quad 1 has FBX UV (1, 0) -> V-flipped to (1, 1).
        let q1c1 = mesh.polygons()[1].corners[1] as usize;
        assert!((uvs[q1c1][0] - 1.0).abs() < 1e-5 && (uvs[q1c1][1] - 1.0).abs() < 1e-5);
    }
}
