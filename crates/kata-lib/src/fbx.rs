use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use glam::{DMat4, DVec3, Mat4};
use kata_model::{AlphaMode, Column, Material, Mesh, Morph, PartTree, Pbr, Report, Skeleton, TextureRef};
use ufbx::{Matrix, Vec3};

use crate::import::{Error, Names, SkinTally, Textures, count_loss, input, rows, strongest, unique_path};

const FORMAT: &str = "FBX";
const NO_METAL: f32 = 0.0;
const FULL_ROUGH: f32 = 1.0;
const OPAQUE: f64 = 1.0;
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
        if joints.order.len() > usize::from(u16::MAX) + 1 {
            return Err(input(
                FORMAT,
                format!("{} joints; Kata addresses at most 65536", joints.order.len()),
            ));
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
        for (slot, world) in self.world.iter().enumerate() {
            let local =
                usize::try_from(self.parents[slot]).map_or(*world, |parent| self.world[parent].inverse() * *world);
            let (scale, rotation, translation) = single_matrix(local).to_scale_rotation_translation();
            translations.push(translation.to_array());
            rotations.push(rotation.to_array());
            scales.push(scale.to_array());
        }
        report.defaults.push(
            "skeleton: rest transforms are the bind pose (cluster bind matrices, else the bind pose, else the nodes)"
                .into(),
        );
        Some(Skeleton {
            names: self.names.clone().into(),
            parents: self.parents.clone().into(),
            translations: translations.into(),
            rotations: rotations.into(),
            scales: scales.into(),
            bind_reference: None,
            inverse_binds: self
                .world
                .iter()
                .map(|world| rows(single_matrix(world.inverse())))
                .collect(),
        })
    }
}

fn read_materials(scene: &ufbx::Scene, base: Option<&Path>, tree: &mut PartTree, report: &mut Report) -> Vec<String> {
    let mut taken = Names::default();
    let mut names: Vec<String> = Vec::new();
    let mut loaded = Textures::default();
    let mut dropped_textures = 0;
    for (index, material) in scene.materials.iter().enumerate() {
        let name = taken.unique(&material.element.name, "material", index, report);
        let pbr = &material.pbr;
        let color = pbr.base_color.value_vec4;
        let opacity = if pbr.opacity.has_value {
            pbr.opacity.value_vec4.x
        } else {
            OPAQUE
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
        let used = [diffuse, pbr.normal_map.texture.as_deref(), emission.texture.as_deref()];
        dropped_textures += material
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
        let base_color_texture = reference(diffuse, base, tree, &mut loaded);
        let normal_texture = reference(used[1], base, tree, &mut loaded);
        let emissive_texture = reference(used[2], base, tree, &mut loaded);
        tree.materials.insert(
            name.clone(),
            Material {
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
                    } else {
                        NO_METAL
                    }),
                    roughness_factor: Some(if pbr.roughness.has_value {
                        channel(pbr.roughness.value_vec4.x)
                    } else {
                        FULL_ROUGH
                    }),
                    metallic_roughness_texture: None,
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
                alpha_mode: (opacity < OPAQUE).then_some(AlphaMode::Blend),
                ..Material::default()
            },
        );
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

fn reference(
    texture: Option<&ufbx::Texture>,
    base: Option<&Path>,
    tree: &mut PartTree,
    loaded: &mut Textures,
) -> Option<TextureRef> {
    let image = texture_image(texture?, base, tree, loaded)?;
    Some(TextureRef {
        image,
        tex_coord: None,
        scale: None,
        strength: None,
        extensions: None,
    })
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

fn corner_key(mesh: &ufbx::Mesh, ix: usize) -> (u32, u32, u32) {
    (
        mesh.vertex_indices[ix],
        if mesh.vertex_normal.exists {
            mesh.vertex_normal.indices[ix]
        } else {
            0
        },
        if mesh.vertex_uv.exists {
            mesh.vertex_uv.indices[ix]
        } else {
            0
        },
    )
}

fn triangulate(mesh: &ufbx::Mesh, faces: &[ufbx::Face], flipped: bool) -> Result<(Corners, Vec<[u32; 3]>), Error> {
    let mut scratch = vec![0u32; mesh.max_face_triangles * 3];
    let mut found: BTreeMap<(u32, u32, u32), usize> = BTreeMap::new();
    let mut triangles = Vec::new();
    for &face in faces {
        let count = ufbx::triangulate_face(&mut scratch, mesh, face) as usize;
        for corner in scratch[..count * 3].as_chunks::<3>().0 {
            triangles.push(corner.map(|ix| {
                let ix = ix as usize;
                *found.entry(corner_key(mesh, ix)).or_insert(ix)
            }));
        }
    }
    let order: Vec<((u32, u32, u32), usize)> = found.into_iter().collect();
    let slots: HashMap<(u32, u32, u32), u32> = order
        .iter()
        .enumerate()
        .map(|(slot, &(key, _))| u32::try_from(slot).map(|slot| (key, slot)))
        .collect::<Result<_, _>>()
        .map_err(|_| input(FORMAT, "mesh has over 2^32 vertices"))?;
    let indices = triangles
        .into_iter()
        .map(|corner| {
            let mut triangle = corner.map(|ix| slots[&corner_key(mesh, ix)]);
            if flipped {
                triangle.swap(1, 2);
            }
            triangle
        })
        .collect();
    let keys = order.into_iter().map(|((point, _, _), ix)| (point, ix)).collect();
    Ok((Corners { keys }, indices))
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

fn rigid_columns(joint: u16, count: usize) -> (Column<[u16; 4]>, Column<[f32; 4]>) {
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
) -> (Column<[u16; 4]>, Column<[f32; 4]>) {
    let all_weights: &[ufbx::SkinWeight] = &skin.weights;
    let (slots, weights): (Vec<_>, Vec<_>) = corners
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
            tally.push(strongest(influences))
        })
        .unzip();
    (slots.into(), weights.into())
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
    let cluster = skin.and_then(|skin| skin.clusters.first());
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
        let (corners, indices) = triangulate(mesh, &faces, to_world.determinant() < 0.0)?;
        let path = unique_path(tree, &name, &format!("mesh{}", tree.parts.len()), report)?;
        let positions: Column<[f32; 3]> = corners
            .keys
            .iter()
            .map(|&(point, _)| single(to_world.transform_point3(dvec(mesh.vertices[point as usize]))))
            .collect();
        let normals = mesh.vertex_normal.exists.then(|| {
            corners
                .keys
                .iter()
                .map(|&(_, ix)| {
                    let normal = dvec(mesh.vertex_normal.values[mesh.vertex_normal.indices[ix] as usize]);
                    single(normal_matrix.transform_vector3(normal).normalize_or_zero())
                })
                .collect()
        });
        let uvs = mesh.vertex_uv.exists.then(|| {
            corners
                .keys
                .iter()
                .map(|&(_, ix)| {
                    let uv = mesh.vertex_uv.values[mesh.vertex_uv.indices[ix] as usize];
                    #[allow(clippy::cast_possible_truncation)]
                    [uv.x as f32, (1.0 - uv.y) as f32]
                })
                .collect()
        });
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
                normals,
                uvs,
                joints: joint_slots,
                weights: weight_slots,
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
    let extra_uv = scene
        .meshes
        .iter()
        .map(|mesh| mesh.uv_sets.len().saturating_sub(1))
        .sum();
    let colors = scene.meshes.iter().map(|mesh| mesh.color_sets.len()).sum();
    let tangents = scene.meshes.iter().filter(|mesh| mesh.vertex_tangent.exists).count();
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
        (extra_uv, "UV sets beyond the first"),
        (colors, "vertex color sets"),
        (
            tangents,
            "meshes' tangents (Kata computes them from normals and UVs on demand)",
        ),
        (non_triangles, "point and line faces"),
        (scene.cache_deformers.len(), "geometry cache deformers"),
        (scene.constraints.len(), "constraints"),
    ] {
        count_loss(report, count, what);
    }
}
