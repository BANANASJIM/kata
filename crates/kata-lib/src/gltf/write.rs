use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use gltf::binary::{Glb, Header};
use gltf::json::accessor::{ComponentType, Type};
use gltf::json::buffer::Target;
use gltf::json::mesh::Semantic;
use gltf::json::validation::Checked;
use kata_model::{Level, MTOON_SPEC_VERSION, Material, Mesh, PartTree, Sampler, SemanticPath, TextureRef, bare_name};
use serde_json::{Value, json};

use super::material::{ANISOTROPY, EMISSIVE_STRENGTH, extension_names, index_textures, sampler_json};
use super::{Error, MTOON, MeshExtras, core_attribute};

pub struct Built {
    pub root: Value,
    textures: BTreeMap<(String, Option<Sampler>), usize>,
    images: BTreeMap<String, usize>,
    materials: BTreeMap<String, usize>,
    pub bin: Vec<u8>,
    pub joint_nodes: Vec<usize>,
    pub part_nodes: BTreeMap<SemanticPath, usize>,
}

impl Built {
    /// The index of the texture that pairs this image with this sampler, if any material uses the pair.
    #[must_use]
    pub fn texture(&self, image: &str, sampler: Option<Sampler>) -> Option<usize> {
        self.textures.get(&(image.to_owned(), sampler)).copied()
    }

    /// The index of an embedded glTF image by its Kata image key.
    #[must_use]
    pub fn image(&self, image: &str) -> Option<usize> {
        self.images.get(image).copied()
    }

    /// The index of a glTF material by its Kata material name.
    #[must_use]
    pub fn material(&self, material: &str) -> Option<usize> {
        self.materials.get(material).copied()
    }

    pub fn to_glb(&self) -> Result<Vec<u8>, Error> {
        let glb = Glb {
            header: Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: serde_json::to_vec(&self.root)?.into(),
            bin: (!self.bin.is_empty()).then_some(Cow::Borrowed(self.bin.as_slice())),
        };
        let mut bytes = Vec::new();
        glb.to_writer(&mut bytes)?;
        Ok(bytes)
    }
}

type TextureIndex<'a> = BTreeMap<(&'a str, Option<Sampler>), usize>;

fn material_json(
    name: &str,
    material: &Material,
    textures: &TextureIndex,
    images: &BTreeMap<&str, usize>,
) -> Result<Value, Error> {
    let mut value = material.to_json();
    index_textures(&mut value, &|image, sampler| {
        images
            .contains_key(image)
            .then(|| textures[&(image, sampler)])
            .ok_or_else(|| {
                let known: Vec<_> = images.keys().collect();
                Error::Unsupported(format!("material {name:?} uses image {image:?}; images: {known:?}"))
            })
    })?;
    if let Some(body) = value.as_object_mut().and_then(|map| map.remove("anisotropy")) {
        value["extensions"][ANISOTROPY] = body;
    }
    if let Some(body) = value.as_object_mut().and_then(|map| map.remove("emissiveStrength")) {
        value["extensions"][EMISSIVE_STRENGTH] = body;
    }
    if let Some(mut body) = value.as_object_mut().and_then(|map| map.remove("mtoon")) {
        body["specVersion"] = json!(MTOON_SPEC_VERSION);
        value["extensions"][MTOON] = body;
    }
    value["name"] = json!(name);
    Ok(value)
}

struct LibraryJson {
    materials: Vec<Value>,
    textures: Vec<Value>,
    images: Vec<Value>,
    samplers: Vec<Value>,
    index: BTreeMap<(String, Option<Sampler>), usize>,
    image_index: BTreeMap<String, usize>,
    material_index: BTreeMap<String, usize>,
}

fn library_json(tree: &PartTree, extra_textures: &[&TextureRef], out: &mut Out) -> Result<LibraryJson, Error> {
    let images: BTreeMap<&str, usize> = tree
        .images
        .keys()
        .enumerate()
        .map(|(index, name)| (name.as_str(), index))
        .collect();
    let used: BTreeSet<(&str, Option<Sampler>)> = tree
        .materials
        .values()
        .flat_map(Material::textures)
        .chain(extra_textures.iter().copied())
        .map(|texture| (texture.image.as_str(), texture.sampler))
        .collect();
    let textures: TextureIndex = used
        .iter()
        .copied()
        .enumerate()
        .map(|(index, key)| (key, index))
        .collect();
    let samplers: BTreeSet<Sampler> = used.iter().filter_map(|(_, sampler)| *sampler).collect();
    let materials = tree
        .materials
        .iter()
        .map(|(name, material)| material_json(name, material, &textures, &images))
        .collect::<Result<Vec<_>, _>>()?;
    let mut image_json = Vec::new();
    for (name, image) in &tree.images {
        image_json.push(json!({"bufferView": out.view(&image.data, None), "mimeType": image.mime_type, "name": name}));
    }
    let mut texture_json = Vec::new();
    for (image, sampler) in textures.keys() {
        let source = images.get(image).ok_or_else(|| {
            let known: Vec<_> = images.keys().collect();
            Error::Unsupported(format!("texture uses image {image:?}; images: {known:?}"))
        })?;
        let mut texture = json!({"source": source});
        if let Some(sampler) = sampler {
            texture["sampler"] = json!(samplers.iter().position(|known| known == sampler));
        }
        texture_json.push(texture);
    }
    let material_index: BTreeMap<String, usize> = tree
        .materials
        .keys()
        .enumerate()
        .map(|(index, name)| (name.clone(), index))
        .collect();
    let image_index: BTreeMap<String, usize> = images
        .iter()
        .map(|(name, &index)| ((*name).to_owned(), index))
        .collect();
    Ok(LibraryJson {
        materials,
        textures: texture_json,
        images: image_json,
        samplers: samplers.into_iter().map(sampler_json).collect(),
        index: textures
            .into_iter()
            .map(|((image, sampler), index)| ((image.to_owned(), sampler), index))
            .collect(),
        image_index,
        material_index,
    })
}

fn used_extensions(tree: &PartTree, extra_textures: &[&TextureRef]) -> BTreeSet<String> {
    tree.materials
        .values()
        .flat_map(|material| {
            let own = material.mtoon.is_some().then(|| MTOON.to_owned());
            own.into_iter().chain(extension_names(material))
        })
        .chain(
            extra_textures
                .iter()
                .filter_map(|texture| texture.extensions.as_ref()?.as_object())
                .flat_map(|extensions| extensions.keys().cloned()),
        )
        .collect()
}

const AFFINE_ROW: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
const AFFINE_ROW_TOLERANCE: f32 = 1e-4;

fn gltf_inverse_bind(joint: &str, mut matrix: [[f32; 4]; 4]) -> Result<[[f32; 4]; 4], Error> {
    if !matrix.as_flattened().iter().copied().all(f32::is_finite) {
        return Err(Error::Unsupported(format!(
            "joint {joint:?} has a non-finite inverse bind matrix"
        )));
    }
    let last = matrix[3];
    if last
        .iter()
        .zip(AFFINE_ROW)
        .any(|(actual, expected)| (actual - expected).abs() > AFFINE_ROW_TOLERANCE)
    {
        return Err(Error::Unsupported(format!(
            "joint {joint:?} has non-affine inverse bind last row {last:?}; glTF requires [0, 0, 0, 1]"
        )));
    }
    // glTF 2.0 requires an exact [0, 0, 0, 1] bottom row; snap rounding drift from earlier 4x4 inversions.
    matrix[3] = AFFINE_ROW;
    Ok(kata_model::transpose(matrix))
}

pub fn build(tree: &PartTree) -> Result<Built, Error> {
    build_with_textures(tree, &[])
}

pub fn build_with_textures(tree: &PartTree, extra_textures: &[&TextureRef]) -> Result<Built, Error> {
    let mut out = Out::default();
    let mut nodes = Vec::new();
    let mut scene = Vec::new();
    let mut skins = Vec::new();
    if let Some(skeleton) = tree.skeleton.as_ref().filter(|skeleton| !skeleton.names.is_empty()) {
        let mut children = vec![Vec::new(); skeleton.names.len()];
        for (child, &parent) in skeleton.parents.iter().enumerate() {
            usize::try_from(parent).map_or_else(|_| scene.push(child), |parent| children[parent].push(child));
        }
        for (index, name) in skeleton.names.iter().enumerate() {
            let mut node = json!({
                "name": name,
                "translation": skeleton.translations[index],
                "rotation": skeleton.rotations[index],
                "scale": skeleton.scales[index],
            });
            if !children[index].is_empty() {
                node["children"] = json!(children[index]);
            }
            nodes.push(node);
        }
        let matrices: Vec<_> = skeleton
            .names
            .iter()
            .zip(skeleton.inverse_binds.iter())
            .map(|(name, &bind)| gltf_inverse_bind(name, bind))
            .collect::<Result<_, _>>()?;
        let inverse_binds = out.push(&matrices, matrices.len(), Type::Mat4, ComponentType::F32, None);
        skins.push(
            json!({"joints": (0..skeleton.names.len()).collect::<Vec<_>>(), "inverseBindMatrices": inverse_binds}),
        );
    }
    let joint_nodes: Vec<usize> = (0..nodes.len()).collect();
    let mut meshes = Vec::new();
    let mut part_nodes = BTreeMap::new();
    for (path, mesh) in &tree.parts {
        // glTF 2.0 forbids zero-count accessors and zero-byte bufferViews; skip faceless or empty meshes.
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            continue;
        }
        let mut node = json!({"name": path, "mesh": meshes.len()});
        if mesh.joints.is_some() && !skins.is_empty() {
            node["skin"] = json!(0);
        }
        let mat_index = material(tree, path, mesh)?;
        let mat_ref = mesh
            .material
            .as_deref()
            .and_then(|name| tree.materials.get(name).map(|mat| (name, mat)));
        meshes.push(out.mesh(path, mesh, mat_index, mat_ref)?);
        scene.push(nodes.len());
        part_nodes.insert(path.clone(), nodes.len());
        nodes.push(node);
    }
    let library = library_json(tree, extra_textures, &mut out)?;
    let mut root = json!({
        "asset": {"version": "2.0", "generator": concat!("kata ", env!("CARGO_PKG_VERSION"))},
        "scene": 0,
        "scenes": [{"nodes": scene}],
    });
    for (key, items) in [
        ("nodes", nodes),
        ("meshes", meshes),
        ("skins", skins),
        ("materials", library.materials),
        ("samplers", library.samplers),
        ("textures", library.textures),
        ("images", library.images),
        ("accessors", out.accessors),
        ("bufferViews", out.views),
    ] {
        if !items.is_empty() {
            root[key] = Value::Array(items);
        }
    }
    if !out.bin.is_empty() {
        root["buffers"] = json!([{"byteLength": out.bin.len()}]);
    }
    let used = used_extensions(tree, extra_textures);
    if !used.is_empty() {
        root["extensionsUsed"] = json!(used);
    }
    Ok(Built {
        root,
        textures: library.index,
        images: library.image_index,
        materials: library.material_index,
        bin: out.bin,
        joint_nodes,
        part_nodes,
    })
}

fn material(tree: &PartTree, path: &SemanticPath, mesh: &Mesh) -> Result<Option<usize>, Error> {
    mesh.material
        .as_ref()
        .map(|name| {
            tree.materials.keys().position(|known| known == name).ok_or_else(|| {
                let known: Vec<_> = tree.materials.keys().collect();
                Error::Unsupported(format!("part {path} uses material {name:?}; materials: {known:?}"))
            })
        })
        .transpose()
}

fn semantic(name: &str) -> Option<Semantic> {
    match serde_json::from_value::<Checked<Semantic>>(json!(name)) {
        Ok(Checked::Valid(semantic)) if !core_attribute(&semantic) => Some(semantic),
        _ => None,
    }
}

fn gltf_semantic(name: &str, width: usize) -> Option<Semantic> {
    match name {
        "tangent" if matches!(width, 3 | 4) => Some(Semantic::Tangents),
        "color" if matches!(width, 3 | 4) => Some(Semantic::Colors(0)),
        "_OUTLINE_NORMAL" | "_SHADING_NORMAL" => (width == 3).then(|| semantic(name)).flatten(),
        "_OUTLINE_WIDTH" | "_OUTLINE_Z" => (width == 1).then(|| semantic(name)).flatten(),
        "_FLOW" => (width == 2).then(|| semantic(name)).flatten(),
        _ => {
            if let Some(rest) = name.strip_prefix("uv")
                && !rest.is_empty()
                && !rest.starts_with('0')
                && rest.bytes().all(|b| b.is_ascii_digit())
                && let Ok(set) = rest.parse::<u32>()
                && width == 2
            {
                return Some(Semantic::TexCoords(set));
            }
            if let Some(rest) = name.strip_prefix("color")
                && !rest.is_empty()
                && !rest.starts_with('0')
                && rest.bytes().all(|b| b.is_ascii_digit())
                && let Ok(set) = rest.parse::<u32>()
                && matches!(width, 3 | 4)
            {
                return Some(Semantic::Colors(set));
            }
            let sem = semantic(name)?;
            let valid_width = match sem {
                Semantic::Tangents => width == 4,
                Semantic::TexCoords(_) => width == 2,
                Semantic::Colors(_) => matches!(width, 3 | 4),
                Semantic::Extras(_) => (1..=4).contains(&width),
                _ => false,
            };
            valid_width.then_some(sem)
        }
    }
}

fn normalized_tangents(values: &[f32], width: usize) -> Vec<[f32; 4]> {
    let unit = |x: f32, y: f32, z: f32| {
        let v = glam::Vec3::new(x, y, z);
        if v.is_finite() {
            v.try_normalize().unwrap_or(glam::Vec3::X)
        } else {
            glam::Vec3::X
        }
    };
    if width == 3 {
        values
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[x, y, z]| {
                let n = unit(x, y, z);
                [n.x, n.y, n.z, 1.0]
            })
            .collect()
    } else {
        values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[x, y, z, w]| {
                let n = unit(x, y, z);
                let sign = if w < 0.0 { -1.0 } else { 1.0 };
                [n.x, n.y, n.z, sign]
            })
            .collect()
    }
}

fn clamped_colors(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|&v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 })
        .collect()
}

/// The key of the column that each glTF vertex attribute holds. Of same-named columns a corner one, whose seam copies
/// may differ, comes before a point one.
#[must_use]
pub fn vertex_attributes(mesh: &Mesh) -> BTreeMap<Semantic, &str> {
    let mut held = BTreeMap::new();
    for level in [Level::Corner, Level::Point] {
        for (key, attribute) in &mesh.attributes {
            if attribute.level == level
                && attribute.is_vertex_floats()
                && let Some(semantic) = gltf_semantic(bare_name(key, level), attribute.width)
            {
                held.entry(semantic).or_insert(key.as_str());
            }
        }
    }
    held
}

#[derive(Default)]
struct Out {
    zero_deltas: BTreeMap<usize, usize>,
    bin: Vec<u8>,
    accessors: Vec<Value>,
    views: Vec<Value>,
}

impl Out {
    fn view(&mut self, bytes: &[u8], target: Option<Target>) -> usize {
        let start = self.bin.len().next_multiple_of(4);
        self.bin.resize(start, 0);
        self.bin.extend_from_slice(bytes);
        let mut entry = json!({"buffer": 0, "byteOffset": start, "byteLength": bytes.len()});
        if let Some(target) = target {
            let code = match target {
                Target::ArrayBuffer => 34962_u32,
                Target::ElementArrayBuffer => 34963_u32,
            };
            entry["target"] = json!(code);
        }
        self.views.push(entry);
        self.views.len() - 1
    }

    fn push<T: bytemuck::Pod>(
        &mut self,
        items: &[T],
        count: usize,
        ty: Type,
        component: ComponentType,
        target: Option<Target>,
    ) -> usize {
        let view = self.view(bytemuck::cast_slice(items), target);
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": component.as_gl_enum(),
            "count": count,
            "type": ty,
        }));
        self.accessors.len() - 1
    }

    fn vec3(&mut self, items: &[[f32; 3]]) -> usize {
        let index = self.push(
            items,
            items.len(),
            Type::Vec3,
            ComponentType::F32,
            Some(Target::ArrayBuffer),
        );
        let [low, high] = kata_model::bounds(items.iter().copied());
        self.accessors[index]["min"] = json!(low);
        self.accessors[index]["max"] = json!(high);
        index
    }

    /// The offsets of a morph. One that moves a small part of the mesh lists the points it moves, since a blink on a
    /// whole head is nearly all zeros.
    fn deltas(&mut self, items: &[[f32; 3]]) -> usize {
        let moved: Vec<u32> = (0..)
            .zip(items)
            .filter_map(|(row, item)| (glam::Vec3::from(*item) != glam::Vec3::ZERO).then_some(row))
            .collect();
        if moved.is_empty() {
            if let Some(&index) = self.zero_deltas.get(&items.len()) {
                return index;
            }
            let index = self.vec3(items);
            self.zero_deltas.insert(items.len(), index);
            return index;
        }
        if moved.len() * (size_of::<u32>() + size_of::<[f32; 3]>()) >= size_of_val(items) {
            return self.vec3(items);
        }
        let values: Vec<[f32; 3]> = moved
            .iter()
            .map(|&row| items[usize::try_from(row).expect("a row of the mesh")])
            .collect();
        let [rows, values] = [
            self.view(bytemuck::cast_slice(&moved), None),
            self.view(bytemuck::cast_slice(&values), None),
        ];
        let [low, high] = kata_model::bounds(items.iter().copied());
        self.accessors.push(json!({
            "componentType": ComponentType::F32.as_gl_enum(),
            "count": items.len(),
            "type": Type::Vec3,
            "min": low,
            "max": high,
            "sparse": {
                "count": moved.len(),
                "indices": {"bufferView": rows, "componentType": ComponentType::U32.as_gl_enum()},
                "values": {"bufferView": values},
            },
        }));
        self.accessors.len() - 1
    }

    fn push_skin_attributes(
        &mut self,
        path: &SemanticPath,
        mesh: &Mesh,
        attributes: &mut serde_json::Map<String, Value>,
    ) -> Result<(), Error> {
        let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
            return Ok(());
        };
        let sets = joints.width.div_ceil(4);
        let mut zero_count = 0_usize;
        let mut first_zero = None;
        for i in 0..weights.len() {
            let mut sum = 0.0_f64;
            for set in 0..sets {
                for w in weights.quartet(i, set) {
                    if !w.is_finite() || w < 0.0 {
                        return Err(Error::Unsupported(format!(
                            "part {path} vertex {i} has invalid skin weight {w}; glTF 2.0 requires finite non-negative weights"
                        )));
                    }
                    sum += f64::from(w);
                }
            }
            if sum == 0.0 {
                zero_count += 1;
                first_zero.get_or_insert(i);
            } else if (sum - 1.0).abs() > 1e-3 {
                return Err(Error::Unsupported(format!(
                    "part {path} vertex {i} has non-normalized skin weight sum {sum:.6}; glTF 2.0 requires vertex weights to sum to 1.0"
                )));
            }
        }
        if let Some(first) = first_zero {
            return Err(Error::Unsupported(format!(
                "part {path} has {zero_count} unbound vertex/vertices with zero total skin weight (first at vertex {first}); glTF 2.0 requires normalized skin weights summing to 1.0"
            )));
        }
        for set in 0..sets {
            let w: Vec<[f32; 4]> = (0..weights.len()).map(|i| weights.quartet(i, set)).collect();
            // glTF 2.0 section 3.7.3.1 requires joint index 0 whenever the corresponding weight is 0.
            let j: Vec<[u16; 4]> = (0..joints.len())
                .map(|i| {
                    let jq = joints.quartet(i, set);
                    let wq = w[i];
                    std::array::from_fn(|k| if wq[k] == 0.0 { 0 } else { jq[k] })
                })
                .collect();
            let slot = u32::try_from(set).expect("glTF accessor index");
            let j_acc = self.push(&j, j.len(), Type::Vec4, ComponentType::U16, Some(Target::ArrayBuffer));
            let w_acc = self.push(&w, w.len(), Type::Vec4, ComponentType::F32, Some(Target::ArrayBuffer));
            attributes.insert(Semantic::Joints(slot).to_string(), json!(j_acc));
            attributes.insert(Semantic::Weights(slot).to_string(), json!(w_acc));
        }
        Ok(())
    }

    fn push_extra_attributes(&mut self, mesh: &Mesh, attributes: &mut serde_json::Map<String, Value>) {
        for (semantic, key) in vertex_attributes(mesh) {
            let attribute = &mesh.attributes[key];
            let values = attribute.as_floats().expect("vertex floats");
            let accessor = match semantic {
                Semantic::Tangents => {
                    let tangents = normalized_tangents(values, attribute.width);
                    self.push(
                        &tangents,
                        tangents.len(),
                        Type::Vec4,
                        ComponentType::F32,
                        Some(Target::ArrayBuffer),
                    )
                }
                Semantic::Colors(_) => {
                    let colors = clamped_colors(values);
                    let ty = if attribute.width == 3 { Type::Vec3 } else { Type::Vec4 };
                    self.push(
                        &colors,
                        attribute.rows(),
                        ty,
                        ComponentType::F32,
                        Some(Target::ArrayBuffer),
                    )
                }
                _ => {
                    let ty = [Type::Scalar, Type::Vec2, Type::Vec3, Type::Vec4][attribute.width - 1];
                    self.push(
                        values,
                        attribute.rows(),
                        ty,
                        ComponentType::F32,
                        Some(Target::ArrayBuffer),
                    )
                }
            };
            attributes.insert(semantic.to_string(), json!(accessor));
        }
    }

    fn mesh(
        &mut self,
        path: &SemanticPath,
        mesh: &Mesh,
        material: Option<usize>,
        mat_ref: Option<(&str, &Material)>,
    ) -> Result<Value, Error> {
        let mut attributes = serde_json::Map::new();
        attributes.insert(Semantic::Positions.to_string(), json!(self.vec3(&mesh.positions)));
        if let Some(normals) = &mesh.normals {
            let acc = self.push(
                normals,
                normals.len(),
                Type::Vec3,
                ComponentType::F32,
                Some(Target::ArrayBuffer),
            );
            attributes.insert(Semantic::Normals.to_string(), json!(acc));
        }
        if let Some(uvs) = &mesh.uvs {
            let acc = self.push(
                uvs,
                uvs.len(),
                Type::Vec2,
                ComponentType::F32,
                Some(Target::ArrayBuffer),
            );
            attributes.insert(Semantic::TexCoords(0).to_string(), json!(acc));
        }
        self.push_skin_attributes(path, mesh, &mut attributes)?;
        self.push_extra_attributes(mesh, &mut attributes);
        let texcoords: BTreeSet<u32> = attributes
            .keys()
            .filter_map(|key| key.strip_prefix("TEXCOORD_")?.parse::<u32>().ok())
            .collect();
        if let Some(&highest) = texcoords.iter().next_back()
            && usize::try_from(highest).ok() != Some(texcoords.len() - 1)
        {
            let sets: Vec<u32> = texcoords.into_iter().collect();
            return Err(Error::Unsupported(format!(
                "part {path} has non-contiguous TEXCOORD sets {sets:?}; glTF 2.0 requires contiguous TEXCOORD_0..k without gaps"
            )));
        }
        if let Some((mat_name, mat)) = mat_ref {
            for texture in mat.textures() {
                let tc = texture.tex_coord.unwrap_or(0);
                if !texcoords.contains(&tc) {
                    let sets: Vec<u32> = texcoords.iter().copied().collect();
                    return Err(Error::Unsupported(format!(
                        "part {path} uses material {mat_name:?} referencing TEXCOORD_{tc}, but primitive provides TEXCOORD sets {sets:?}"
                    )));
                }
            }
        }
        let idx_acc = self.push(
            &mesh.indices,
            mesh.indices.len() * 3,
            Type::Scalar,
            ComponentType::U32,
            Some(Target::ElementArrayBuffer),
        );
        let mut primitive = json!({"attributes": attributes, "indices": idx_acc});
        if let Some(material) = material {
            primitive["material"] = json!(material);
        }
        let mut mesh_json = json!({"name": path, "primitives": []});
        if !mesh.morphs.is_empty() {
            let mut targets = Vec::new();
            for (_, morph) in &mesh.morphs {
                let mut target = json!({Semantic::Positions.to_string(): self.deltas(&morph.positions)});
                if let Some(normals) = &morph.normals {
                    target[Semantic::Normals.to_string()] = json!(self.deltas(normals));
                }
                targets.push(target);
            }
            primitive["targets"] = json!(targets);
        }
        let width = mesh.joints.as_ref().map(|j| j.width).filter(|w| !w.is_multiple_of(4));
        if width.is_some() || !mesh.morphs.is_empty() {
            mesh_json["extras"] = json!(MeshExtras {
                width,
                target_names: mesh.morphs.iter().map(|(name, _)| name.clone()).collect()
            });
        }
        mesh_json["primitives"] = json!([primitive]);
        Ok(mesh_json)
    }
}
