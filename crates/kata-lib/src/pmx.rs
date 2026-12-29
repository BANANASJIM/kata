use std::collections::BTreeMap;
use std::path::Path;

use glam::Mat4;
use kata_model::{
    AlphaMode, Attribute, Carry, Level, Material, Mesh, Morph, PartTree, Pbr, Report, Skeleton, TextureRef,
};

use crate::import::{
    Error, FULL_ROUGH, NO_METAL, Names, Options, SkinTally, Textures, check_joints, count_loss, input, texture_alpha,
    translucent, unique_path,
};

const MAGIC_VERSION_MIN: f32 = 2.0;
const GLOBALS: usize = 8;
const VERSION_2_1: f32 = 2.05;
const UTF8: u8 = 1;
const TWO_SIDED: u8 = 0x01;

const BONE_TAIL_INDEXED: u16 = 0x0001;
const BONE_IK: u16 = 0x0020;
const BONE_INHERIT: u16 = 0x0300;
const BONE_FIXED_AXIS: u16 = 0x0400;
const BONE_LOCAL_AXIS: u16 = 0x0800;
const BONE_EXTERNAL_PARENT: u16 = 0x2000;

const MORPH_VERTEX: u8 = 1;
const MORPH_FLIP: u8 = 9;
const MORPH_IMPULSE: u8 = 10;

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], Error> {
        let end = self
            .at
            .checked_add(count)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| input("PMX", format!("the file ends inside a field at byte {}", self.at)))?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        Ok(self.take(N)?.try_into().expect("take returned N bytes"))
    }

    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn i32(&mut self) -> Result<i32, Error> {
        Ok(i32::from_le_bytes(self.array()?))
    }

    fn f32(&mut self) -> Result<f32, Error> {
        Ok(f32::from_le_bytes(self.array()?))
    }

    fn floats<const N: usize>(&mut self) -> Result<[f32; N], Error> {
        let mut values = [0.0; N];
        for value in &mut values {
            *value = self.f32()?;
        }
        Ok(values)
    }

    fn count(&mut self, what: &str) -> Result<usize, Error> {
        let count = self.i32()?;
        usize::try_from(count).map_err(|_| input("PMX", format!("{what} count is {count}")))
    }

    fn text(&mut self, utf8: bool) -> Result<String, Error> {
        let length = self.count("text length")?;
        let raw = self.take(length)?;
        if utf8 {
            Ok(String::from_utf8_lossy(raw).into_owned())
        } else {
            let units: Vec<u16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair))
                .collect();
            Ok(String::from_utf16_lossy(&units))
        }
    }

    fn index(&mut self, size: usize, signed: bool) -> Result<i64, Error> {
        Ok(match (size, signed) {
            (1, true) => i64::from(i8::from_le_bytes(self.array()?)),
            (1, false) => i64::from(self.u8()?),
            (2, true) => i64::from(i16::from_le_bytes(self.array()?)),
            (2, false) => i64::from(self.u16()?),
            (4, _) => i64::from(self.i32()?),
            _ => return Err(input("PMX", format!("index size {size} is not 1, 2 or 4"))),
        })
    }

    fn skip(&mut self, count: usize) -> Result<(), Error> {
        self.take(count).map(|_| ())
    }
}

struct Sizes {
    utf8: bool,
    extra_uvs: usize,
    vertex: usize,
    texture: usize,
    material: usize,
    bone: usize,
    morph: usize,
    rigid: usize,
}

struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    extra_uvs: Vec<[f32; 4]>,
    bones: Vec<(i64, f32)>,
    edge_scale: f32,
}

struct Surface {
    name: String,
    diffuse: [f32; 4],
    flags: u8,
    texture: i64,
    faces: usize,
}

struct Bone {
    name: String,
    head: [f32; 3],
    parent: i64,
}

struct Offsets {
    name: String,
    kind: u8,
    vertices: Vec<(usize, [f32; 3])>,
}

#[derive(Default)]
struct Tally(BTreeMap<&'static str, usize>);

impl Tally {
    fn add(&mut self, what: &'static str) {
        *self.0.entry(what).or_default() += 1;
    }

    fn add_if(&mut self, condition: bool, what: &'static str) {
        if condition {
            self.add(what);
        }
    }

    fn flush(self, report: &mut Report) {
        for (what, count) in self.0 {
            report.losses.push(format!("dropped {count} {what}"));
        }
    }
}

fn header(reader: &mut Reader) -> Result<(f32, Sizes), Error> {
    if reader.take(4)? != b"PMX " {
        return Err(input("PMX", "missing the \"PMX \" signature"));
    }
    let version = reader.f32()?;
    if version < MAGIC_VERSION_MIN {
        return Err(input("PMX", format!("version {version} is older than 2.0")));
    }
    let count = usize::from(reader.u8()?);
    if count < GLOBALS {
        return Err(input(
            "PMX",
            format!("header has {count} globals; PMX 2.x has {GLOBALS}"),
        ));
    }
    let globals = reader.take(count)?;
    let size = |slot: usize| usize::from(globals[slot]);
    Ok((
        version,
        Sizes {
            utf8: globals[0] == UTF8,
            extra_uvs: size(1),
            vertex: size(2),
            texture: size(3),
            material: size(4),
            bone: size(5),
            morph: size(6),
            rigid: size(7),
        },
    ))
}

fn read_vertex(reader: &mut Reader, sizes: &Sizes, tally: &mut Tally) -> Result<Vertex, Error> {
    let position = reader.floats()?;
    let normal = reader.floats()?;
    let uv = reader.floats()?;
    let mut extra_uvs = Vec::with_capacity(sizes.extra_uvs);
    for _ in 0..sizes.extra_uvs {
        extra_uvs.push(reader.floats()?);
    }
    let kind = reader.u8()?;
    let bone = |reader: &mut Reader| reader.index(sizes.bone, true);
    let bones = match kind {
        0 => vec![(bone(reader)?, 1.0)],
        1 | 3 => {
            let (a, b) = (bone(reader)?, bone(reader)?);
            let weight = reader.f32()?;
            if kind == 3 {
                reader.skip(36)?;
                tally.add("SDEF vertices (approximated as BDEF2)");
            }
            vec![(a, weight), (b, 1.0 - weight)]
        }
        2 | 4 => {
            let ids = [bone(reader)?, bone(reader)?, bone(reader)?, bone(reader)?];
            let weights: [f32; 4] = reader.floats()?;
            tally.add_if(kind == 4, "QDEF vertices (dual quaternion skinning, blended as BDEF4)");
            ids.into_iter().zip(weights).collect()
        }
        other => return Err(input("PMX", format!("unknown deform type {other}"))),
    };
    let edge_scale = reader.f32()?;
    Ok(Vertex {
        position,
        normal,
        uv,
        extra_uvs,
        bones,
        edge_scale,
    })
}

fn read_surface(reader: &mut Reader, sizes: &Sizes, textures: &[String], tally: &mut Tally) -> Result<Surface, Error> {
    let utf8 = sizes.utf8;
    let name = reader.text(utf8)?;
    reader.text(utf8)?;
    let diffuse = reader.floats()?;
    reader.skip(4 * 7)?;
    let flags = reader.u8()?;
    reader.skip(4 * 5)?;
    let texture = reader.index(sizes.texture, true)?;
    let sphere = reader.index(sizes.texture, true)?;
    reader.u8()?;
    if reader.u8()? == 0 {
        let toon = reader.index(sizes.texture, true)?;
        tally.add_if(toon >= 0, "toon textures (materials)");
    } else {
        reader.u8()?;
        tally.add("shared toon references (materials)");
    }
    reader.text(utf8)?;
    let faces = reader.count("surface")? / 3;
    tally.add_if(sphere >= 0, "sphere maps (materials)");
    tally.add_if(
        usize::try_from(texture).is_ok_and(|index| index >= textures.len()),
        "texture indices out of range (materials)",
    );
    Ok(Surface {
        name,
        diffuse,
        flags,
        texture,
        faces,
    })
}

fn read_bone(reader: &mut Reader, sizes: &Sizes, tally: &mut Tally) -> Result<Bone, Error> {
    let utf8 = sizes.utf8;
    let name = reader.text(utf8)?;
    reader.text(utf8)?;
    let head = reader.floats()?;
    let parent = reader.index(sizes.bone, true)?;
    reader.i32()?;
    let flags = reader.u16()?;
    if flags & BONE_TAIL_INDEXED == 0 {
        reader.skip(12)?;
    } else {
        reader.index(sizes.bone, true)?;
    }
    if flags & BONE_INHERIT != 0 {
        reader.index(sizes.bone, true)?;
        reader.f32()?;
        tally.add("bones that inherit rotation or translation (append transform)");
    }
    if flags & BONE_FIXED_AXIS != 0 {
        reader.skip(12)?;
        tally.add("bones with a fixed axis");
    }
    if flags & BONE_LOCAL_AXIS != 0 {
        reader.skip(24)?;
        tally.add("bones with a local axis");
    }
    if flags & BONE_EXTERNAL_PARENT != 0 {
        reader.i32()?;
        tally.add("bones with an external parent");
    }
    if flags & BONE_IK != 0 {
        reader.index(sizes.bone, true)?;
        reader.skip(8)?;
        for _ in 0..reader.count("IK link")? {
            reader.index(sizes.bone, true)?;
            if reader.u8()? != 0 {
                reader.skip(24)?;
            }
        }
        tally.add("IK chains");
    }
    Ok(Bone { name, head, parent })
}

fn read_morph(reader: &mut Reader, sizes: &Sizes, tally: &mut Tally) -> Result<Offsets, Error> {
    let name = reader.text(sizes.utf8)?;
    reader.text(sizes.utf8)?;
    reader.u8()?;
    let kind = reader.u8()?;
    let count = reader.count("morph offset")?;
    let mut vertices = Vec::new();
    for _ in 0..count {
        match kind {
            MORPH_VERTEX => {
                let vertex = reader.index(sizes.vertex, false)?;
                let vertex = usize::try_from(vertex).map_err(|_| input("PMX", "negative vertex index in a morph"))?;
                vertices.push((vertex, reader.floats()?));
            }
            0 | MORPH_FLIP => reader.skip(sizes.morph + 4)?,
            2 => reader.skip(sizes.bone + 28)?,
            3..=7 => reader.skip(sizes.vertex + 16)?,
            8 => reader.skip(sizes.material + 1 + 4 * 28)?,
            MORPH_IMPULSE => reader.skip(sizes.rigid + 1 + 24)?,
            other => return Err(input("PMX", format!("unknown morph type {other}"))),
        }
    }
    tally.add_if(kind != MORPH_VERTEX, morph_label(kind));
    tally.add_if(
        kind == MORPH_VERTEX && vertices.is_empty(),
        "empty vertex morphs (placeholders)",
    );
    Ok(Offsets { name, kind, vertices })
}

const fn morph_label(kind: u8) -> &'static str {
    match kind {
        0 => "group morphs",
        2 => "bone morphs",
        3..=7 => "UV morphs",
        8 => "material morphs",
        MORPH_FLIP => "flip morphs",
        _ => "impulse morphs",
    }
}

struct Physics {
    bodies: usize,
    joints: usize,
    soft: usize,
}

fn physics_counts(reader: &mut Reader, sizes: &Sizes, version: f32) -> Result<Physics, Error> {
    for _ in 0..reader.count("display frame")? {
        reader.text(sizes.utf8)?;
        reader.text(sizes.utf8)?;
        reader.u8()?;
        for _ in 0..reader.count("display frame entry")? {
            let kind = reader.u8()?;
            reader.skip(if kind == 0 { sizes.bone } else { sizes.morph })?;
        }
    }
    let bodies = reader.count("rigid body")?;
    for _ in 0..bodies {
        reader.text(sizes.utf8)?;
        reader.text(sizes.utf8)?;
        reader.skip(sizes.bone + 1 + 2 + 1 + 4 * 14 + 1)?;
    }
    let joints = reader.count("joint")?;
    for _ in 0..joints {
        reader.text(sizes.utf8)?;
        reader.text(sizes.utf8)?;
        reader.skip(1 + 2 * sizes.rigid + 4 * 24)?;
    }
    let soft = if version >= VERSION_2_1 {
        reader.count("soft body")?
    } else {
        0
    };
    Ok(Physics { bodies, joints, soft })
}

pub fn read(bytes: &[u8], base: Option<&Path>, options: Options) -> Result<(PartTree, Report), Error> {
    let mut reader = Reader { bytes, at: 0 };
    let (version, sizes) = header(&mut reader)?;
    let mut report = Report::default();
    let mut tally = Tally::default();
    for _ in 0..4 {
        reader.text(sizes.utf8)?;
    }

    let mut vertices = Vec::new();
    for _ in 0..reader.count("vertex")? {
        vertices.push(read_vertex(&mut reader, &sizes, &mut tally)?);
    }
    let mut indices = Vec::new();
    for _ in 0..reader.count("index")? {
        let index = reader.index(sizes.vertex, false)?;
        indices.push(u32::try_from(index).map_err(|_| input("PMX", "vertex index out of range"))?);
    }
    let mut textures = Vec::new();
    for _ in 0..reader.count("texture")? {
        textures.push(reader.text(sizes.utf8)?);
    }
    let mut surfaces = Vec::new();
    for _ in 0..reader.count("material")? {
        surfaces.push(read_surface(&mut reader, &sizes, &textures, &mut tally)?);
    }
    let mut bones = Vec::new();
    for _ in 0..reader.count("bone")? {
        bones.push(read_bone(&mut reader, &sizes, &mut tally)?);
    }
    let mut morphs = Vec::new();
    for _ in 0..reader.count("morph")? {
        morphs.push(read_morph(&mut reader, &sizes, &mut tally)?);
    }
    let physics = physics_counts(&mut reader, &sizes, version);

    let scale = options.mmd_unit_meters;
    report.defaults.push(format!(
        "PMX {version:.1}: 1 MMD unit = {scale} m (default; pass mmd_unit_meters to change); converted from left-handed \
         -Z forward to Kata's right-handed +Z forward by negating z and reversing triangle winding"
    ));
    check_joints("PMX", bones.len())?;
    let mut tree = PartTree::default();
    if !bones.is_empty() {
        tree.skeleton = Some(skeleton(&bones, scale, &mut report)?);
    }
    let materials = materials(&surfaces, &textures, base, &mut tree, &mut report);
    build_parts(
        &Source {
            vertices: &vertices,
            indices: &indices,
            surfaces: &surfaces,
            morphs: &morphs,
            extra_uvs: sizes.extra_uvs,
            scale,
        },
        &materials,
        bones.len(),
        &mut tree,
        &mut report,
    )?;

    match physics {
        Ok(physics) => {
            for (count, what) in [
                (physics.bodies, "rigid bodies"),
                (physics.joints, "physics joints"),
                (physics.soft, "soft bodies"),
            ] {
                count_loss(&mut report, count, what);
            }
        }
        Err(error) => report.losses.push(format!(
            "the file ends inside its display frames or physics ({error}); their rigid bodies, joints and soft bodies \
             are dropped and uncounted"
        )),
    }
    report.losses.push(
        "dropped display frames and the material parameters Kata does not model (specular, ambient, edge)".into(),
    );
    tally.flush(&mut report);
    Ok((tree, report))
}

fn world(position: [f32; 3], scale: f32) -> [f32; 3] {
    [position[0] * scale, position[1] * scale, -position[2] * scale]
}

fn skeleton(bones: &[Bone], scale: f32, report: &mut Report) -> Result<Skeleton, Error> {
    let heads: Vec<[f32; 3]> = bones.iter().map(|bone| world(bone.head, scale)).collect();
    let mut taken = Names::default();
    let mut names: Vec<String> = Vec::new();
    let mut parents = Vec::new();
    for (index, bone) in bones.iter().enumerate() {
        names.push(taken.unique(&bone.name, "joint", index, report));
        parents.push(match usize::try_from(bone.parent) {
            Err(_) => -1,
            Ok(parent) if parent < bones.len() && parent != index => {
                i32::try_from(parent).expect("bone counts fit i32")
            }
            Ok(parent) => {
                return Err(input(
                    "PMX",
                    format!("bone {index} has parent {parent}; the file has {} bones", bones.len()),
                ));
            }
        });
    }
    let translations = parents
        .iter()
        .zip(&heads)
        .map(|(&parent, head)| {
            usize::try_from(parent).map_or(*head, |parent| {
                std::array::from_fn(|axis| head[axis] - heads[parent][axis])
            })
        })
        .collect();
    Ok(Skeleton {
        names: names.into(),
        parents: parents.into(),
        translations,
        rotations: vec![[0.0, 0.0, 0.0, 1.0]; bones.len()].into(),
        scales: vec![[1.0; 3]; bones.len()].into(),
        bind_reference: None,
        inverse_binds: heads
            .iter()
            .map(|head| {
                kata_model::transpose(Mat4::from_translation(-glam::Vec3::from_array(*head)).to_cols_array_2d())
            })
            .collect(),
    })
}

fn materials(
    surfaces: &[Surface],
    textures: &[String],
    base: Option<&Path>,
    tree: &mut PartTree,
    report: &mut Report,
) -> Vec<String> {
    let mut taken = Names::default();
    let mut names: Vec<String> = Vec::new();
    let mut loaded = Textures::default();
    let mut modes = BTreeMap::new();
    for (index, surface) in surfaces.iter().enumerate() {
        let name = taken.unique(&surface.name, "material", index, report);
        let image = usize::try_from(surface.texture)
            .ok()
            .and_then(|texture| textures.get(texture))
            .filter(|file| tree.images.contains_key(*file) || loaded.load_file(tree, file, base, &[file.as_str()]))
            .cloned();
        let mode = translucent(f64::from(surface.diffuse[3])).unwrap_or_else(|| {
            image.as_ref().map_or(AlphaMode::Opaque, |key| {
                modes
                    .entry(key.clone())
                    .or_insert_with(|| texture_alpha(&tree.images[key]))
                    .clone()
            })
        });
        tree.materials.insert(
            name.clone(),
            Material {
                pbr_metallic_roughness: Some(Pbr {
                    base_color_factor: Some(surface.diffuse),
                    base_color_texture: image.map(TextureRef::new),
                    metallic_factor: Some(NO_METAL),
                    roughness_factor: Some(FULL_ROUGH),
                    metallic_roughness_texture: None,
                }),
                alpha_mode: Some(mode),
                double_sided: Some(surface.flags & TWO_SIDED != 0),
                ..Material::default()
            },
        );
        names.push(name);
    }
    if !surfaces.is_empty() {
        report.defaults.push(format!(
            "materials: metallicFactor {NO_METAL} and roughnessFactor {FULL_ROUGH} (PMX has no PBR); base color is the \
             diffuse color"
        ));
    }
    loaded.report(report);
    names
}

struct Source<'a> {
    vertices: &'a [Vertex],
    indices: &'a [u32],
    surfaces: &'a [Surface],
    morphs: &'a [Offsets],
    extra_uvs: usize,
    scale: f32,
}

struct Remapped {
    slots: Vec<u32>,
    order: Vec<usize>,
    corners: Vec<u32>,
}

fn remap(triangles: &[u32], vertices: usize, material: &str) -> Result<Remapped, Error> {
    let mut remapped = Remapped {
        slots: vec![u32::MAX; vertices],
        order: Vec::new(),
        corners: Vec::new(),
    };
    for &index in triangles {
        let slot = remapped.slots.get_mut(index as usize).ok_or_else(|| {
            input(
                "PMX",
                format!("material {material:?} uses vertex {index} of {vertices}"),
            )
        })?;
        if *slot == u32::MAX {
            *slot = u32::try_from(remapped.order.len()).expect("vertex counts fit u32");
            remapped.order.push(index as usize);
        }
        remapped.corners.push(*slot);
    }
    Ok(remapped)
}

type Skinning = kata_model::SkinColumns;

fn skinning(used: &[&Vertex], joints: usize, tally: &mut SkinTally) -> Result<Skinning, Error> {
    let mut rows = Vec::new();
    for vertex in used {
        let mut influences = Vec::new();
        for &(bone, weight) in &vertex.bones {
            let Ok(bone) = usize::try_from(bone) else {
                continue;
            };
            let joint = u16::try_from(bone)
                .ok()
                .filter(|_| bone < joints)
                .ok_or_else(|| input("PMX", format!("a vertex uses bone {bone} of {joints}")))?;
            influences.push((joint, weight));
        }
        rows.push(tally.push(influences));
    }
    Ok(kata_model::skin_columns(rows, 4))
}

fn vertex_morphs(source: &Source, names: &[String], remapped: &Remapped, applied: &mut [bool]) -> Vec<(String, Morph)> {
    let mut morphs = Vec::new();
    for ((offsets, name), applied) in source
        .morphs
        .iter()
        .filter(|morph| morph.kind == MORPH_VERTEX)
        .zip(names)
        .zip(applied)
    {
        let mut deltas = vec![[0.0; 3]; remapped.order.len()];
        let mut touched = false;
        for &(vertex, delta) in &offsets.vertices {
            if let Some(&slot) = remapped.slots.get(vertex).filter(|&&slot| slot != u32::MAX) {
                deltas[slot as usize] = world(delta, source.scale);
                touched = true;
            }
        }
        if touched {
            *applied = true;
            morphs.push((
                name.clone(),
                Morph {
                    positions: deltas.into(),
                    normals: None,
                },
            ));
        }
    }
    morphs
}

fn part_attributes(used: &[&Vertex], extra_uvs: usize) -> BTreeMap<String, Attribute> {
    let mut attributes = BTreeMap::new();
    for ch in 0..extra_uvs {
        let is_vec2 = used
            .iter()
            .all(|vertex| vertex.extra_uvs[ch][2] == 0.0 && vertex.extra_uvs[ch][3] == 0.0);
        let (width, values): (usize, Vec<f32>) = if is_vec2 {
            (
                2,
                used.iter()
                    .flat_map(|vertex| [vertex.extra_uvs[ch][0], vertex.extra_uvs[ch][1]])
                    .collect(),
            )
        } else {
            (4, used.iter().flat_map(|vertex| vertex.extra_uvs[ch]).collect())
        };
        let mut attr = Attribute::floats(width, values);
        attr.level = Level::Corner;
        attr.carry = Carry::LinearInIsland;
        attributes.insert(format!("uv{}", ch + 1), attr);
    }
    let edge_scales: Vec<f32> = used
        .iter()
        .map(|vertex| {
            let s = vertex.edge_scale;
            if s.is_finite() && s >= 0.0 { s } else { 0.0 }
        })
        .collect();
    if !edge_scales.is_empty() {
        let mut attr = Attribute::floats(1, edge_scales);
        attr.level = Level::Point;
        attr.carry = Carry::Linear;
        attributes.insert("outline_width".into(), attr);
    }
    attributes
}

fn build_parts(
    source: &Source,
    materials: &[String],
    joints: usize,
    tree: &mut PartTree,
    report: &mut Report,
) -> Result<(), Error> {
    let mut taken = Names::default();
    let mut morph_names: Vec<String> = Vec::new();
    for (index, morph) in source
        .morphs
        .iter()
        .enumerate()
        .filter(|(_, morph)| morph.kind == MORPH_VERTEX)
    {
        morph_names.push(taken.unique(&morph.name, "morph", index, report));
    }
    let mut applied = vec![false; morph_names.len()];
    let mut first = 0;
    let mut tally = SkinTally::default();
    for (surface, material) in source.surfaces.iter().zip(materials) {
        let range = first..first + surface.faces * 3;
        first = range.end;
        let triangles = source.indices.get(range).ok_or_else(|| {
            input(
                "PMX",
                format!("material {material:?} has more faces than the file has indices"),
            )
        })?;
        if triangles.is_empty() {
            report
                .defaults
                .push(format!("material {material:?} has no faces; made no part for it"));
            continue;
        }
        let remapped = remap(triangles, source.vertices.len(), material)?;
        let used: Vec<&Vertex> = remapped.order.iter().map(|&index| &source.vertices[index]).collect();
        let skin = if joints > 0 {
            Some(skinning(&used, joints, &mut tally)?)
        } else {
            None
        };
        let path = unique_path(tree, &surface.name, &format!("material{}", tree.parts.len()), report)?;
        let (joint_slots, weight_slots) = skin.unzip();
        let attributes = part_attributes(&used, source.extra_uvs);
        tree.parts.insert(
            path,
            Mesh {
                positions: used.iter().map(|vertex| world(vertex.position, source.scale)).collect(),
                normals: Some(used.iter().map(|vertex| world(vertex.normal, 1.0)).collect()),
                uvs: Some(used.iter().map(|vertex| vertex.uv).collect()),
                joints: joint_slots,
                weights: weight_slots,
                attributes,
                indices: remapped
                    .corners
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|&[a, b, c]| [a, c, b])
                    .collect(),
                morphs: vertex_morphs(source, &morph_names, &remapped, &mut applied),
                material: Some(material.clone()),
                ..Mesh::default()
            },
        );
    }
    tally.report("PMX", report);
    let stray = source
        .morphs
        .iter()
        .filter(|morph| morph.kind == MORPH_VERTEX)
        .flat_map(|morph| &morph.vertices)
        .filter(|(vertex, _)| *vertex >= source.vertices.len())
        .count();
    count_loss(
        report,
        stray,
        "vertex morph offsets that name vertices the file does not have",
    );
    let unplaced = source
        .morphs
        .iter()
        .filter(|morph| morph.kind == MORPH_VERTEX)
        .zip(&applied)
        .filter(|(morph, applied)| !morph.vertices.is_empty() && !**applied)
        .count();
    count_loss(report, unplaced, "vertex morphs that move no vertex of any face");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pmx_preserves_opaque_depth_and_respects_texture_and_diffuse_alpha() {
        for (pixel, alpha, expected) in [
            (255, 1.0, AlphaMode::Opaque),
            (0, 1.0, AlphaMode::Mask),
            (128, 1.0, AlphaMode::Blend),
            (255, 0.5, AlphaMode::Blend),
        ] {
            let mut tree = PartTree::default();
            let png = kata_image::encode_png_rgba8([2, 1], &[[255; 4], [0, 0, 0, pixel]]).expect("encode PNG");
            let key = "surface.png".to_owned();
            tree.images
                .insert(key.clone(), crate::import::image_from(&png).expect("read PNG").0);
            let surface = Surface {
                name: "skin".into(),
                diffuse: [1., 1., 1., alpha],
                flags: 0,
                texture: 0,
                faces: 1,
            };
            materials(&[surface], &[key], None, &mut tree, &mut Report::default());
            assert_eq!(tree.materials["skin"].alpha_mode, Some(expected));
        }
    }
}
