//! The character value: its parts, skeleton, mapping, materials, images and relations, and its files.
use std::io::Read;
use std::path::Path;

use kata_lib::gltf;
use kata_lib::import::{self, Options as ImportOptions};
use kata_model::{
    CHARACTER_TY, IMAGE_MIME_TYPES, Image, Mapping, Material, Mesh, OpSpec, Param, PartTree, Relations, Report,
    SemanticPath, Skeleton, Ty, registry,
};
use serde_json::json;

use crate::recipe::{invalidate, mark_edited, replay::members};
use crate::spec::{PATH, mapping_shape, op, param};
use crate::validate::{check_material, check_skin};
use crate::{Args, Error, Out, Problem, input};

macro_rules! formats {
    () => {
        "glTF, GLB, VRM, FBX or PMX"
    };
}

const FILE: Param = param("file", "GLB file, or a .json recipe file").of(Ty::File);
const SOURCE: Param = param(
    "file",
    concat!(
        "a ",
        formats!(),
        " file (PMX 2.0/2.1), or a recipe file, told apart by its content; - is stdin. A recipe file opens from its \
         cache when the cache matches the recipe, else rebuilds from the assets in KATA_LOCAL_INDEX"
    ),
)
.of(Ty::File);
const MMD_UNIT: Param = param(
    "mmd_unit_meters",
    "meters per MMD unit when the file is PMX; None uses the importer's default, and the report says so",
)
.of(Ty::Float)
.unit("m per MMD unit")
.keyword()
.optional();
const NAME: Param = param("name", "name of the material or image").of(Ty::Str);
const MAPPING_VALUE: Param = param("mapping", mapping_shape!()).of(Ty::Object("Mapping"));
const RELATIONS: Param = param(
    "relations",
    "allowed_contacts [{a,b}] name paths meant to touch, descendants and self contact included. \
     rigid_attachments [{part,region?,joint,tolerance}] name what one joint carries rigidly through deform and a \
     rest pose change, tolerance in meters. allowed_contacts and tolerance are only stored. \
     drivers map destination joint to {source,weight,roll?} for local rest-relative rotation. \
     Finite weights outside [0,1] extrapolate in native poses and are reported in extrapolated_drivers. \
     VRM constraints require weights in [0,1]. Set roll to X, Y or Z for twist about a local destination axis. \
     couplings map control names to the grid and chain described by rig_pose.",
)
.of(Ty::Object("Relations"));

pub const LOAD: OpSpec = op(
    "load",
    concat!(
        "Read a ",
        formats!(),
        " file (FBX and PMX convert to meters, +Y up, +Z forward); also returns a report of defaults used and of \
         what the file had that Kata does not keep. glTF images come with it, from the file, data URIs and the \
         files beside it. losses names each image it could not read, with its path and the material slots left \
         empty. Put the file in place and load again, or set it with with_image and with_material. warnings \
         names toon values outside their range, kept as they are"
    ),
    &[SOURCE, MMD_UNIT],
    &[],
)
.returns(Ty::Tuple(&[CHARACTER_TY, Ty::Value("Report")]))
.errors(&["invalid_input", "io", "gltf"])
.examples(&["character, report = kata.load(\"in.glb\")\nprint(report.losses)"]);

pub const SAVE: OpSpec = op(
    "save",
    "Write GLB with Kata extras; loading it back gives the same values bit for bit. A .json file is a recipe file: \
     the recipe from assets without computed geometry, checked to rebuild the character exactly, with a cache \
     beside it (name.cache.glb). Each part must start from a step Kata can run again (kata.asset, a generator) or \
     freeform, not from bare geometry",
    &[FILE],
    &[],
)
.returns(Ty::Nothing)
.errors(&["io", "gltf"])
.method();

pub const PARTS: OpSpec = op(
    "parts",
    "List part paths",
    &[
        param("prefix", "only paths at or under this one, matched by whole segments")
            .of(Ty::Str)
            .optional(),
    ],
    &[],
)
.returns(Ty::List(&Ty::Str))
.errors(&["invalid_input"])
.method();

pub const PART: OpSpec = op("part", "Read one part", &[PATH], &[])
    .returns(Ty::Value("Part"))
    .errors(&["invalid_input", "unknown_part"])
    .method();

pub const WITH_PART: OpSpec = op(
    "with_part",
    "Add or replace this part. New arrays or edits to generated data receive agent provenance. See recipe(character)['requests'] for pending readers.",
    &[PATH, param("part", "the part value").of(Ty::Value("Part"))],
    &["<path>/*"],
)
.returns(CHARACTER_TY)
.errors(&["invalid_input"])
.method();

pub const WITHOUT_PART: OpSpec = op(
    "without_part",
    "Remove this part and expression binds to it, dropping expressions left without binds. \
     Connections to the removed support pause. Other connections may still move the same points. \
     Removing a member changes its shared steps and layouts. To undo, use the character from before removal.",
    &[PATH],
    &["<path>/*", "mapping/expressions.*", "<dependent parts>/recipe"],
)
.returns(CHARACTER_TY)
.errors(&["invalid_input", "unknown_part"])
.method();

pub const MAPPING_OP: OpSpec = op(
    "mapping",
    concat!(
        "The character's mapping: ",
        mapping_shape!(),
        "; pose, deform, render and export use it when given no mapping"
    ),
    &[],
    &[],
)
.returns(Ty::Object("Mapping"))
.errors(&[])
.method();

pub const WITH_MAPPING: OpSpec = op(
    "with_mapping",
    "Return a new character with this mapping; every joint and bound morph must exist",
    &[MAPPING_VALUE],
    &["mapping/*"],
)
.returns(CHARACTER_TY)
.errors(&["invalid_input", "unknown_part"])
.method();

pub const WITH_SKELETON: OpSpec = op(
    "with_skeleton",
    "Return a new character with this skeleton, or none, and these parts added or replaced in the same step; \
     every part is checked against the new skeleton only after both are in place",
    &[
        param(
            "skeleton",
            "the skeleton value, or None; joint names are any unique strings, parents are -1 for a root",
        )
        .of(Ty::Union(&[Ty::Value("Skeleton"), Ty::Nothing])),
        param("parts", "{path: part} to add or replace together with the skeleton")
            .of(Ty::Map(&Ty::Value("Part")))
            .optional(),
    ],
    &["skeleton/*", "<path>/*"],
)
.returns(CHARACTER_TY)
.errors(&["invalid_input"])
.method();

pub const SKELETON: OpSpec = op(
    "skeleton",
    "The character's skeleton, or None: per joint its name, parent, rest translation, rotation and scale \
     (relative to the parent) and inverse bind matrix",
    &[],
    &[],
)
.returns(Ty::Union(&[Ty::Value("Skeleton"), Ty::Nothing]))
.errors(&[])
.method();

pub const WITH_MATERIAL: OpSpec = op(
    "with_material",
    "Return a new character with this material added or replaced; parts use it through their material field",
    &[
        NAME,
        param(
            "material",
            "glTF PBR fields under pbrMetallicRoughness (including baseColorFactor) plus a toon object, the KATA_materials_toon extension: {class, channels: {NAME: {value, \
             baseTint, texture, component, scale, offset}}, ramp: {stops: [{at, color: CHANNEL, cool: CHANNEL}], rows: \
             {ID: {stops, interpolation}}, interpolation: linear | smooth | step}, outline: {mode: none | hull, width, unit: screen_ratio | world_mm}}. \
             Channel names, types, ranges, units, defaults and texture encodings are \
             data('standard')['materials']; your own channels start with studio.; a channel's value is its \
             constant, baseTint multiplies the base colour, a texture decodes as sample * scale + offset. \
             A constant outside its range is kept and raises a UserWarning. \
             Textures are {image: NAME, texCoord, extensions: {KHR_texture_transform}, sampler: {magFilter, minFilter, wrapS, wrapT}}. A channel or \
             ramp the material leaves out takes its class's value, then the registry default (ramp stops -0.1 \
             shade, 0.1 base). A core field you leave out takes the initial value of a new material: \
             baseColorFactor [1,1,1,1], metallicFactor 0, roughnessFactor 1, emissiveFactor [0,0,0], alphaMode \
             OPAQUE, alphaCutoff 0.5 (MASK only), doubleSided false. export writes the toon object as \
             VRMC_materials_mtoon 1.0 (shift = -(a+b)/2 and toony = 1-(b-a)/2 for a two-colour ramp from a to \
             b), writes a value MToon does not allow at its limit and lists what changed or was lost",
        )
        .of(Ty::Object("Material")),
    ],
    &["materials/<name>/*"],
)
.returns(CHARACTER_TY)
.errors(&["invalid_input", "unknown_name"])
.method();

pub const WITHOUT_MATERIAL: OpSpec = op(
    "without_material",
    "Return a new character without this material; refused while a part still uses it",
    &[NAME],
    &["materials/<name>/*"],
)
.returns(CHARACTER_TY)
.errors(&["unknown_name", "in_use"])
.method();

pub const WITH_IMAGE: OpSpec = op(
    "with_image",
    "Return a new character with this image blob added or replaced; materials point at it by name",
    &[
        NAME,
        param("data", "encoded PNG or JPEG bytes").of(Ty::Bytes),
        param("mime_type", "MIME type of the encoded bytes").of(Ty::Choice(&IMAGE_MIME_TYPES)),
    ],
    &["images/<name>/*"],
)
.returns(CHARACTER_TY)
.errors(&["invalid_input"])
.method();

pub const WITHOUT_IMAGE: OpSpec = op(
    "without_image",
    "Return a new character without this image; refused while a material still uses it",
    &[NAME],
    &["images/<name>/*"],
)
.returns(CHARACTER_TY)
.errors(&["unknown_name", "in_use"])
.method();

pub const WITH_RELATIONS: OpSpec = op(
    "with_relations",
    "Return a new character with these relations; save keeps them",
    &[RELATIONS],
    &["relations/*"],
)
.returns(CHARACTER_TY)
.errors(&["invalid_input"])
.method();

pub fn parse(path: &str) -> Result<SemanticPath, Error> {
    path.parse().map_err(|error| {
        let error = input(error);
        match SemanticPath::from_name(path) {
            Ok(derived) => error.suggest(format!("did you mean {derived}?")),
            Err(_) => error,
        }
    })
}

pub fn load(file: &Path) -> Result<(PartTree, Report), Error> {
    load_with(file, ImportOptions::default())
}

pub fn load_with(file: &Path, options: ImportOptions) -> Result<(PartTree, Report), Error> {
    let io = |source| Error::Io {
        file: file.display().to_string(),
        source,
    };
    let mut bytes = Vec::new();
    if file == Path::new("-") {
        std::io::stdin().read_to_end(&mut bytes).map_err(io)?;
    } else {
        bytes = std::fs::read(file).map_err(io)?;
    }
    let mut loaded = read_file(file, &bytes, options)?;
    crate::recipe::pending::admit(&mut loaded.0, None).map_err(|error| {
        input(format!(
            "{}: {error}. Only builds before this check wrote such a file; open it with the build that wrote it \
             and take the part out of its connections or remove the step, then save it again",
            file.display()
        ))
    })?;
    let retired = crate::recipe::pending::retired(&loaded.0);
    loaded.1.warnings.retain(|warning| {
        !retired
            .iter()
            .any(|(name, _)| warning.starts_with(&format!("{name}: freeform is kept but not replayable")))
    });
    loaded.1.warnings.extend(retired.into_iter().map(|(_, said)| said));
    Ok(loaded)
}

fn read_file(file: &Path, bytes: &[u8], options: ImportOptions) -> Result<(PartTree, Report), Error> {
    if bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{')
        && let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes)
        && super::recipe_file::is_recipe_file(&value)
    {
        let mut loaded = super::recipe_file::load(&value, file)?;
        let pending = crate::recipe::pending::paths(&loaded.0);
        loaded.1.warnings.extend(crate::recipe::pending::warnings(&pending));
        // The file's own check names reads of missing steps; add only reads of missing parts.
        let said = loaded.1.warnings.clone();
        loaded.1.warnings.extend(
            crate::recipe::pending::dangling(&loaded.0)
                .into_iter()
                .filter(|w| !said.contains(w)),
        );
        return Ok(loaded);
    }
    let mut loaded = import::read(bytes, file.parent(), options)?;
    loaded
        .0
        .skeleton
        .as_ref()
        .map(Skeleton::validate)
        .transpose()
        .map_err(input)?;
    loaded
        .1
        .warnings
        .extend(crate::recipe::pending::warnings(&crate::recipe::pending::paths(
            &loaded.0,
        )));
    loaded.1.warnings.extend(crate::recipe::pending::dangling(&loaded.0));
    for (path, mesh) in &loaded.0.parts {
        if let Some(reason) = super::connections::freeform_conflict(mesh.recipe.iter()) {
            loaded.1.warnings.push(format!("{path}: {reason}"));
        }
    }
    Ok(loaded)
}

pub fn glb(tree: &PartTree) -> Result<Vec<u8>, Error> {
    Ok(gltf::write(tree)?)
}

pub fn save(tree: &PartTree, file: &Path) -> Result<(), Error> {
    // Kata writes no file it would refuse to open.
    crate::recipe::pending::admit(&mut tree.clone(), Some(tree))?;
    if file.extension().is_some_and(|ext| ext == "json") {
        return super::recipe_file::save(tree, file);
    }
    std::fs::write(file, glb(tree)?).map_err(|source| Error::Io {
        file: file.display().to_string(),
        source,
    })
}

pub fn parts<'a>(tree: &'a PartTree, prefix: Option<&str>) -> Result<Vec<&'a SemanticPath>, Error> {
    let prefix = prefix.map(parse).transpose()?;
    Ok(tree
        .parts
        .keys()
        .filter(|path| prefix.as_ref().is_none_or(|prefix| path.is_within(prefix)))
        .collect())
}

pub fn part<'a>(tree: &'a PartTree, path: &str) -> Result<&'a Mesh, Error> {
    tree.parts.get(&parse(path)?).ok_or_else(|| missing_part(tree, path))
}

pub(super) fn missing_part(tree: &PartTree, path: &str) -> Error {
    let known = tree.parts.keys().map(SemanticPath::as_str);
    Error::unknown("unknown_part", path, known, tree.missing_part(path)).suggest("character.parts()")
}

/// The character with `mesh` at `path`, which then passes the same check as an op's result.
pub fn with_part(tree: &PartTree, path: &str, mesh: Mesh) -> Result<PartTree, Error> {
    let mut result = put_part(tree, path, mesh)?;
    admitted(tree, &mut result)?;
    Ok(result)
}

/// `result`, made from `given`, after the entry check: requests are worked out again on what it returns.
fn admitted(given: &PartTree, result: &mut PartTree) -> Result<(), Error> {
    let before = result.parts.clone();
    crate::recipe::pending::admit(result, Some(given))?;
    if result.parts != before {
        crate::recipe::pending::invalidate(result)?;
    }
    Ok(())
}

fn put_part(tree: &PartTree, path: &str, mut mesh: Mesh) -> Result<PartTree, Error> {
    let path = parse(path)?;
    let old = tree.parts.get(&path);
    if old.is_none() && mesh.recipe.iter().any(|s| members::grouped(s)) {
        if let Some(mut restored) = members::rejoin(tree, &path, &mesh)? {
            crate::recipe::pending::stamp(&mut restored);
            restored = insert_part(restored, path.clone(), mesh)?;
            crate::recipe::pending::invalidate(&mut restored)?;
            return Ok(restored);
        }
        mark_edited(&mut mesh);
    }
    let foreign = !members::same_fields(old, &mesh);
    if (foreign && mesh.recipe.iter().any(|s| s.stash.get("transform").is_some()))
        || mesh.recipe.is_empty()
        || mesh
            .recipe
            .iter()
            .any(|step| step.params.get("path").is_some_and(|p| p != path.as_str()))
    {
        mark_edited(&mut mesh);
    } else if let Some(old) = tree.parts.get(&path) {
        invalidate(old, &mut mesh);
        crate::recipe::replay::timeline::hand(tree, old, &mut mesh);
    }
    let changed = tree.parts.get(&path) != Some(&mesh);
    let mut result = tree.clone();
    if old.is_some() && !crate::recipe::replay::members::same_fields(old, &mesh) {
        crate::recipe::replay::members::leave(&mut result, &path, |s| s.stash.get("transform").is_some())?;
    }
    // What the followers of this part last ran on, before the replacement they do not follow.
    crate::recipe::pending::stamp(&mut result);
    let mut result = insert_part(result, path.clone(), mesh)?;
    if changed {
        crate::recipe::pending::invalidate(&mut result)?;
    }
    Ok(result)
}

pub fn insert_part(mut tree: PartTree, path: SemanticPath, mesh: Mesh) -> Result<PartTree, Error> {
    crate::validate::check_part(&tree, &path, &mesh)?;
    tree.parts.insert(path, mesh);
    Ok(tree)
}

pub fn without_part(tree: &PartTree, path: &str) -> Result<PartTree, Error> {
    part(tree, path)?;
    let path = parse(path)?;
    let mut result = tree.clone();
    super::connections::before_removal(tree, &path, &mut result)?;
    crate::recipe::replay::members::remove(&mut result, &path)?;
    result.parts.remove(&path);
    super::connections::after_removal(tree, &path, &mut result)?;
    result.mapping.expressions.retain(|_, binds| {
        let before = binds.len();
        binds.retain(|bind| bind.part != path);
        before == 0 || !binds.is_empty()
    });
    crate::recipe::pending::recheck(&mut result)?;
    Ok(result)
}

pub fn with_mapping(tree: &PartTree, mapping: Mapping) -> Result<PartTree, Error> {
    let joints = tree.skeleton.as_ref().map_or(&[][..], |skeleton| &skeleton.names[..]);
    if let Some((name, joint)) = mapping.bones.iter().find(|(_, joint)| !joints.contains(joint)) {
        return Err(Error::Input(format!(
            "mapping.bones.{name} names joint {joint}; joints: {}",
            joints.join(", ")
        )));
    }
    for (name, binds) in &mapping.expressions {
        for bind in binds {
            let mesh = part(tree, bind.part.as_str())?;
            if !mesh.morphs.iter().any(|(morph, _)| *morph == bind.morph) {
                let known: Vec<&str> = mesh.morphs.iter().map(|(morph, _)| morph.as_str()).collect();
                return Err(Error::Input(format!(
                    "mapping.expressions.{name} binds morph {} of part {}; morphs: {}",
                    bind.morph,
                    bind.part,
                    known.join(", ")
                )));
            }
        }
    }
    Ok(PartTree {
        mapping,
        ..tree.clone()
    })
}

pub fn with_skeleton(
    tree: &PartTree,
    skeleton: Option<Skeleton>,
    parts: impl IntoIterator<Item = (String, Mesh)>,
) -> Result<PartTree, Error> {
    if let Some(skeleton) = &skeleton {
        skeleton.validate().map_err(input)?;
    }
    let original = tree;
    let mut tree = PartTree {
        skeleton,
        ..tree.clone()
    };
    let mut parts = parts.into_iter().peekable();
    if parts.peek().is_none()
        && let (Some(a), Some(b)) = (&original.skeleton, &tree.skeleton)
        && a != b
        && a.names == b.names
        && a.parents == b.parents
    {
        use crate::recipe::replay::articulation::motion;
        motion::install(original, &mut tree, motion::REPLACE, json!({}), None)?;
    }
    // What the followers of the replaced parts last ran on, before the replacements, as with_part records.
    let replacing = parts.peek().is_some();
    if replacing {
        crate::recipe::pending::stamp(&mut tree);
    }
    for (path, mesh) in parts {
        let path = parse(&path)?;
        mesh.validate().map_err(input)?;
        check_material(&tree, &path, &mesh)?;
        tree.parts.insert(path, mesh);
    }
    for (path, mesh) in &tree.parts {
        check_skin(path, mesh, tree.skeleton.as_ref())?;
    }
    if replacing {
        crate::recipe::pending::invalidate(&mut tree)?;
        admitted(original, &mut tree)?;
    }
    Ok(tree)
}

pub fn with_material(tree: &PartTree, name: &str, material: Material) -> Result<PartTree, Error> {
    if let Some(texture) = material
        .textures()
        .find(|texture| !tree.images.contains_key(&texture.image))
    {
        let known: Vec<_> = tree.images.keys().map(String::as_str).collect();
        return Err(Error::Input(format!(
            "material {name} uses image {}; images: {} (add it with with_image)",
            texture.image,
            known.join(", ")
        )));
    }
    if let Some(toon) = &material.toon {
        registry()
            .validate(toon)
            .map_err(|message| Error::Input(format!("material {name}: {message}")))?;
    }
    let mut tree = tree.clone();
    tree.materials
        .insert(name.to_owned(), material.with_core(&registry().core));
    Ok(tree)
}

pub fn with_image(tree: &PartTree, name: &str, image: Image) -> Result<PartTree, Error> {
    if !IMAGE_MIME_TYPES.contains(&image.mime_type.as_str()) {
        return Err(Error::Input(format!(
            "image {name} has mime_type {}; glTF images are {}",
            image.mime_type,
            IMAGE_MIME_TYPES.join(" or ")
        )));
    }
    let mut tree = tree.clone();
    tree.images.insert(name.to_owned(), image);
    Ok(tree)
}

pub fn without_material(tree: &PartTree, name: &str) -> Result<PartTree, Error> {
    known(name, "material", tree.materials.keys())?;
    if let Some(path) = tree
        .parts
        .iter()
        .find_map(|(path, mesh)| (mesh.material.as_deref() == Some(name)).then_some(path))
    {
        return Err(in_use(
            name,
            path.as_str(),
            format!("part {path} uses material {name}; give it another material or none first"),
        ));
    }
    let mut tree = tree.clone();
    tree.materials.remove(name);
    Ok(tree)
}

pub fn without_image(tree: &PartTree, name: &str) -> Result<PartTree, Error> {
    known(name, "image", tree.images.keys())?;
    if let Some(material) = tree.materials.iter().find_map(|(material, value)| {
        value
            .textures()
            .any(|texture| texture.image == name)
            .then_some(material)
    }) {
        return Err(in_use(
            name,
            material,
            format!("material {material} uses image {name}; replace that material first"),
        ));
    }
    let mut tree = tree.clone();
    tree.images.remove(name);
    Ok(tree)
}

fn in_use(name: &str, user: &str, message: String) -> Error {
    Error::Problem(Box::new(Problem {
        code: "in_use",
        message,
        target: Some(name.to_owned()),
        actual: Some(json!(user)),
        suggestion: Some(format!("change or remove {user} first")),
        ..Problem::default()
    }))
}

fn known<'a>(name: &str, kind: &str, known: impl Iterator<Item = &'a String>) -> Result<(), Error> {
    let known: Vec<_> = known.map(String::as_str).collect();
    if known.contains(&name) {
        return Ok(());
    }
    let message = format!("no {kind} {name}; {kind}s: {}", known.join(", "));
    Err(Error::unknown("unknown_name", name, known, message))
}

#[must_use]
pub fn with_relations(tree: &PartTree, relations: Relations) -> PartTree {
    PartTree {
        relations,
        ..tree.clone()
    }
}

pub(super) fn run_load(args: &Args<'_>) -> Result<Out, Error> {
    let options = crate::ImportOptions {
        mmd_unit_meters: args.json_opt("mmd_unit_meters")?.unwrap_or(crate::MMD_UNIT_METERS),
    };
    let (tree, report) = crate::load_with(args.file("file")?, options)?;
    Ok(Out::Tuple(vec![Out::Character(Box::new(tree)), Out::Report(report)]))
}
