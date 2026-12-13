pub mod anatomy;
mod conform;
pub mod deform;
pub mod edits;
pub mod face;
mod modeling;
mod primitives;
mod receipt;
mod verify;
pub mod video;

pub use conform::{STANDARD, conform};
pub use kata_conform::{Item as ConformItem, Report as ConformReport};
pub use modeling::{
    closest_points, garment_shell, generation_receipt, hair_cards, mark_edited, project_points, transfer_weights,
};
pub use primitives::{append_chains, blend_weights, merge_weights, profile, strip};
pub use receipt::{Edit, Receipt};
pub use verify::{Expect, ProblemCount, Surprise, Verdict, verify};

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;

use bytemuck::Pod;
pub use kata_annotate::Annotation;
pub use kata_check::{Finding as CheckFinding, PoseSet, Report as CheckReport};
use kata_export::{Manifest, Profile};
pub use kata_kernel::Pose;
use kata_kernel::weights;
pub use kata_kernel::weights::{INFLUENCES, Skin, Weights};
pub use kata_lib::import::{MMD_UNIT_METERS, Options as ImportOptions};
pub use kata_lib::intersect::Hits;
pub use kata_lib::mesh::Welded;
use kata_lib::{gltf, import, intersect, mesh};
use kata_model::{
    CHARACTER_TY, Column, Diff, EDIT_TY, FACES_TY, Footprint, IMAGE_MIME_TYPES, Image, JSON_TY, Mapping, Material,
    Mesh, OpSpec, POINTS_TY, Param, PartTree, RECEIPT_TY, Relations, Report, SemanticPath, Skeleton, Ty,
};
pub use kata_rig::Moves;
pub use kata_view::{Backend, Channel, Recipe, Render};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Input(String),
    #[error("{}", .0.message)]
    Problem(Box<Problem>),
    #[error("{0}")]
    Bundled(String),
    #[error("{0}")]
    Gltf(#[from] gltf::Error),
    #[error("{file}: {source}")]
    Io { file: String, source: std::io::Error },
    #[error("{0}")]
    Render(String),
}

/// An error as data: what went wrong, where, what would have been valid, and what to try.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Problem {
    pub code: &'static str,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

/// Every error code an op can give, with what it means.
pub const ERRORS: &[(&str, &str)] = &[
    (
        "invalid_input",
        "a value has the wrong shape, type or range; the message says which and what is valid",
    ),
    ("unknown_part", "no part at that path; expected lists the parts"),
    (
        "unknown_name",
        "a material, image, control, expression, recipe or profile the character or bundle lacks",
    ),
    (
        "unknown_measure",
        "a measure the body set does not define; expected lists the measures",
    ),
    (
        "in_use",
        "refused while something still refers to it; remove or replace the user first",
    ),
    (
        "report_mismatch",
        "a check report of another character than the one given",
    ),
    (
        "bundled_data",
        "a bundled asset failed to parse; a bug in Kata, not in the call",
    ),
    ("io", "a file could not be read or written"),
    ("gltf", "a file is not valid glTF"),
    (
        "render",
        "rendering failed: no usable Vulkan adapter, or image encoding",
    ),
];

impl Error {
    /// A name that is not there, with the names that are.
    pub fn unknown<S: AsRef<str>>(
        code: &'static str,
        name: &str,
        known: impl IntoIterator<Item = S>,
        message: String,
    ) -> Self {
        let known: Vec<String> = known.into_iter().map(|name| name.as_ref().to_owned()).collect();
        let suggestion = known
            .iter()
            .filter(|_| !name.is_empty())
            .find(|candidate| candidate.contains(name) || name.contains(candidate.as_str()))
            .map(|close| format!("did you mean {close}?"));
        Self::Problem(Box::new(Problem {
            code,
            message,
            target: Some(name.to_owned()),
            expected: Some(json!(known)),
            actual: Some(json!(name)),
            suggestion,
        }))
    }

    /// Any error in the structured form.
    #[must_use]
    pub fn problem(&self) -> Problem {
        let plain = |code| Problem {
            code,
            message: self.to_string(),
            ..Problem::default()
        };
        match self {
            Self::Problem(problem) => (**problem).clone(),
            Self::Input(_) => plain("invalid_input"),
            Self::Bundled(_) => plain("bundled_data"),
            Self::Gltf(_) => plain("gltf"),
            Self::Io { .. } => plain("io"),
            Self::Render(_) => plain("render"),
        }
    }
}

impl From<import::Error> for Error {
    fn from(error: import::Error) -> Self {
        match error {
            import::Error::Gltf(error) => Self::Gltf(error),
            error => Self::Input(error.to_string()),
        }
    }
}

impl From<kata_view::Error> for Error {
    fn from(error: kata_view::Error) -> Self {
        match error {
            kata_view::Error::Png(_) | kata_view::Error::Gpu(_) => Self::Render(error.to_string()),
            _ => Self::Input(error.to_string()),
        }
    }
}

impl From<kata_export::Error> for Error {
    fn from(error: kata_export::Error) -> Self {
        match error {
            kata_export::Error::Input(message) => Self::Input(message),
            kata_export::Error::Gltf(error) => Self::Gltf(error),
        }
    }
}

/// How a receipt or report says the call used the character's own mapping.
pub const OWN_MAPPING: &str = "mapping: the character's own";

const fn param(name: &'static str, help: &'static str) -> Param {
    Param::new(name, help)
}

const fn op(
    name: &'static str,
    summary: &'static str,
    params: &'static [Param],
    changes: &'static [&'static str],
) -> OpSpec {
    OpSpec::new(name, summary, params).changes(changes)
}

const FILE: Param = param("file", "GLB or glTF file; - is stdin when reading").of(Ty::File);
const SOURCE: Param = param(
    "file",
    "a glTF, GLB, VRM, FBX or PMX 2.0/2.1 file, told apart by its content; - is stdin",
)
.of(Ty::File);
const MMD_UNIT: Param = param(
    "mmd_unit_meters",
    "meters per MMD unit when the file is PMX; None uses 0.08, and the report says so",
)
.of(Ty::Float)
.unit("m per MMD unit")
.keyword()
.optional();
const NAME: Param = param("name", "name of the material or image").of(Ty::Str);
pub const DEFAULT_POSES: &str = include_str!("../../../assets/poses.json");
pub const RECIPES: &str = include_str!("../../../assets/recipes.json");
pub const THRESHOLDS: &str = include_str!("../../../assets/check.json");

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Thresholds {
    touch: f32,
}

const MAPPING: Param = param(
    "mapping",
    "{bones: {Kata standard joint: joint name}, expressions: {Kata expression: [{part, morph, weight}]}}, names as \
     default_standard() gives them; a JSON file for the CLI; None is the character's own mapping",
)
.of(Ty::Object("Mapping"));
const CHARACTER: Param = param("character", "a character").of(CHARACTER_TY);
const MAPPING_VALUE: Param = param(
    "mapping",
    "{bones: {Kata standard joint: joint name}, expressions: {Kata expression: [{part, morph, weight}]}}",
)
.of(Ty::Object("Mapping"));
const RELATIONS: Param = param(
    "relations",
    "{allowed_contacts: [{a: PATH, b: PATH}], rigid_attachments: [{part: PATH, region: NAME (optional), joint: \
     JOINT, tolerance: meters}]}; an allowed contact covers every part at or under a and b, a part with itself \
     included; a rigid attachment's drift is measured on skinning alone, so morphs of the pose move where it is \
     expected too",
)
.of(Ty::Object("Relations"));
const POSE: Param = param(
    "pose",
    "{name, bones: {Kata joint: TURN}, joints: {joint: TURN}, expressions: {name: weight}, morphs: [{part, morph, \
     weight}]}, a JSON file in the CLI; the same shape as one pose of a pose set, so bundled poses work as they are; \
     bones (Kata standard joints) and expressions (Kata expressions) resolve through mapping; TURN is {axis: [x, y, \
     z], degrees}, about a model axis through the joint on top of the rest pose, the axis in the rest-pose model \
     frame and carried by the turns of ancestor joints",
)
.of(Ty::Object("Pose"));
const TOUCH: Param = param(
    "touch",
    "meters; a crossing pair is touching, not crossing, when neither face reaches more than touch through the \
     other's plane (the shallower side counts), like a closed eyelid meeting the lower lid; None is the bundled \
     touch (default_thresholds)",
)
.of(Ty::Float)
.unit("m")
.optional();
const PATH: Param = param("path", "semantic path of a part, like hair.bangs.L").of(Ty::Str);
const POSITIONS: Param = param("positions", "vertex positions, (N, 3)").of(POINTS_TY).unit("m");
const FACES: Param = param("faces", "triangles, (F, 3)").of(FACES_TY).unit("vertex index");
const LIMIT: Param = param("limit", "influences kept per vertex, 1 to 4")
    .of(Ty::Int)
    .unit("influences")
    .or("4");

pub const OPS: &[OpSpec] = &[
    op(
        "spec",
        "The contract of one op: its signature, input and output schema with units and defaults, footprint, errors \
         and examples. Without a name, every op with a one-line summary, the coordinate convention and the error \
         codes",
        &[param("name", "an op name, as spec() lists them").of(Ty::Str).optional()],
        &[],
    )
    .returns(JSON_TY)
    .errors(&["unknown_name"])
    .examples(&["print(kata.spec()[\"ops\"])\nprint(kata.spec(\"deform\")[\"signature\"])"]),
    primitives::APPEND,
    primitives::STRIP,
    primitives::PROFILE,
    primitives::MERGE,
    primitives::BLEND,
    modeling::CLOSEST,
    modeling::TRANSFER,
    modeling::HAIR,
    modeling::GARMENT,
    face::CONTROLS,
    face::EDIT,
    face::DISPLACE,
    face::MEASURE,
    face::SHEET,
    face::COMPARE,
    anatomy::DEFINITIONS,
    anatomy::EXTRACT,
    anatomy::OVERLAY,
    verify::VERIFY,
    conform::CONFORM,
    conform::DEFAULT_STANDARD,
    deform::DEFORM,
    deform::DISPLACE,
    deform::CONTROL_SET,
    deform::ATTACH,
    deform::FOLLOW,
    deform::CLEARANCE,
    op(
        "load",
        "Read a glTF, GLB, VRM, FBX or PMX file (FBX and PMX convert to meters, +Y up, +Z forward); also returns a \
         report of defaults used and of what the file had that Kata does not keep",
        &[SOURCE, MMD_UNIT],
        &[],
    )
    .returns(Ty::Tuple(&[CHARACTER_TY, Ty::Value("Report")]))
    .errors(&["invalid_input", "io", "gltf"])
    .examples(&["character, report = kata.load(\"in.glb\")\nprint(report.losses)"]),
    op(
        "save",
        "Write GLB with Kata extras; loading it back gives the same values bit for bit",
        &[FILE],
        &[],
    )
    .returns(Ty::Nothing)
    .errors(&["io", "gltf"])
    .method(),
    op(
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
    .method(),
    op("part", "Read one part", &[PATH], &[])
        .returns(Ty::Value("Part"))
        .errors(&["invalid_input", "unknown_part"])
        .method(),
    op(
        "with_part",
        "Add or replace this part. New arrays or edits to generated data receive agent provenance.",
        &[PATH, param("part", "the part value").of(Ty::Value("Part"))],
        &["<path>/*"],
    )
    .returns(CHARACTER_TY)
    .errors(&["invalid_input"])
    .method(),
    op(
        "without_part",
        "Return a new character without this part; expression binds to it go, and an expression left with no binds \
         goes too",
        &[PATH],
        &["<path>/*", "mapping/expressions.*"],
    )
    .returns(CHARACTER_TY)
    .errors(&["invalid_input", "unknown_part"])
    .method(),
    op(
        "mapping",
        "The character's mapping: {bones: {Kata standard joint: joint}, expressions: {Kata expression: [{part, \
         morph, weight}]}}; pose, check, deform, render and export use it when given no mapping",
        &[],
        &[],
    )
    .returns(Ty::Object("Mapping"))
    .errors(&[])
    .method(),
    op(
        "with_mapping",
        "Return a new character with this mapping; every joint and bound morph must exist",
        &[MAPPING_VALUE],
        &["mapping/*"],
    )
    .returns(CHARACTER_TY)
    .errors(&["invalid_input", "unknown_part"])
    .method(),
    op(
        "annotate",
        "Describe a character in the Kata standard (default_standard()). Maps its joints to Kata joint names (the \
         humanoid by the source's names, every other joint into a namespace like spring.hair or extra), names each \
         part by role (body.skin, head.face, eye.L.iris, hair.front, cloth.skirt...) with regions and landmarks, \
         finds expression controls and composes the compound expressions, turns a character that faces -Z to face \
         +Z, and bakes the standard rest pose. Keeps what the character already has (a VRM's humanoid and \
         expressions, standard paths, landmarks) as authored. The receipt holds, per joint, part, landmark and \
         expression its status (authored | inferred | composed | missing), confidence and evidence; the source map \
         used and the scores that chose it; whether it turned; the rest-pose turns; normalizations; losses",
        &[
            CHARACTER,
            param(
                "source",
                "the source map whose names to read (sources()): generic, vroid, mmd, mixamo; None picks the one \
                 whose joint names match best",
            )
            .of(Ty::Choice(&["generic", "vroid", "mmd", "mixamo"]))
            .optional(),
            param(
                "rest",
                "bake the standard rest pose (A-pose); False keeps the source's rest",
            )
            .of(Ty::Bool)
            .or("True"),
        ],
        &[],
    )
    .footprint(Footprint {
        changes: &[
            "<part>/* (parts get standard semantic paths, regions and landmarks)",
            "skeleton/* (a facing turn, then the standard rest pose)",
            "mapping/*",
            "relations/* (renamed parts)",
            "standard",
        ],
        knock_on: &[
            "positions, normals and morph deltas follow the facing turn and the rest pose as bake_rest_pose moves \
             them; unskinned parts turn with the facing, and follow the rest pose only through a rigid attachment",
            "vertices no face uses are dropped; face numbers, regions and landmarks stay",
        ],
        side_effects: &["paths change, so scripts that named the source paths need the report's parts[].from"],
    })
    .returns(EDIT_TY)
    .errors(&["invalid_input", "bundled_data"])
    .examples(&["edit = kata.annotate(kata.load(\"avatar.vrm\")[0])\nprint(edit.receipt.summary())"]),
    op(
        "sources",
        "The bundled source maps: per source (VRM 0.x, VRM 1.0, VRoid, MMD/PMX, Mixamo, generic) its names for Kata \
         joints, parts, slots and expressions; annotate and load read them",
        &[],
        &[],
    )
    .returns(JSON_TY)
    .errors(&["bundled_data"]),
    op(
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
    .method(),
    op(
        "skeleton",
        "The character's skeleton, or None: per joint its name, parent, rest translation, rotation and scale \
         (relative to the parent) and inverse bind matrix",
        &[],
        &[],
    )
    .returns(Ty::Union(&[Ty::Value("Skeleton"), Ty::Nothing]))
    .errors(&[])
    .method(),
    op(
        "part_path",
        "The part path load derives from a glTF node name: characters other than letters, digits, _ and . become _, \
         repeated or edge _ and empty segments go",
        &[param("name", "a glTF node, mesh or material name").of(Ty::Str)],
        &[],
    )
    .returns(Ty::Str)
    .errors(&["invalid_input"]),
    op(
        "prune_joints",
        "Return a new character with only these joints. Each removed joint's weights go to its nearest kept \
         ancestor; kept joints are reparented to their nearest kept ancestor; rigid attachments follow their joint's \
         weights (one whose joint has no destination keeps its name, and check skips it). Pruning every joint leaves \
         no skeleton. The receipt's moves maps each removed joint to the joint that took its weights, or None",
        &[
            CHARACTER,
            param("keep", "joint names to keep; in the CLI, a JSON file holding the list").of(Ty::List(&Ty::Str)),
        ],
        &[],
    )
    .footprint(Footprint {
        changes: &[
            "skeleton/*",
            "<part>/joints",
            "<part>/weights",
            "relations/rigid_attachments",
            "mapping/bones",
        ],
        knock_on: &[
            "kept joints keep their world transforms and inverse binds; skinned positions stay put where the \
             skeleton sits in its bind pose (world times inverse bind is identity)",
            "mapping entries of \
                                                                                              removed joints go",
        ],
        side_effects: &[
            "bends between a removed joint and its kept ancestor are lost; its vertices follow the ancestor",
            "a removed joint's non-uniform scale under a rotated kept child leaves a shear that translation, \
             rotation and scale cannot hold, so that child's world transform changes",
        ],
    })
    .returns(EDIT_TY)
    .errors(&["invalid_input"]),
    op(
        "rename_joints",
        "Return a new character with joints renamed; joints left out keep their names; rigid attachments follow",
        &[
            CHARACTER,
            param("names", "{old name: new name}, a JSON file in the CLI").of(Ty::Map(&Ty::Str)),
        ],
        &[],
    )
    .footprint(Footprint {
        changes: &["skeleton/names", "relations/rigid_attachments", "mapping/bones"],
        knock_on: &["the mapping follows the new names"],
        side_effects: &[],
    })
    .returns(EDIT_TY)
    .errors(&["invalid_input"]),
    op(
        "retarget",
        "Return a new character bound to the target skeleton. Each source joint's weights go to the target joint it \
         maps to, or else to the mapping of its nearest mapped ancestor; rigid attachments follow the same way (one \
         whose joint has no destination keeps its name). The receipt's moves maps each source joint to its target \
         joint, or None",
        &[
            CHARACTER,
            param(
                "skeleton",
                "the target skeleton; in the CLI, a GLB whose skeleton it is",
            )
            .of(Ty::Value("Skeleton")),
            param(
                "joints",
                "{source joint: target joint}, a JSON file in the CLI; None maps joints with equal names",
            )
            .of(Ty::Map(&Ty::Str))
            .optional(),
        ],
        &[],
    )
    .footprint(Footprint {
        changes: &[
            "skeleton/*",
            "<part>/joints",
            "<part>/weights",
            "relations/rigid_attachments",
            "mapping/bones",
        ],
        knock_on: &[
            "skinned positions stay put where the target sits in its bind pose; elsewhere they follow the target's \
             world times inverse bind",
            "mapping entries follow joints that joints maps; the rest go",
        ],
        side_effects: &[],
    })
    .returns(EDIT_TY)
    .errors(&["invalid_input"]),
    op(
        "vertex_normals",
        "Smooth vertex normals (meshoptimizer: faces weighted by corner angle and edge lengths), averaged over the \
         faces around each position that are joined by edges, so UV seams stay smooth; where faces only touch at a \
         point, a vertex takes one fan's normal; a vertex on no face gets [0, 0, 0]",
        &[POSITIONS, FACES],
        &[],
    )
    .returns(POINTS_TY)
    .errors(&["invalid_input"]),
    op(
        "weld",
        "Merge vertices with equal positions into the first of them. Returns the part, remap (old vertex -> new \
         vertex), and a report: vertices [before, after], differing {field: vertices whose value differed from the \
         one kept}, degenerate_faces. Faces, regions and landmarks keep their numbers",
        &[param("part", "a part").of(Ty::Value("Part"))],
        &["<part>/*"],
    )
    .returns(Ty::Tuple(&[Ty::Value("Part"), Ty::Array("uint32", &["N"]), JSON_TY]))
    .errors(&[]),
    op(
        "boundary_loops",
        "Closed loops of single-face edges, following consistent winding and skipping open or branched components; \
         vertices with equal positions count as one (the first of them), so UV seams are not boundaries",
        &[POSITIONS, FACES],
        &[],
    )
    .returns(Ty::List(&Ty::Array("uint32", &["L"])))
    .errors(&["invalid_input"]),
    op(
        "limit_weights",
        "Per vertex: sum the weights of repeated joints, keep the largest limit influences, rescale them to sum 1 (a \
         vertex whose kept weights sum to 0 stays as it is) and pad unused slots with joint 0, weight 0",
        &[
            param("joints", "joints of a part, (N, 4)")
                .of(Ty::Array("uint16", &["N", "4"]))
                .unit("joint index"),
            param("weights", "weights of a part, (N, 4)")
                .of(Ty::Array("float32", &["N", "4"]))
                .unit("weight"),
            LIMIT,
        ],
        &[],
    )
    .returns(Ty::Tuple(&[
        Ty::Array("uint16", &["N", "4"]),
        Ty::Array("float32", &["N", "4"]),
    ]))
    .errors(&["invalid_input"]),
    op(
        "pack_weights",
        "Dense weights (N, joints) to the (N, 4) joints and weights a part holds, the way limit_weights does",
        &[
            param("dense", "one column per joint, (N, J)")
                .of(Ty::Array("float32", &["N", "J"]))
                .unit("weight"),
            LIMIT,
        ],
        &[],
    )
    .returns(Ty::Tuple(&[
        Ty::Array("uint16", &["N", "4"]),
        Ty::Array("float32", &["N", "4"]),
    ]))
    .errors(&["invalid_input"]),
    op(
        "with_material",
        "Return a new character with this material added or replaced; parts use it through their material field",
        &[
            NAME,
            param(
                "material",
                "glTF PBR fields plus an mtoon object (VRMC_materials_mtoon 1.0); textures are {image: NAME}. Absent \
                 fields take the format default: baseColorFactor [1,1,1,1], metallicFactor 1, roughnessFactor 1, \
                 emissiveFactor [0,0,0], alphaMode OPAQUE, alphaCutoff 0.5, doubleSided false; MToon \
                 transparentWithZWrite false, renderQueueOffsetNumber 0, shadeColorFactor [1,1,1], \
                 shadingShiftFactor 0, shadingToonyFactor 0.9, giEqualizationFactor 0.9, matcapFactor [1,1,1], \
                 parametricRimColorFactor [0,0,0], rimLightingMixFactor 1, parametricRimFresnelPowerFactor 5, \
                 parametricRimLiftFactor 0, outlineWidthMode none, outlineWidthFactor 0, outlineColorFactor [0,0,0], \
                 outlineLightingMixFactor 1, uvAnimation speeds 0",
            )
            .of(Ty::Object("Material")),
        ],
        &["materials/<name>/*"],
    )
    .returns(CHARACTER_TY)
    .errors(&["invalid_input", "unknown_name"])
    .method(),
    op(
        "without_material",
        "Return a new character without this material; refused while a part still uses it",
        &[NAME],
        &["materials/<name>/*"],
    )
    .returns(CHARACTER_TY)
    .errors(&["unknown_name", "in_use"])
    .method(),
    op(
        "with_image",
        "Return a new character with this image blob added or replaced; materials point at it by name",
        &[
            NAME,
            param("data", "encoded PNG or JPEG bytes").of(Ty::Bytes),
            param("mime_type", "image/png or image/jpeg").of(Ty::Choice(&["image/png", "image/jpeg"])),
        ],
        &["images/<name>/*"],
    )
    .returns(CHARACTER_TY)
    .errors(&["invalid_input"])
    .method(),
    op(
        "without_image",
        "Return a new character without this image; refused while a material still uses it",
        &[NAME],
        &["images/<name>/*"],
    )
    .returns(CHARACTER_TY)
    .errors(&["unknown_name", "in_use"])
    .method(),
    op(
        "export",
        "Write a lossy copy in another format and return what it lost or changed; the character is unchanged. A \
         profile with a rest pose (vrm1: the T-pose VRM 1.0 requires) turns the mapped bones it aims (arms, hands, \
         fingers) to it and bakes that as the rest, as bake_rest_pose does, and lists each turn",
        &[
            param("character", "a character").of(CHARACTER_TY),
            param(
                "profile",
                "a built-in profile name (vrm1) or the path of a profile JSON file",
            )
            .of(Ty::Str),
            MAPPING.optional(),
            param(
                "meta",
                "format metadata the profile requires, like name and authors; a JSON file for the CLI",
            )
            .of(Ty::Object("Meta"))
            .optional(),
        ],
        &[],
    )
    .returns(Ty::Tuple(&[Ty::Bytes, RECEIPT_TY]))
    .errors(&["invalid_input", "unknown_name", "bundled_data"])
    .examples(&[
        "data, receipt = kata.export(character, \"vrm1\", meta={\"name\": \"A\", \"authors\": \
         [\"me\"]})\nprint(receipt.losses)",
    ]),
    op(
        "with_relations",
        "Return a new character with these relations; save keeps them",
        &[RELATIONS],
        &["relations/*"],
    )
    .returns(CHARACTER_TY)
    .errors(&["invalid_input"])
    .method(),
    op(
        "check",
        "Pose the character through each pose and report: part pairs, and faces within one part, whose triangles \
         cross (intersection, or contact where allowed), located by faces, regions, joints and a point; crossings no \
         deeper than touch apart, as touch; rigid attachments that drift past their tolerance (detached); coverage, \
         including joints no pose turned; the defaults it used; its inputs; and, given a baseline report of the same \
         schema, per finding what rose or fell, with problem and touch rises counted apart. Expression poses fold \
         morphs in like any pose. problems counts intersection and detached findings",
        &[
            param("character", "the character, as loaded").of(CHARACTER_TY),
            param(
                "poses",
                "pose set {schema: 2, poses: [POSE]}, a JSON file in the CLI; POSE as in pose; None is default_poses",
            )
            .of(Ty::Object("PoseSet"))
            .optional(),
            MAPPING.optional(),
            param(
                "relations",
                "same shape as with_relations takes, a JSON file in the CLI; None uses the character's own",
            )
            .of(Ty::Object("Relations"))
            .optional(),
            TOUCH,
            param(
                "baseline",
                "an earlier check report to compare against, a JSON file in the CLI",
            )
            .of(Ty::Object("CheckReport"))
            .optional(),
        ],
        &[],
    )
    .returns(Ty::Object("CheckReport"))
    .errors(&["invalid_input", "bundled_data"])
    .examples(&[
        "report = kata.check(character)\nprint(report[\"problems\"], report[\"coverage\"][\"skipped_poses\"])",
    ]),
    op(
        "render",
        "Render a character from a camera recipe into color (RGBA), depth (meters along the view direction), normal \
         (world space, unflipped, smooth where the part has normals) and ID channels; ID is (index into parts, face \
         index), -1 outside any part. Deterministic per backend: the same input gives the same bytes; across \
         backends only within tolerance. The summary lists the resolved recipe, options, camera, defaults used, \
         adapter used, and what the renderer ignored",
        &[
            CHARACTER,
            param(
                "recipe",
                "a name from default_recipes, or a recipe value {direction: camera position seen from the target, \
                 up, projection: orthographic | {perspective: {fov}}, near: meters, target: whole | {part: PATH} | \
                 {point: {at, radius}} | {bounds: {min, max}} | {bone: NAME} | {bone_sphere: NAME, a sphere round \
                 the bone, so every angle has the same magnification}, margin, isolate, clay: true draws neutral \
                 shading with no textures or toon, hide: [PATH or glob like hair.* to leave out, with everything \
                 under it], highlight: [check findings to colour by kind, with a legend]}, or {base: NAME, ...fields \
                 to change}; geometry nearer than near is clipped; a bone resolves through mapping or as a joint \
                 name to the bounds of the vertices mainly skinned to that joint",
            )
            .of(Ty::Union(&[Ty::Str, Ty::Object("Recipe")])),
            param("pose", "a pose to apply first, as for pose")
                .of(Ty::Object("Pose"))
                .optional()
                .keyword(),
            param(
                "part",
                "frame this part path and everything under it; replaces the recipe's target",
            )
            .of(Ty::Str)
            .optional()
            .keyword(),
            param(
                "at",
                "[x, y, z] to frame, like a check finding's at; needs radius; replaces the recipe's target",
            )
            .of(Ty::Tuple(&[Ty::Float, Ty::Float, Ty::Float]))
            .unit("m")
            .optional()
            .keyword(),
            param(
                "radius",
                "meters around at that stay in frame; a finding's size is a good start",
            )
            .of(Ty::Float)
            .unit("m")
            .optional()
            .keyword(),
            param(
                "isolate",
                "draw only the framed part, so nothing occludes it; None keeps the recipe's value",
            )
            .of(Ty::Bool)
            .optional()
            .keyword(),
            param("size", "[width, height] of the full frame; None keeps the bundled size")
                .of(Ty::Tuple(&[Ty::Int, Ty::Int]))
                .unit("px")
                .optional()
                .keyword(),
            param(
                "crop",
                "[x, y, width, height] in frame pixels; only that window is drawn and returned",
            )
            .of(Ty::Tuple(&[Ty::Int, Ty::Int, Ty::Int, Ty::Int]))
            .unit("px")
            .optional()
            .keyword(),
            param(
                "backend",
                "auto (a GPU if there is one) or cpu (a software Vulkan adapter); None keeps the bundled one",
            )
            .of(Ty::Choice(&["auto", "cpu"]))
            .optional()
            .keyword(),
            MAPPING.optional().keyword(),
            param(
                "channels",
                "which of color, depth, normal, id to return in Python, None for all four; the CLI writes one PNG, \
                 chosen with --channel",
            )
            .of(Ty::List(&Ty::Choice(&["color", "depth", "normal", "id"])))
            .optional()
            .keyword(),
        ],
        &[],
    )
    .returns(Ty::Value("Render"))
    .errors(&[
        "invalid_input",
        "unknown_part",
        "unknown_name",
        "bundled_data",
        "render",
    ])
    .examples(&["png = kata.render(character, \"front\", channels=[\"color\"]).png(\"color\")"]),
    op(
        "render_video",
        "Render a sequence of frames of one or more characters into an H.264 MP4 (yuv420p) for an agent that can \
         watch video; a .png out takes a one-frame sequence and writes the comparison sheet. Several characters are \
         laid out as a grid of cells, every cell drawn from the same camera and the same sequence frame, labeled \
         with its variant. The camera is held still across the whole sequence (one target fitted to the union of \
         every frame and cell; a turntable fits the bounding sphere). Deterministic per backend: the same input \
         gives the same bytes. The summary lists the resolved sequence, per cell its placement and fixed recipe, per \
         frame its label, values and hold, the encoder with the ffmpeg and x264 build, defaults used, adapter used, \
         and what the renderer ignored",
        &[
            CHARACTER
                .with_help(
                    "a character, or a list of cells (Python: each a Character, a (label, Character) or (label, \
                     Character, recipe) tuple, or {label, character, recipe}; CLI: FILE plus --variants, a list of \
                     {label, file, recipe}); a cell is labeled by its label or its index and may carry its own \
                     recipe, like a front, side and back view of one character in one synchronized grid",
                )
                .of(Ty::Union(&[
                    CHARACTER_TY,
                    Ty::List(&Ty::Union(&[
                        CHARACTER_TY,
                        Ty::Tuple(&[Ty::Str, CHARACTER_TY]),
                        Ty::Tuple(&[Ty::Str, CHARACTER_TY, Ty::Union(&[Ty::Str, Ty::Object("Recipe")])]),
                        Ty::Object("Cell"),
                    ])),
                ])),
            param(
                "sequence",
                "one of {turntable: {frames, degrees, start, pose}} (frame i at start + degrees * i / frames about \
                 +Y, positive counter-clockwise seen from above); {poses: {set: POSE SET, between, hold}} (each \
                 pose, held hold seconds, with between interpolated frames toward the next, each turn along its \
                 shortest arc, so 350 to 10 degrees is 20 degrees); {sweep: {expression: NAME | morph: {part, \
                 morph}, from, to, frames}} (weights from to, ends included); {frames: [{label, pose, direction, up, \
                 hold}]} (hold in seconds, default bundled, so a sampler at 1 frame a second sees every one); \
                 {still: {pose, hold}}; absent fields take the bundled values, which the summary lists; a JSON file \
                 in the CLI",
            )
            .of(Ty::Object("Sequence")),
            param("out", "MP4 file to write, or a .png for a one-frame sequence").of(Ty::File),
            param(
                "recipe",
                "as for render; its target is replaced by one fixed over the sequence; None is the bundled one",
            )
            .of(Ty::Union(&[Ty::Str, Ty::Object("Recipe")]))
            .optional()
            .keyword(),
            param("fps", "frames per second; None keeps the bundled one")
                .of(Ty::Int)
                .unit("frames per second")
                .optional()
                .keyword(),
            param(
                "size",
                "[width, height] of one cell, in pixels; the canvas of an mp4 must come out even; None keeps the \
                 bundled size",
            )
            .of(Ty::Tuple(&[Ty::Int, Ty::Int]))
            .unit("px")
            .optional()
            .keyword(),
            param(
                "backend",
                "auto (a GPU if there is one) or cpu (a software Vulkan adapter); None keeps the bundled one",
            )
            .of(Ty::Choice(&["auto", "cpu"]))
            .optional()
            .keyword(),
            MAPPING.optional().keyword(),
            param("channel", "color, depth, normal or id, drawn as video; None is color")
                .of(Ty::Choice(&["color", "depth", "normal", "id"]))
                .optional()
                .keyword(),
            param(
                "label",
                "draw the frame index and value, and the variant label on each cell of a grid; None keeps the \
                 bundled one",
            )
            .of(Ty::Bool)
            .optional()
            .keyword(),
            param(
                "columns",
                "cells per row; None is the square root of the cell count, rounded up",
            )
            .of(Ty::Int)
            .unit("cells")
            .optional()
            .keyword(),
        ],
        &[],
    )
    .returns(Ty::Object("VideoSummary"))
    .errors(&["invalid_input", "bundled_data", "render", "io"]),
    op(
        "default_video",
        "The bundled values render_video uses where the sequence or arguments give none: fps, cell size, recipe, \
         hold, turntable, sweep, label overlay, id palette and encoder settings",
        &[],
        &[],
    )
    .returns(JSON_TY)
    .errors(&["bundled_data"]),
    op(
        "default_recipes",
        "The bundled camera recipes and render options (size, backend, shading) that render uses",
        &[],
        &[],
    )
    .returns(JSON_TY)
    .errors(&["bundled_data"]),
    op(
        "default_thresholds",
        "The bundled thresholds check and intersecting_faces use where relations or arguments give none: touch, in \
         meters, absorbs the rounding of posed positions where two surfaces meet",
        &[],
        &[],
    )
    .returns(JSON_TY)
    .errors(&["bundled_data"]),
    op(
        "default_poses",
        "The bundled pose set check uses when given none; it names Kata standard joints and expressions",
        &[],
        &[],
    )
    .returns(JSON_TY)
    .errors(&["bundled_data"]),
    op(
        "pose",
        "Return a new character with joints turned and morphs applied to positions",
        &[CHARACTER, POSE, MAPPING.optional()],
        &["skeleton/rotations", "<part>/positions", "<part>/normals"],
    )
    .returns(EDIT_TY)
    .errors(&["invalid_input"])
    .examples(&["raised = kata.pose(character, kata.default_poses()[\"poses\"][2]).value"]),
    op(
        "bake_rest_pose",
        "Return a new character whose rest is this pose: joints keep the posed rotations, inverse binds become the \
         inverse of their posed world matrices, skinned parts take the posed positions and normals, and morph deltas \
         turn with them; the pose's morphs stay applied, the only change to unskinned parts",
        &[CHARACTER, POSE, MAPPING.optional()],
        &[],
    )
    .footprint(Footprint {
        changes: &[
            "skeleton/rotations",
            "skeleton/inverse_binds",
            "<part>/positions",
            "<part>/normals",
            "<part>/morphs.*",
        ],
        knock_on: &[
            "the baked character at rest looks as the posed one did; skinning is identity there",
            "posing it again starts from the baked rest: TURN axes are read in the new rest frame",
        ],
        side_effects: &[
            "morph deltas are turned by the bake pose's skinning, so they match exactly at that pose and \
             approximately (as linear blend skinning does) elsewhere",
        ],
    })
    .returns(EDIT_TY)
    .errors(&["invalid_input"]),
    op(
        "evaluate",
        "World positions of every part after skinning (linear blend) with the current skeleton",
        &[CHARACTER],
        &[],
    )
    .returns(Ty::Map(&POINTS_TY))
    .errors(&[]),
    op(
        "world_matrices",
        "World matrix of every joint, in skeleton order (row-major, m @ v)",
        &[CHARACTER],
        &[],
    )
    .returns(Ty::Array("float32", &["J", "4", "4"]))
    .errors(&[]),
    op(
        "intersecting_faces",
        "Pairs [face of a, face of b] whose triangles cross, by exact predicates (faces that meet without passing \
         through, and coplanar overlap, do not cross), as {crossing, touching}; touching holds the pairs no deeper \
         than touch. Without b, faces of a against each other; faces that share a vertex are tested on their other \
         edges, so a seam of shared or duplicated vertices gives the same result",
        &[
            param("a_positions", "vertex positions of mesh a, (N, 3)")
                .of(POINTS_TY)
                .unit("m"),
            param("a_faces", "triangles of mesh a, (F, 3)")
                .of(FACES_TY)
                .unit("vertex index"),
            param("b_positions", "vertex positions of mesh b, (N, 3)")
                .of(POINTS_TY)
                .unit("m")
                .optional(),
            param("b_faces", "triangles of mesh b, (F, 3)")
                .of(FACES_TY)
                .unit("vertex index")
                .optional(),
            TOUCH.keyword(),
        ],
        &[],
    )
    .returns(Ty::Map(&Ty::Array("uint32", &["P", "2"])))
    .errors(&["invalid_input", "bundled_data"]),
    op(
        "diff",
        "Field paths (like hair.bangs/positions) created, changed bit for bit, or removed from old to new",
        &[
            param("old", "a character").of(CHARACTER_TY),
            param("new", "a character").of(CHARACTER_TY),
        ],
        &[],
    )
    .returns(Ty::Value("Diff"))
    .errors(&[]),
];

fn parse(path: &str) -> Result<SemanticPath, Error> {
    path.parse().map_err(|error| Error::Input(format!("{error}")))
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
    let loaded = import::read(&bytes, file.parent(), options)?;
    loaded.0.skeleton.as_ref().map(check_skeleton).transpose()?;
    Ok(loaded)
}

pub fn glb(tree: &PartTree) -> Result<Vec<u8>, Error> {
    Ok(gltf::write(tree)?)
}

pub fn save(tree: &PartTree, file: &Path) -> Result<(), Error> {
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
    tree.parts.get(&parse(path)?).ok_or_else(|| {
        let known: Vec<_> = tree.parts.keys().map(SemanticPath::as_str).collect();
        let message = format!("no part {path}; parts: {}", known.join(", "));
        Error::unknown("unknown_part", path, known, message)
    })
}

pub fn with_part(tree: &PartTree, path: &str, mut mesh: Mesh) -> Result<PartTree, Error> {
    let path = parse(path)?;
    let old = tree.parts.get(&path);
    if old != Some(&mesh)
        && mesh.source.as_ref().is_none_or(|source| {
            source.params.get("path").is_some_and(|p| p != path.as_str())
                || old.is_some_and(|prior| prior.source == mesh.source)
        })
    {
        mark_edited(&mut mesh);
    }
    insert_part(tree.clone(), path, mesh)
}

fn insert_part(mut tree: PartTree, path: SemanticPath, mesh: Mesh) -> Result<PartTree, Error> {
    check_mesh(&mesh)?;
    check_skin(&path, &mesh, tree.skeleton.as_ref())?;
    check_material(&tree, &path, &mesh)?;
    tree.parts.insert(path, mesh);
    Ok(tree)
}

fn check_material(tree: &PartTree, path: &SemanticPath, mesh: &Mesh) -> Result<(), Error> {
    let Some(name) = mesh
        .material
        .as_ref()
        .filter(|name| !tree.materials.contains_key(*name))
    else {
        return Ok(());
    };
    let known: Vec<_> = tree.materials.keys().map(String::as_str).collect();
    Err(Error::Input(format!(
        "part {path} uses material {name}; materials: {} (add it with with_material)",
        known.join(", ")
    )))
}

pub fn without_part(tree: &PartTree, path: &str) -> Result<PartTree, Error> {
    part(tree, path)?;
    let path = parse(path)?;
    let mut tree = tree.clone();
    tree.parts.remove(&path);
    tree.mapping.expressions.retain(|_, binds| {
        let before = binds.len();
        binds.retain(|bind| bind.part != path);
        before == 0 || !binds.is_empty()
    });
    Ok(tree)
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

pub fn annotate(tree: &PartTree, source: Option<&str>, rest: bool) -> Result<(PartTree, Annotation), Error> {
    kata_annotate::annotate(tree, source, rest).map_err(|error| match error {
        kata_annotate::Error::Input(message) | kata_annotate::Error::Data(message) => Error::Input(message),
    })
}

#[must_use]
pub fn sources() -> Value {
    kata_model::source::raw_sources()
}

pub fn with_skeleton(
    tree: &PartTree,
    skeleton: Option<Skeleton>,
    parts: impl IntoIterator<Item = (String, Mesh)>,
) -> Result<PartTree, Error> {
    if let Some(skeleton) = &skeleton {
        check_skeleton(skeleton)?;
    }
    let mut tree = PartTree {
        skeleton,
        ..tree.clone()
    };
    for (path, mesh) in parts {
        let path = parse(&path)?;
        check_mesh(&mesh)?;
        check_material(&tree, &path, &mesh)?;
        tree.parts.insert(path, mesh);
    }
    for (path, mesh) in &tree.parts {
        check_skin(path, mesh, tree.skeleton.as_ref())?;
    }
    Ok(tree)
}

pub fn part_path(name: &str) -> Result<SemanticPath, Error> {
    gltf::part_path(name, &mut Report::default()).map_err(|error| Error::Input(error.to_string()))
}

fn rig<T>(result: Result<T, kata_rig::Error>) -> Result<T, Error> {
    result.map_err(|error| Error::Input(error.to_string()))
}

pub fn prune_joints(tree: &PartTree, keep: &[String]) -> Result<(PartTree, Moves), Error> {
    rig(kata_rig::prune(tree, keep))
}

pub fn rename_joints(tree: &PartTree, names: &BTreeMap<String, String>) -> Result<PartTree, Error> {
    let renamed = rig(kata_rig::rename(tree, names))?;
    renamed.skeleton.as_ref().map(check_skeleton).transpose()?;
    Ok(renamed)
}

pub fn retarget(
    tree: &PartTree,
    skeleton: &Skeleton,
    joints: Option<&BTreeMap<String, String>>,
) -> Result<(PartTree, Moves), Error> {
    check_skeleton(skeleton)?;
    rig(kata_rig::retarget(tree, skeleton, joints))
}

pub fn vertex_normals(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Result<Column<[f32; 3]>, Error> {
    check_faces("faces", positions, faces)?;
    Ok(mesh::vertex_normals(positions, faces))
}

#[must_use]
pub fn weld(part: &Mesh) -> (Mesh, Column<u32>, Welded) {
    mesh::weld(part)
}

pub fn boundary_loops(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Result<Vec<Vec<u32>>, Error> {
    check_faces("faces", positions, faces)?;
    Ok(mesh::boundary_loops(positions, faces))
}

pub fn limit_weights(joints: &[[u16; 4]], weights: &[[f32; 4]], limit: usize) -> Result<Skin, Error> {
    primitives::matching_rows(joints.len(), weights.len())?;
    weights::limit(joints, weights, limit).map_err(|error| Error::Input(error.to_string()))
}

pub fn pack_weights(dense: &[f32], joints: usize, limit: usize) -> Result<Skin, Error> {
    weights::pack(dense, joints, limit).map_err(|error| Error::Input(error.to_string()))
}

fn check_faces(name: &str, positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Result<(), Error> {
    faces
        .iter()
        .flatten()
        .find(|&&vertex| vertex as usize >= positions.len())
        .map_or(Ok(()), |vertex| {
            Err(Error::Input(format!(
                "{name} reference vertex {vertex}; valid vertices are 0..{}",
                positions.len()
            )))
        })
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
    let mut tree = tree.clone();
    tree.materials.insert(name.to_owned(), material);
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

pub fn export(
    tree: &PartTree,
    profile: &str,
    mapping: Option<&str>,
    meta: Option<&str>,
) -> Result<(Vec<u8>, Manifest), Error> {
    let profile = match Profile::builtin(profile) {
        Some(profile) => profile,
        None => Profile::parse(&std::fs::read_to_string(profile).map_err(|_| {
            let names = Profile::builtin_names();
            let message = format!(
                "no profile {profile}; built-in profiles: {}; or give the path of a profile JSON file",
                names.join(", ")
            );
            Error::unknown("unknown_name", profile, names, message)
        })?)?,
    };
    let invalid = |what: &'static str| move |error: serde_json::Error| Error::Input(format!("{what}: {error}"));
    Ok(kata_export::export(
        tree,
        &profile,
        &mapping
            .map(serde_json::from_str::<Mapping>)
            .transpose()
            .map_err(invalid("mapping"))?
            .unwrap_or_else(|| tree.mapping.clone()),
        &meta
            .map_or_else(|| Ok(Map::new()), serde_json::from_str)
            .map_err(invalid("meta"))?,
    )?)
}

#[must_use]
pub fn with_relations(tree: &PartTree, relations: Relations) -> PartTree {
    PartTree {
        relations,
        ..tree.clone()
    }
}

pub fn check(
    tree: &PartTree,
    poses: Option<&PoseSet>,
    mapping: Option<&Mapping>,
    relations: Option<&Relations>,
    touch: Option<f32>,
    baseline: Option<&CheckReport>,
) -> Result<CheckReport, Error> {
    let bundled: PoseSet = bundled("bundled poses", DEFAULT_POSES)?;
    let used = touch.map_or_else(bundled_touch, Ok)?;
    let mut report = kata_check::check(
        tree,
        poses.unwrap_or(&bundled),
        Some(mapping.unwrap_or(&tree.mapping)),
        relations.unwrap_or(&tree.relations),
        used,
        baseline,
    )
    .map_err(|error| Error::Input(error.to_string()))?;
    report.inputs.character = Some(fingerprint(tree));
    if touch.is_none() {
        report
            .defaults
            .push(format!("touch: {used} m, bundled (default_thresholds)"));
    }
    if poses.is_none() {
        report.defaults.push("poses: the bundled set (default_poses)".into());
    }
    if relations.is_none() {
        report.defaults.push("relations: the character's own".into());
    }
    if mapping.is_none() {
        report.defaults.push(OWN_MAPPING.into());
    }
    Ok(report)
}

pub fn pose(tree: &PartTree, pose: &Pose, mapping: Option<&Mapping>) -> Result<PartTree, Error> {
    kata_kernel::pose(tree, pose, Some(mapping.unwrap_or(&tree.mapping)))
        .map_err(|error| Error::Input(error.to_string()))
}

pub fn bake_rest_pose(tree: &PartTree, pose: &Pose, mapping: Option<&Mapping>) -> Result<PartTree, Error> {
    Ok(kata_kernel::bake(&self::pose(tree, pose, mapping)?))
}

#[must_use]
pub fn evaluate(tree: &PartTree) -> BTreeMap<SemanticPath, Column<[f32; 3]>> {
    kata_kernel::evaluate(tree)
}

#[must_use]
pub fn world_matrices(tree: &PartTree) -> Column<[[f32; 4]; 4]> {
    tree.skeleton.as_ref().map_or_default(kata_kernel::world_matrices)
}

#[derive(Debug, Default)]
pub struct Overrides {
    pub part: Option<String>,
    pub at: Option<[f32; 3]>,
    pub radius: Option<f32>,
    pub isolate: Option<bool>,
    pub size: Option<[u32; 2]>,
    pub crop: Option<[u32; 4]>,
    pub backend: Option<Backend>,
    pub mapping: Option<Mapping>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    options: kata_view::Options,
    recipes: BTreeMap<String, kata_view::Recipe>,
}

pub fn recipe(name: &str) -> Result<Recipe, Error> {
    let mut bundle: Bundle = bundled("bundled recipes", RECIPES)?;
    bundle.recipes.remove(name).ok_or_else(|| {
        let known: Vec<_> = bundle.recipes.keys().map(String::as_str).collect();
        let message = format!(
            "no recipe {name}; bundled: {}; or give a recipe value",
            known.join(", ")
        );
        Error::unknown("unknown_name", name, known, message)
    })
}

pub fn recipe_value(mut value: serde_json::Value) -> Result<Recipe, Error> {
    let Some(base) = value.as_object_mut().and_then(|fields| fields.remove("base")) else {
        return from_json("recipe", &value.to_string());
    };
    let name = base
        .as_str()
        .ok_or_else(|| Error::Input("a recipe base is the name of a bundled recipe".into()))?;
    let mut merged = serde_json::to_value(recipe(name)?).expect("a recipe serializes");
    if let (Some(into), serde_json::Value::Object(fields)) = (merged.as_object_mut(), value) {
        into.extend(fields);
    }
    from_json("recipe", &merged.to_string())
}

pub fn view(tree: &PartTree, mut recipe: Recipe, overrides: &Overrides, pose: Option<&Pose>) -> Result<Render, Error> {
    let mut options = bundled::<Bundle>("bundled recipes", RECIPES)?.options;
    let mut defaults = vec!["shading: the bundled light, ambient, base and background".to_owned()];
    if overrides.size.is_none() {
        defaults.push(format!("size: {:?} (bundled)", options.size));
    }
    if overrides.backend.is_none() {
        defaults.push(format!("backend: {:?} (bundled)", options.backend));
    }
    options.size = overrides.size.unwrap_or(options.size);
    options.crop = overrides.crop.or(options.crop);
    options.backend = overrides.backend.unwrap_or(options.backend);
    recipe.isolate = overrides.isolate.unwrap_or(recipe.isolate);
    recipe.target = match (&overrides.part, overrides.at, overrides.radius) {
        (Some(_), Some(_), _) => return Err(Error::Input("give part or at, not both".into())),
        (Some(part), None, _) => kata_view::Target::Part(parse(part)?),
        (None, Some(at), Some(radius)) => kata_view::Target::Point { at, radius },
        (None, Some(_), None) => return Err(Error::Input("at needs radius, in meters".into())),
        (None, None, _) => recipe.target,
    };
    let posed = pose
        .map(|pose| self::pose(tree, pose, overrides.mapping.as_ref()))
        .transpose()?;
    let tree = posed.as_ref().unwrap_or(tree);
    let positions = kata_kernel::evaluate(tree);
    if let kata_view::Target::Bone(bone) | kata_view::Target::BoneSphere(bone) = &recipe.target {
        let (min, max) = bone_bounds(
            tree,
            &positions,
            bone,
            Some(overrides.mapping.as_ref().unwrap_or(&tree.mapping)),
        )?;
        recipe.target = if matches!(recipe.target, kata_view::Target::BoneSphere(_)) {
            let (low, high) = (glam::Vec3::from(min), glam::Vec3::from(max));
            kata_view::Target::Point {
                at: ((low + high) * 0.5).to_array(),
                radius: (high - low).length() * 0.5,
            }
        } else {
            kata_view::Target::Bounds { min, max }
        };
    }
    let mut normals = kata_kernel::evaluate_normals(tree);
    let geometry = positions
        .into_iter()
        .map(|(path, positions)| {
            let normals = normals.remove(&path);
            (path, kata_view::Geometry { positions, normals })
        })
        .collect();
    let mut render = kata_view::render(tree, &geometry, &recipe, &options)?;
    render.defaults = defaults;
    Ok(render)
}

fn bone_bounds(
    tree: &PartTree,
    positions: &BTreeMap<SemanticPath, Column<[f32; 3]>>,
    bone: &str,
    mapping: Option<&Mapping>,
) -> Result<([f32; 3], [f32; 3]), Error> {
    let skeleton = tree
        .skeleton
        .as_ref()
        .ok_or_else(|| Error::Input(format!("target bone {bone} needs a skeleton")))?;
    let joint = mapping
        .and_then(|mapping| mapping.bones.get(bone))
        .map_or(bone, String::as_str);
    let root = skeleton
        .names
        .iter()
        .position(|name| name.as_str() == joint)
        .ok_or_else(|| {
            Error::Input(format!(
                "no joint {joint} for bone {bone}; give a mapping that names it, or use a joint: {}",
                skeleton.names.join(", ")
            ))
        })?;
    let points = tree.parts.iter().flat_map(|(path, mesh)| {
        let skin = mesh
            .joints
            .iter()
            .zip(mesh.weights.iter())
            .flat_map(|(joints, weights)| joints.iter().zip(weights.iter()));
        skin.zip(positions[path].iter())
            .filter_map(move |((joints, weights), point)| {
                let weight: f32 = joints
                    .iter()
                    .zip(weights)
                    .filter(|&(&joint, _)| usize::from(joint) == root)
                    .map(|(_, weight)| weight)
                    .sum();
                (weight > 0.5).then_some(*point)
            })
    });
    let bounds = points.fold(None, |bounds: Option<([f32; 3], [f32; 3])>, point| {
        Some(bounds.map_or((point, point), |(min, max)| {
            (
                std::array::from_fn(|axis| min[axis].min(point[axis])),
                std::array::from_fn(|axis| max[axis].max(point[axis])),
            )
        }))
    });
    bounds.ok_or_else(|| Error::Input(format!("no vertex is mainly skinned to {joint}")))
}

pub type Triangles<'a> = (&'a [[f32; 3]], &'a [[u32; 3]]);

fn bundled_touch() -> Result<f32, Error> {
    Ok(bundled::<Thresholds>("bundled thresholds", THRESHOLDS)?.touch)
}

pub fn intersecting_faces(a: Triangles<'_>, b: Option<Triangles<'_>>, touch: Option<f32>) -> Result<Hits, Error> {
    let touch = touch.map_or_else(bundled_touch, Ok)?;
    check_faces("a_faces", a.0, a.1)?;
    let Some(a) = intersect::surface(a.0, a.1) else {
        return Ok(Hits::default());
    };
    let Some(b) = b else {
        return Ok(intersect::self_intersecting_faces(&a, touch));
    };
    check_faces("b_faces", b.0, b.1)?;
    Ok(intersect::surface(b.0, b.1).map_or_else(Hits::default, |b| intersect::intersecting_faces(&a, &b, touch)))
}

pub fn from_json<T: DeserializeOwned>(what: &str, text: &str) -> Result<T, Error> {
    serde_json::from_str(text).map_err(|error| Error::Input(format!("{what}: {error}")))
}

/// Parse a bundled asset; a failure is Kata's, not the caller's.
pub fn bundled<T: DeserializeOwned>(what: &str, text: &str) -> Result<T, Error> {
    serde_json::from_str(text).map_err(|error| Error::Bundled(format!("{what}: {error}")))
}

/// A fingerprint of every field of the character, as check reports and verify name it.
#[must_use]
pub fn fingerprint(tree: &PartTree) -> String {
    let fields = fields(tree);
    kata_check::fingerprint(
        fields
            .iter()
            .flat_map(|(key, value)| [key.as_bytes(), &[0], value.as_ref(), &[0]]),
    )
}

#[must_use]
pub fn diff(old: &PartTree, new: &PartTree) -> Diff {
    let (old, new) = (fields(old), fields(new));
    Diff {
        created: new.keys().filter(|field| !old.contains_key(*field)).cloned().collect(),
        changed: new
            .iter()
            .filter(|(field, value)| old.get(*field).is_some_and(|was| was != *value))
            .map(|(field, _)| field.clone())
            .collect(),
        removed: old.keys().filter(|field| !new.contains_key(*field)).cloned().collect(),
    }
}

pub fn check_mesh(mesh: &Mesh) -> Result<(), Error> {
    let vertices = mesh.positions.len();
    let faces = mesh.indices.len();
    let invalid = |message: String| Err(Error::Input(message));
    if let Some(&index) = mesh
        .indices
        .iter()
        .flatten()
        .max()
        .filter(|&&index| index as usize >= vertices)
    {
        return invalid(format!(
            "indices reference vertex {index}; valid vertices are 0..{vertices}"
        ));
    }
    if mesh.joints.is_some() != mesh.weights.is_some() {
        return invalid("joints and weights go together; give both or neither".into());
    }
    let mut rows = vec![
        ("normals".to_owned(), mesh.normals.as_ref().map(|c| c.len())),
        ("uvs".to_owned(), mesh.uvs.as_ref().map(|c| c.len())),
        ("joints".to_owned(), mesh.joints.as_ref().map(|c| c.len())),
        ("weights".to_owned(), mesh.weights.as_ref().map(|c| c.len())),
    ];
    for (name, attribute) in &mesh.attributes {
        rows.push((
            format!("attributes.{name}"),
            Some(attribute.values.len() / attribute.width.max(1)),
        ));
    }
    for (name, morph) in &mesh.morphs {
        rows.push((format!("morphs.{name}.positions"), Some(morph.positions.len())));
        rows.push((
            format!("morphs.{name}.normals"),
            morph.normals.as_ref().map(|c| c.len()),
        ));
    }
    for (name, count) in rows {
        if let Some(count) = count.filter(|&count| count != vertices) {
            return invalid(format!(
                "{name} has {count} rows; positions has {vertices}, so it needs {vertices}"
            ));
        }
    }
    for (name, region) in &mesh.regions {
        if let Some(&face) = region.iter().find(|&&face| face as usize >= faces) {
            return invalid(format!(
                "regions.{name} references face {face}; valid faces are 0..{faces}"
            ));
        }
    }
    for (name, anchor) in &mesh.landmarks {
        if anchor.face as usize >= faces {
            return invalid(format!(
                "landmarks.{name} is on face {}; valid faces are 0..{faces}",
                anchor.face
            ));
        }
    }
    Ok(())
}

pub fn check_skeleton(skeleton: &Skeleton) -> Result<(), Error> {
    let joints = skeleton.names.len();
    let invalid = |message: String| Err(Error::Input(message));
    if joints == 0 {
        return invalid("a skeleton has at least one joint; give None for no skeleton".into());
    }
    for (name, count) in [
        ("parents", skeleton.parents.len()),
        ("translations", skeleton.translations.len()),
        ("rotations", skeleton.rotations.len()),
        ("scales", skeleton.scales.len()),
        ("inverse_binds", skeleton.inverse_binds.len()),
    ] {
        if count != joints {
            return invalid(format!(
                "skeleton {name} has {count} rows; names has {joints}, so it needs {joints}"
            ));
        }
    }
    if skeleton
        .bind_reference
        .as_ref()
        .is_some_and(|rows| rows.len() != joints || !rows.iter().flatten().flatten().all(|x| x.is_finite()))
    {
        return invalid("bind_reference needs one finite matrix per joint".into());
    }
    if let Some((joint, parent)) = skeleton.parents.iter().enumerate().find(|&(joint, &parent)| {
        parent < -1 || usize::try_from(parent).is_ok_and(|parent| parent >= joints || parent == joint)
    }) {
        return invalid(format!(
            "joint {joint} has parent {parent}; valid parents are -1 (root) or another joint 0..{joints}"
        ));
    }
    let cyclic = (0..joints).find(|&start| {
        let mut at = start;
        for _ in 0..joints {
            match usize::try_from(skeleton.parents[at]) {
                Ok(parent) => at = parent,
                Err(_) => return false,
            }
        }
        true
    });
    if let Some(joint) = cyclic {
        return invalid(format!(
            "joint {joint} is its own ancestor; parents must form a forest, ending at -1"
        ));
    }
    let mut seen = BTreeSet::new();
    if let Some(name) = skeleton.names.iter().find(|name| !seen.insert(*name)) {
        return invalid(format!("joint name {name} appears twice; joint names must be unique"));
    }
    Ok(())
}

fn check_skin(path: &SemanticPath, mesh: &Mesh, skeleton: Option<&Skeleton>) -> Result<(), Error> {
    let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
        return Ok(());
    };
    let count = skeleton.map_or(0, |skeleton| skeleton.names.len());
    let slots = joints
        .iter()
        .zip(weights.iter())
        .enumerate()
        .flat_map(|(vertex, (joints, weights))| {
            joints
                .iter()
                .zip(weights)
                .enumerate()
                .map(move |(slot, pair)| (vertex, slot, pair))
        });
    for (vertex, slot, (&joint, &weight)) in slots {
        if usize::from(joint) >= count {
            return Err(Error::Input(format!(
                "part {path} vertex {vertex} slot {slot} names joint {joint} (weight {weight}); the skeleton has \
                 {count} joints (set it with with_skeleton, parts and all, to change both at once). glTF needs a \
                 valid joint even in a slot of weight 0, so pad unused slots with joint 0"
            )));
        }
    }
    Ok(())
}

fn bytes<T: Pod>(column: &[T]) -> Cow<'_, [u8]> {
    Cow::Borrowed(bytemuck::cast_slice(column))
}

fn leaves(key: &str, value: &Value, fields: &mut BTreeMap<String, Cow<'_, [u8]>>) {
    match value {
        Value::Object(map) => map
            .iter()
            .for_each(|(field, item)| leaves(&format!("{key}.{field}"), item, fields)),
        leaf => {
            fields.insert(key.to_owned(), Cow::Owned(leaf.to_string().into_bytes()));
        }
    }
}

fn fields(tree: &PartTree) -> BTreeMap<String, Cow<'_, [u8]>> {
    let mut fields = BTreeMap::new();
    for (path, mesh) in &tree.parts {
        let mut put = |field: String, value| fields.insert(format!("{path}/{field}"), value);
        put("positions".into(), bytes(&mesh.positions));
        put("indices".into(), bytes(&mesh.indices));
        mesh.normals.as_ref().map(|c| put("normals".into(), bytes(c)));
        mesh.uvs.as_ref().map(|c| put("uvs".into(), bytes(c)));
        mesh.joints.as_ref().map(|c| put("joints".into(), bytes(c)));
        mesh.weights.as_ref().map(|c| put("weights".into(), bytes(c)));
        mesh.material
            .as_ref()
            .map(|name| put("material".into(), Cow::Borrowed(name.as_bytes())));
        if let Some(layer) = &mesh.layer {
            put("layer".into(), Cow::Borrowed(bytemuck::bytes_of(layer)));
        }
        if let Some(source) = &mesh.source {
            put(
                "source".into(),
                Cow::Owned(serde_json::to_vec(source).expect("source serializes")),
            );
        }
        for (name, attribute) in &mesh.attributes {
            put(format!("attributes.{name}"), bytes(&attribute.values));
        }
        for (name, morph) in &mesh.morphs {
            put(format!("morphs.{name}.positions"), bytes(&morph.positions));
            morph
                .normals
                .as_ref()
                .map(|c| put(format!("morphs.{name}.normals"), bytes(c)));
        }
        for (name, region) in &mesh.regions {
            put(format!("regions.{name}"), bytes(region));
        }
        for (name, anchor) in &mesh.landmarks {
            let words = [
                anchor.face,
                anchor.barycentric[0].to_bits(),
                anchor.barycentric[1].to_bits(),
                anchor.barycentric[2].to_bits(),
            ];
            put(
                format!("landmarks.{name}"),
                Cow::Owned(bytemuck::cast_slice(&words).to_vec()),
            );
        }
    }
    for (name, material) in &tree.materials {
        fields.insert(format!("materials/{name}"), Cow::Borrowed(&[]));
        if let Value::Object(map) = material.to_json() {
            for (field, value) in &map {
                leaves(&format!("materials/{name}/{field}"), value, &mut fields);
            }
        }
    }
    for (name, image) in &tree.images {
        fields.insert(format!("images/{name}/data"), Cow::Borrowed(&image.data));
        fields.insert(
            format!("images/{name}/mime_type"),
            Cow::Borrowed(image.mime_type.as_bytes()),
        );
    }
    if let serde_json::Value::Object(relations) = serde_json::to_value(&tree.relations).expect("relations serialize") {
        for (field, value) in relations {
            fields.insert(format!("relations/{field}"), Cow::Owned(value.to_string().into_bytes()));
        }
    }
    if let Value::Object(mapping) = serde_json::to_value(&tree.mapping).expect("mappings serialize") {
        for (section, entries) in mapping {
            for (name, value) in entries.as_object().into_iter().flatten() {
                fields.insert(
                    format!("mapping/{section}.{name}"),
                    Cow::Owned(value.to_string().into_bytes()),
                );
            }
        }
    }
    if let Some(version) = tree.standard {
        fields.insert("standard".into(), Cow::Owned(version.to_le_bytes().to_vec()));
    }
    if let Some(skeleton) = &tree.skeleton {
        let names = skeleton
            .names
            .iter()
            .flat_map(|name| name.as_str().bytes().chain([0]))
            .collect();
        fields.insert("skeleton/names".into(), Cow::Owned(names));
        fields.insert("skeleton/parents".into(), bytes(&skeleton.parents));
        fields.insert("skeleton/translations".into(), bytes(&skeleton.translations));
        fields.insert("skeleton/rotations".into(), bytes(&skeleton.rotations));
        fields.insert("skeleton/scales".into(), bytes(&skeleton.scales));
        fields.insert("skeleton/inverse_binds".into(), bytes(&skeleton.inverse_binds));
        if let Some(reference) = &skeleton.bind_reference {
            fields.insert("skeleton/bind_reference".into(), bytes(reference));
        }
    }
    fields
}

/// One op's contract by name, or the catalog of every op.
pub fn spec(name: Option<&str>) -> Result<Value, Error> {
    let Some(name) = name else {
        let ops: Map<String, Value> = OPS
            .iter()
            .map(|op| (op.name.to_owned(), json!(op.headline())))
            .collect();
        let errors: Map<String, Value> = ERRORS
            .iter()
            .map(|(code, meaning)| ((*code).to_owned(), json!(meaning)))
            .collect();
        return Ok(json!({"convention": kata_model::CONVENTION, "ops": ops, "errors": errors}));
    };
    OPS.iter()
        .find(|op| op.name == name)
        .map(|op| json!(op))
        .ok_or_else(|| {
            let known: Vec<&str> = OPS.iter().map(|op| op.name).collect();
            let message = format!("no op {name}; spec() lists them: {}", known.join(", "));
            Error::unknown("unknown_name", name, known, message)
        })
}
