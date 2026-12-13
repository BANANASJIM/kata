use kata_model::{
    CHARACTER_TY, EDIT_TY, Footprint, IMAGE_MIME_TYPES, JSON_TY, OpSpec, POINTS_TY, Param, RECEIPT_TY, Ty,
};

use crate::spec::{CHARACTER, MAPPING, PATH, mapping_shape, op, param};

macro_rules! formats {
    () => {
        "glTF, GLB, VRM, FBX or PMX"
    };
}

const FILE: Param = param("file", "GLB or glTF file; - is stdin when reading").of(Ty::File);
const SOURCE: Param = param(
    "file",
    concat!(
        "a ",
        formats!(),
        " file (PMX 2.0/2.1), told apart by its content; - is stdin"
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

pub const LOAD: OpSpec = op(
    "load",
    concat!(
        "Read a ",
        formats!(),
        " file (FBX and PMX convert to meters, +Y up, +Z forward); also returns a report of defaults used and of \
         what the file had that Kata does not keep"
    ),
    &[SOURCE, MMD_UNIT],
    &[],
)
.returns(Ty::Tuple(&[CHARACTER_TY, Ty::Value("Report")]))
.errors(&["invalid_input", "io", "gltf"])
.examples(&["character, report = kata.load(\"in.glb\")\nprint(report.losses)"]);

pub const SAVE: OpSpec = op(
    "save",
    "Write GLB with Kata extras; loading it back gives the same values bit for bit",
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
    "Add or replace this part. New arrays or edits to generated data receive agent provenance.",
    &[PATH, param("part", "the part value").of(Ty::Value("Part"))],
    &["<path>/*"],
)
.returns(CHARACTER_TY)
.errors(&["invalid_input"])
.method();

pub const WITHOUT_PART: OpSpec = op(
    "without_part",
    "Return a new character without this part; expression binds to it go, and an expression left with no binds \
     goes too",
    &[PATH],
    &["<path>/*", "mapping/expressions.*"],
)
.returns(CHARACTER_TY)
.errors(&["invalid_input", "unknown_part"])
.method();

pub const MAPPING_OP: OpSpec = op(
    "mapping",
    concat!(
        "The character's mapping: ",
        mapping_shape!(),
        "; pose, check, deform, render and export use it when given no mapping"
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

pub const ANNOTATE: OpSpec = op(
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
.examples(&["edit = kata.annotate(kata.load(\"avatar.vrm\")[0])\nprint(edit.receipt.summary())"]);

pub const SOURCES: OpSpec = op(
    "sources",
    "The bundled source maps: per source (VRM 0.x, VRM 1.0, VRoid, MMD/PMX, Mixamo, generic) its names for Kata \
     joints, parts, slots and expressions; annotate and load read them",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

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

pub const PART_PATH: OpSpec = op(
    "part_path",
    "The part path load derives from a glTF node name: characters other than letters, digits, _ and . become _, \
     repeated or edge _ and empty segments go",
    &[param("name", "a glTF node, mesh or material name").of(Ty::Str)],
    &[],
)
.returns(Ty::Str)
.errors(&["invalid_input"]);

pub const WITH_MATERIAL: OpSpec = op(
    "with_material",
    "Return a new character with this material added or replaced; parts use it through their material field",
    &[
        NAME,
        param(
            "material",
            "glTF PBR fields plus a toon object, the KATA_materials_toon extension: {class, channels: {NAME: {value, \
             baseTint, texture, component, scale, offset}}, ramp: {stops: [{at, color: CHANNEL, cool: CHANNEL}], rows: \
             {ID: {stops, interpolation}}, interpolation: linear | smooth | step}, outline: {mode: none | hull, width, unit: screen_ratio | world_mm}}. \
             Channel names, types, ranges, units, defaults and texture encodings are \
             default_standard()[\"materials\"]; your own channels start with studio.; a channel's value is its \
             constant, baseTint multiplies the base colour, a texture decodes as sample * scale + offset. \
             Textures are {image: NAME, texCoord, extensions: {KHR_texture_transform}, sampler: {magFilter, minFilter, wrapS, wrapT}}. A channel or \
             ramp the material leaves out takes its class's value, then the registry default (ramp stops -0.1 \
             shade, 0.1 base). A core field you leave out takes the initial value of a new material: \
             baseColorFactor [1,1,1,1], metallicFactor 0, roughnessFactor 1, emissiveFactor [0,0,0], alphaMode \
             OPAQUE, alphaCutoff 0.5 (MASK only), doubleSided false. export writes the toon object as \
             VRMC_materials_mtoon 1.0 (shift = -(a+b)/2 and toony = 1-(b-a)/2 for a two-colour ramp from a to \
             b) and lists what MToon cannot hold",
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

pub const EXPORT: OpSpec = op(
    "export",
    "Write a lossy copy in another format and return what it lost or changed; the character is unchanged. A \
     profile with a rest pose (vrm1: the T-pose VRM 1.0 requires) turns the mapped bones it aims (arms, hands, \
     fingers) to it and bakes that as the rest, as bake_rest_pose does, and lists each turn",
    &[
        param("character", "a character").of(CHARACTER_TY),
        param(
            "profile",
            "a built-in profile name (vrm1 or gltf) or the path of a profile JSON file",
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
]);

pub const WITH_RELATIONS: OpSpec = op(
    "with_relations",
    "Return a new character with these relations; save keeps them",
    &[RELATIONS],
    &["relations/*"],
)
.returns(CHARACTER_TY)
.errors(&["invalid_input"])
.method();

pub const POSE_OP: OpSpec = op(
    "pose",
    "Return a new character with joints turned and morphs applied to positions",
    &[CHARACTER, POSE, MAPPING.optional()],
    &["skeleton/rotations", "<part>/positions", "<part>/normals"],
)
.returns(EDIT_TY)
.errors(&["invalid_input"])
.examples(&["raised = kata.pose(character, kata.default_poses()[\"poses\"][2]).value"]);

pub const BAKE_REST_POSE: OpSpec = op(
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
.errors(&["invalid_input"]);

pub const EVALUATE: OpSpec = op(
    "evaluate",
    "World positions of every part after skinning (linear blend) with the current skeleton",
    &[CHARACTER],
    &[],
)
.returns(Ty::Map(&POINTS_TY))
.errors(&[]);

pub const WORLD_MATRICES: OpSpec = op(
    "world_matrices",
    "World matrix of every joint, in skeleton order (row-major, m @ v)",
    &[CHARACTER],
    &[],
)
.returns(Ty::Array("float32", &["J", "4", "4"]))
.errors(&[]);

pub const DIFF: OpSpec = op(
    "diff",
    "Field paths (like hair.bangs/positions) created, changed bit for bit, or removed from old to new",
    &[
        param("old", "a character").of(CHARACTER_TY),
        param("new", "a character").of(CHARACTER_TY),
    ],
    &[],
)
.returns(Ty::Value("Diff"))
.errors(&[]);
