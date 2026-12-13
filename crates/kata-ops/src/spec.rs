use kata_model::{
    CHARACTER_TY, EDIT_TY, FACES_TY, Footprint, IMAGE_MIME_TYPES, JSON_TY, OpSpec, POINTS_TY, Param, RECEIPT_TY, Ty,
};
use serde_json::{Map, Value, json};

use crate::{
    ERRORS, Error, anatomy, conform, deform, face, modeling, param as shape, primitives, resources, review, shading,
    triage, verify,
};

pub const fn param(name: &'static str, help: &'static str) -> Param {
    Param::new(name, help)
}

pub const fn op(
    name: &'static str,
    summary: &'static str,
    params: &'static [Param],
    changes: &'static [&'static str],
) -> OpSpec {
    OpSpec::new(name, summary, params).changes(changes)
}

macro_rules! mapping_shape {
    () => {
        "{bones: {Kata standard joint: joint name}, expressions: {Kata expression: [{part, morph, weight}]}}"
    };
}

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

pub const MAPPING: Param = param(
    "mapping",
    concat!(
        mapping_shape!(),
        ", names as default_standard() gives them; a JSON file for the CLI; None is the character's own mapping"
    ),
)
.of(Ty::Object("Mapping"));
pub const CHARACTER: Param = param("character", "a character").of(CHARACTER_TY);
const VIDEO_CHARACTER: Param = CHARACTER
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
    ]));
const VIDEO_FPS: Param = param("fps", "frames per second; None keeps the bundled one")
    .of(Ty::Int)
    .unit("frames per second")
    .optional()
    .keyword();
const VIDEO_SIZE: Param = param(
    "size",
    "[width, height] of one cell, in pixels; the canvas of an mp4 must come out even; None keeps the \
                 bundled size",
)
.of(Ty::Tuple(&[Ty::Int, Ty::Int]))
.unit("px")
.optional()
.keyword();
const VIDEO_BACKEND: Param = param(
    "backend",
    "auto (a GPU if there is one) or cpu (a software Vulkan adapter); None keeps the bundled one",
)
.of(Ty::Choice(&["auto", "cpu"]))
.optional()
.keyword();
const VIDEO_MAPPING: Param = MAPPING.optional().keyword();
const VIDEO_CHANNEL: Param = param("channel", "color, depth, normal or id, drawn as video; None is color")
    .of(Ty::Choice(&["color", "depth", "normal", "id"]))
    .optional()
    .keyword();
const VIDEO_LABEL: Param = param(
    "label",
    "draw the frame index and value, and the variant label on each cell of a grid; None keeps the \
                 bundled one",
)
.of(Ty::Bool)
.optional()
.keyword();
const VIDEO_COLUMNS: Param = param(
    "columns",
    "cells per row; None is the square root of the cell count, rounded up",
)
.of(Ty::Int)
.unit("cells")
.optional()
.keyword();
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
const TOUCH: Param = param(
    "touch",
    "meters; a crossing pair is touching, not crossing, when neither face reaches more than touch through the \
     other's plane (the shallower side counts), like a closed eyelid meeting the lower lid; None is the bundled \
     touch (default_thresholds)",
)
.of(Ty::Float)
.unit("m")
.optional();
pub const PATH: Param = param("path", "semantic path of a part, like hair.bangs.L").of(Ty::Str);
const POSITIONS: Param = param("positions", "vertex positions, (N, 3)").of(POINTS_TY).unit("m");
const FACES: Param = param("faces", "triangles, (F, 3)").of(FACES_TY).unit("vertex index");
pub const LIMIT: Param = param("limit", "influences kept per vertex, 1 to 4")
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
    resources::RESOURCES,
    primitives::APPEND,
    primitives::STRIP,
    primitives::PROFILE,
    primitives::MERGE,
    primitives::BLEND,
    modeling::CLOSEST,
    modeling::TRANSFER,
    modeling::HAIR,
    crate::hair::LAYOUT,
    crate::hair::EDIT,
    review::hair::SPEC,
    modeling::GARMENT,
    crate::surface::PANELS,
    crate::surface::SECTION,
    crate::surface::REVIEW,
    crate::surface::SETTLE,
    crate::garment::DRAPE,
    crate::garment::EDIT,
    crate::garment::REVIEW,
    crate::layer::BIND,
    crate::expression::BIND,
    crate::expression::CHECK,
    crate::features::RECIPE,
    face::FACE,
    face::MEASURE,
    face::SHEET,
    face::COMPARE,
    shape::SPEC,
    shape::GENERATE,
    shape::FIT,
    shape::TUNE,
    shape::CHECK,
    shape::LAYERS,
    anatomy::DEFINITIONS,
    anatomy::EXTRACT,
    anatomy::OVERLAY,
    crate::ranges::RANGES,
    review::DEPTH_OP,
    review::OVERLAY_OP,
    review::METRICS_OP,
    review::RELIEF_OP,
    review::REVIEW_OP,
    review::expose::SPEC,
    crate::turnaround::TURNAROUND_OP,
    shading::DEFAULT_SHADING,
    shading::LOAD_SHADING,
    shading::FACE_THRESHOLD,
    shading::OUTLINE_NORMALS,
    shading::LIGHT_SWEEP,
    shading::EXPORT_PREVIEW,
    shading::SHADING_SHEET,
    verify::VERIFY,
    triage::TRIAGE,
    conform::CONFORM,
    conform::DEFAULT_STANDARD,
    crate::pick::PICK,
    crate::sculpt::SELECT,
    crate::sculpt::LAYERS,
    crate::sculpt::SCULPT,
    deform::DEFORM,
    deform::DISPLACE,
    deform::CONTROL_SET,
    deform::ATTACH,
    deform::FOLLOW,
    deform::CLEARANCE,
    op(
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
        "rig_refit",
        "Resolve pivot positions together on the input rest surface. Keep joint orientations and the world positions of \
         unlisted joints. The receipt gives actual world shifts in meters by joint name under joints",
        &[
            CHARACTER,
            param("anchors", "bone or joint to Point, with mapping taking precedence. Use {landmark: [part, name]}, \
                {region: [part, name]}, {joint: name}, {point: [x, y, z]} or {mix: [[Point, weight], ...]} summing to 1. \
                JSON file in the CLI")
                .of(Ty::Map(&Ty::Object("Point"))).unit("m"),
        ],
        &[],
    )
    .footprint(Footprint {
        changes: &["skeleton/translations", "skeleton/inverse_binds", "skeleton/bind_reference"],
        knock_on: &["inverse binds compensate for pivot shifts so the input skin stays put"],
        side_effects: &["subsequent poses rotate around the new pivots with the existing weights"],
    })
    .returns(EDIT_TY)
    .errors(&["invalid_input"])
    .examples(&["edit = kata.rig_refit(character, {'upper_arm.L': {'region': ['body.skin', 'socket.L']}})"]),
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
        "cloth_motion",
        "Bake a welded cloth triangle mesh against a linearly moving body. Returns (positions including frame zero, \
         report with backend, steps, sample_every, body_lower_bound_m and self_lower_bound_m). Concatenate layers \
         into one mesh. Start separated. An unresolved swept substep fails the bake.",
        &[
            POSITIONS,
            FACES,
            param("body_positions", "Animated obstacle vertices, including the initial pose (T, B, 3)")
                .of(Ty::Array("float32", &["T", "B", "3"]))
                .unit("m"),
            param("body_faces", "Fixed body triangle indices").of(FACES_TY).unit("vertex index"),
            param(
                "settings",
                "{backend: auto, gpu or cpu, pins: fixed cloth vertex IDs, fps, substeps per frame, cache_substeps \
                 (include all substeps), iterations per substep, projection_passes, clearance, self_gap (null disables \
                 self and inter-layer contact), friction, gravity, damping (retained velocity per substep), density, \
                 stretch, bend, guide}. Gaps are projection targets. Half is the acceptance floor for nonincident pairs.",
            )
            .of(Ty::Object("ClothMotion"))
            .unit("m, s, kg/m², N/m, guide N/m³")
            .defaults(kata_garment::drape::MotionSettings::defaults),
        ],
        &[],
    )
    .returns(Ty::Tuple(&[Ty::Array("float32", &["S", "N", "3"]), JSON_TY]))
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
            param("mime_type", "MIME type of the encoded bytes").of(Ty::Choice(&IMAGE_MIME_TYPES)),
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
        "Pose the character through each pose and report issues: the findings of one kind between one part pair \
         (and region) over every pose, worst first (problems before the rest, then by the bundled rank: visible, \
         size, poses, count), each with its poses and counts, worst pose, extent, point, regions, joints and its \
         count in the pose with no turns (rest). Findings are part pairs, and faces within one part, whose \
         triangles cross (intersection, or contact where allowed by relations, or within a part whose source op is \
         in the bundled self_contact), located by faces, regions, joints and a point; crossings no deeper than \
         touch apart, as touch; rigid attachments that drift past their tolerance (detached). totals count \
         findings and issues per kind. The first top issues are listed and omitted counts the rest; findings holds \
         every finding with its faces only with detail. Also coverage, including joints no pose turned; the \
         defaults it used; its inputs; and, given a baseline (the earlier character, or its report of the same schema listing all its \
         issues, top 0), per issue what rose or fell. Expression poses fold morphs in like any pose. problems counts \
         intersection and detached findings. triage ranks issues by what shows",
        &[
            param("character", "the character, as loaded").of(CHARACTER_TY),
            param(
                "poses",
                "pose set {poses: [POSE], schema: 2 (optional)}, a JSON file in the CLI; POSE as in pose; None is \
                 default_poses",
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
                "the earlier character to compare against (checked here with the same poses, mapping, relations and touch), \
                 or an earlier check report that lists all its issues; in the CLI a model file, or a report as a .json \
                 file or inline JSON",
            )
            .of(Ty::Union(&[CHARACTER_TY, Ty::Object("CheckReport")]))
            .optional(),
            param(
                "top",
                "issues to list, all for 0; None is the bundled number (default_thresholds)",
            )
            .of(Ty::Int)
            .unit("issues")
            .optional()
            .keyword(),
            param("detail", "also return every finding with its faces, which can be megabytes")
                .of(Ty::Bool)
                .or("False")
                .keyword(),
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
                 the bone, so every angle has the same magnification}, margin, isolate, shading: the name of a built-in \
                 program as for the shading argument, hide: [PATH or glob like hair.* to leave out, with everything \
                 under it], highlight: [check findings to colour by kind, with a legend], lighting: as the lighting \
                 argument, outline: {unit: screen_ratio | world_mm, scale}, how this camera will scale outline \
                 widths, msaa: true for four colour samples and filtered steps (on in closeup and gameplay), \
                 shadows: {resolution: texels per side, default 2048, set 0 to disable, fringe_follow: blend from head \
                 forward toward key, default 0.38}, present: {exposure in stops, tint: RGB multipliers, bloom: {threshold in linear RGB, \
                 sigma in px, strength}}}, or {base: NAME, ...fields to change}; geometry \
                 nearer than near is clipped; a bone resolves through mapping or as a joint name to the bounds of \
                 the vertices mainly skinned to that joint; closeup and gameplay are the reference cameras for \
                 judging a character, lit by the character lighting",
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
                "color, linear, depth, normal, id and opt-in present (display transform) in Python, None for the first five. color is the \
                 8-bit sRGB preview of linear, the float32 linear RGBA the lights give, before any tone mapping; \
                 the CLI writes one PNG, chosen with --channel",
            )
            .of(Ty::List(&Ty::Choice(&["color", "linear", "depth", "normal", "id", "present"])))
            .optional()
            .keyword(),
            param(
                "lighting",
                "a name from default_recipes()[\"options\"][\"lighting\"], or a value {lights: [{frame: head | body \
                 | camera, direction: [x, y, z] | {yaw, pitch} in degrees, color: linear RGB, intensity}], ambient: \
                 {color, intensity}, rim: {color, intensity, power} (optional, a Fresnel rim), time, seed, cool (optional cool ramp mix)}; a light \
                 turns with its frame: head and body follow the joints default_recipes()[\"options\"][\"frames\"] \
                 names in the posed character, with right, up and forward its rest-pose +X, +Y and +Z; camera has \
                 right, up and forward toward the viewer; yaw turns toward right and pitch toward up; a missing \
                 head falls back to body, then camera, and the summary's defaults say so; hybrid casts from the first light for shadow.receive materials; \
                 None keeps the recipe's, or the bundled one; the summary's lighting gives each light's world \
                 direction",
            )
            .of(Ty::Union(&[Ty::Str, Ty::Object("Lighting")]))
            .optional()
            .keyword(),
            param(
                "shading",
                "the shading program: a built-in name from default_shading() (hybrid, the default, cel, pbr, mtoon, debug.<input semantic or effect>, toon: a two-tone \
                 ramp; clay: one matte colour for judging the surface; flat: the base colour unlit), or a program \
                 from load_shading; None keeps the recipe's, or the bundled one. The summary's program gives its \
                 name and reads, and coverage per material the data it leaves unread (losses) and the defaults its \
                 inputs take (value and source: class, manifest or registry)",
            )
            .of(Ty::Union(&[Ty::Str, shading::PROGRAM_TY]))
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
        "review_head",
        "Render synchronized head orbits with Kata shading, normalized per cell using anatomy on head.face. \
         +Z front, +Y up. Each frame gives yaw, pitch, camera vectors and visible pixels by part in cell order \
         (zero counts omitted). Use index / fps to seek. A single view can be saved as PNG.",
        &[
            VIDEO_CHARACTER,
            param("out", "MP4 file to write, or a .png for a one-frame sequence").of(Ty::File),
            param("orbit", "steps per full yaw ring (72), pitches in degrees ([0,30,60,90,-30,-60,-90]), \
                   center in eye-to-chin units from the anatomy origin ([0,1.45,-0.85]), radius (2.1). \
                   Orthographic padding moves the near plane toward the viewer in radii (0). \
                   Each pole holds half a second. Optional views [[yaw,pitch],...] replace all rings.")
                .of(Ty::Object("Orbit")).optional().keyword(),
            param(
                "recipe",
                "front by default. A target.point sets a fixed world-space sphere and bypasses anatomy",
            )
            .of(Ty::Union(&[Ty::Str, Ty::Object("Recipe")]))
            .optional()
            .keyword(),
            VIDEO_FPS,
            VIDEO_SIZE,
            VIDEO_BACKEND,
            VIDEO_MAPPING,
            VIDEO_CHANNEL,
            VIDEO_LABEL,
            VIDEO_COLUMNS,
        ],
        &[],
    )
    .returns(Ty::Object("VideoSummary"))
    .errors(&["invalid_input", "bundled_data", "render", "io"])
    .examples(&["kata.review_head(character, 'head.mp4')"]),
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
            VIDEO_CHARACTER,
            param(
                "sequence",
                "one of {head: orbit} (see review_head); {turntable: {frames, degrees, start, pose}} (frame i at start + degrees * i / frames about \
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
            VIDEO_FPS,
            VIDEO_SIZE,
            VIDEO_BACKEND,
            VIDEO_MAPPING,
            VIDEO_CHANNEL,
            VIDEO_LABEL,
            VIDEO_COLUMNS,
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
        "The bundled camera recipes and render options (size, backend, shading, lighting, frames) that render uses",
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::INFLUENCES;

    #[test]
    fn the_limit_default_is_the_influence_cap() {
        assert_eq!(LIMIT.default, Some(INFLUENCES.to_string().as_str()));
    }
}
