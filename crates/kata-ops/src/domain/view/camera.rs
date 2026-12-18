//! Making a camera: from values or matrices, or placed round a character.
use kata_model::{CHARACTER_TY, OpSpec, Ty};
use kata_view::{CAMERA_FIELDS, Camera};
use serde_json::{Map, Value};

use crate::core::view::{Subject, follows, named, points};
use crate::spec::{MAPPING, op, param};
use crate::{Args, Error, Out, input};

const CAMERA_TY: Ty = Ty::Value("Camera");
const PAIR: Ty = Ty::Tuple(&[Ty::Float, Ty::Float]);
const POINT: Ty = Ty::Tuple(&[Ty::Float, Ty::Float, Ty::Float]);
const SIDE: Ty = Ty::Union(&[PAIR, POINT]);
const MATRIX: Ty = Ty::Array("float64", &["4", "4"]);

pub(super) const CAMERA: OpSpec = op(
    "camera",
    "A camera set by values, by matrices, or by matrices with values over them. Every function that looks at a \
     character takes it. Its matrices are the camera, and all else is read from them, under the same names: None for \
     what they do not have, with the reason in notes; near_plane is the near plane as [a, b, c, d] in the world. In \
     JSON a camera is view, projection, aspect and look_at; what those mean stands under derived, which is not read \
     back. \
     camera.replace(field=value, ...) takes the same fields, changes those and keeps the rest. camera.to_dict() is the \
     fields it is made of, to keep, and goes wherever a camera does. A render's camera is \
     the exact one of that picture. World axes are right-handed, +Y up, in meters. The camera looks along the -Z of its \
     view. Matrices multiply column vectors, [x, y, z, w] = projection @ view @ [point, 1], and clip space runs -1..1 \
     right and up, and 0 at the near plane to 1 at the far one. Any invertible matrix draws, picks and measures right; \
     one that also scales, or gives only the product, is split into a rigid view and a projection with the same product",
    &[
        param(
            "position",
            "where the camera is; replace keeps it looking at what it looks at",
        )
            .of(POINT)
            .unit("m")
            .optional()
            .keyword(),
        param(
            "look_at",
            "the point to look at, which comes to the middle of the picture and which orbit and direction turn about. \
             With view or matrix it only says what to turn about",
        )
            .of(POINT)
            .unit("m")
            .optional()
            .keyword(),
        param(
            "direction",
            "the side to look from, as [yaw, pitch] like frame or [x, y, z] toward the camera; without position the \
             camera moves round look_at, or turns on the spot when it has none",
        )
        .of(SIDE)
        .unit("degrees")
        .optional()
        .keyword(),
        param("up", "what is up in the picture; None keeps the horizon level")
            .of(POINT)
            .unit("direction")
            .optional()
            .keyword(),
        param("fov", "vertical angle of a perspective camera; None is 30 unless height or a matrix is given")
            .of(Ty::Float)
            .unit("degrees")
            .optional()
            .keyword(),
        param("height", "what an orthographic camera shows from top to bottom")
            .of(Ty::Float)
            .unit("m")
            .optional()
            .keyword(),
        param(
            "offset",
            "where the point straight ahead lies, [right, up] from the middle of the picture, to shift the picture \
             without turning",
        )
        .of(PAIR)
        .unit("half widths and half heights")
        .optional()
        .keyword(),
        param(
            "near",
            "cut away what is nearer along the direction; None is 0.01 for perspective, and cuts nothing of a \
             character for orthographic",
        )
        .of(Ty::Float)
        .unit("m")
        .optional()
        .keyword(),
        param("far", "cut away what is farther; None cuts nothing of a character")
            .of(Ty::Float)
            .unit("m")
            .optional()
            .keyword(),
        param(
            "aspect",
            "the picture's width over its height; a picture of another shape shows more on two sides. Given with \
             projection or matrix, the shape those were made for, None for square pixels",
        )
        .of(Ty::Float)
        .unit("ratio")
        .optional()
        .keyword(),
        param("view", "world to camera, a rotation and a move")
            .of(MATRIX)
            .unit("m")
            .optional()
            .keyword(),
        param("projection", "camera to clip space").of(MATRIX).unit("clip space").optional().keyword(),
        param("matrix", "projection @ view, when that is all there is")
            .of(MATRIX)
            .unit("clip space")
            .optional()
            .keyword(),
        param(
            "clip",
            "the depth range of the given projection or matrix: zero_one (None) as above, gl -1 to 1, reversed 1 to \
             0. It reads back as zero_one",
        )
        .of(Ty::Choice(&["zero_one", "gl", "reversed"]))
        .optional()
        .keyword(),
        param("orbit", "then turn about look_at by [yaw, pitch], yaw about the world's +Y")
            .of(PAIR)
            .unit("degrees")
            .optional()
            .keyword(),
        param(
            "crop",
            "then keep the part [x, y, width, height] of the picture, from its top left corner; numbers outside 0..1 \
             show more",
        )
        .of(Ty::Tuple(&[Ty::Float, Ty::Float, Ty::Float, Ty::Float]))
        .unit("fractions of the picture")
        .optional()
        .keyword(),
    ],
    &[],
)
.returns(CAMERA_TY)
.errors(&["invalid_input"])
.examples(&[
    "cam = kata.camera(position=[0.3, 1.5, 0.6], look_at=[0, 1.45, 0.1], fov=30)\nnearer = \
     cam.replace(position=[0.2, 1.48, 0.4])",
    "shifted = cam.projection.copy()\nshifted[0, 2] = 0.3\ncam = kata.camera(view=cam.view, projection=shifted)",
]);

pub(super) const FRAME: OpSpec = op(
    "frame",
    "The camera that holds a character, or a part, bone or point of it, from a given side. It fits the sphere round \
     a part, bone or point, so any turn keeps the size, and the upright cylinder round a whole character, so yaw does. \
     It only places the camera: what stands in front is drawn too",
    &[
        param(
            "character",
            "a character, or several to hold at once, like one posed several ways",
        )
        .of(Ty::Union(&[CHARACTER_TY, Ty::List(&CHARACTER_TY)])),
        param(
            "direction",
            "the side to look from, as [yaw, pitch] or [x, y, z] toward the camera. Yaw 0 faces the character, 90 its \
             left side (+X) and 180 its back; pitch 90 looks down from above",
        )
        .of(SIDE)
        .unit("degrees")
        .or("[0, 0]"),
        param(
            "part",
            "hold the parts this path or pattern names, like head.face or hair.*",
        )
        .of(Ty::Str)
        .optional()
        .keyword(),
        param(
            "bone",
            "hold the vertices that mostly follow this bone, by its Kata or joint name",
        )
        .of(Ty::Str)
        .optional()
        .keyword(),
        param("at", "hold a sphere round this point; give radius too")
            .of(POINT)
            .unit("m")
            .optional()
            .keyword(),
        param("radius", "the size of that sphere")
            .of(Ty::Float)
            .unit("m")
            .optional()
            .keyword(),
        param("fov", "vertical angle of a perspective camera; None is orthographic")
            .of(Ty::Float)
            .unit("degrees")
            .optional()
            .keyword(),
        param("margin", "room left round what it holds")
            .of(Ty::Float)
            .unit("fraction of its size")
            .or("0.05")
            .keyword(),
        param("aspect", "the picture's width over its height")
            .of(Ty::Float)
            .unit("ratio")
            .or("1")
            .keyword(),
        MAPPING.optional().keyword(),
    ],
    &[],
)
.returns(CAMERA_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "cam = kata.frame(character, [30, -10], part=\"head.face\")\nkata.render(character, cam).save(\"face.png\")",
]);

pub(super) fn run_camera(args: &Args<'_>) -> Result<Out, Error> {
    let fields = CAMERA_FIELDS
        .iter()
        .filter_map(|&name| {
            args.json_opt(name)
                .map(|value| Some((name.to_owned(), value?)))
                .transpose()
        })
        .collect::<Result<Map<String, Value>, Error>>()?;
    Ok(Out::Camera(Box::new(Camera::read(&Value::Object(fields))?)))
}

pub(super) fn run_frame(args: &Args<'_>) -> Result<Out, Error> {
    let trees = args.characters("character")?;
    let posed = trees
        .iter()
        .map(|tree| crate::evaluate(tree))
        .collect::<Result<Vec<_>, _>>()?;
    let around = || posed.iter().flat_map(|positions| points(positions, |_| true)).collect();
    let mapping = args.json_opt("mapping")?;
    let at = (args.json_opt::<[f64; 3]>("at")?, args.json_opt::<f64>("radius")?);
    let subject = match (args.str_opt("part")?, args.str_opt("bone")?, at) {
        (None, None, (None, None)) => Subject::whole(around())?,
        (None, None, (Some(at), Some(radius))) => Subject::sphere(at.into(), radius, around()),
        (Some(pattern), None, (None, None)) => {
            let held = trees
                .iter()
                .zip(&posed)
                .map(|(tree, positions)| named(tree, positions, pattern));
            Subject::part(&held.collect::<Result<Vec<_>, _>>()?.concat(), around())?
        }
        (None, Some(bone), (None, None)) => {
            let held = trees
                .iter()
                .zip(&posed)
                .map(|(tree, positions)| follows(tree, positions, bone, mapping.as_ref()));
            Subject::part(&held.collect::<Result<Vec<_>, _>>()?.concat(), around())?
        }
        _ => {
            return Err(input(
                "give one of part, bone, or at with radius, the meters round that point to hold",
            ));
        }
    };
    let side = kata_view::aim(&args.json::<Vec<f64>>("direction")?)?;
    let camera = subject.frame(side, args.json_opt("fov")?, args.json("margin")?, args.json("aspect")?)?;
    Ok(Out::Camera(Box::new(camera)))
}
