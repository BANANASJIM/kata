use std::collections::BTreeMap;
use std::io::{IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;

use kata_model::{Mesh, PartTree};
use kata_ops::{Error, ImportOptions, domain, ops};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

struct Verb {
    words: &'static str,
    ops: &'static [&'static str],
    positional: &'static [&'static str],
    flags: &'static [&'static str],
}

const VERBS: &[Verb] = &[
    Verb {
        words: "surface profile",
        ops: &["profile"],
        positional: &[],
        flags: &["value", "count"],
    },
    Verb {
        words: "surface strip",
        ops: &["strip"],
        positional: &[],
        flags: &["rows", "v"],
    },
    Verb {
        words: "skin blend",
        ops: &["blend_weights"],
        positional: &[],
        flags: &["joints", "weights", "limit", "format"],
    },
    Verb {
        words: "skin merge",
        ops: &["merge_weights"],
        positional: &[],
        flags: &["joints", "weights"],
    },
    Verb {
        words: "skeleton append",
        ops: &["append_chains", "load", "save"],
        positional: &["file", "out"],
        flags: &["parent", "chains"],
    },
    Verb {
        words: "surface panels",
        ops: &["surface_panels", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "pattern"],
    },
    Verb {
        words: "surface section",
        ops: &["surface_section", "load"],
        positional: &["file"],
        flags: &["path", "plane"],
    },
    Verb {
        words: "surface review",
        ops: &["surface_review", "load"],
        positional: &["file"],
        flags: &["path", "review"],
    },
    Verb {
        words: "surface settle",
        ops: &["surface_settle", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "settings"],
    },
    Verb {
        words: "hair layout",
        ops: &["hair_layout", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "style"],
    },
    Verb {
        words: "hair edit",
        ops: &["hair_edit", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "batch"],
    },
    Verb {
        words: "hair cards",
        ops: &["hair_cards", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "group"],
    },
    Verb {
        words: "garment shell",
        ops: &["garment_shell", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "shell"],
    },
    Verb {
        words: "surface closest",
        ops: &["closest_points", "load"],
        positional: &["file"],
        flags: &["path", "points", "region", "format"],
    },
    Verb {
        words: "skin transfer",
        ops: &["transfer_weights", "load"],
        positional: &["file"],
        flags: &["path", "points", "region", "format"],
    },
    Verb {
        words: "garment drape",
        ops: &["garment_drape", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "pattern"],
    },
    Verb {
        words: "garment edit",
        ops: &["garment_edit", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "edit"],
    },
    Verb {
        words: "garment review",
        ops: &["garment_review", "load"],
        positional: &["file"],
        flags: &["path", "review"],
    },
    Verb {
        words: "layer bind",
        ops: &["layer_bind", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "layer"],
    },
    Verb {
        words: "expression bind",
        ops: &["expression_bind", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "profile"],
    },
    Verb {
        words: "expression check",
        ops: &["expression_check", "load"],
        positional: &["file"],
        flags: &["expressions"],
    },
    Verb {
        words: "feature recipe",
        ops: &["feature_recipe", "load", "save"],
        positional: &["file", "out"],
        flags: &["recipe", "guide"],
    },
    Verb {
        words: "face rig",
        ops: &["face_rig"],
        positional: &[],
        flags: &[],
    },
    Verb {
        words: "face measure",
        ops: &["face_measure", "load"],
        positional: &["file"],
        flags: &["expressions", "rig"],
    },
    Verb {
        words: "face sheet",
        ops: &["face_sheet", "load"],
        positional: &["file", "png"],
        flags: &["edits", "rows", "views", "size", "backend", "rig", "control_set"],
    },
    Verb {
        words: "face compare",
        ops: &["face_compare", "load"],
        positional: &["file"],
        flags: &[
            "reference",
            "view",
            "expression",
            "image",
            "png",
            "size",
            "backend",
            "rig",
        ],
    },
    Verb {
        words: "check layers",
        ops: &["layer_check", "load"],
        positional: &["file"],
        flags: &["layers", "poses"],
    },
    Verb {
        words: "param spec",
        ops: &["param_spec", "load"],
        positional: &["template"],
        flags: &["character"],
    },
    Verb {
        words: "param generate",
        ops: &["param_generate", "save"],
        positional: &["template", "out"],
        flags: &["params", "detail", "poses"],
    },
    Verb {
        words: "param fit",
        ops: &["param_fit", "load", "save"],
        positional: &["template", "file", "out"],
        flags: &["detail", "poses"],
    },
    Verb {
        words: "param tune",
        ops: &["param_tune", "load", "save"],
        positional: &["template", "file", "out"],
        flags: &["params", "delta", "poses"],
    },
    Verb {
        words: "param check",
        ops: &["param_check", "load"],
        positional: &["template", "file"],
        flags: &["poses"],
    },
    Verb {
        words: "sculpt select",
        ops: &["soft_select", "load"],
        positional: &["file"],
        flags: &["path", "selection"],
    },
    Verb {
        words: "sculpt layers",
        ops: &["sculpt_layers", "load"],
        positional: &["file"],
        flags: &["path"],
    },
    Verb {
        words: "sculpt edit",
        ops: &["sculpt", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "name", "brush", "selection", "scale", "enabled", "remove"],
    },
    Verb {
        words: "deform run",
        ops: &["deform", "load", "save"],
        positional: &["file", "out"],
        flags: &[
            "field",
            "controls",
            "displacements",
            "transport",
            "control_set",
            "mapping",
        ],
    },
    Verb {
        words: "deform displace",
        ops: &["deform_displace", "load"],
        positional: &["file"],
        flags: &[
            "points",
            "field",
            "controls",
            "path",
            "control_set",
            "mapping",
            "format",
        ],
    },
    Verb {
        words: "deform controls",
        ops: &["deform_controls"],
        positional: &[],
        flags: &[],
    },
    Verb {
        words: "surface attach",
        ops: &["attach", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "surface", "region"],
    },
    Verb {
        words: "surface follow",
        ops: &["follow", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "was"],
    },
    Verb {
        words: "surface clearance",
        ops: &["clearance", "load", "save"],
        positional: &["file", "out"],
        flags: &["path", "surface", "clearance", "region"],
    },
    Verb {
        words: "anatomy standard",
        ops: &["anatomy_standard"],
        positional: &[],
        flags: &[],
    },
    Verb {
        words: "anatomy extract",
        ops: &["anatomy", "load"],
        positional: &["file"],
        flags: &["target", "parts", "hints", "standard"],
    },
    Verb {
        words: "hair review",
        ops: &["hair_review", "load"],
        positional: &["file", "png"],
        flags: &["path", "reference", "views", "mode", "size", "backend", "features"],
    },
    Verb {
        words: "review depth",
        ops: &["review_depth", "load"],
        positional: &["file", "reference", "png"],
        flags: &["view", "size", "backend", "layers", "scale"],
    },
    Verb {
        words: "review overlay",
        ops: &["review_overlay", "load"],
        positional: &["file", "reference", "png"],
        flags: &["view", "size", "backend", "layers", "features"],
    },
    Verb {
        words: "review metrics",
        ops: &["review_metrics", "load"],
        positional: &["file", "reference"],
        flags: &["views", "size", "backend", "layers", "features", "scale"],
    },
    Verb {
        words: "review relief",
        ops: &["review_relief", "load"],
        positional: &["file", "png"],
        flags: &["view", "size", "backend", "hide"],
    },
    Verb {
        words: "review exposure",
        ops: &["review_exposure", "load"],
        positional: &["file", "png"],
        flags: &["views", "size", "backend", "rules", "poses", "hide"],
    },
    Verb {
        words: "review ranges",
        ops: &["range_guide", "load"],
        positional: &["file"],
        flags: &["guide"],
    },
    Verb {
        words: "review run",
        ops: &["review", "load"],
        positional: &["file", "png"],
        flags: &[
            "reference",
            "views",
            "size",
            "backend",
            "layers",
            "features",
            "scale",
            "hide",
            "guide",
        ],
    },
    Verb {
        words: "review turnaround",
        ops: &["review_turnaround", "load"],
        positional: &["file", "turnaround", "png"],
        flags: &["views", "backend", "top", "background", "part_map", "part"],
    },
    Verb {
        words: "anatomy overlay",
        ops: &["anatomy_overlay", "load"],
        positional: &["file", "png"],
        flags: &["report", "views", "size", "backend", "standard"],
    },
    Verb {
        words: "parts list",
        ops: &["parts", "load"],
        positional: &["file"],
        flags: &["prefix", "format"],
    },
    Verb {
        words: "part get",
        ops: &["part", "load"],
        positional: &["file"],
        flags: &["path", "field", "format"],
    },
    Verb {
        words: "model convert",
        ops: &["save", "load"],
        positional: &["file", "out"],
        flags: &[],
    },
    Verb {
        words: "model export",
        ops: &["export", "load"],
        positional: &["file", "out"],
        flags: &["profile", "mapping", "meta", "format"],
    },
    Verb {
        words: "model annotate",
        ops: &["annotate", "load", "save"],
        positional: &["file", "out"],
        flags: &["source", "rest", "format"],
    },
    Verb {
        words: "model mapping",
        ops: &["mapping", "load"],
        positional: &["file"],
        flags: &[],
    },
    Verb {
        words: "model sources",
        ops: &["sources"],
        positional: &[],
        flags: &[],
    },
    Verb {
        words: "model diff",
        ops: &["diff"],
        positional: &["old", "new"],
        flags: &["format"],
    },
    Verb {
        words: "model pose",
        ops: &["pose", "load", "save"],
        positional: &["file", "out"],
        flags: &["pose", "mapping"],
    },
    Verb {
        words: "model bake-rest",
        ops: &["bake_rest_pose", "load", "save"],
        positional: &["file", "out"],
        flags: &["pose", "mapping"],
    },
    Verb {
        words: "model verify",
        ops: &["verify", "load"],
        positional: &["old", "new"],
        flags: &["expect", "check", "control_set", "detail", "format"],
    },
    Verb {
        words: "skeleton get",
        ops: &["skeleton", "load"],
        positional: &["file"],
        flags: &["format"],
    },
    Verb {
        words: "skeleton refit",
        ops: &["rig_refit", "load", "save"],
        positional: &["file", "out"],
        flags: &["anchors", "format"],
    },
    Verb {
        words: "skeleton prune",
        ops: &["prune_joints", "load", "save"],
        positional: &["file", "out"],
        flags: &["keep", "format"],
    },
    Verb {
        words: "skeleton rename",
        ops: &["rename_joints", "load", "save"],
        positional: &["file", "out"],
        flags: &["names"],
    },
    Verb {
        words: "skeleton retarget",
        ops: &["retarget", "load", "save"],
        positional: &["file", "out"],
        flags: &["skeleton", "joints", "format"],
    },
    Verb {
        words: "check run",
        ops: &["check", "load"],
        positional: &["file"],
        flags: &[
            "poses",
            "mapping",
            "relations",
            "touch",
            "baseline",
            "top",
            "detail",
            "format",
        ],
    },
    Verb {
        words: "check triage",
        ops: &["triage", "load"],
        positional: &["file", "report"],
        flags: &["poses", "mapping", "views", "top", "backend", "format"],
    },
    Verb {
        words: "check conform",
        ops: &["conform", "load"],
        positional: &["file"],
        flags: &["profile", "mapping", "format"],
    },
    Verb {
        words: "check standard",
        ops: &["default_standard"],
        positional: &[],
        flags: &[],
    },
    Verb {
        words: "check poses",
        ops: &["default_poses"],
        positional: &[],
        flags: &[],
    },
    Verb {
        words: "check thresholds",
        ops: &["default_thresholds"],
        positional: &[],
        flags: &[],
    },
    Verb {
        words: "view render",
        ops: &["render", "pick", "explain", "preview", "load"],
        positional: &["file", "png"],
        flags: &[
            "recipe", "pose", "part", "at", "radius", "isolate", "size", "crop", "backend", "mapping", "channel",
            "lighting", "shading", "pixels", "rect", "behind", "mask", "delta", "compare",
        ],
    },
    Verb {
        words: "view shading",
        ops: &["default_shading"],
        positional: &[],
        flags: &[],
    },
    Verb {
        words: "view shading-check",
        ops: &["load_shading"],
        positional: &["manifest"],
        flags: &[],
    },
    Verb {
        words: "view video-defaults",
        ops: &["default_video"],
        positional: &[],
        flags: &[],
    },
    Verb {
        words: "review head",
        ops: &["review_head", "load"],
        positional: &["file", "mp4"],
        flags: &[
            "orbit", "variants", "recipe", "fps", "size", "backend", "mapping", "channel", "label", "columns",
        ],
    },
    Verb {
        words: "view video",
        ops: &["render_video", "load"],
        positional: &["file", "mp4"],
        flags: &[
            "sequence", "variants", "recipe", "fps", "size", "backend", "mapping", "channel", "label", "columns",
        ],
    },
    Verb {
        words: "view recipes",
        ops: &["default_recipes"],
        positional: &[],
        flags: &[],
    },
    Verb {
        words: "resources",
        ops: &["resources"],
        positional: &[],
        flags: &["kind", "index"],
    },
    Verb {
        words: "spec",
        ops: &["spec"],
        positional: &[],
        flags: &["name"],
    },
];

const CLI_PARAMS: &[(&str, &str)] = &[
    ("png", "PNG file to write"),
    (
        "compare",
        "candidate character file for preview. Write the candidate PNG in the first character's camera and include change counts",
    ),
    ("mp4", "MP4 file to write, or a .png for a one-frame sequence"),
    (
        "variants",
        "more characters as cells of the grid after FILE: a JSON list of {label, file, recipe (optional)}, inline or a file",
    ),
    (
        "channel",
        "color (default) | depth | normal | id; the PNG to write. depth is 16-bit, 0 to 65535 across camera.near to camera.far in the JSON; id is 16-bit RGBA = part index (65535 outside any part), face low 16 bits, face high 16 bits, alpha 65535 on a hit",
    ),
    ("out", "GLB file to write"),
    (
        "field",
        "one field, like positions, morphs.blink.positions or regions.scalp; omit to list fields",
    ),
    (
        "format",
        "json (default) | jsonl | csv | tsv; the last three print a list one record per line (check run: its findings; check conform: its items)",
    ),
];

const STDIO: &str = "-";

const EXIT_CODES: &str = "Exit codes:
  0  success
  1  a file could not be read or written, is not valid glTF, rendering failed (no usable Vulkan adapter, or PNG encoding), or a bundled asset failed to parse (a bug in kata)
  2  usage: unknown verb or flag, bad path, no such part or field, or a mapping the target format cannot take; fix the command
  3  check run found problems: with --baseline, some count rose against it; without, intersection or detached findings; the report is on stdout
  4  model verify: the expectation was not met; the verdict is on stdout";

enum Failure {
    Usage(String),
    Ops(Error),
    Found(String),
    Unmet(String),
}

impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        Self::Ops(error)
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let print = |output: String, code| match std::io::stdout().lock().write_all(output.as_bytes()) {
        Ok(()) => ExitCode::from(code),
        Err(_) => ExitCode::from(1),
    };
    let fail = |code, reason: &str, message: String| {
        eprintln!("{}", json!({"code": reason, "message": message}));
        ExitCode::from(code)
    };
    let structured = |code, reason: &str, error: &Error| {
        let mut problem = json!(error.problem());
        problem["error"] = problem["code"].take();
        problem["code"] = json!(reason);
        eprintln!("{problem}");
        ExitCode::from(code)
    };
    match run(&args) {
        Ok(output) => print(output, 0),
        Err(Failure::Found(output)) => print(output, 3),
        Err(Failure::Unmet(output)) => print(output, 4),
        Err(Failure::Usage(message)) => fail(2, "usage", message),
        Err(Failure::Ops(error @ (Error::Input(_) | Error::Problem(_)))) => structured(2, "usage", &error),
        Err(Failure::Ops(error @ Error::Bundled(_))) => structured(1, "bundled", &error),
        Err(Failure::Ops(error @ Error::Gltf(_))) => fail(1, "gltf", error.to_string()),
        Err(Failure::Ops(error @ Error::Io { .. })) => fail(1, "io", error.to_string()),
        Err(Failure::Ops(error @ Error::Render(_))) => fail(1, "render", error.to_string()),
    }
}

const FILE_ARGS: [&str; 3] = ["file", "old", "new"];

fn import_flags(verb: &Verb) -> Vec<&'static str> {
    let reads = verb.positional.iter().any(|name| FILE_ARGS.contains(name));
    ops()
        .filter(|op| reads && op.name == "load")
        .flat_map(|op| op.params.iter().skip(1).map(|param| param.name))
        .collect()
}

fn flags_of(verb: &Verb) -> Vec<&'static str> {
    verb.flags.iter().copied().chain(import_flags(verb)).collect()
}

fn import_options(flags: &BTreeMap<&str, String>) -> Result<ImportOptions, Failure> {
    let mut options = ImportOptions::default();
    if let Some(value) = flags.get("mmd_unit_meters") {
        options.mmd_unit_meters = value
            .parse()
            .map_err(|_| Failure::Usage(format!("--mmd_unit_meters={value} is not a number")))?;
    }
    Ok(options)
}

type Split<'a> = (Vec<&'a str>, BTreeMap<&'a str, String>);

fn split<'a>(verb: &Verb, args: &'a [String]) -> Result<Split<'a>, Failure> {
    let mut positional = Vec::new();
    let mut flags = BTreeMap::new();
    for arg in &args[verb.words.split(' ').count()..] {
        match arg.strip_prefix("--").map(|flag| flag.split_once('=')) {
            Some(Some((name, value))) if flags_of(verb).contains(&name) => {
                flags.insert(name, value.to_owned());
            }
            Some(_) => {
                return Err(Failure::Usage(format!(
                    "unknown flag {arg}; {} takes --name=value for: {}",
                    verb.words,
                    flags_of(verb).join(", ")
                )));
            }
            None => positional.push(arg.as_str()),
        }
    }
    if positional.len() != verb.positional.len() {
        return Err(Failure::Usage(format!("{} takes {}", verb.words, usage(verb))));
    }
    Ok((positional, flags))
}

fn command(args: &[String]) -> Result<&'static Verb, Failure> {
    VERBS
        .iter()
        .find(|verb| {
            verb.words
                .split(' ')
                .eq(args.iter().take(verb.words.split(' ').count()).map(String::as_str))
        })
        .ok_or_else(|| Failure::Usage(format!("unknown command {:?}; run kata --help", args.join(" "))))
}

fn run(args: &[String]) -> Result<String, Failure> {
    if args.is_empty() || args.iter().any(|arg| arg == "--help" || arg == "-h") || args[0] == "help" {
        return Ok(help(args));
    }
    let verb = command(args)?;
    let (positional, flags) = split(verb, args)?;
    if matches!(verb.words, "model verify" | "model diff") && positional.iter().all(|file| *file == STDIO) {
        return Err(Failure::Usage(format!(
            "{} reads two files and stdin holds only one; give a path for one of them",
            verb.words
        )));
    }
    if verb.words == "surface follow" && positional[0] == STDIO && flags.get("was").is_some_and(|was| was == STDIO) {
        return Err(Failure::Usage(
            "surface follow needs a path for either the input or --was".into(),
        ));
    }
    let options = import_options(&flags)?;
    let load = |file: &str| -> Result<PartTree, Failure> {
        let (tree, report) = kata_ops::load_with(Path::new(file), options)?;
        for (kind, notes) in [("default", &report.defaults), ("loss", &report.losses)] {
            for note in notes {
                eprintln!("{}", json!({ kind: note }));
            }
        }
        Ok(tree)
    };
    let piped = pipes_out(verb, &positional, &flags)?;
    let format = flags.get("format").map_or("json", String::as_str);
    let data = match verb.words {
        "surface profile" | "surface strip" | "skin blend" | "skin merge" => primitives(verb.words, &flags)?,
        "parts list" => {
            let tree = load(positional[0])?;
            let records: Vec<Value> = kata_ops::parts(&tree, flags.get("prefix").map(String::as_str))?
                .into_iter()
                .map(|path| summary(path.as_str(), &tree.parts[path]))
                .collect();
            Value::Array(records)
        }
        "part get" => part_field(&load(positional[0])?, &flags)?,
        "expression check" => domain::expression::check(&load(positional[0])?, json_flag(&flags, "expressions")?),
        words if MODELING.contains(&words) => modeling(words, &load(positional[0])?, &positional, &flags)?,
        "model convert" => {
            let (tree, report) = kata_ops::load_with(Path::new(positional[0]), options)?;
            emit(positional[1], &kata_ops::glb(&tree)?)?;
            json!(report)
        }
        "model export" => export(&load(positional[0])?, positional[1], &flags)?,
        "model annotate" | "model mapping" => standardize(verb.words, &load(positional[0])?, &positional, &flags)?,
        "model sources" => kata_ops::sources(),
        "model verify" => return verify(&load(positional[0])?, &load(positional[1])?, &flags, format),
        "model diff" => json!(kata_ops::diff(&load(positional[0])?, &load(positional[1])?)),
        "model pose" | "model bake-rest" => pose(verb.words, &load(positional[0])?, positional[1], &flags)?,
        "view recipes" => kata_ops::bundled("bundled recipes", kata_ops::RECIPES)?,
        "view shading" => domain::shading::default_shading()?,
        "view shading-check" => json!(domain::shading::load_file(Path::new(positional[0]))?),
        "view render" => view(load(positional[0])?, positional[1], &flags, load)?,
        "view video" | "review head" => video(&load, &positional, &flags, verb.words == "review head")?,
        "view video-defaults" => kata_ops::bundled("bundled video", domain::view::video::VIDEO)?,
        "skeleton get" => skeleton(&load(positional[0])?),
        "skeleton refit" | "skeleton append" | "skeleton prune" | "skeleton rename" | "skeleton retarget" => {
            edit_skeleton(verb.words, &load(positional[0])?, positional[1], &flags, &load)?
        }
        "check run" => return check(&load(positional[0])?, &flags, format, &load),
        "check triage" => return triaged(&load(positional[0])?, positional[1], &flags, format),
        "check conform" => return conform(&load(positional[0])?, &flags, format),
        "check layers" => domain::param::layer_check(
            &load(positional[0])?,
            &needed(&flags, "layers", verb.words)?,
            &json_flag::<Vec<_>>(&flags, "poses")?.unwrap_or_default(),
        ),
        "check standard" => kata_ops::bundled("bundled standard", kata_ops::STANDARD)?,
        "check poses" => kata_ops::bundled("default poses", kata_ops::DEFAULT_POSES)?,
        "check thresholds" => kata_ops::bundled("default thresholds", kata_ops::THRESHOLDS)?,
        "face rig" => kata_ops::bundled("bundled face rig", kata_ops::measure::RIG)?,
        "param spec" | "param check" | "param fit" | "param generate" | "param tune" => {
            param(verb.words, &positional, &flags, &load)?
        }
        "deform controls" => kata_ops::bundled("bundled control set", kata_ops::reshape::SET)?,
        "deform run" | "deform displace" => deform(verb.words, &load(positional[0])?, &positional, &flags)?,
        "surface attach" | "surface follow" | "surface clearance" => {
            refit(verb.words, &load(positional[0])?, positional[1], &flags, &load)?
        }
        "face measure" | "face sheet" | "face compare" => face(verb.words, &load(positional[0])?, &positional, &flags)?,
        "anatomy standard" => kata_ops::measure::bundled_anatomy()?,
        "review ranges" => {
            kata_ops::ranges::ranges(&load(positional[0])?, &json_flag(&flags, "guide")?.unwrap_or_default())?
        }
        "review exposure" => exposure(&load(positional[0])?, &positional, &flags)?,
        "review depth" | "review overlay" | "review metrics" | "review relief" | "review run" | "hair review"
        | "review turnaround" => review(verb.words, &load(positional[0])?, &positional, &flags, &load)?,
        "anatomy extract" | "anatomy overlay" => anatomy(verb.words, &load(positional[0])?, &positional, &flags)?,
        "resources" => kata_ops::resources(flags.get("kind").map(String::as_str), flags.get("index").map(Path::new))?,
        "spec" => kata_ops::spec(flags.get("name").map(String::as_str))?,
        other => return Err(Failure::Usage(format!("{other} has no handler; this is a bug in kata"))),
    };
    if piped {
        eprintln!("{}", json!({"report": data}));
        return Ok(String::new());
    }
    render(&data, format)
}

fn pipes_out(verb: &Verb, positional: &[&str], flags: &BTreeMap<&str, String>) -> Result<bool, Failure> {
    let piped = verb
        .positional
        .iter()
        .position(|name| *name == "out")
        .is_some_and(|at| positional[at] == STDIO);
    if piped && flags.get("format").is_some_and(|format| format != "json") {
        return Err(Failure::Usage(format!(
            "{} with OUT - prints its report as JSON on stderr; --format must be json or omitted",
            verb.words
        )));
    }
    if piped && std::io::stdout().is_terminal() {
        return Err(Failure::Usage(format!(
            "{} would write GLB bytes to the terminal; pipe stdout into a file or another kata command",
            verb.words
        )));
    }
    Ok(piped)
}

fn part_field(tree: &PartTree, flags: &BTreeMap<&str, String>) -> Result<Value, Failure> {
    let path = flags
        .get("path")
        .ok_or_else(|| Failure::Usage("part get needs --path=PART".into()))?;
    let fields = fields(kata_ops::part(tree, path)?);
    flags.get("field").map_or_else(
        || {
            Ok(Value::Object(
                fields
                    .iter()
                    .map(|(name, value)| (name.clone(), shape(value)))
                    .collect(),
            ))
        },
        |field| {
            fields.get(field).cloned().ok_or_else(|| {
                let known: Vec<_> = fields.keys().map(String::as_str).collect();
                Failure::Usage(format!(
                    "part {path} has no field {field}; fields: {}",
                    known.join(", ")
                ))
            })
        },
    )
}

fn primitives(verb: &str, flags: &BTreeMap<&str, String>) -> Result<Value, Failure> {
    let number = |name: &str, value: &str| {
        value
            .parse::<usize>()
            .map_err(|e| Failure::Usage(format!("--{name}: {e}")))
    };
    match verb {
        "surface profile" => {
            let count = flags
                .get("count")
                .ok_or_else(|| Failure::Usage("missing --count=N".into()))?;
            Ok(json!(domain::surface::profile(
                &needed(flags, "value", verb)?,
                number("count", count)?
            )?))
        }
        "surface strip" => {
            let rows: Vec<_> = needed(flags, "rows", verb)?;
            let v: Vec<_> = needed(flags, "v", verb)?;
            let mesh = kata_ops::strip(&rows, &v)?;
            Ok(Value::Object(fields(&mesh).into_iter().collect()))
        }
        "skin merge" => {
            let joints: Vec<_> = needed(flags, "joints", verb)?;
            let weights: Vec<_> = needed(flags, "weights", verb)?;
            let (joints, weights) = domain::skin::merge_weights(&joints, &weights)?;
            Ok(json!({"joints":joints,"weights":weights}))
        }
        _ => {
            let joints: Vec<_> = needed(flags, "joints", verb)?;
            let weights: Vec<_> = needed(flags, "weights", verb)?;
            let limit = flags
                .get("limit")
                .map_or(Ok(kata_ops::INFLUENCES), |s| number("limit", s))?;
            Ok(records(&domain::skin::blend_weights(&joints, &weights, limit)?))
        }
    }
}

fn records(rows: &impl serde::Serialize) -> Value {
    let json = serde_json::to_string(rows).expect("records serialize");
    serde_json::from_str(&json).expect("records parse")
}

const MODELING: &[&str] = &[
    "sculpt select",
    "sculpt layers",
    "sculpt edit",
    "surface panels",
    "surface section",
    "surface review",
    "surface settle",
    "garment drape",
    "garment edit",
    "garment review",
    "feature recipe",
    "layer bind",
    "expression bind",
    "hair layout",
    "hair edit",
    "hair cards",
    "garment shell",
    "surface closest",
    "skin transfer",
];

fn sculpt(
    verb: &str,
    tree: &PartTree,
    path: &str,
    files: &[&str],
    flags: &BTreeMap<&str, String>,
) -> Result<Value, Failure> {
    match verb {
        "sculpt select" => Ok(json!(domain::sculpt::soft_select(
            tree,
            path,
            &needed(flags, "selection", verb)?
        )?)),
        "sculpt layers" => Ok(json!(domain::sculpt::layers(tree, path)?)),
        _ => {
            let name = flags
                .get("name")
                .ok_or_else(|| Failure::Usage("sculpt edit needs --name=LAYER".into()))?;
            let change = domain::sculpt::Change {
                brush: name_or_json(flags, "brush")?,
                selection: json_flag(flags, "selection")?,
                scale: json_flag(flags, "scale")?,
                enabled: json_flag(flags, "enabled")?,
                remove: json_flag(flags, "remove")?.unwrap_or_default(),
            };
            written(files[1], &domain::sculpt::sculpt(tree, path, name, change)?)
        }
    }
}

fn modeling(verb: &str, tree: &PartTree, files: &[&str], flags: &BTreeMap<&str, String>) -> Result<Value, Failure> {
    if verb == "feature recipe" {
        let recipe = needed(flags, "recipe", verb)?;
        let guide = json_flag(flags, "guide")?.unwrap_or_default();
        return written(files[1], &domain::face::features::apply(tree, &recipe, &guide)?);
    }
    let path = flags
        .get("path")
        .ok_or_else(|| Failure::Usage(format!("{verb} needs --path=PART")))?;
    let flag = match verb {
        "sculpt select" | "sculpt layers" | "sculpt edit" => return sculpt(verb, tree, path, files, flags),
        "surface panels" => {
            return written(
                files[1],
                &domain::surface::surface_panels(tree, path, &needed(flags, "pattern", verb)?)?,
            );
        }
        "surface section" => {
            return Ok(domain::surface::surface_section(
                tree,
                path,
                &needed(flags, "plane", verb)?,
            )?);
        }
        "surface review" => {
            return Ok(domain::surface::surface_review(
                tree,
                path,
                &needed(flags, "review", verb)?,
            )?);
        }
        "surface settle" => {
            return written(
                files[1],
                &domain::surface::surface_settle(tree, path, &needed(flags, "settings", verb)?)?,
            );
        }
        "garment drape" => {
            return written(
                files[1],
                &domain::garment::drape(tree, path, &needed(flags, "pattern", verb)?)?,
            );
        }
        "garment edit" => {
            return written(
                files[1],
                &domain::garment::edit(tree, path, &needed(flags, "edit", verb)?)?,
            );
        }
        "garment review" => {
            return Ok(domain::garment::review(tree, path, &needed(flags, "review", verb)?)?);
        }
        "expression bind" => {
            return written(
                files[1],
                &kata_ops::recipe::expression::bind(tree, path, json_flag(flags, "profile")?.as_ref())?,
            );
        }
        "layer bind" => {
            return written(
                files[1],
                &kata_ops::recipe::layer::bind(tree, path, json_flag(flags, "layer")?.as_ref())?,
            );
        }
        "hair layout" => "style",
        "hair edit" => "batch",
        "hair cards" => "group",
        "garment shell" => "shell",
        _ => {
            let points: Vec<[f32; 3]> = needed(flags, "points", verb)?;
            let region = flags.get("region").map(String::as_str);
            return if verb == "surface closest" {
                Ok(records(&kata_ops::closest_points(tree, path, &points, region)?))
            } else {
                Ok(records(&domain::skin::transfer_weights(tree, path, &points, region)?))
            };
        }
    };
    let raw: Value = needed(flags, flag, verb)?;
    let edit = match flag {
        "style" => domain::hair::layout(tree, path, &raw)?,
        "batch" => domain::hair::edit(tree, path, &raw)?,
        "group" => domain::hair::hair_cards(tree, path, &raw)?,
        _ => domain::garment::garment_shell(tree, path, &raw)?,
    };
    written(files[1], &edit)
}

fn io_failure(file: &str) -> impl FnOnce(std::io::Error) -> Failure {
    let file = file.to_owned();
    move |source| Failure::Ops(Error::Io { file, source })
}

fn write(file: &str, bytes: &[u8]) -> Result<(), Failure> {
    std::fs::write(file, bytes).map_err(io_failure(file))
}

fn emit(out: &str, bytes: &[u8]) -> Result<(), Failure> {
    if out == STDIO {
        let mut stdout = std::io::stdout().lock();
        stdout
            .write_all(bytes)
            .and_then(|()| stdout.flush())
            .map_err(io_failure(out))
    } else {
        write(out, bytes)
    }
}

fn verify(old: &PartTree, new: &PartTree, flags: &BTreeMap<&str, String>, format: &str) -> Result<String, Failure> {
    let expect = needed(flags, "expect", "model verify")?;
    let set = kata_ops::reshape::control_set(json_flag(flags, "control_set")?)?;
    let verdict = kata_ops::verify(
        old,
        new,
        &expect,
        json_flag(flags, "check")?.as_ref(),
        &set,
        json_flag(flags, "detail")?.unwrap_or_default(),
    )?;
    let output = render(&records(&verdict), format)?;
    if verdict.met {
        Ok(output)
    } else {
        Err(Failure::Unmet(output))
    }
}

fn param(
    verb: &str,
    positional: &[&str],
    flags: &BTreeMap<&str, String>,
    load: &impl Fn(&str) -> Result<PartTree, Failure>,
) -> Result<Value, Failure> {
    let template = Path::new(positional[0]);
    let poses: Vec<_> = json_flag(flags, "poses")?.unwrap_or_default();
    Ok(match verb {
        "param spec" => domain::param::spec(
            template,
            flags.get("character").map(|file| load(file)).transpose()?.as_ref(),
        )?,
        "param check" => domain::param::check(&load(positional[1])?, template, &poses)?,
        "param generate" => written(
            positional[1],
            &domain::param::generate(
                template,
                &json_flag(flags, "params")?.unwrap_or_default(),
                json_flag(flags, "detail")?.unwrap_or(true),
                &poses,
            )?,
        )?,
        "param fit" => written(
            positional[2],
            &domain::param::fit(
                &load(positional[1])?,
                template,
                json_flag(flags, "detail")?.unwrap_or(true),
                &poses,
            )?,
        )?,
        "param tune" => written(
            positional[2],
            &domain::param::tune(
                &load(positional[1])?,
                template,
                &json_flag(flags, "params")?.unwrap_or_default(),
                &json_flag(flags, "delta")?.unwrap_or_default(),
                &poses,
            )?,
        )?,
        _ => unreachable!("param verb"),
    })
}

fn review(
    words: &str,
    tree: &PartTree,
    files: &[&str],
    flags: &BTreeMap<&str, String>,
    load: &dyn Fn(&str) -> Result<PartTree, Failure>,
) -> Result<Value, Failure> {
    if words == "review turnaround" {
        let views: Option<Vec<String>> = json_flag(flags, "views")?;
        let part_map: Option<BTreeMap<String, Vec<String>>> = json_flag(flags, "part_map")?;
        let background = flags
            .get("background")
            .map(|value| {
                value
                    .parse()
                    .map_err(|_| Failure::Usage(format!("--background={value} is not 0 to 255")))
            })
            .transpose()?;
        return written_png(
            files[2],
            domain::turnaround::review(
                tree,
                &domain::turnaround::Request {
                    turnaround: Path::new(files[1]),
                    views: views.as_deref(),
                    backend: named(flags, "backend")?,
                    top: named(flags, "top")?,
                    background,
                    part_map: part_map.as_ref(),
                    part: flags.get("part").map(String::as_str),
                },
            )?,
        );
    }
    let reference = match words {
        "review depth" | "review overlay" | "review metrics" => Some(load(files[1])?),
        "review run" | "hair review" => flags.get("reference").map(|file| load(file)).transpose()?,
        _ => None,
    };
    let view: Option<Value> = flags
        .get("view")
        .map(|text| {
            if inline(text) {
                kata_ops::from_json("--view", text)
            } else {
                Ok(Value::String(text.clone()))
            }
        })
        .transpose()?;
    let views: Option<Vec<Value>> = match view {
        Some(view) => Some(vec![view]),
        None => json_flag(flags, "views")?,
    };
    let (layers, features, hide) = (
        json_flag(flags, "layers")?,
        json_flag(flags, "features")?,
        json_flag::<Vec<String>>(flags, "hide")?,
    );
    let guide = json_flag(flags, "guide")?;
    let request = kata_ops::review::Request {
        guide: guide.as_ref(),
        reference: reference.as_ref(),
        views: views.as_deref(),
        size: json_flag(flags, "size")?,
        backend: named(flags, "backend")?,
        features: features.as_ref(),
        layers: layers.as_ref(),
        scale: flags
            .get("scale")
            .map(|scale| {
                scale
                    .parse()
                    .map_err(|_| Failure::Usage(format!("--scale={scale} is not a number")))
            })
            .transpose()?,
        hide: hide.as_deref(),
    };
    Ok(match words {
        "hair review" => written_png(
            files[1],
            domain::hair::review::review(
                tree,
                flags
                    .get("path")
                    .ok_or_else(|| Failure::Usage("hair review needs --path=PART".into()))?,
                flags.get("mode").map_or("color", String::as_str),
                &request,
            )?,
        )?,
        "review depth" => written_png(files[2], kata_ops::review::depth(tree, &request)?)?,
        "review overlay" => written_png(files[2], kata_ops::review::overlay(tree, &request)?)?,
        "review metrics" => kata_ops::review::metrics(tree, &request)?,
        "review relief" => {
            write(files[1], &kata_ops::review::relief(tree, &request)?)?;
            Value::Null
        }
        _ => written_png(files[1], kata_ops::review::review(tree, &request)?)?,
    })
}

fn exposure(tree: &PartTree, files: &[&str], flags: &BTreeMap<&str, String>) -> Result<Value, Failure> {
    let views: Option<Vec<Value>> = json_flag(flags, "views")?;
    let rules = json_flag(flags, "rules")?;
    let poses: Option<Vec<kata_ops::Pose>> = json_flag(flags, "poses")?;
    let hide: Option<Vec<String>> = json_flag(flags, "hide")?;
    written_png(
        files[1],
        domain::garment::expose::review(
            tree,
            &domain::garment::expose::Request {
                views: views.as_deref(),
                size: json_flag(flags, "size")?,
                backend: named(flags, "backend")?,
                rules: rules.as_ref(),
                poses: poses.as_deref(),
                hide: hide.as_deref(),
            },
        )?,
    )
}

fn written_png(file: &str, (png, data): (Vec<u8>, Value)) -> Result<Value, Failure> {
    write(file, &png)?;
    Ok(data)
}

fn anatomy(words: &str, tree: &PartTree, files: &[&str], flags: &BTreeMap<&str, String>) -> Result<Value, Failure> {
    let standard = kata_ops::measure::anatomy_standard(json_flag(flags, "standard")?)?;
    if words == "anatomy extract" {
        let parts: Option<Vec<String>> = json_flag(flags, "parts")?;
        let target = flags.get("target").map_or("head", String::as_str);
        let hints = json_flag(flags, "hints")?.unwrap_or_default();
        return Ok(json!(kata_ops::measure::extract(
            tree, target, parts, &hints, &standard
        )?));
    }
    let report = needed(flags, "report", words)?;
    let views: Option<Vec<Value>> = json_flag(flags, "views")?;
    let views = views
        .map(|views| views.iter().map(kata_ops::recipe_arg).collect::<Result<Vec<_>, _>>())
        .transpose()?;
    let request = domain::anatomy::Overlay {
        views: views.as_deref(),
        size: json_flag(flags, "size")?,
        backend: named(flags, "backend")?,
    };
    let (png, data) = domain::anatomy::overlay(tree, &report, &request, &standard)?;
    write(files[1], &png)?;
    Ok(data)
}

fn face(words: &str, tree: &PartTree, files: &[&str], flags: &BTreeMap<&str, String>) -> Result<Value, Failure> {
    let rig = kata_ops::measure::face_rig(json_flag(flags, "rig")?)?;
    let size = json_flag(flags, "size")?;
    let backend = named(flags, "backend")?;
    let recipe = |text: &str| {
        if inline(text) {
            kata_ops::from_json("--view", text)
        } else {
            kata_ops::recipe(text)
        }
    };
    match words {
        "face measure" => Ok(domain::face::measure(
            tree,
            json_flag(flags, "expressions")?.as_ref(),
            &rig,
        )?),
        "face sheet" => {
            let views: Option<Vec<Value>> = json_flag(flags, "views")?;
            let views = views
                .map(|views| {
                    views
                        .iter()
                        .map(|view| view.as_str().map_or_else(|| recipe(&view.to_string()), recipe))
                        .collect::<Result<Vec<_>, _>>()
                })
                .transpose()?;
            let edits: Vec<BTreeMap<String, f64>> = json_flag(flags, "edits")?.unwrap_or_else(|| vec![BTreeMap::new()]);
            let set = kata_ops::reshape::control_set(json_flag(flags, "control_set")?)?;
            let request = domain::face::Sheet {
                edits: &edits,
                set: &set,
                rows: json_flag(flags, "rows")?,
                views: views.as_deref(),
                size,
                backend,
            };
            let (png, cells) = domain::face::sheet(tree, &request, &rig)?;
            write(files[1], &png)?;
            Ok(cells)
        }
        _ => {
            let reference: BTreeMap<String, [f32; 2]> = needed(flags, "reference", words)?;
            let image = flags
                .get("image")
                .map(|file| {
                    std::fs::read(file).map_err(|source| Error::Io {
                        file: file.clone(),
                        source,
                    })
                })
                .transpose()?;
            let request = domain::face::Comparison {
                reference: &reference,
                view: flags.get("view").map(|view| recipe(view)).transpose()?,
                expression: flags.get("expression").map(String::as_str),
                image: image.as_deref(),
                size,
                backend,
            };
            let (png, report) = domain::face::compare(tree, &request, &rig)?;
            match (png, flags.get("png")) {
                (Some(png), Some(file)) => write(file, &png)?,
                (None, Some(_)) => {
                    return Err(Failure::Usage(
                        "--png needs --image, the reference to draw beside".into(),
                    ));
                }
                _ => {}
            }
            Ok(report)
        }
    }
}

fn deform(words: &str, tree: &PartTree, files: &[&str], flags: &BTreeMap<&str, String>) -> Result<Value, Failure> {
    let set = kata_ops::reshape::control_set(json_flag(flags, "control_set")?)?;
    let field: Option<kata_ops::reshape::FieldSpec> = json_flag(flags, "field")?;
    let controls: Option<BTreeMap<String, f64>> = json_flag(flags, "controls")?;
    let mapping: Option<kata_model::Mapping> = json_flag(flags, "mapping")?;
    let request = kata_ops::reshape::Request {
        field: field.as_ref(),
        controls: controls.as_ref(),
        mapping: mapping.as_ref(),
        ..kata_ops::reshape::Request::default()
    };
    if words == "deform displace" {
        let points: Vec<[f32; 3]> = needed(flags, "points", words)?;
        let path = flags.get("path").map(String::as_str);
        return Ok(json!(kata_ops::reshape::displace(tree, &points, &request, path, &set)?));
    }
    let displacements: Option<kata_ops::reshape::Displacements> = json_flag(flags, "displacements")?;
    let request = kata_ops::reshape::Request {
        displacements: displacements.as_ref(),
        transport: named(flags, "transport")?,
        ..request
    };
    written(files[1], &kata_ops::reshape::deform(tree, &request, &set)?)
}

fn written(out: &str, edit: &kata_ops::Edit) -> Result<Value, Failure> {
    emit(out, &kata_ops::glb(&edit.value)?)?;
    Ok(json!(edit.receipt))
}

fn refit(
    words: &str,
    tree: &PartTree,
    out: &str,
    flags: &BTreeMap<&str, String>,
    load: &dyn Fn(&str) -> Result<PartTree, Failure>,
) -> Result<Value, Failure> {
    let flag = |name: &str| {
        flags
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| Failure::Usage(format!("{words} needs --{name}=VALUE")))
    };
    let region = flags.get("region").map(String::as_str);
    let edit = match words {
        "surface attach" => domain::surface::attach(tree, flag("path")?, flag("surface")?, region)?,
        "surface follow" => domain::surface::follow(tree, flag("path")?, &load(flag("was")?)?)?,
        _ => {
            let clearance = json_flag(flags, "clearance")?
                .ok_or_else(|| Failure::Usage(format!("{words} needs --clearance=METERS")))?;
            domain::surface::clearance(tree, flag("path")?, flag("surface")?, &clearance, region)?
        }
    };
    written(out, &edit)
}

fn export(tree: &PartTree, out: &str, flags: &BTreeMap<&str, String>) -> Result<Value, Failure> {
    let flag = |name: &str| {
        flags
            .get(name)
            .ok_or_else(|| Failure::Usage(format!("model export needs --{name}=VALUE")))
    };
    let read = |file: &String| std::fs::read_to_string(file).map_err(io_failure(file));
    let meta = flags.get("meta").map(read).transpose()?;
    let mapping = flags.get("mapping").map(read).transpose()?;
    let (bytes, receipt) = kata_ops::export_receipt(tree, flag("profile")?, mapping.as_deref(), meta.as_deref())?;
    emit(out, &bytes)?;
    if flags.get("format").is_some_and(|format| format != "json") {
        return Ok(receipt.extras["manifest"].clone());
    }
    Ok(json!(receipt))
}

fn standardize(
    words: &str,
    tree: &PartTree,
    positional: &[&str],
    flags: &BTreeMap<&str, String>,
) -> Result<Value, Failure> {
    if words == "model mapping" {
        return Ok(json!(tree.mapping));
    }
    let out = positional[1];
    let rest = json_flag::<bool>(flags, "rest")?.unwrap_or(true);
    written(
        out,
        &kata_ops::annotate(tree, flags.get("source").map(String::as_str), rest)?,
    )
}

fn pose(words: &str, tree: &PartTree, out: &str, flags: &BTreeMap<&str, String>) -> Result<Value, Failure> {
    let pose = needed(flags, "pose", words)?;
    let mapping = json_flag(flags, "mapping")?;
    let posed = if words == "model pose" {
        kata_ops::pose_edit(tree, &pose, mapping.as_ref())?
    } else {
        kata_ops::bake_rest_pose_edit(tree, &pose, mapping.as_ref())?
    };
    written(out, &posed)
}

fn view(
    tree: PartTree,
    out: &str,
    flags: &BTreeMap<&str, String>,
    load: impl FnOnce(&str) -> Result<PartTree, Failure>,
) -> Result<Value, Failure> {
    let overrides = kata_ops::Overrides {
        part: flags.get("part").cloned(),
        at: json_flag(flags, "at")?,
        radius: json_flag(flags, "radius")?,
        isolate: json_flag(flags, "isolate")?,
        size: json_flag(flags, "size")?,
        crop: json_flag(flags, "crop")?,
        backend: named(flags, "backend")?,
        mapping: json_flag(flags, "mapping")?,
        lighting: name_or_json(flags, "lighting")?,
        shading: shading_flag(flags)?,
    };
    let channel = flags
        .get("channel")
        .map_or("color", String::as_str)
        .parse::<kata_ops::Channel>()
        .map_err(|error| Failure::Usage(error.to_string()))?;
    let recipe = recipe_flag(flags)?
        .ok_or_else(|| Failure::Usage("view render needs --recipe=NAME, FILE or inline JSON".into()))?;
    let pose = json_flag(flags, "pose")?;
    let frame = kata_ops::Frame {
        render: kata_ops::render_recipe(&tree, recipe, &overrides, pose.as_ref())?,
        tree,
        overrides,
        pose,
        channels: vec![channel],
    };
    let render = &frame.render;
    let mut summary = json!(render.summary());
    let pixels: Vec<_> = json_flag(flags, "pixels")?.unwrap_or_default();
    let rect = json_flag(flags, "rect")?;
    let mask: Option<Vec<Vec<bool>>> = json_flag(flags, "mask")?;
    let [w, h] = render.size.map(|n| n as usize);
    if mask
        .as_ref()
        .is_some_and(|rows| rows.len() != h || rows.iter().any(|row| row.len() != w))
    {
        return Err(Failure::Usage(format!("give mask shape [{h},{w}]")));
    }
    let mask = mask.map(|rows| rows.into_iter().flatten().collect::<Vec<_>>());
    let area = domain::view::pick::Area {
        rect,
        mask: mask.as_deref(),
    };
    if ["behind", "mask", "delta"].iter().any(|&key| flags.contains_key(key)) {
        let query = domain::view::pick::Query {
            pixels: &pixels,
            area,
            behind: json_flag(flags, "behind")?.unwrap_or(3),
            delta: json_flag(flags, "delta")?,
        };
        summary["explain"] = domain::view::pick::explain(&frame, &query)?;
    } else if flags.contains_key("pixels") || flags.contains_key("rect") {
        summary["pick"] = domain::view::pick::pick(render, &pixels, rect)?;
    }
    let candidate;
    let output = if let Some(file) = flags.get("compare") {
        let (after, report) = domain::view::pick::preview(&frame, &load(file)?, area)?;
        summary["preview"] = report;
        summary["candidate"] = json!(after.summary());
        candidate = after;
        &candidate
    } else {
        render
    };
    write(out, &output.png(channel).map_err(Error::from)?)?;
    Ok(summary)
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Variant {
    label: String,
    file: String,
    #[serde(default)]
    recipe: Option<Value>,
}

fn video(
    load: &dyn Fn(&str) -> Result<PartTree, Failure>,
    positional: &[&str],
    flags: &BTreeMap<&str, String>,
    head: bool,
) -> Result<Value, Failure> {
    if positional[1] == STDIO {
        return Err(Failure::Usage(
            "video output writes a file; give a path for MP4, not -".into(),
        ));
    }
    let variants: Vec<Variant> = json_flag(flags, "variants")?.unwrap_or_default();
    let stem = Path::new(positional[0])
        .file_stem()
        .map_or_else(String::new, |stem| stem.to_string_lossy().into_owned());
    let trees = std::iter::once((stem, positional[0], None))
        .chain(
            variants
                .iter()
                .map(|variant| (variant.label.clone(), variant.file.as_str(), variant.recipe.as_ref())),
        )
        .map(|(label, file, recipe)| {
            let recipe = recipe.map(kata_ops::recipe_arg).transpose()?;
            Ok((label, load(file)?, recipe))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let cells: Vec<_> = trees
        .iter()
        .map(|(label, tree, recipe)| domain::view::video::Cell {
            label: label.clone(),
            tree,
            recipe: recipe.clone(),
        })
        .collect();
    let sequence = if head {
        domain::view::video::Sequence::Head(json_flag(flags, "orbit")?.unwrap_or_default())
    } else {
        json_flag(flags, "sequence")?
            .ok_or_else(|| Failure::Usage("view video needs --sequence=FILE or inline JSON".into()))?
    };
    let options = domain::view::video::Options {
        recipe: recipe_flag(flags)?,
        fps: json_flag(flags, "fps")?,
        size: json_flag(flags, "size")?,
        backend: named(flags, "backend")?,
        mapping: json_flag(flags, "mapping")?,
        channel: flags
            .get("channel")
            .map(|name| name.parse::<kata_ops::Channel>())
            .transpose()
            .map_err(|error| Failure::Usage(error.to_string()))?,
        label: json_flag(flags, "label")?,
        columns: json_flag(flags, "columns")?,
    };
    Ok(json!(domain::view::video::render_video(
        &cells,
        &sequence,
        &options,
        Path::new(positional[1])
    )?))
}

fn check(
    tree: &PartTree,
    flags: &BTreeMap<&str, String>,
    format: &str,
    load: &dyn Fn(&str) -> Result<PartTree, Failure>,
) -> Result<String, Failure> {
    let given = flags.get("baseline").map(String::as_str);
    let (earlier, earlier_report) = if given.is_some_and(|text| {
        inline(text)
            || Path::new(text)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
    }) {
        (None, json_flag(flags, "baseline")?)
    } else {
        (given.map(load).transpose()?, None)
    };
    let baseline = earlier
        .as_ref()
        .map(domain::check::Baseline::Character)
        .or_else(|| earlier_report.as_ref().map(domain::check::Baseline::Report));
    let report = domain::check::check(
        tree,
        json_flag(flags, "poses")?.as_ref(),
        json_flag(flags, "mapping")?.as_ref(),
        json_flag(flags, "relations")?.as_ref(),
        json_flag(flags, "touch")?,
        baseline,
        domain::check::Show {
            top: json_flag(flags, "top")?,
            detail: json_flag(flags, "detail")?.unwrap_or_default(),
        },
    )?;
    reported(&report, format)
}

fn triaged(tree: &PartTree, report: &str, flags: &BTreeMap<&str, String>, format: &str) -> Result<String, Failure> {
    let report = std::fs::read_to_string(report).map_err(|source| Error::Io {
        file: report.to_owned(),
        source,
    })?;
    let (poses, mapping, views) = (
        json_flag(flags, "poses")?,
        json_flag(flags, "mapping")?,
        json_flag::<Vec<String>>(flags, "views")?,
    );
    let request = domain::check::triage::Request {
        poses: poses.as_ref(),
        mapping: mapping.as_ref(),
        views: views.as_deref(),
        top: json_flag(flags, "top")?,
        backend: named(flags, "backend")?,
    };
    reported(
        &domain::check::triage::triage(tree, &kata_ops::from_json("report", &report)?, &request)?,
        format,
    )
}

fn reported(report: &kata_ops::CheckReport, format: &str) -> Result<String, Failure> {
    let data = match format {
        "json" => records(report),
        _ if report.findings.is_empty() => {
            records(&report.issues.iter().map(kata_ops::CheckIssue::row).collect::<Vec<_>>())
        }
        _ => records(
            &report
                .findings
                .iter()
                .map(kata_ops::CheckFinding::row)
                .collect::<Vec<_>>(),
        ),
    };
    let output = render(&data, format)?;
    let worse = report
        .delta
        .as_ref()
        .map_or(report.problems > 0, |delta| delta.increased > 0);
    if worse { Err(Failure::Found(output)) } else { Ok(output) }
}

fn edit_skeleton(
    words: &str,
    tree: &PartTree,
    out: &str,
    flags: &BTreeMap<&str, String>,
    load: &dyn Fn(&str) -> Result<PartTree, Failure>,
) -> Result<Value, Failure> {
    let edit = match words {
        "skeleton refit" => domain::rig::rig_refit(tree, &needed(flags, "anchors", words)?)?,
        "skeleton prune" => domain::rig::prune_joints_edit(tree, &needed::<Vec<String>>(flags, "keep", words)?)?,
        "skeleton rename" => domain::rig::rename_joints_edit(tree, &needed(flags, "names", words)?)?,
        "skeleton append" => {
            let parent = flags
                .get("parent")
                .ok_or_else(|| Failure::Usage("missing --parent=JOINT".into()))?;
            let chains: Vec<_> = needed(flags, "chains", words)?;
            domain::rig::append_chains_edit(tree, parent, &chains)?
        }
        _ => {
            let target = flags
                .get("skeleton")
                .ok_or_else(|| Failure::Usage(format!("{words} needs --skeleton=GLB")))?;
            let skeleton = load(target)?.skeleton.ok_or_else(|| {
                Failure::Usage(format!("--skeleton={target} has no skeleton; give a GLB with a skin"))
            })?;
            domain::rig::retarget_edit(tree, &skeleton, json_flag(flags, "joints")?.as_ref())?
        }
    };
    let moves = edit.receipt.extras.get("moves").cloned();
    let receipt = written(out, &edit)?;
    match moves {
        Some(Value::Object(moves)) if flags.get("format").is_some_and(|format| format != "json") => Ok(moves
            .into_iter()
            .map(|(joint, to)| json!({"joint": joint, "to": to}))
            .collect()),
        _ => Ok(receipt),
    }
}

fn recipe_flag(flags: &BTreeMap<&str, String>) -> Result<Option<kata_ops::Recipe>, Failure> {
    let Some(text) = flags.get("recipe") else {
        return Ok(None);
    };
    let recipe = if inline(text) || Path::new(text).is_file() {
        kata_ops::recipe_arg(&json_flag(flags, "recipe")?.expect("the flag is set"))?
    } else {
        kata_ops::recipe(text)?
    };
    Ok(Some(recipe))
}

/// A built-in program by name, or a manifest file whose source sits beside it.
fn shading_flag(flags: &BTreeMap<&str, String>) -> Result<Option<kata_ops::ShadingChoice>, Failure> {
    let Some(text) = flags.get("shading") else {
        return Ok(None);
    };
    if !Path::new(text).is_file() {
        return Ok(Some(kata_ops::ShadingChoice::Named(text.clone())));
    }
    let program = domain::shading::load_file(Path::new(text))?;
    Ok(Some(kata_ops::from_json(
        "--shading",
        &json!({"manifest": program.manifest, "source": program.source}).to_string(),
    )?))
}

/// A name, or a value inline or in a file.
fn name_or_json<T: DeserializeOwned>(flags: &BTreeMap<&str, String>, flag: &str) -> Result<Option<T>, Failure> {
    match flags.get(flag) {
        Some(text) if !inline(text) && !Path::new(text).is_file() => Ok(Some(kata_ops::from_json(
            &format!("--{flag}"),
            &json!(text).to_string(),
        )?)),
        _ => json_flag(flags, flag),
    }
}

/// Inline when it looks like JSON (an object, array, string or scalar), else a file.
fn inline(text: &str) -> bool {
    serde_json::from_str::<Value>(text).is_ok() || text.trim_start().starts_with(['{', '['])
}

fn json_flag<T: DeserializeOwned>(flags: &BTreeMap<&str, String>, flag: &str) -> Result<Option<T>, Failure> {
    let Some(text) = flags.get(flag) else { return Ok(None) };
    if inline(text) {
        return Ok(Some(kata_ops::from_json(&format!("--{flag}"), text)?));
    }
    let content = std::fs::read_to_string(text).map_err(|source| Error::Io {
        file: text.clone(),
        source,
    })?;
    Ok(Some(kata_ops::from_json(&format!("--{flag}={text}"), &content)?))
}

fn named<T: DeserializeOwned>(flags: &BTreeMap<&str, String>, flag: &str) -> Result<Option<T>, Failure> {
    flags
        .get(flag)
        .map(|name| Ok(kata_ops::from_name(&format!("--{flag}"), name)?))
        .transpose()
}

fn needed<T: DeserializeOwned>(flags: &BTreeMap<&str, String>, flag: &str, verb: &str) -> Result<T, Failure> {
    json_flag(flags, flag)?.ok_or_else(|| Failure::Usage(format!("{verb} needs --{flag}=FILE")))
}

fn skeleton(tree: &PartTree) -> Value {
    let Some(skeleton) = &tree.skeleton else {
        return json!([]);
    };
    (0..skeleton.names.len())
        .map(|joint| {
            json!({
                "name": skeleton.names[joint],
                "parent": usize::try_from(skeleton.parents[joint]).ok().map(|parent| &skeleton.names[parent]),
                "translation": skeleton.translations[joint],
                "rotation": skeleton.rotations[joint],
                "scale": skeleton.scales[joint],
                "inverse_bind": skeleton.inverse_binds[joint],
            })
        })
        .collect()
}

fn summary(path: &str, mesh: &Mesh) -> Value {
    json!({
        "path": path,
        "vertices": mesh.positions.len(),
        "faces": mesh.indices.len(),
        "skinned": mesh.joints.is_some(),
        "morphs": mesh.morphs.len(),
    })
}

fn fields(mesh: &Mesh) -> BTreeMap<String, Value> {
    mesh.fields()
        .into_iter()
        .map(|(name, field)| (name, field.json()))
        .collect()
}

fn shape(value: &Value) -> Value {
    match value {
        Value::Array(rows) => match rows.first() {
            Some(Value::Array(row)) => json!([rows.len(), row.len()]),
            _ => json!([rows.len()]),
        },
        _ => json!([]),
    }
}

fn conform(tree: &PartTree, flags: &BTreeMap<&str, String>, format: &str) -> Result<String, Failure> {
    let profile = flags
        .get("profile")
        .ok_or_else(|| Failure::Usage("check conform needs --profile=NAME (check standard lists them)".into()))?;
    let report = kata_ops::measure::conform(tree, profile, json_flag(flags, "mapping")?.as_ref())?;
    let data = if format == "json" {
        records(&report)
    } else {
        records(&report.items.iter().map(kata_ops::ConformItem::row).collect::<Vec<_>>())
    };
    render(&data, format)
}

fn render(data: &Value, format: &str) -> Result<String, Failure> {
    let rows = || {
        data.as_array().ok_or_else(|| {
            Failure::Usage(format!(
                "--format={format} prints a list, and this result is one object; use --format=json"
            ))
        })
    };
    let cell = |value: &Value| value.as_str().map_or_else(|| value.to_string(), str::to_owned);
    let line = |values: Vec<String>, separator: &str| values.join(separator) + "\n";
    let delimited = |separator: &str| -> Result<String, Failure> {
        let rows = rows()?;
        let header = rows
            .first()
            .and_then(Value::as_object)
            .map(|first| line(first.keys().cloned().collect(), separator));
        let body = rows.iter().map(|row| match row {
            Value::Array(items) => line(items.iter().map(cell).collect(), separator),
            Value::Object(record) => line(record.values().map(cell).collect(), separator),
            scalar => line(vec![cell(scalar)], separator),
        });
        Ok(header.into_iter().chain(body).collect())
    };
    match format {
        "json" if std::io::stdout().is_terminal() => Ok(format!("{data:#}\n")),
        "json" => Ok(format!("{data}\n")),
        "jsonl" => Ok(rows()?.iter().map(|row| row.to_string() + "\n").collect()),
        "csv" => delimited(","),
        "tsv" => delimited("\t"),
        other => Err(Failure::Usage(format!(
            "unknown format {other}; use json, jsonl, csv or tsv"
        ))),
    }
}

fn param_help(verb: &Verb, name: &str) -> String {
    let from_ops = ops()
        .filter(|op| verb.ops.contains(&op.name) || op.name == "load")
        .flat_map(|op| op.params)
        .find(|param| param.name == name)
        .map(|param| {
            let unit = param.unit.map_or_else(String::new, |unit| format!("; {unit}"));
            let help = format!("({}{unit}) {}", param.ty, param.help);
            param.defaults.as_ref().map_or_else(
                || help.clone(),
                |defaults| format!("{help} Defaults: {}", json!(defaults)),
            )
        });
    from_ops.unwrap_or_else(|| {
        CLI_PARAMS
            .iter()
            .find(|(param, _)| *param == name)
            .map_or_else(String::new, |(_, help)| (*help).to_owned())
    })
}

fn usage(verb: &Verb) -> String {
    let positional = verb.positional.iter().map(|name| name.to_uppercase());
    let flags = flags_of(verb).into_iter().map(|name| format!("[--{name}=…]"));
    positional.chain(flags).collect::<Vec<_>>().join(" ")
}

fn verb_help(verb: &Verb) -> String {
    let summary = ops().find(|op| verb.ops.first() == Some(&op.name)).map_or(
        "Print the coordinate convention and every op's parameters, as JSON",
        |op| op.summary,
    );
    let flags = flags_of(verb);
    let params = verb
        .positional
        .iter()
        .chain(&flags)
        .map(|name| format!("  {name}: {}\n", param_help(verb, name)));
    format!(
        "kata {} {}\n{summary}\n{}",
        verb.words,
        usage(verb),
        params.collect::<String>()
    )
}

fn help(args: &[String]) -> String {
    let asked = args
        .iter()
        .filter(|arg| !arg.starts_with('-') && *arg != "help")
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    if let Some(verb) = VERBS.iter().find(|verb| !asked.is_empty() && verb.words == asked) {
        return verb_help(verb);
    }
    let verbs: String = VERBS.iter().map(verb_help).collect::<Vec<_>>().join("\n");
    format!(
        "kata <resource> <verb> [ARGS] [--name=value]...\n\
         stdout is data only (JSON; --format=jsonl|csv|tsv for lists); errors are one JSON object on stderr.\n\
         Loading also prints {{\"default\"}} and {{\"loss\"}} lines on stderr for defaults used and data not kept.\n\
         FILE may be - for stdin; an OUT that is a GLB may be - for stdout, which then holds only the bytes (an error on a terminal) and the JSON the verb would have printed goes to stderr as {{\"report\": ...}}, so verbs chain with pipes. Nothing is kept between calls.\n\n{verbs}\n{EXIT_CODES}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::{CLI_PARAMS, FILE_ARGS, VERBS, flags_of, import_flags, ops};

    fn cli_only(name: &str) -> bool {
        CLI_PARAMS.iter().any(|(param, _)| *param == name)
    }

    #[test]
    fn every_verb_names_ops_and_flags_from_the_contract() {
        let mut gaps = Vec::new();
        for verb in VERBS {
            let ops: Vec<_> = ops().filter(|op| verb.ops.contains(&op.name)).collect();
            if ops.len() != verb.ops.len() {
                gaps.push(format!(
                    "kata {} names ops {:?} the contract lacks",
                    verb.words, verb.ops
                ));
            }
            for flag in flags_of(verb) {
                let declared = ops.iter().flat_map(|op| op.params).any(|param| param.name == flag);
                if !declared && !cli_only(flag) && !import_flags(verb).contains(&flag) {
                    gaps.push(format!("kata {} --{flag} is in no op's contract", verb.words));
                }
            }
        }
        assert!(gaps.is_empty(), "{}", gaps.join("\n"));
    }

    #[test]
    fn every_parameter_of_a_verbs_op_reaches_the_command_line() {
        let mut gaps = Vec::new();
        for verb in VERBS {
            let Some(op) = ops().find(|op| verb.ops.first() == Some(&op.name)) else {
                continue;
            };
            let flags = flags_of(verb);
            let reads = verb.positional.iter().any(|name| FILE_ARGS.contains(name));
            for param in op.params {
                let reached = flags.contains(&param.name)
                    || verb.positional.contains(&param.name)
                    || (param.name == "character" && reads)
                    || (param.name == "channels" && flags.contains(&"channel"))
                    || (param.name == "out" && verb.positional.contains(&"mp4"))
                    || (param.name == "source" && verb.positional.contains(&"manifest"));
                if !reached {
                    gaps.push(format!("{}.{} has no flag in kata {}", op.name, param.name, verb.words));
                }
            }
        }
        assert!(gaps.is_empty(), "{}", gaps.join("\n"));
    }
}
