//! Handlers of the core ops, and argument readers the domains share.

use kata_model::Mapping;
use kata_view::{Backend, Recipe};
use serde_json::Value;

use crate::{Args, Error, Out, Pose, from_name, recipe_arg};

type Run = Result<Out, Error>;

/// An error the front end reports as data, whatever its kind.
pub fn as_problem(error: &Error) -> Error {
    Error::Problem(Box::new(error.problem()))
}

pub fn backend(args: &Args<'_>) -> Result<Option<Backend>, Error> {
    args.str_opt("backend")?
        .map(|name| from_name("backend", name))
        .transpose()
}

pub fn recipe(args: &Args<'_>, name: &str) -> Result<Recipe, Error> {
    recipe_arg(&args.json::<Value>(name)?)
}

pub fn recipe_opt(args: &Args<'_>, name: &str) -> Result<Option<Recipe>, Error> {
    args.json_opt::<Value>(name)?.as_ref().map(recipe_arg).transpose()
}

pub fn recipes(args: &Args<'_>, name: &str) -> Result<Option<Vec<Recipe>>, Error> {
    args.json_opt::<Vec<Value>>(name)?
        .map(|views| views.iter().map(recipe_arg).collect())
        .transpose()
}

pub fn resources(args: &Args<'_>) -> Run {
    crate::resources(args.str_opt("kind")?, args.file_opt("index")?)
        .map(|listed| Out::json(&listed))
        .map_err(|error| as_problem(&error))
}

pub fn range_guide(args: &Args<'_>) -> Run {
    let guide = args.json_opt("guide")?.unwrap_or_default();
    crate::ranges::ranges(args.character("character")?, &guide).map(|data| Out::json(&data))
}

pub fn review_depth(args: &Args<'_>) -> Run {
    let review = crate::review::Arguments::read(args)?;
    crate::review::depth(
        args.character("character")?,
        &review.request(Some(args.character("reference")?)),
    )
    .map(Out::picture)
}

pub fn review_overlay(args: &Args<'_>) -> Run {
    let review = crate::review::Arguments::read(args)?;
    crate::review::overlay(
        args.character("character")?,
        &review.request(Some(args.character("reference")?)),
    )
    .map(Out::picture)
}

pub fn review_metrics(args: &Args<'_>) -> Run {
    let review = crate::review::Arguments::read(args)?;
    crate::review::metrics(
        args.character("character")?,
        &review.request(Some(args.character("reference")?)),
    )
    .map(|data| Out::json(&data))
}

pub fn review_relief(args: &Args<'_>) -> Run {
    let review = crate::review::Arguments::read(args)?;
    crate::review::relief(args.character("character")?, &review.request(None)).map(Out::Bytes)
}

pub fn review(args: &Args<'_>) -> Run {
    let guide = args.json_opt("guide")?;
    let review = crate::review::Arguments::read(args)?;
    let request = crate::review::Request {
        guide: guide.as_ref(),
        ..review.request(args.character_opt("reference")?)
    };
    crate::review::review(args.character("character")?, &request).map(Out::picture)
}

pub fn review_exposure(args: &Args<'_>) -> Run {
    let views: Option<Vec<Value>> = args.json_opt("views")?;
    let hide: Option<Vec<String>> = args.json_opt("hide")?;
    let rules = args.json_opt("rules")?;
    let poses: Option<Vec<Pose>> = args.json_opt("poses")?;
    let request = crate::review::expose::Request {
        views: views.as_deref(),
        size: args.json_opt("size")?,
        backend: backend(args)?,
        rules: rules.as_ref(),
        poses: poses.as_deref(),
        hide: hide.as_deref(),
    };
    crate::review::expose::review(args.character("character")?, &request).map(Out::picture)
}

pub fn review_turnaround(args: &Args<'_>) -> Run {
    let views: Option<Vec<String>> = args.json_opt("views")?;
    let part_map = args.json_opt("part_map")?;
    let request = crate::turnaround::Request {
        turnaround: args.file("turnaround")?,
        views: views.as_deref(),
        backend: backend(args)?,
        top: args.str_opt("top")?.map(|name| from_name("top", name)).transpose()?,
        background: args.json_opt("background")?,
        part_map: part_map.as_ref(),
        part: args.str_opt("part")?,
    };
    crate::turnaround::review(args.character("character")?, &request).map(Out::picture)
}

pub fn verify(args: &Args<'_>) -> Run {
    let check: Option<crate::CheckReport> = args.json_opt("check")?;
    let set = crate::deform::control_set(args.json_opt("control_set")?)?;
    crate::verify(
        args.character("old")?,
        args.character("new")?,
        &args.json("expect")?,
        check.as_ref(),
        &set,
        args.json("detail")?,
    )
    .map(|verdict| Out::json(&verdict))
}

pub fn load(args: &Args<'_>) -> Run {
    let options = crate::ImportOptions {
        mmd_unit_meters: args.json_opt("mmd_unit_meters")?.unwrap_or(crate::MMD_UNIT_METERS),
    };
    let (tree, report) = crate::load_with(args.file("file")?, options)?;
    Ok(Out::Tuple(vec![Out::Character(Box::new(tree)), Out::Report(report)]))
}

pub fn annotate(args: &Args<'_>) -> Run {
    crate::edits::annotate(
        args.character("character")?,
        args.str_opt("source")?,
        args.json("rest")?,
    )
    .map(Out::edit)
}

pub fn part_path(args: &Args<'_>) -> Run {
    crate::part_path(args.str("name")?).map(|path| Out::Str(path.into()))
}

pub fn export(args: &Args<'_>) -> Run {
    let mapping = args.text_opt("mapping")?;
    let meta = args.text_opt("meta")?;
    let (bytes, receipt) = crate::edits::export(
        args.character("character")?,
        args.str("profile")?,
        mapping.as_deref(),
        meta.as_deref(),
    )?;
    Ok(Out::Tuple(vec![Out::Bytes(bytes), Out::Receipt(Box::new(receipt))]))
}

pub fn pose(args: &Args<'_>) -> Run {
    let mapping: Option<Mapping> = args.json_opt("mapping")?;
    crate::edits::pose(args.character("character")?, &args.json("pose")?, mapping.as_ref()).map(Out::edit)
}

pub fn bake_rest_pose(args: &Args<'_>) -> Run {
    let mapping: Option<Mapping> = args.json_opt("mapping")?;
    crate::edits::bake_rest_pose(args.character("character")?, &args.json("pose")?, mapping.as_ref()).map(Out::edit)
}

pub fn evaluate(args: &Args<'_>) -> Run {
    let positions = crate::evaluate(args.character("character")?);
    Ok(Out::Map(
        positions
            .iter()
            .map(|(path, rows)| (path.to_string(), Out::rows(rows)))
            .collect(),
    ))
}

pub fn world_matrices(args: &Args<'_>) -> Run {
    let matrices = crate::world_matrices(args.character("character")?);
    Ok(Out::F32(crate::Array {
        values: matrices.as_flattened().as_flattened().to_vec(),
        shape: vec![matrices.len(), 4, 4],
    }))
}

pub fn diff(args: &Args<'_>) -> Run {
    Ok(Out::Diff(crate::diff(args.character("old")?, args.character("new")?)))
}

pub fn u32_rows<const N: usize>(rows: &[[u32; N]]) -> Out {
    Out::U32(crate::Array {
        values: rows.as_flattened().to_vec(),
        shape: vec![rows.len(), N],
    })
}

pub fn u32_vector(values: Vec<u32>) -> Out {
    let shape = vec![values.len()];
    Out::U32(crate::Array { values, shape })
}

pub fn skin((joints, weights): &crate::Skin) -> Out {
    Out::Tuple(vec![
        Out::U16(crate::Array {
            values: joints.as_flattened().to_vec(),
            shape: vec![joints.len(), 4],
        }),
        Out::rows(weights),
    ])
}

pub fn weight_columns(rows: &[crate::Weights]) -> Out {
    let joints: Vec<[u16; 4]> = rows.iter().map(|row| row.joints).collect();
    let weights: Vec<[f32; 4]> = rows.iter().map(|row| row.weights).collect();
    Out::Map(vec![
        (
            "joints".to_owned(),
            Out::U16(crate::Array {
                values: joints.as_flattened().to_vec(),
                shape: vec![joints.len(), 4],
            }),
        ),
        ("weights".to_owned(), Out::rows(&weights)),
        (
            "dropped".to_owned(),
            Out::vector(rows.iter().map(|row| row.dropped).collect()),
        ),
    ])
}

/// The size, backend and mapping a shading sheet or sweep renders with.
pub fn overrides(args: &Args<'_>) -> Result<crate::Overrides, Error> {
    Ok(crate::Overrides {
        size: args.json_opt("size")?,
        backend: backend(args)?,
        mapping: args.json_opt("mapping")?,
        ..Default::default()
    })
}
