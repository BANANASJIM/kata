use std::borrow::Cow;
use std::collections::BTreeMap;

use bytemuck::Pod;
use kata_model::{CHARACTER_TY, Diff, Field, OpSpec, PartTree, Ty, Values};
use serde_json::Value;

use crate::spec::{op, param};
use crate::{Args, Error, Out};

/// A fingerprint of every field of the character: FNV-1a over the names and bytes, as 16 hex digits.
#[must_use]
pub fn fingerprint(tree: &PartTree) -> String {
    digest(
        fields(tree)
            .iter()
            .flat_map(|(key, value)| [key.as_bytes(), &[0], value.as_ref(), &[0]])
            .flatten()
            .copied(),
    )
}

fn digest(bytes: impl Iterator<Item = u8>) -> String {
    let hash = bytes.fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{hash:016x}")
}

pub(super) fn field_signature(field: &Field<'_>) -> String {
    digest(field_bytes(field).iter().copied())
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

fn bytes<T: Pod>(column: &[T]) -> Cow<'_, [u8]> {
    Cow::Borrowed(bytemuck::cast_slice(column))
}

fn field_bytes<'a>(field: &Field<'a>) -> Cow<'a, [u8]> {
    match *field {
        Field::Points(rows) => bytes(rows),
        Field::Uvs(rows) => bytes(rows),
        Field::Indices(rows) => bytes(rows),
        Field::Joints(rows) => bytes(&rows.values),
        Field::Weights(rows) => bytes(&rows.values),
        Field::Attribute(attribute) => {
            let mut bits = format!("{:?} {:?} {} ", attribute.level, attribute.carry, attribute.width).into_bytes();
            match &attribute.values {
                Values::F32(values) => bits.extend_from_slice(bytemuck::cast_slice(values)),
                Values::I32(values) => bits.extend_from_slice(bytemuck::cast_slice(values)),
            }
            if let Some(edges) = &attribute.edges {
                bits.extend_from_slice(bytemuck::cast_slice(edges));
            }
            Cow::Owned(bits)
        }
        Field::Faces(rows) | Field::Sizes(rows) => bytes(rows),
        Field::PointIds(rows) | Field::FaceIds(rows) => bytes(rows),
        Field::Anchor(anchor) => {
            let words = [
                anchor.face,
                anchor.barycentric[0].to_bits(),
                anchor.barycentric[1].to_bits(),
                anchor.barycentric[2].to_bits(),
            ];
            Cow::Owned(bytemuck::cast_slice(&words).to_vec())
        }
        Field::Layer(layer) => Cow::Owned(layer.to_ne_bytes().to_vec()),
        Field::Flag(on) => Cow::Owned(vec![u8::from(on)]),
        Field::Material(name) => Cow::Borrowed(name.as_bytes()),
        Field::Recipe(steps) => {
            Cow::Owned(serde_json::to_vec(&kata_model::recipe::describe(steps)).expect("recipes serialize"))
        }
    }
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
        for (name, field) in mesh.fields() {
            fields.insert(format!("{path}/{name}"), field_bytes(&field));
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
pub(super) fn run_diff(args: &Args<'_>) -> Result<Out, Error> {
    Ok(Out::Diff(crate::diff(args.character("old")?, args.character("new")?)))
}
