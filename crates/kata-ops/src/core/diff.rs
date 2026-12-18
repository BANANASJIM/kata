use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use bytemuck::Pod;
use kata_model::{CHARACTER_TY, Diff, Field, Mesh, OpSpec, PartTree, Ty, Values};
use serde_json::Value;

use crate::spec::{op, param};
use crate::{Args, Error, Out};

/// A fingerprint of every field of the character: FNV-1a over the names and bytes, as 16 hex digits.
#[must_use]
pub fn fingerprint(tree: &PartTree) -> String {
    let fields = fields(tree);
    let data: Vec<_> = fields.iter().map(|(key, entry)| (key, entry.bytes())).collect();
    digest(
        data.iter()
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

/// A signature of a part's data that an algorithm can read: every column, not its recipe or display settings.
#[must_use]
pub fn part_signature(mesh: &Mesh) -> String {
    signature_of(mesh, |_| true)
}

/// As `part_signature`, over the columns whose names `keep` accepts.
#[must_use]
pub fn signature_of(mesh: &Mesh, keep: impl Fn(&str) -> bool) -> String {
    let fields = mesh.fields();
    digest(
        fields
            .iter()
            .filter(|(name, field)| {
                keep(name)
                    && !matches!(
                        field,
                        Field::Recipe(_) | Field::Material(_) | Field::Layer(_) | Field::Flag(_)
                    )
            })
            .flat_map(|(name, field)| {
                let data = field_bytes(field);
                [
                    sized(name.len(), name.as_bytes()).into_owned(),
                    sized(data.len(), &data).into_owned(),
                ]
            })
            .flatten(),
    )
}

/// A signature of a JSON value with object keys in sorted order and arrays in their own order.
#[must_use]
pub fn value_signature(value: &Value) -> String {
    digest(canonical(value).to_string().into_bytes().into_iter())
}

fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|key| (key.clone(), canonical(&map[key])))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        leaf => leaf.clone(),
    }
}

#[must_use]
pub fn diff(old: &PartTree, new: &PartTree) -> Diff {
    let (old, new) = (fields(old), fields(new));
    Diff {
        created: new.keys().filter(|field| !old.contains_key(*field)).cloned().collect(),
        changed: new
            .iter()
            .filter(|(field, entry)| old.get(*field).is_some_and(|was| !was.same(entry)))
            .map(|(field, _)| field.clone())
            .collect(),
        removed: old.keys().filter(|field| !new.contains_key(*field)).cloned().collect(),
    }
}

/// Bytes led by a count, so neighbouring columns cannot run into each other.
fn sized(count: usize, bytes: &[u8]) -> Cow<'static, [u8]> {
    let mut out = (count as u64).to_le_bytes().to_vec();
    out.extend_from_slice(bytes);
    Cow::Owned(out)
}

fn bytes<T: Pod>(column: &[T]) -> Cow<'_, [u8]> {
    Cow::Borrowed(bytemuck::cast_slice(column))
}

fn field_bytes<'a>(field: &Field<'a>) -> Cow<'a, [u8]> {
    match *field {
        Field::Points(rows) => bytes(rows),
        Field::Uvs(rows) => bytes(rows),
        Field::Indices(rows) => bytes(rows),
        Field::Joints(rows) => sized(rows.width, bytemuck::cast_slice(&rows.values)),
        Field::Weights(rows) => sized(rows.width, bytemuck::cast_slice(&rows.values)),
        Field::Attribute(attribute) => {
            let mut bits = format!("{:?} {:?} {} ", attribute.level, attribute.carry, attribute.width).into_bytes();
            let (kind, values): (&[u8], &[u8]) = match &attribute.values {
                Values::F32(values) => (b"f32", bytemuck::cast_slice(values)),
                Values::I32(values) => (b"i32", bytemuck::cast_slice(values)),
            };
            bits.extend_from_slice(kind);
            bits.extend_from_slice(&sized(values.len(), values));
            if let Some(edges) = &attribute.edges {
                bits.extend_from_slice(&sized(edges.len(), bytemuck::cast_slice(edges)));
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

/// A field's data, turned into bytes only when the two sides do not share it.
enum Entry<'a> {
    Field(Field<'a>),
    Bytes(Cow<'a, [u8]>),
}

impl Entry<'_> {
    fn bytes(&self) -> Cow<'_, [u8]> {
        match self {
            Self::Field(field) => field_bytes(field),
            Self::Bytes(bytes) => Cow::Borrowed(bytes),
        }
    }

    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Field(a), Self::Field(b)) if shared(a, b) => true,
            (Self::Bytes(a), Self::Bytes(b)) if std::ptr::eq(a.as_ref(), b.as_ref()) => true,
            _ => self.bytes() == other.bytes(),
        }
    }
}

/// Columns are immutable shared arrays, so two fields holding the same one are equal without reading it.
fn shared(a: &Field<'_>, b: &Field<'_>) -> bool {
    fn one<T>(a: &[T], b: &[T]) -> bool {
        std::ptr::eq(a, b)
    }
    match (a, b) {
        (Field::Points(a), Field::Points(b)) => one(a, b),
        (Field::Uvs(a), Field::Uvs(b)) => one(a, b),
        (Field::Indices(a), Field::Indices(b)) => one(a, b),
        (Field::Faces(a), Field::Faces(b)) | (Field::Sizes(a), Field::Sizes(b)) => one(a, b),
        (Field::PointIds(a), Field::PointIds(b)) | (Field::FaceIds(a), Field::FaceIds(b)) => one(a, b),
        (Field::Joints(a), Field::Joints(b)) => a.width == b.width && one(&a.values, &b.values),
        (Field::Weights(a), Field::Weights(b)) => a.width == b.width && one(&a.values, &b.values),
        (Field::Attribute(a), Field::Attribute(b)) => {
            let values = match (&a.values, &b.values) {
                (Values::F32(x), Values::F32(y)) => one(x, y),
                (Values::I32(x), Values::I32(y)) => one(x, y),
                _ => false,
            };
            let edges = match (&a.edges, &b.edges) {
                (Some(x), Some(y)) => one(x, y),
                (None, None) => true,
                _ => false,
            };
            values && edges && a.width == b.width && a.level == b.level && a.carry == b.carry
        }
        (Field::Recipe(a), Field::Recipe(b)) => a.len() == b.len() && a.iter().zip(*b).all(|(x, y)| Arc::ptr_eq(x, y)),
        _ => false,
    }
}

fn leaves(key: &str, value: &Value, fields: &mut BTreeMap<String, Entry<'_>>) {
    match value {
        Value::Object(map) => map
            .iter()
            .for_each(|(field, item)| leaves(&format!("{key}.{field}"), item, fields)),
        leaf => {
            fields.insert(key.to_owned(), Entry::Bytes(Cow::Owned(leaf.to_string().into_bytes())));
        }
    }
}

fn fields(tree: &PartTree) -> BTreeMap<String, Entry<'_>> {
    let mut fields = BTreeMap::new();
    for (path, mesh) in &tree.parts {
        for (name, field) in mesh.fields() {
            fields.insert(format!("{path}/{name}"), Entry::Field(field));
        }
    }
    for (name, material) in &tree.materials {
        fields.insert(format!("materials/{name}"), Entry::Bytes(Cow::Borrowed(&[])));
        if let Value::Object(map) = material.to_json() {
            for (field, value) in &map {
                leaves(&format!("materials/{name}/{field}"), value, &mut fields);
            }
        }
    }
    for (name, image) in &tree.images {
        fields.insert(format!("images/{name}/data"), Entry::Bytes(Cow::Borrowed(&image.data)));
        fields.insert(
            format!("images/{name}/mime_type"),
            Entry::Bytes(Cow::Borrowed(image.mime_type.as_bytes())),
        );
    }
    if let serde_json::Value::Object(relations) = serde_json::to_value(&tree.relations).expect("relations serialize") {
        for (field, value) in relations {
            fields.insert(
                format!("relations/{field}"),
                Entry::Bytes(Cow::Owned(value.to_string().into_bytes())),
            );
        }
    }
    if let Value::Object(mapping) = serde_json::to_value(&tree.mapping).expect("mappings serialize") {
        for (section, entries) in mapping {
            for (name, value) in entries.as_object().into_iter().flatten() {
                fields.insert(
                    format!("mapping/{section}.{name}"),
                    Entry::Bytes(Cow::Owned(value.to_string().into_bytes())),
                );
            }
        }
    }
    if let Some(version) = tree.standard {
        fields.insert(
            "standard".into(),
            Entry::Bytes(Cow::Owned(version.to_le_bytes().to_vec())),
        );
    }
    if let Some(skeleton) = &tree.skeleton {
        let names = skeleton
            .names
            .iter()
            .flat_map(|name| name.as_str().bytes().chain([0]))
            .collect();
        fields.insert("skeleton/names".into(), Entry::Bytes(Cow::Owned(names)));
        fields.insert("skeleton/parents".into(), Entry::Bytes(bytes(&skeleton.parents)));
        fields.insert(
            "skeleton/translations".into(),
            Entry::Bytes(bytes(&skeleton.translations)),
        );
        fields.insert("skeleton/rotations".into(), Entry::Bytes(bytes(&skeleton.rotations)));
        fields.insert("skeleton/scales".into(), Entry::Bytes(bytes(&skeleton.scales)));
        fields.insert(
            "skeleton/inverse_binds".into(),
            Entry::Bytes(bytes(&skeleton.inverse_binds)),
        );
        if let Some(reference) = &skeleton.bind_reference {
            fields.insert("skeleton/bind_reference".into(), Entry::Bytes(bytes(reference)));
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
