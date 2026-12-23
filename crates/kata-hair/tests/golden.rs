//! Pins the swept geometry of every fixture byte for byte.

mod fixtures;

use std::fmt::Write as _;

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};
use kata_model::{Mesh, Values};

/// `[points, corners, faces, attributes]` digests of each fixture, taken on `main@03aca78`.
const GOLDEN: [(&str, [&str; 4]); 8] = [
    (
        "f1",
        [
            "0dca5acb37fcf491a61210939ed19398",
            "dfbc43beca667c2fd88206ac45f96b5b",
            "83e0597a6d183ea9ea2f6fb4cf184873",
            "55994f7eaae91f93d40529e8932e6d51",
        ],
    ),
    (
        "f2",
        [
            "9266cb80ada2ff72f83e94113aca85a7",
            "678f6964e908512819deee8325f98842",
            "2ec79cda88e92c4adb5dcdabc2761925",
            "d6191395f8dec7be0dbc6dd3524e6b49",
        ],
    ),
    (
        "f3",
        [
            "1f460e7b9ba0023fbea8c37675bfe0fd",
            "1c6a6cc29caa623fad26b7792a621991",
            "389ad7431a79ac31b0bef1416aa4fcc0",
            "201a498aa6765edb985acfacd7c5f023",
        ],
    ),
    (
        "f4",
        [
            "c9d8cbbc3f48e731f68cd7ce7b0e232d",
            "9631e28498c6f6fb8a5e23b2f49c3f42",
            "49f20f08d74e2b3718db9d5febebc337",
            "7b7effe8a5d87310811c764f76289bce",
        ],
    ),
    (
        "f5",
        [
            "bef1aec27b4ad8ec22fe8801d1e2f54d",
            "e08b22d0d76a8a78a9d086e09334f7d4",
            "3813dc18718527e2f10e506b575bb74d",
            "2197ee4f95fbe6c24fcbf072dba507c2",
        ],
    ),
    (
        "f6",
        [
            "8de7eadaef950232dcbc3041d17a946e",
            "702a3aa3c5b5e01cf6f6122c8dc6640c",
            "173788eec3edb923a5c30e7e271920ab",
            "ebc765a002e6afc07bbeefcbe9980303",
        ],
    ),
    (
        "f7",
        [
            "1533dc23a3c4ac7f8557525ebf74c898",
            "c2787ffdca53d60684aa0700d7e77341",
            "83e0597a6d183ea9ea2f6fb4cf184873",
            "83ac20dca8370c28926be26822d8b7ef",
        ],
    ),
    (
        "f1_arched",
        [
            "8ddff447010e2f81f6a066f52ecfaeb0",
            "ee27044a35e0054d4da27453ae3766fd",
            "3288a2c588afb4fefc034f7e1ef5fb9b",
            "caaa0e4232052925fea0279f3751ee2e",
        ],
    ),
];

struct Table(Blake2b<U16>);

impl Table {
    fn new() -> Self {
        Self(Blake2b::new())
    }

    fn label(&mut self, text: &str) {
        self.0.update((text.len() as u64).to_le_bytes());
        self.0.update(text);
    }

    fn floats<'a>(&mut self, name: &str, values: impl IntoIterator<Item = &'a f32>) {
        self.label(name);
        for value in values {
            self.0.update(value.to_bits().to_le_bytes());
        }
    }

    fn integers(&mut self, name: &str, values: impl IntoIterator<Item = u64>) {
        self.label(name);
        for value in values {
            self.0.update(value.to_le_bytes());
        }
    }

    fn hex(self) -> String {
        self.0.finalize().iter().fold(String::new(), |mut text, byte| {
            write!(text, "{byte:02x}").expect("write to a string");
            text
        })
    }
}

fn digests(mesh: &Mesh) -> [String; 4] {
    let mut points = Table::new();
    points.floats("position", mesh.positions.as_flattened());
    points.integers("id", mesh.point_ids.as_ref().expect("point ids").iter().copied());

    let mut corners = Table::new();
    corners.floats("normal", mesh.normals.as_ref().expect("normals").as_flattened());
    corners.floats("uv", mesh.uvs.as_ref().expect("uvs").as_flattened());

    let mut faces = Table::new();
    faces.integers("corner", mesh.indices.as_flattened().iter().map(|&i| u64::from(i)));
    let sizes = mesh.polygon_sizes.as_ref().expect("polygon sizes");
    faces.integers("size", sizes.iter().map(|&n| u64::from(n)));
    faces.integers("id", mesh.face_ids.as_ref().expect("face ids").iter().copied());

    let mut attributes = Table::new();
    for (name, column) in &mesh.attributes {
        attributes.label(&format!("{:?}/{:?}/{}", column.level, column.carry, column.width));
        match &column.values {
            Values::F32(values) => attributes.floats(name, values.iter()),
            Values::I32(values) => attributes.integers(name, values.iter().map(|&v| u64::from(v.cast_unsigned()))),
        }
    }
    [points, corners, faces, attributes].map(Table::hex)
}

#[test]
fn fixture_geometry_matches_the_golden_digests() {
    let actual: Vec<_> = fixtures::all().iter().map(|f| (f.name, digests(&f.mesh()))).collect();
    let golden: Vec<_> = GOLDEN
        .iter()
        .map(|&(name, columns)| (name, columns.map(str::to_owned)))
        .collect();
    assert_eq!(actual, golden, "[points, corners, faces, attributes] digests changed");
}
