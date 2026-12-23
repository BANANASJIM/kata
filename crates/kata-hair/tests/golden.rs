//! Pins the swept geometry of every fixture byte for byte.

mod fixtures;

use std::fmt::Write as _;

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};
use kata_model::{Mesh, Values};

/// `[points, corners, faces, attributes]` digests of each fixture.
const GOLDEN: [(&str, [&str; 4]); 8] = [
    (
        "f1",
        [
            "b9f219538c4bbf04300d1b81145b887d",
            "7ba14654062d378158b433a80e34fafe",
            "3d69ae920bc85548625a052cf0e25a46",
            "392ab63125c656d22ea8e6fccac928d3",
        ],
    ),
    (
        "f2",
        [
            "557f2916345e526f0483ca1089f9e1ea",
            "ec93437be12a8b772593d639d0322c7f",
            "e8160cd47d84a72cc6f0ff85c74c6205",
            "1e581fc50312f95d89458e606204b3cf",
        ],
    ),
    (
        "f3",
        [
            "bcc2f88b7e9ef35d835a081c43581ab2",
            "16eaa9c776ecc648dd40200f19e5a4ca",
            "7d92a2c40aca76042ecf11de8d09fe70",
            "98b315c22a4206bc456b426d128ebc9c",
        ],
    ),
    (
        "f4",
        [
            "c785f4498d8277ec4efd96e37aa4d34d",
            "479d8f8e901adec9e2572a66767e422f",
            "60273b16fcf38430914ffb1a4793640c",
            "a2a1eba9c17b90f5c29b9bcfdf33a58f",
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
            "30d58fa5ed82ca07585ff0ab97bec5b3",
            "ca57cfd766088f4bf93bcb8f7a3b4692",
            "3d69ae920bc85548625a052cf0e25a46",
            "fc688f18623f3433be4cd0963addd81f",
        ],
    ),
    (
        "f1_arched",
        [
            "520888f0e38ff982f264061daa00ea87",
            "2baf0f3db52f2be36b73733c6bb7ece7",
            "3a8033c7df38d7c4ea3c1664b65f7154",
            "c4b17dd1d5bce2bbb2b7b1b9431560c7",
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
