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
            "cd72186cd27e0591fd1d66fece48ce39",
            "26f8a50e526304db0d80f80a446a9cf2",
            "3f41bf0866493f85ae1eb94326b63e8f",
            "b3c3ed6ac14aa11f6c0a8e121a120439",
        ],
    ),
    (
        "f2",
        [
            "e3410019ad8700d52fbd0ca1565ceb1e",
            "eedd22f40b66f2e09b66811b103e5101",
            "5aca105bda0c18e82b44207dd38c2d58",
            "109be3ee48cf80c7ad7f0a684973a803",
        ],
    ),
    (
        "f3",
        [
            "a86c77ea1d9a9ac33dd46f97683e8798",
            "c9a69d76a13ea417382258cb7852a76e",
            "9e564dd1d274d0c8c2700c54fd2a3a7a",
            "d20ae32ca1bf86fc7c20cc7a6219e4ab",
        ],
    ),
    (
        "f4",
        [
            "491eea5cb6bc50400cad8c6f093dc170",
            "8b57c5ceebe5f051a551c5e815e6e477",
            "36f7970fdd1a840e7839a4fda5b3b9bf",
            "a9c63e0a51ba8e71f3189fabe6c48755",
        ],
    ),
    (
        "f5",
        [
            "99e9a10882ded4eff571daaff980682a",
            "fcd937aaa07c5fd34403d6d85bbd86ea",
            "757a06f3036e26a4c7393dfb1df3e6a8",
            "457cbe214cff42ab8f79e625a96e7bfb",
        ],
    ),
    (
        "f6",
        [
            "c3168e8dd5589a7f65278279f6c97ebc",
            "c223e08e59937a393bff076b7f85bbc3",
            "eeb1de754428a55cf0c44cbd403dc2a9",
            "53a80c7a1a1a8c5cc4c3675f3e7f9319",
        ],
    ),
    (
        "f7",
        [
            "1ad0c7af6aefca47623bffda29f74b3c",
            "2a5427e6f8c7256cb93c6b598214af67",
            "3f41bf0866493f85ae1eb94326b63e8f",
            "74bf3fe75bd0a78e0b6e0e8a644f27e6",
        ],
    ),
    (
        "f1_arched",
        [
            "f07b767eeacf97953e7224cc87444a8c",
            "ba24da44cb4c53eaee3a130fe21085b3",
            "5b939dd18c4abb1af5edfb9f5e143fc7",
            "ac0328e372716cb9ae7ca66afe3e5db8",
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
    let actual: Vec<_> = fixtures::all()
        .iter()
        .map(|f| (f.name, digests(&f.sweep_with(&serde_json::json!({})).0)))
        .collect();
    let golden: Vec<_> = GOLDEN
        .iter()
        .map(|&(name, columns)| (name, columns.map(str::to_owned)))
        .collect();
    assert_eq!(actual, golden, "[points, corners, faces, attributes] digests changed");
}
