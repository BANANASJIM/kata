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
            "a46f2b04bcd28052bce143d1d6ac3427",
            "fd57ea9cf771b487e0a4f2edd1799b9c",
            "3f41bf0866493f85ae1eb94326b63e8f",
            "50209856de73c6c63a107c3c79b33a7d",
        ],
    ),
    (
        "f2",
        [
            "2932baf68243332056b2c434ed77c6d1",
            "377ecd40a50ce115a11a2ee687cce6a7",
            "5aca105bda0c18e82b44207dd38c2d58",
            "ec107b75ab9f339ec5c335698eb012fe",
        ],
    ),
    (
        "f3",
        [
            "a389e364903742f012c71b88ae69cf83",
            "20a2c482a0de50210ad2d06906497b21",
            "9e564dd1d274d0c8c2700c54fd2a3a7a",
            "2f3ca9de76085bd2e4afb1f1789ac0bd",
        ],
    ),
    (
        "f4",
        [
            "bb1f2fd12993701d103b7b7026fee58b",
            "09d13b3983ddfcbd14295aea680c3cb1",
            "36f7970fdd1a840e7839a4fda5b3b9bf",
            "889c4273066d8fa492bf0edf2858ff90",
        ],
    ),
    (
        "f5",
        [
            "a3038d855a1acf550a2d92c1d3600c0d",
            "2bf2e6615a42d201e78bfb7859d888a6",
            "757a06f3036e26a4c7393dfb1df3e6a8",
            "9168f77c5305d0c181fc518d2378a53f",
        ],
    ),
    (
        "f6",
        [
            "8efc631c838d9b90155e4b6710174862",
            "500dc554f707fd83f270166077bab8ab",
            "e7c3bd811ca8e4afbe800b8b715b60cc",
            "d36714cccfaf7c2f728832af5bcba52a",
        ],
    ),
    (
        "f7",
        [
            "e8d80943f67436d4d9e0d45ba0e60320",
            "4dfc05060fd8c30f443c372357277ebb",
            "3f41bf0866493f85ae1eb94326b63e8f",
            "084aa415ab01c5cad7ba469e8b0ba9e5",
        ],
    ),
    (
        "f1_arched",
        [
            "02aff2dfbf740147da2fc1cfe5664b04",
            "32066b7c0b2c0ecbb72bb4f1a0a2c26c",
            "5b939dd18c4abb1af5edfb9f5e143fc7",
            "edd8838d84f5d4fe1a0790341f6bd97e",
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
