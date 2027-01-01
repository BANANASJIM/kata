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
            "9d0ddc6b7bcb782643d9ac3e7802ab4d",
            "8648e9766c944bfc9454858a142abc37",
            "c0cc79187b2d6c9487e8e5080195349e",
            "6e97ee5ad9e828df061c4d8d56b6b1ed",
        ],
    ),
    (
        "f2",
        [
            "dc5eea76f3fde84c01dcaaca126c3abb",
            "996f737a8145c74bd24edacd9c4c4509",
            "e42fc6f97b6c8a645092f7453cbea8a7",
            "39322d29a9c058c093ed6554d415dea2",
        ],
    ),
    (
        "f3",
        [
            "464ccdea4ee3c27188c515bb55075192",
            "2e9ce85c03f27f18722530ad87e7c7d6",
            "9e564dd1d274d0c8c2700c54fd2a3a7a",
            "6eb4bf2de54392fa309f95784dce1e14",
        ],
    ),
    (
        "f4",
        [
            "f095ff4f2b34af17666b662141513a4a",
            "280509e81f30dc9fed7cffcf3ed77b03",
            "36f7970fdd1a840e7839a4fda5b3b9bf",
            "87c7bf05ff78e718b325e9e6b7dec4d6",
        ],
    ),
    (
        "f5",
        [
            "754a644bbbe97da8533ded44fa032106",
            "b7a7e5871c9855cdc27514af241cb7de",
            "37a7377abaa46a998e79597a6d4cb123",
            "18598c9a8267f1193cd500cda8cdbdf1",
        ],
    ),
    (
        "f6",
        [
            "19eaf81af8665832c36fa8437ac3220a",
            "697cfb80dcfff10e1c4582678ab8793e",
            "e7c3bd811ca8e4afbe800b8b715b60cc",
            "7d9dd0e49af440ea2488b96858eb96dd",
        ],
    ),
    (
        "f7",
        [
            "9dc75fe79e3351f4d305c10836cf6956",
            "5e90e819160180a289bb6df1c981d3c6",
            "c0cc79187b2d6c9487e8e5080195349e",
            "cb54d7c2ff23dff4960261c8290f66bf",
        ],
    ),
    (
        "f1_arched",
        [
            "cc9b40061c3a56e84f5b5d1cd9bbfbc8",
            "064893a980a1d4d27ebc829e47dbb10b",
            "5b939dd18c4abb1af5edfb9f5e143fc7",
            "1367e01ca0f185f4147c693bfae8a770",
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
