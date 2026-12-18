use std::collections::BTreeMap;
use std::io::Cursor;

use glam::{Quat, Vec3};
use image::{ImageFormat, RgbaImage};
use kata_lib::gltf;
use kata_lib::import::Options;
use kata_model::{PartTree, Report, SemanticPath};
use kata_ops::{Error, Pose};

const TOLERANCE: f32 = 1e-4;
const MMD_UNIT: f32 = kata_ops::MMD_UNIT_METERS;

fn path(text: &str) -> SemanticPath {
    text.parse().expect(text)
}

fn encoded(format: ImageFormat) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    RgbaImage::new(2, 2).write_to(&mut bytes, format).expect("encode");
    bytes.into_inner()
}

fn load(bytes: &[u8], extra: &[(&str, Vec<u8>)], options: Options) -> Result<(PartTree, Report), Error> {
    let dir = tempfile::tempdir().expect("tempdir");
    for (name, data) in extra {
        let file = dir.path().join(name);
        std::fs::create_dir_all(file.parent().expect("parent")).expect("mkdir");
        std::fs::write(file, data).expect("write");
    }
    let file = dir.path().join("character.bin");
    std::fs::write(&file, bytes).expect("write");
    kata_ops::load_with(&file, options)
}

fn noted(notes: &[String], text: &str) -> bool {
    notes.iter().any(|note| note.contains(text))
}

fn turned_head(name: &str) -> Pose {
    Pose {
        name: "nod".into(),
        joints: BTreeMap::from([(
            name.into(),
            kata_kernel::Turn {
                axis: [1.0, 0.0, 0.0],
                degrees: 90.0,
            },
        )]),
        ..Pose::default()
    }
}

const fn translation_of(matrix: &[[f32; 4]; 4]) -> [f32; 3] {
    [matrix[0][3], matrix[1][3], matrix[2][3]]
}

fn multiply(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    std::array::from_fn(|row| std::array::from_fn(|column| (0..4).map(|k| a[row][k] * b[k][column]).sum()))
}

fn assert_identity(matrix: &[[f32; 4]; 4]) {
    for (row, values) in matrix.iter().enumerate() {
        for (column, value) in values.iter().enumerate() {
            let want = if row == column { 1.0 } else { 0.0 };
            assert!((value - want).abs() < TOLERANCE, "{matrix:?}");
        }
    }
}

fn assert_near(actual: [f32; 3], expected: [f32; 3]) {
    let distance = Vec3::from(actual).distance(Vec3::from(expected));
    assert!(distance < TOLERANCE, "{actual:?} != {expected:?}");
}

fn assert_round_trips_and_poses(tree: &PartTree, part: &SemanticPath, head: &str, pivot: [f32; 3]) {
    let bytes = gltf::write(tree).expect("write");
    let (again, _) = gltf::read(&bytes, None).expect("read");
    assert_eq!(kata_ops::diff(tree, &again), kata_model::Diff::default());
    let rest = kata_ops::evaluate(tree).expect("GPU");
    let posed = kata_ops::evaluate(&kata_ops::pose(tree, &turned_head(head), None).expect("pose")).expect("GPU");
    let weights = tree.parts[part].weights.as_ref().expect("weights");
    let joints = tree.parts[part].joints.as_ref().expect("joints");
    let head_slot = tree
        .skeleton
        .as_ref()
        .expect("skeleton")
        .names
        .iter()
        .position(|name| name == head)
        .expect("head joint");
    let turn = Quat::from_axis_angle(Vec3::X, 90f32.to_radians());
    for (vertex, from) in rest[part].iter().enumerate() {
        let share: f32 = joints[vertex]
            .iter()
            .zip(&weights[vertex])
            .filter(|&(&joint, _)| usize::from(joint) == head_slot)
            .map(|(_, weight)| weight)
            .sum();
        let moved = pivot_turn(Vec3::from(*from), Vec3::from(pivot), turn);
        let expected = Vec3::from(*from).lerp(moved, share);
        assert_near(posed[part][vertex], expected.to_array());
    }
}

fn pivot_turn(point: Vec3, pivot: Vec3, turn: Quat) -> Vec3 {
    pivot + turn * (point - pivot)
}

mod pmx {
    use super::*;

    const UTF16: u8 = 0;
    const UTF8: u8 = 1;

    fn text(out: &mut Vec<u8>, encoding: u8, value: &str) {
        let raw: Vec<u8> = if encoding == UTF16 {
            value.encode_utf16().flat_map(u16::to_le_bytes).collect()
        } else {
            value.as_bytes().to_vec()
        };
        out.extend(i32::try_from(raw.len()).expect("length").to_le_bytes());
        out.extend(raw);
    }

    fn floats(out: &mut Vec<u8>, values: &[f32]) {
        out.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    }

    fn count(out: &mut Vec<u8>, value: usize) {
        out.extend(i32::try_from(value).expect("count").to_le_bytes());
    }

    fn vertex(out: &mut Vec<u8>, position: [f32; 3], deform: &[u8], tail: &[f32]) {
        floats(out, &position);
        floats(out, &[0.0, 0.0, -1.0, 0.25, 0.5]);
        out.extend(deform);
        floats(out, tail);
        floats(out, &[1.0]);
    }

    fn material(out: &mut Vec<u8>, encoding: u8, name: &str, texture: i8, faces: usize) {
        text(out, encoding, name);
        text(out, encoding, "");
        floats(out, &[1.0, 0.5, 0.25, 0.5]);
        floats(out, &[0.0; 7]);
        out.push(1);
        floats(out, &[0.0; 5]);
        out.extend(texture.to_le_bytes());
        out.extend((-1i8).to_le_bytes());
        out.push(0);
        out.push(0);
        out.extend(0i8.to_le_bytes());
        text(out, encoding, "");
        count(out, faces * 3);
    }

    fn bone(out: &mut Vec<u8>, encoding: u8, name: &str, head: [f32; 3], parent: i8, flags: u16) {
        text(out, encoding, name);
        text(out, encoding, "");
        floats(out, &head);
        out.extend(parent.to_le_bytes());
        count(out, 0);
        out.extend(flags.to_le_bytes());
        if flags & 1 == 0 {
            floats(out, &[0.0; 3]);
        } else {
            out.extend(1i8.to_le_bytes());
        }
        if flags & 0x300 != 0 {
            out.extend(0i8.to_le_bytes());
            floats(out, &[1.0]);
        }
    }

    pub struct Spec {
        pub encoding: u8,
        pub version: f32,
        pub parents: [i8; 2],
        pub textures: Vec<&'static str>,
        pub soft_bodies: usize,
        pub cut: usize,
    }

    impl Spec {
        pub fn new(encoding: u8) -> Self {
            Self {
                encoding,
                version: 2.0,
                parents: [-1, 0],
                textures: vec!["tex/face.png", "tex/missing.bmp", "Tex\\HAIR.TGA"],
                soft_bodies: 0,
                cut: 0,
            }
        }
    }

    pub fn model(encoding: u8) -> Vec<u8> {
        build(&Spec::new(encoding))
    }

    pub fn build(spec: &Spec) -> Vec<u8> {
        let encoding = spec.encoding;
        let mut out = b"PMX ".to_vec();
        floats(&mut out, &[spec.version]);
        out.extend([8, encoding, 0, 1, 1, 1, 1, 1, 1]);
        for name in ["モデル", "", "", ""] {
            text(&mut out, encoding, name);
        }
        count(&mut out, 4);
        let at = |x: f32, y: f32| [x, y, -5.0];
        vertex(&mut out, at(0.0, 0.0), &[0, 0], &[]);
        vertex(&mut out, at(0.0, 20.0), &[1, 0, 1], &[0.25]);
        vertex(&mut out, at(10.0, 0.0), &[2, 1, 0, 0, 0], &[0.4, 0.3, 0.2, 0.1]);
        vertex(
            &mut out,
            at(10.0, 20.0),
            &[3, 0, 1],
            &[0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        );
        count(&mut out, 9);
        out.extend([0, 1, 2, 2, 1, 3, 0, 1, 3]);
        count(&mut out, spec.textures.len());
        for texture in &spec.textures {
            text(&mut out, encoding, texture);
        }
        count(&mut out, 3);
        material(&mut out, encoding, "顔", 0, 1);
        material(&mut out, encoding, "顔", 1, 1);
        material(&mut out, encoding, "髪", 2, 1);
        count(&mut out, 2);
        bone(
            &mut out,
            encoding,
            "センター",
            [0.0, 10.0, 0.0],
            spec.parents[0],
            0x001F,
        );
        bone(&mut out, encoding, "頭", [0.0, 20.0, 0.0], spec.parents[1], 0x0102);
        count(&mut out, 3);
        text(&mut out, encoding, "まばたき");
        text(&mut out, encoding, "");
        out.extend([1, 1]);
        count(&mut out, 2);
        out.push(0);
        floats(&mut out, &[0.0, 2.0, 1.0]);
        out.push(200);
        floats(&mut out, &[0.0, 2.0, 1.0]);
        text(&mut out, encoding, "空");
        text(&mut out, encoding, "");
        out.extend([1, 1]);
        count(&mut out, 0);
        text(&mut out, encoding, "骨");
        text(&mut out, encoding, "");
        out.extend([0, 2]);
        count(&mut out, 1);
        out.extend(0i8.to_le_bytes());
        floats(&mut out, &[0.0; 7]);
        count(&mut out, 0);
        count(&mut out, 1);
        text(&mut out, encoding, "剛体");
        text(&mut out, encoding, "");
        out.extend(0i8.to_le_bytes());
        out.push(0);
        out.extend(0u16.to_le_bytes());
        out.push(0);
        floats(&mut out, &[0.0; 14]);
        out.push(0);
        count(&mut out, 0);
        if spec.version > 2.05 {
            count(&mut out, spec.soft_bodies);
        }
        out.truncate(out.len() - spec.cut);
        out
    }

    pub fn files() -> Vec<(&'static str, Vec<u8>)> {
        vec![
            ("tex/face.png", encoded(ImageFormat::Png)),
            ("tex/hair.tga", encoded(ImageFormat::Tga)),
        ]
    }

    #[test]
    fn loads_with_converted_axes_units_and_original_names() {
        for encoding in [UTF16, UTF8] {
            let (tree, report) = load(&model(encoding), &files(), Options::default()).expect("load");
            let skeleton = tree.skeleton.as_ref().expect("skeleton");
            assert_eq!(&*skeleton.names, ["センター", "頭"]);
            assert_eq!(&*skeleton.parents, [-1, 0]);
            assert_near(skeleton.translations[0], [0.0, 10.0 * MMD_UNIT, 0.0]);
            assert_near(skeleton.translations[1], [0.0, 10.0 * MMD_UNIT, 0.0]);
            assert_near(
                [skeleton.inverse_binds[1][1][3], 0.0, 0.0],
                [-20.0 * MMD_UNIT, 0.0, 0.0],
            );
            let names: Vec<_> = tree.parts.keys().map(SemanticPath::as_str).collect();
            assert_eq!(names, ["顔", "顔_1", "髪"]);
            let face = &tree.parts[&path("顔")];
            assert_near(face.positions[1], [0.0, 20.0 * MMD_UNIT, 5.0 * MMD_UNIT]);
            assert_near(face.normals.as_ref().expect("normals")[0], [0.0, 0.0, 1.0]);
            assert_eq!(face.material.as_deref(), Some("顔"));
            assert_eq!(tree.parts[&path("顔_1")].material.as_deref(), Some("顔.1"));
            assert!(
                noted(&report.defaults, &format!("1 MMD unit = {MMD_UNIT} m")),
                "{report:?}"
            );
            assert!(noted(&report.defaults, r#"two materials are named "顔""#));
            assert!(noted(&report.defaults, "converted 1 TGA textures to PNG"));
            for loss in [
                "1 empty vertex morphs (placeholders)",
                "1 vertex morph offsets that name vertices the file does not have",
                "1 SDEF vertices",
                "1 bone morphs",
                "1 rigid bodies",
                "1 bones that inherit rotation",
                r#"texture "tex/missing.bmp": not found"#,
                "3 toon textures",
            ] {
                assert!(noted(&report.losses, loss), "{loss}: {report:?}");
            }
            let hair = &tree.materials["髪"];
            let image = hair
                .pbr_metallic_roughness
                .as_ref()
                .and_then(|pbr| pbr.base_color_texture.as_ref());
            assert_eq!(tree.images[&image.expect("texture").image].mime_type, "image/png");
        }
    }

    #[test]
    fn triangles_face_the_way_their_normals_do() {
        let (tree, _) = load(&model(UTF16), &files(), Options::default()).expect("load");
        for part in ["顔", "顔_1"] {
            let mesh = &tree.parts[&path(part)];
            let normals = mesh.normals.as_ref().expect("normals");
            for &[a, b, c] in mesh.indices.iter() {
                let corner = |index: u32| Vec3::from(mesh.positions[index as usize]);
                let geometric = (corner(b) - corner(a)).cross(corner(c) - corner(a));
                assert!(geometric.dot(Vec3::from(normals[a as usize])) > 0.0, "{part}");
            }
        }
    }

    #[test]
    fn skin_weights_are_normalized_and_vertex_morphs_follow_their_parts() {
        let (tree, _) = load(&model(UTF16), &files(), Options::default()).expect("load");
        for mesh in tree.parts.values() {
            for weights in mesh.weights.as_ref().expect("weights") {
                assert!((weights.iter().sum::<f32>() - 1.0).abs() < TOLERANCE, "{weights:?}");
            }
        }
        let blink = &tree.parts[&path("顔")].morphs;
        assert_eq!(blink[0].0, "まばたき");
        assert_near(blink[0].1.positions[0], [0.0, 2.0 * MMD_UNIT, -MMD_UNIT]);
        assert_eq!(tree.parts[&path("顔_1")].morphs.len(), 0);
    }

    #[test]
    fn the_unit_is_a_parameter_and_the_report_says_which_was_used() {
        let options = Options { mmd_unit_meters: 0.1 };
        let (tree, report) = load(&model(UTF16), &files(), options).expect("load");
        assert_near(tree.parts[&path("顔")].positions[1], [0.0, 2.0, 0.5]);
        assert!(noted(&report.defaults, "1 MMD unit = 0.1 m"));
    }

    #[test]
    fn round_trips_to_glb_and_poses() {
        let (tree, _) = load(&model(UTF8), &files(), Options::default()).expect("load");
        assert_round_trips_and_poses(&tree, &path("顔"), "頭", [0.0, 20.0 * MMD_UNIT, 0.0]);
    }

    #[test]
    fn a_missing_texture_directory_is_a_loss_not_an_error() {
        let (tree, report) = load(&model(UTF16), &[], Options::default()).expect("load");
        assert!(tree.images.is_empty());
        assert!(noted(&report.losses, r#"texture "tex/face.png": not found"#));
    }

    #[test]
    fn a_bone_parent_cycle_is_an_input_error() {
        for parents in [[1, 0], [0, 0]] {
            let spec = Spec {
                parents,
                ..Spec::new(UTF16)
            };
            match load(&build(&spec), &files(), Options::default()) {
                Err(Error::Input(message)) => {
                    assert!(message.contains("parent") || message.contains("ancestor"), "{message}");
                }
                other => panic!("expected an input error, got {other:?}"),
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn textures_outside_the_model_folder_are_dropped_and_reported() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model_dir = dir.path().join("model");
        std::fs::create_dir_all(&model_dir).expect("mkdir");
        std::fs::create_dir_all(dir.path().join("outside")).expect("mkdir");
        let secret = encoded(ImageFormat::Png);
        std::fs::write(dir.path().join("outside/secret.png"), &secret).expect("write");
        std::fs::write(model_dir.join("fine.png"), &secret).expect("write");
        match std::os::unix::fs::symlink(dir.path().join("outside/secret.png"), model_dir.join("link.png")) {
            Ok(()) => {}
            // Both paths exist, so these mean the filesystem refuses links (ntfs3 answers ENOENT).
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::PermissionDenied
                        | std::io::ErrorKind::Unsupported
                        | std::io::ErrorKind::NotFound
                ) =>
            {
                eprintln!("skipped: the temporary directory's filesystem has no symbolic links ({error})");
                return;
            }
            Err(error) => panic!("link: {error}"),
        }
        let file = model_dir.join("character.bin");
        for (textures, dropped) in [
            (
                vec!["../outside/secret.png", "link.png", "fine.png"],
                vec!["../outside/secret.png", "link.png"],
            ),
            (vec!["C:\\secret.png", "fine.png", "fine.png"], vec!["C:\\secret.png"]),
        ] {
            std::fs::write(
                &file,
                build(&Spec {
                    textures,
                    ..Spec::new(UTF8)
                }),
            )
            .expect("write");
            let (tree, report) = kata_ops::load(&file).expect("load");
            assert_eq!(tree.images.keys().map(String::as_str).collect::<Vec<_>>(), ["fine.png"]);
            for key in dropped {
                let note = format!("texture {key:?}: outside the model folder");
                assert!(noted(&report.losses, &note), "{note}: {report:?}");
            }
        }
    }

    #[test]
    fn a_truncated_physics_section_is_reported() {
        let spec = Spec {
            cut: 4,
            ..Spec::new(UTF16)
        };
        let (_, report) = load(&build(&spec), &files(), Options::default()).expect("load");
        assert!(
            noted(&report.losses, "the file ends inside its display frames or physics"),
            "{report:?}"
        );
    }

    #[test]
    fn soft_bodies_of_pmx_2_1_are_counted() {
        let spec = Spec {
            version: 2.1,
            soft_bodies: 2,
            ..Spec::new(UTF16)
        };
        let (_, report) = load(&build(&spec), &files(), Options::default()).expect("load");
        assert!(noted(&report.losses, "2 soft bodies"), "{report:?}");
    }

    #[test]
    fn broken_files_are_input_errors() {
        let whole = model(UTF16);
        for (bytes, expected) in [
            (whole[..40].to_vec(), "ends inside a field"),
            (
                [b"PMX ".as_slice(), &2.0f32.to_le_bytes()].concat(),
                "ends inside a field",
            ),
            (b"Pmd\0".to_vec(), "PMD"),
        ] {
            match load(&bytes, &[], Options::default()) {
                Err(Error::Input(message)) => assert!(message.contains(expected), "{message}"),
                other => panic!("expected an input error, got {other:?}"),
            }
        }
    }
}

mod fbx {
    use super::*;

    struct Layout {
        unit: f64,
        scale: f64,
        up: (u8, i8),
        front: (u8, i8),
        coord: i8,
        place: fn([f64; 3]) -> [f64; 3],
    }

    const METERS_Y_UP: Layout = Layout {
        unit: 100.0,
        scale: 1.0,
        up: (1, 1),
        front: (2, 1),
        coord: 1,
        place: |point| point,
    };
    const LEFT_HANDED: Layout = Layout {
        unit: 100.0,
        scale: 1.0,
        up: (1, 1),
        front: (2, 1),
        coord: -1,
        place: |[x, y, z]| [-x, y, z],
    };
    const CENTIMETERS_Z_UP: Layout = Layout {
        unit: 1.0,
        scale: 100.0,
        up: (2, 1),
        front: (1, -1),
        coord: 1,
        place: |[x, y, z]| [x * 100.0, -z * 100.0, y * 100.0],
    };

    fn list(values: &[f64]) -> String {
        let items: Vec<_> = values.iter().map(|value| format!("{value:?}")).collect();
        format!("*{} {{\n\t\t\ta: {}\n\t\t}}", values.len(), items.join(","))
    }

    fn matrix(layout: &Layout, translation: [f64; 3]) -> Vec<f64> {
        let at = (layout.place)(translation);
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, at[0], at[1], at[2], 1.0,
        ]
    }

    fn flat(layout: &Layout, points: &[[f64; 3]]) -> Vec<f64> {
        points.iter().flat_map(|&point| (layout.place)(point)).collect()
    }

    fn direction(layout: &Layout, points: &[[f64; 3]]) -> Vec<f64> {
        let scale = layout.scale.recip();
        flat(layout, points).iter().map(|value| value * scale).collect()
    }

    fn model(id: u32, name: &str, kind: &str, local: &[f64; 3]) -> String {
        format!(
            "\tModel: {id}, \"Model::{name}\", \"{kind}\" {{\n\t\tVersion: 232\n\t\tProperties70:  {{\n\t\t\tP: \
             \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",{:?},{:?},{:?}\n\t\t}}\n\t}}\n",
            local[0], local[1], local[2]
        )
    }

    const POINTS: [[f64; 3]; 4] = [[-0.1, 1.0, 0.0], [0.1, 1.0, 0.0], [-0.1, 1.6, 0.0], [0.1, 1.6, 0.0]];
    const HIPS: [f64; 3] = [0.0, 1.0, 0.0];
    const HEAD: [f64; 3] = [0.0, 1.6, 0.0];

    #[allow(clippy::too_many_lines)]
    fn ascii(layout: &Layout) -> Vec<u8> {
        let hips_at = (layout.place)(HIPS);
        let head_local = {
            let head = (layout.place)(HEAD);
            [head[0] - hips_at[0], head[1] - hips_at[1], head[2] - hips_at[2]]
        };
        let mut out = format!(
            "; FBX 7.4.0 project file\nFBXHeaderExtension:  {{\n\tFBXHeaderVersion: 1003\n\tFBXVersion: \
             7400\n}}\nGlobalSettings:  {{\n\tVersion: 1000\n\tProperties70:  {{\n\t\tP: \"UpAxis\", \"int\", \
             \"Integer\", \"\",{}\n\t\tP: \"UpAxisSign\", \"int\", \"Integer\", \"\",{}\n\t\tP: \"FrontAxis\", \
             \"int\", \"Integer\", \"\",{}\n\t\tP: \"FrontAxisSign\", \"int\", \"Integer\", \"\",{}\n\t\tP: \
             \"CoordAxis\", \"int\", \"Integer\", \"\",0\n\t\tP: \"CoordAxisSign\", \"int\", \"Integer\", \
             \"\",{}\n\t\tP: \"UnitScaleFactor\", \"double\", \"Number\", \"\",{:?}\n\t}}\n}}\nObjects:  {{\n",
            layout.up.0, layout.up.1, layout.front.0, layout.front.1, layout.coord, layout.unit
        );
        put(
            &mut out,
            format_args!(
                "\tGeometry: 1000, \"Geometry::\", \"Mesh\" {{\n\t\tVertices: {}\n\t\tPolygonVertexIndex: {}\n\t\t\
             LayerElementNormal: 0 {{\n\t\t\tVersion: 101\n\t\t\tName: \"\"\n\t\t\tMappingInformationType: \
             \"ByVertice\"\n\t\t\tReferenceInformationType: \"Direct\"\n\t\t\tNormals: {}\n\t\t}}\n\t\t\
             LayerElementUV: 0 {{\n\t\t\tVersion: 101\n\t\t\tName: \"UVMap\"\n\t\t\tMappingInformationType: \
             \"ByVertice\"\n\t\t\tReferenceInformationType: \"Direct\"\n\t\t\tUV: {}\n\t\t}}\n\t\t\
             LayerElementMaterial: 0 {{\n\t\t\tVersion: 101\n\t\t\tName: \"\"\n\t\t\tMappingInformationType: \
             \"AllSame\"\n\t\t\tReferenceInformationType: \"IndexToDirect\"\n\t\t\tMaterials: *1 {{\n\t\t\t\ta: \
             0\n\t\t\t}}\n\t\t}}\n\t\tLayer: 0 {{\n\t\t\tVersion: 100\n\t\t\tLayerElement:  {{\n\t\t\t\tType: \
             \"LayerElementNormal\"\n\t\t\t\tTypedIndex: 0\n\t\t\t}}\n\t\t\tLayerElement:  {{\n\t\t\t\tType: \
             \"LayerElementUV\"\n\t\t\t\tTypedIndex: 0\n\t\t\t}}\n\t\t\tLayerElement:  {{\n\t\t\t\tType: \
             \"LayerElementMaterial\"\n\t\t\t\tTypedIndex: 0\n\t\t\t}}\n\t\t}}\n\t}}\n",
                list(&flat(layout, &POINTS)),
                list(&[0.0, 1.0, 3.0, -3.0]),
                list(&direction(layout, &[[0.0, 0.0, 1.0]; 4])),
                list(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
            ),
        );
        out += &model(2000, "Body", "Mesh", &[0.0; 3]);
        out += &model(2001, "Hips", "LimbNode", &hips_at);
        out += &model(2002, "Head", "LimbNode", &head_local);
        out += &model(2003, "Marker", "Null", &[0.0; 3]);
        out += "\tNodeAttribute: 3001, \"NodeAttribute::\", \"LimbNode\" {\n\t\tTypeFlags: \"Skeleton\"\n\t}\n";
        out += "\tNodeAttribute: 3002, \"NodeAttribute::\", \"LimbNode\" {\n\t\tTypeFlags: \"Skeleton\"\n\t}\n";
        out += "\tMaterial: 4000, \"Material::Skin\", \"\" {\n\t\tVersion: 102\n\t\tShadingModel: \"phong\"\n\t\t\
                Properties70:  {\n\t\t\tP: \"DiffuseColor\", \"Color\", \"\", \"A\",0.5,0.25,0.125\n\t\t}\n\t}\n";
        out += "\tTexture: 5000, \"Texture::Skin\", \"\" {\n\t\tType: \"TextureVideoClip\"\n\t\tFileName: \
                \"C:\\\\somewhere\\\\skin.png\"\n\t\tRelativeFilename: \"tex\\\\skin.png\"\n\t}\n";
        out += "\tDeformer: 6000, \"Deformer::\", \"Skin\" {\n\t\tVersion: 101\n\t\tLink_DeformAcuracy: 50\n\t}\n";
        for (id, name, indexes, weights, at) in [
            (6001, "Hips", vec![0.0, 1.0], vec![1.0, 0.5], HIPS),
            (6002, "Head", vec![1.0, 2.0, 3.0], vec![0.5, 1.0, 1.0], HEAD),
        ] {
            put(
                &mut out,
                format_args!(
                    "\tDeformer: {id}, \"SubDeformer::{name}\", \"Cluster\" {{\n\t\tVersion: 100\n\t\tIndexes: {}\n\t\t\
                 Weights: {}\n\t\tTransform: {}\n\t\tTransformLink: {}\n\t}}\n",
                    list(&indexes),
                    list(&weights),
                    list(&matrix(layout, at.map(|value| -value))),
                    list(&matrix(layout, at)),
                ),
            );
        }
        out += "\tDeformer: 6003, \"Deformer::\", \"BlendShape\" {\n\t\tVersion: 100\n\t}\n";
        out += "\tDeformer: 6004, \"SubDeformer::Blink\", \"BlendShapeChannel\" {\n\t\tVersion: 100\n\t\tDeformPercent: \
                0\n\t\tFullWeights: *1 {\n\t\t\ta: 100\n\t\t}\n\t}\n";
        put(
            &mut out,
            format_args!(
                "\tGeometry: 7000, \"Geometry::Blink\", \"Shape\" {{\n\t\tVersion: 100\n\t\tIndexes: *1 {{\n\t\t\ta: \
             0\n\t\t}}\n\t\tVertices: {}\n\t\tNormals: *3 {{\n\t\t\ta: 0,0,0\n\t\t}}\n\t}}\n",
                list(&flat(layout, &[[0.0, 0.01, 0.0]])),
            ),
        );
        out += "}\nConnections:  {\n";
        for (child, parent) in [
            (2000, 0),
            (2001, 0),
            (2002, 2001),
            (2003, 0),
            (1000, 2000),
            (4000, 2000),
            (3001, 2001),
            (3002, 2002),
            (6000, 1000),
            (6001, 6000),
            (6002, 6000),
            (2001, 6001),
            (2002, 6002),
            (6003, 1000),
            (6004, 6003),
            (7000, 6004),
        ] {
            put(&mut out, format_args!("\tC: \"OO\",{child},{parent}\n"));
        }
        out += "\tC: \"OP\",5000,4000, \"DiffuseColor\"\n}\n";
        out.into_bytes()
    }

    fn put(out: &mut String, args: std::fmt::Arguments) {
        out.push_str(&args.to_string());
    }

    fn files() -> Vec<(&'static str, Vec<u8>)> {
        vec![("tex/skin.png", encoded(ImageFormat::Png))]
    }

    fn expected(point: [f64; 3]) -> [f32; 3] {
        point.map(|value| format!("{value}").parse().expect("float"))
    }

    #[test]
    fn units_and_axes_convert_to_kata_conventions_whatever_the_file_uses() {
        for layout in [METERS_Y_UP, CENTIMETERS_Z_UP, LEFT_HANDED] {
            let (tree, report) = load(&ascii(&layout), &files(), Options::default()).expect("load");
            let skeleton = tree.skeleton.as_ref().expect("skeleton");
            assert_eq!(&*skeleton.names, ["Hips", "Head"]);
            assert_eq!(&*skeleton.parents, [-1, 0]);
            let worlds = kata_kernel::world_matrices(skeleton);
            for (joint, at) in [HIPS, HEAD].into_iter().enumerate() {
                assert_near(translation_of(&worlds[joint]), expected(at));
                assert_identity(&multiply(&worlds[joint], &skeleton.inverse_binds[joint]));
            }
            let body = &tree.parts[&path("Body")];
            for (vertex, point) in POINTS.iter().enumerate() {
                assert_near(body.positions[vertex], expected(*point));
            }
            assert_eq!(body.indices.len(), 2);
            for &[a, b, c] in body.indices.iter() {
                let corner = |index: u32| Vec3::from(body.positions[index as usize]);
                let geometric = (corner(b) - corner(a)).cross(corner(c) - corner(a));
                assert!(geometric.z > 0.0, "{} {geometric:?}", layout.coord);
            }
            for normal in body.normals.as_ref().expect("normals").iter() {
                assert_near(*normal, [0.0, 0.0, 1.0]);
            }
            let skin = &tree.materials["Skin"];
            let pbr = skin.pbr_metallic_roughness.as_ref().expect("pbr");
            assert_eq!(pbr.base_color_factor, Some([0.5, 0.25, 0.125, 1.0]));
            assert_eq!(
                pbr.base_color_texture.as_ref().map(|texture| texture.image.as_str()),
                Some("tex/skin.png")
            );
            assert_eq!(tree.images["tex/skin.png"].mime_type, "image/png");
            assert_near(body.morphs[0].1.positions[0], [0.0, 0.01, 0.0]);
            assert_eq!(body.morphs[0].0, "Blink");
            assert!(
                noted(&report.losses, "1 nodes that are neither meshes nor joints"),
                "{report:?}"
            );
        }
    }

    #[test]
    fn round_trips_to_glb_and_poses() {
        let (tree, _) = load(&ascii(&CENTIMETERS_Z_UP), &files(), Options::default()).expect("load");
        assert_round_trips_and_poses(&tree, &path("Body"), "Head", [0.0, 1.6, 0.0]);
    }

    mod rig {
        use std::fmt::Write;

        use glam::{DMat4, DQuat, DVec3};

        use super::{Options, SemanticPath, assert_identity, load, multiply, noted, path, translation_of};

        fn rotation(axis: DVec3, degrees: f64) -> DMat4 {
            DMat4::from_quat(DQuat::from_axis_angle(axis, degrees.to_radians()))
        }

        fn translation(x: f64, y: f64, z: f64) -> DMat4 {
            DMat4::from_translation(DVec3::new(x, y, z))
        }

        fn bind_root() -> DMat4 {
            translation(0.0, 1.0, 0.0) * rotation(DVec3::Z, 90.0)
        }

        fn bind_arm() -> DMat4 {
            bind_root() * translation(0.5, 0.0, 0.0) * rotation(DVec3::X, 45.0)
        }

        const BODY: [[f64; 3]; 3] = [[0.0, 1.2, 0.1], [0.1, 1.3, 0.0], [-0.1, 1.3, 0.0]];
        const HAT: [[f64; 3]; 3] = [[0.1, 1.5, 0.1], [0.2, 1.5, 0.0], [0.1, 1.6, 0.0]];
        const PIN: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0]];
        const PIN_OFFSET: [f64; 3] = [0.0, 0.1, 0.0];

        fn list(values: &[f64]) -> String {
            let items: Vec<_> = values.iter().map(|value| format!("{value:?}")).collect();
            format!("*{} {{\n\t\t\ta: {}\n\t\t}}", values.len(), items.join(","))
        }

        fn geometry(out: &mut String, id: u32, points: &[[f64; 3]; 3]) {
            let flat: Vec<f64> = points.iter().flatten().copied().collect();
            write!(
                out,
                "\tGeometry: {id}, \"Geometry::\", \"Mesh\" {{\n\t\tVertices: {}\n\t\tPolygonVertexIndex: {}\n\t}}\n",
                list(&flat),
                list(&[0.0, 1.0, -3.0])
            )
            .expect("write");
        }

        fn model(out: &mut String, id: u32, name: &str, kind: &str, local: DMat4, degrees: [f64; 3]) {
            let (_, _, at) = local.to_scale_rotation_translation();
            write!(
                out,
                "\tModel: {id}, \"Model::{name}\", \"{kind}\" {{\n\t\tVersion: 232\n\t\tProperties70:  {{\n\t\t\tP: \
                 \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",{:?},{:?},{:?}\n\t\t\tP: \"Lcl Rotation\", \
                 \"Lcl Rotation\", \"\", \"A\",{:?},{:?},{:?}\n\t\t}}\n\t}}\n",
                at.x, at.y, at.z, degrees[0], degrees[1], degrees[2]
            )
            .expect("write");
        }

        fn cluster(out: &mut String, id: u32, name: &str, indexes: &[f64], weights: &[f64], bind: DMat4) {
            write!(
                out,
                "\tDeformer: {id}, \"SubDeformer::{name}\", \"Cluster\" {{\n\t\tVersion: 100\n\t\tIndexes: {}\n\t\tWeights: \
                 {}\n\t\tTransform: {}\n\t\tTransformLink: {}\n\t}}\n",
                list(indexes),
                list(weights),
                list(&bind.inverse().to_cols_array()),
                list(&bind.to_cols_array()),
            )
            .expect("write");
        }

        pub fn ascii(hat_arm_bind: DMat4) -> Vec<u8> {
            let mut out = String::from(
                "; FBX 7.4.0 project file\nFBXHeaderExtension:  {\n\tFBXHeaderVersion: 1003\n\tFBXVersion: 7400\n}\n\
                 GlobalSettings:  {\n\tVersion: 1000\n\tProperties70:  {\n\t\tP: \"UpAxis\", \"int\", \"Integer\", \
                 \"\",1\n\t\tP: \"UpAxisSign\", \"int\", \"Integer\", \"\",1\n\t\tP: \"FrontAxis\", \"int\", \
                 \"Integer\", \"\",2\n\t\tP: \"FrontAxisSign\", \"int\", \"Integer\", \"\",1\n\t\tP: \"CoordAxis\", \
                 \"int\", \"Integer\", \"\",0\n\t\tP: \"CoordAxisSign\", \"int\", \"Integer\", \"\",1\n\t\tP: \
                 \"UnitScaleFactor\", \"double\", \"Number\", \"\",100.0\n\t}\n}\nObjects:  {\n",
            );
            geometry(&mut out, 20, &BODY);
            geometry(&mut out, 21, &HAT);
            geometry(&mut out, 22, &PIN);
            model(&mut out, 10, "Root", "LimbNode", translation(0.0, 1.0, 0.0), [0.0; 3]);
            model(
                &mut out,
                11,
                "Arm",
                "LimbNode",
                translation(0.5, 0.0, 0.0),
                [0.0, 30.0, 0.0],
            );
            model(&mut out, 12, "Body", "Mesh", DMat4::IDENTITY, [0.0; 3]);
            model(&mut out, 13, "Hat", "Mesh", DMat4::IDENTITY, [0.0; 3]);
            model(
                &mut out,
                14,
                "Pin",
                "Mesh",
                translation(PIN_OFFSET[0], PIN_OFFSET[1], PIN_OFFSET[2]),
                [0.0; 3],
            );
            for id in [50, 51] {
                write!(
                    out,
                    "\tNodeAttribute: {id}, \"NodeAttribute::\", \"LimbNode\" {{\n\t\tTypeFlags: \"Skeleton\"\n\t}}\n"
                )
                .expect("write");
            }
            for id in [30, 31] {
                write!(out, "\tDeformer: {id}, \"Deformer::\", \"Skin\" {{\n\t\tVersion: 101\n\t\tLink_DeformAcuracy: 50\n\t}}\n")
                    .expect("write");
            }
            cluster(&mut out, 40, "Root", &[0.0, 1.0], &[1.0, 0.5], bind_root());
            cluster(&mut out, 41, "Arm", &[1.0, 2.0], &[0.5, 1.0], bind_arm());
            cluster(&mut out, 42, "Arm", &[0.0, 1.0, 2.0], &[1.0, 1.0, 1.0], hat_arm_bind);
            out += "}\nConnections:  {\n";
            for (child, parent) in [
                (10, 0),
                (11, 10),
                (12, 0),
                (13, 0),
                (14, 11),
                (20, 12),
                (21, 13),
                (22, 14),
                (50, 10),
                (51, 11),
                (30, 20),
                (31, 21),
                (40, 30),
                (41, 30),
                (42, 31),
                (10, 40),
                (11, 41),
                (11, 42),
            ] {
                writeln!(out, "\tC: \"OO\",{child},{parent}").expect("write");
            }
            out += "}\n";
            out.into_bytes()
        }

        fn expected(points: &[[f64; 3]; 3], through: DMat4) -> Vec<[f32; 3]> {
            points
                .iter()
                .map(|point| {
                    let moved = through.transform_point3(DVec3::from_array(*point));
                    [moved.x, moved.y, moved.z].map(|value| format!("{value}").parse().expect("float"))
                })
                .collect()
        }

        fn assert_close(actual: &[[f32; 3]], expected: &[[f32; 3]], what: &str) {
            for (a, e) in actual.iter().zip(expected) {
                let distance = glam::Vec3::from(*a).distance(glam::Vec3::from(*e));
                assert!(distance < super::TOLERANCE, "{what}: {a:?} != {e:?}");
            }
        }

        #[test]
        fn the_skeleton_is_the_bind_pose_and_parts_keep_their_bound_positions() {
            let (tree, report) = load(&ascii(bind_arm()), &[], Options::default()).expect("load");
            let skeleton = tree.skeleton.as_ref().expect("skeleton");
            assert_eq!(&*skeleton.names, ["Root", "Arm"]);
            let worlds = kata_kernel::world_matrices(skeleton);
            for (joint, bind) in [bind_root(), bind_arm()].into_iter().enumerate() {
                let at = bind.w_axis;
                super::assert_near(
                    translation_of(&worlds[joint]),
                    [at.x, at.y, at.z].map(|value| format!("{value}").parse().expect("float")),
                );
                assert_identity(&multiply(&worlds[joint], &skeleton.inverse_binds[joint]));
            }
            let rest = kata_ops::evaluate(&tree).expect("GPU");
            let part = |name: &str| -> SemanticPath { path(name) };
            assert_close(&rest[&part("Body")], &expected(&BODY, DMat4::IDENTITY), "body");
            assert_close(&rest[&part("Hat")], &expected(&HAT, DMat4::IDENTITY), "hat");
            assert_close(
                &rest[&part("Pin")],
                &expected(
                    &PIN,
                    bind_arm() * translation(PIN_OFFSET[0], PIN_OFFSET[1], PIN_OFFSET[2]),
                ),
                "pin",
            );
            assert_eq!(tree.parts[&part("Hat")].joints.as_ref().expect("joints")[0][0], 1);
            assert!(
                noted(&report.losses, "2 joints posed away from the bind pose"),
                "{report:?}"
            );
            assert!(
                noted(&report.defaults, "bound it rigidly to its parent joint \"Arm\""),
                "{report:?}"
            );
            assert!(!noted(&report.losses, "different bind matrices"), "{report:?}");
        }

        #[test]
        fn meshes_that_bind_a_joint_differently_are_reported() {
            let shifted = translation(0.05, 0.0, 0.0) * bind_arm();
            let (_, report) = load(&ascii(shifted), &[], Options::default()).expect("load");
            assert!(
                noted(&report.losses, "1 joints bound with different bind matrices"),
                "{report:?}"
            );
        }
    }

    #[test]
    fn binary_fbx_that_is_not_a_file_is_an_input_error() {
        let mut bytes = b"Kaydara FBX Binary  \0".to_vec();
        bytes.extend([0; 8]);
        match load(&bytes, &[], Options::default()) {
            Err(Error::Input(message)) => assert!(message.starts_with("FBX:"), "{message}"),
            other => panic!("expected an input error, got {other:?}"),
        }
    }
}

#[test]
fn unrecognized_files_are_input_errors_that_name_what_is_read() {
    match load(b"hello", &[], Options::default()) {
        Err(Error::Input(message)) => assert!(message.contains("glTF/GLB/VRM, FBX"), "{message}"),
        other => panic!("expected an input error, got {other:?}"),
    }
}

#[test]
fn glb_still_loads_through_the_same_door() {
    let tree = PartTree::default();
    let bytes = gltf::write(&tree).expect("write");
    let (loaded, _) = load(&bytes, &[], Options::default()).expect("load");
    assert!(loaded.parts.is_empty());
}

#[test]
fn a_skeleton_whose_joints_are_their_own_ancestors_is_refused() {
    let skeleton = kata_model::Skeleton {
        names: ["a".into(), "b".into()].into(),
        parents: [1, 0].into(),
        translations: [[0.0; 3]; 2].into(),
        rotations: [[0.0, 0.0, 0.0, 1.0]; 2].into(),
        scales: [[1.0; 3]; 2].into(),
        bind_reference: None,
        inverse_binds: [[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]; 2]
            .into(),
    };
    match kata_ops::with_skeleton(&PartTree::default(), Some(skeleton), []) {
        Err(Error::Input(message)) => assert!(message.contains("own ancestor"), "{message}"),
        other => panic!("expected an input error, got {other:?}"),
    }
}
