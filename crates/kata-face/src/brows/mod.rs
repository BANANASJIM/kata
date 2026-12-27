//! Brow-ridge motion and optional cheek lifts on the face surface.

pub mod build;
mod curves;
pub mod data;

#[cfg(test)]
mod tests {
    use super::{build::rig, curves};
    use glam::Vec3;
    use kata_kernel::curves::reversals;
    use kata_model::{Anchor, Mesh, protocol::protocol};
    use serde_json::json;

    const COLS: usize = 17;
    const STEP: f32 = 0.005;
    const SYMMETRY_M: f32 = 1e-6;

    fn grid() -> Mesh {
        let positions = (0_i16..9)
            .flat_map(|y| (-8_i16..=8).map(move |x| [f32::from(x) * STEP, f32::from(y) * STEP, STEP]))
            .collect();
        let cols = u32::try_from(COLS).expect("grid width");
        let mut triangles = Vec::new();
        for row in 0..8 {
            for column in 0..cols - 1 {
                let i = row * cols + column;
                triangles.extend([[i, i + 1, i + cols + 1], [i, i + cols + 1, i + cols]]);
            }
        }
        let mut face = Mesh {
            positions,
            polygon_sizes: Some(vec![4; triangles.len() / 2].into()),
            indices: triangles.into(),
            ..Mesh::default()
        };
        for (side, sign) in [("L", 1), ("R", -1)] {
            for (place, x, y) in [("inner", 2, 5), ("mid", 4, 5), ("outer", 6, 5), ("eye", 4, 4)] {
                let vertex = u32::try_from(8 + sign * x).expect("point column") + y * cols;
                let tri = face
                    .indices
                    .iter()
                    .position(|t| t[0] == vertex)
                    .expect("incident triangle");
                let key = if place == "eye" {
                    format!("eye.{side}.upper.00")
                } else {
                    format!("brow.{side}.{place}")
                };
                face.landmarks.insert(
                    key,
                    Anchor {
                        face: u32::try_from(tri).expect("face index"),
                        barycentric: [1., 0., 0.],
                    },
                );
            }
        }
        face
    }

    #[test]
    fn landmarks_drive_all_controls_without_rim_drift_or_reversals() {
        let mut face = grid();
        let pins = curves::pins(&face);
        let (built, rigged) = rig(face.clone(), None, None, curves::Lines::new(), false).expect("landmark rig");
        let controls = &protocol().expressions.controls["brow"];
        assert_eq!(controls.len(), 15);
        assert_eq!(rigged.expressions.len(), controls.len());
        let find = |key: &str| {
            &built
                .morphs
                .iter()
                .find(|(name, _)| name == key)
                .expect("control")
                .1
                .positions
        };
        let mut max_rim_drift = 0.0_f32;
        for key in controls {
            let delta = find(key);
            assert!(delta.iter().any(|&d| Vec3::from(d).length() > 0.));
            for &v in &pins {
                max_rim_drift = max_rim_drift.max(Vec3::from(delta[v]).length());
            }
            face.positions = built
                .positions
                .iter()
                .zip(delta.iter())
                .map(|(&p, &d)| (Vec3::from(p) + Vec3::from(d)).to_array())
                .collect();
            assert!(reversals(&built, &face).is_empty(), "{key}");
            let opposite = find(&if key.strip_suffix(".R").is_some() {
                key.replace(".R", ".L")
            } else {
                key.replace(".L", ".R")
            });
            for (i, &d) in delta.iter().enumerate() {
                let j = i / COLS * COLS + COLS - 1 - i % COLS;
                let [x, y, z] = opposite[j];
                assert!(Vec3::from(d).distance(Vec3::new(-x, y, z)) < SYMMETRY_M, "{key} at {i}");
            }
        }
        assert_eq!(max_rim_drift, 0.0);
        let inner = 5 * COLS + 10;
        assert!(find("brow.angry")[inner][0] < 0. && find("brow.angry")[inner][1] < 0.);
        assert!(find("brow.sad")[inner][1] > 0.);
        assert!(find("brow.up")[5 * COLS + 8][1] > 0.);
    }

    #[test]
    fn front_projection_mirroring_and_explicit_depth_override() {
        let mut face = grid();
        face.landmarks.clear();
        let lines = serde_json::from_value(json!({"rest":[[0.01,0.02],[0.03,0.02]]})).expect("left line");
        let (built, result) = rig(face, None, None, lines, false).expect("projected rig");
        let surface = kata_lib::project::Projector::new(&built, None).expect("surface");
        for side in ["L", "R"] {
            let auto = curves::resolve(&built, &surface, side, &curves::Lines::new()).expect("edge chain");
            assert_eq!(auto.chain.len(), 5);
            assert!((auto.line[0].z - STEP).abs() < SYMMETRY_M);
        }
        let right = result.report["brows"]["rest.R"][0][0]
            .as_f64()
            .expect("projected coordinate");
        assert!((right + 0.01).abs() < f64::from(SYMMETRY_M));
        let lines =
            serde_json::from_value(json!({"rest.R":[[-0.01,0.03,0.006],[-0.03,0.03,0.006]]})).expect("right line");
        let (_, edited) = rig(built, Some(result.known), None, lines, false).expect("explicit rig");
        assert_eq!(edited.report["brows"]["rest.L"], result.report["brows"]["rest.L"]);
        assert!(
            (edited.report["brows"]["rest.R"][0][2]
                .as_f64()
                .expect("explicit coordinate")
                - 0.006)
                .abs()
                < f64::from(SYMMETRY_M)
        );
    }
}
