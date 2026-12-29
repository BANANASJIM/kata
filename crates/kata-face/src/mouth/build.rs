use std::collections::{BTreeMap, BTreeSet};

use kata_model::{Mapping, Mesh, PartTree, Skeleton};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    clearance,
    data::{LayersConfig, Lips, OpeningSelector, data},
    frame::{MouthFrame, MouthMeta, ensure_jaw_joint, existing_jaw_pivot},
    joint, layers,
    lips::{REST, measure_profile, seal_rest},
    opening::{MouthOpening, detect_with_zone, tag_curves},
    visemes,
};
use crate::{Error, input};

pub type Binds = BTreeMap<String, Vec<(String, f32)>>;

pub struct Context {
    pub skeleton: Option<Skeleton>,
    pub joints: BTreeMap<String, String>,
}

impl Context {
    fn tree(self) -> PartTree {
        PartTree {
            skeleton: self.skeleton,
            mapping: Mapping {
                bones: self.joints,
                ..Mapping::default()
            },
            ..PartTree::default()
        }
    }
}

/// What a face remembers of its mouth in `whole["mouth"]`.
#[derive(Clone, Serialize, Deserialize)]
pub struct Known {
    pub design: Value,
    pub meta: MouthMeta,
    #[serde(default)]
    pub lips: Lips,
    #[serde(default)]
    pub morphs: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opening: Option<OpeningSelector>,
}

/// Output accompanying the rigged face mesh and skeleton.
pub struct Rigged {
    pub expressions: Binds,
    pub report: Value,
    pub known: Known,
}

fn merge_lips(known: &mut Lips, given: &Lips) {
    for (name, spec) in given {
        known.insert(name.clone(), spec.clone());
    }
}

fn attachment_drivers(
    face: &Mesh,
    opening: &MouthOpening,
    frame: &MouthFrame,
    expressions: &Binds,
    cfg: &LayersConfig,
    head: u16,
    jaw: u16,
) -> BTreeMap<&'static str, Value> {
    let mut attachments = BTreeMap::new();
    for (role, joint, gain) in [
        ("teeth_upper", head, 0.0),
        ("teeth_lower", jaw, cfg.teeth_lower_jaw_gain),
        ("tongue", jaw, cfg.tongue_jaw_gain),
    ] {
        let rotations: BTreeMap<_, _> = if gain == 0.0 {
            BTreeMap::new()
        } else {
            face.morphs
                .iter()
                .filter(|(name, _)| expressions.contains_key(name))
                .filter_map(|(name, morph)| {
                    let rotation = layers::jaw_rotation(morph, opening, frame, gain);
                    (rotation != glam::DQuat::IDENTITY)
                        .then(|| (name, glam::DMat3::from_quat(rotation).to_cols_array_2d()))
                })
                .collect()
        };
        attachments.insert(role, json!({"joint": joint, "rotations": rotations}));
    }
    attachments
}

pub fn rig(
    mut face: Mesh,
    context: Context,
    known: Option<Known>,
    design: Option<&Value>,
    lips: &Lips,
    opening_selector: Option<&OpeningSelector>,
) -> Result<(Mesh, Skeleton, Rigged), Error> {
    let data = data()?;
    let d = data.resolve(known.as_ref().map(|k| &k.design), design)?;
    let mut tree = context.tree();

    let effective_selector = opening_selector
        .cloned()
        .or_else(|| known.as_ref().and_then(|k| k.opening.clone()));
    let mut drawn = if let Some(prev) = known {
        face.morphs.retain(|(name, _)| !prev.morphs.contains(name));
        prev.lips
    } else {
        Lips::new()
    };
    merge_lips(&mut drawn, lips);

    let sym_zone = (d.spread_upper.max(d.spread_lower) + 0.5).max(2.5);
    let opening = detect_with_zone(&face, effective_selector.as_ref(), data.motion.symmetry_tol_m, sym_zone)?;
    let existing_jaw = existing_jaw_pivot(&tree, &data);
    let initial_frame = MouthFrame::from_mesh(&face, &opening, &d, existing_jaw);

    let rest_override = drawn.get(REST).and_then(Option::as_ref);
    let sealed = seal_rest(
        &mut face,
        &opening,
        &initial_frame,
        &d,
        rest_override,
        &data.motion.relax,
    )?;

    // Recompute frame after rest sealing so jaw pivot and cavity origin match final resting lip coordinates.
    let frame = MouthFrame::from_mesh(&face, &opening, &d, existing_jaw);
    let rest_measure = measure_profile(&face.positions, &face.indices, &opening, &frame);

    let authored = visemes::author(&mut face, &opening, &frame, &d, &data, &drawn)?;

    let (head, jaw) = ensure_jaw_joint(&mut tree, &data, frame.jaw_pivot)?;
    if face.joints.is_none() {
        face.joints = Some(vec![[head, 0, 0, 0]; face.positions.len()].into());
        face.weights = Some(vec![[1.0, 0.0, 0.0, 0.0]; face.positions.len()].into());
    }
    tag_curves(&mut face, &opening);

    let mut expressions: Binds = BTreeMap::new();
    for (name, _) in &face.morphs {
        if name.starts_with("mouth.") || authored.made.contains(name) {
            expressions.insert(name.clone(), vec![(name.clone(), 1.0)]);
        }
    }

    let meta = frame.meta(&d);
    let mut warnings = Vec::new();
    if !authored.kept.is_empty() {
        warnings.push(format!(
            "{} stay as the face has them. Pass them in lips to make them anew.",
            authored.kept.join(", ")
        ));
    }

    let owned_morphs: BTreeSet<String> = data
        .visemes
        .keys()
        .chain(authored.made.iter())
        .chain(drawn.keys().filter(|name| name.as_str() != REST))
        .cloned()
        .collect();

    warnings.extend(authored.warnings);
    let mut report = json!({
        "design": d,
        "meta": meta,
        "lips": authored.told,
        "sealed": sealed,
        "attachments": attachment_drivers(&face, &opening, &frame, &expressions, &data.layers, head, jaw),
        "audit_weights": data.motion.audit_weights,
        "owned_morphs": owned_morphs,
        "measurements": {
            "mouth_width_m": frame.width,
            "rest_seal_gap_m": rest_measure.max_gap_m,
            "rest_opening_height_m": rest_measure.opening_height_m,
            "rest_lip_crossings": rest_measure.lip_crossings,
            "rest_self_intersections": rest_measure.self_intersections,
            "symmetry_max_error_m": opening.symmetry_max_error_m,
            "is_symmetric": opening.is_symmetric,
            "visemes": authored.measurements,
        },
    });
    if !warnings.is_empty() {
        report["warnings"] = json!(warnings);
    }

    drawn.remove(REST);
    let known = Known {
        design: json!(d),
        meta,
        lips: drawn,
        morphs: authored.made,
        opening: effective_selector,
    };

    Ok((
        face,
        tree.skeleton.expect("mapped head and jaw"),
        Rigged {
            expressions,
            report,
            known,
        },
    ))
}

#[derive(Deserialize)]
pub struct Selection {
    pub roles: Option<BTreeSet<String>>,
    pub tessellation: Option<Value>,
}

pub fn layers(
    face: &Mesh,
    context: Context,
    known: &Known,
    design: Option<&Value>,
    selection: Selection,
) -> Result<(BTreeMap<String, Mesh>, Value), Error> {
    let data = data()?;
    let tess = data.resolve_tessellation(selection.tessellation.as_ref())?;
    let d = data.resolve(Some(&known.design), design)?;
    let tree = context.tree();

    let all_roles: BTreeSet<String> = data.roles.iter().cloned().collect();
    let roles = match selection.roles {
        None => all_roles,
        Some(selected) => {
            if selected.is_empty() {
                return Err(input(format!(
                    "roles must name at least one mouth layer ({})",
                    data.roles.join(", ")
                )));
            }
            if let Some(unknown) = selected.difference(&all_roles).next() {
                return Err(input(format!(
                    "no mouth role {unknown}; the roles are {}",
                    data.roles.join(", ")
                )));
            }
            selected
        }
    };

    let head = joint(&tree, &data.joints.fixed)?;
    let jaw = joint(&tree, &data.joints.moving)?;
    let sym_zone = (d.spread_upper.max(d.spread_lower) + 0.5).max(2.5);
    let opening = detect_with_zone(face, known.opening.as_ref(), data.motion.symmetry_tol_m, sym_zone)?;
    let jaw_pivot = existing_jaw_pivot(&tree, &data).or_else(|| Some(glam::DVec3::from(known.meta.jaw_pivot)));
    let frame = MouthFrame::from_mesh(face, &opening, &d, jaw_pivot);

    let mut built = BTreeMap::new();
    if roles.contains("cavity") {
        built.insert(
            "cavity".to_owned(),
            layers::build_cavity(face, &opening, &frame, &d, &data.layers, &tess, head, jaw),
        );
    }
    if roles.contains("teeth_upper") {
        built.insert(
            "teeth_upper".to_owned(),
            layers::build_teeth(face, &opening, &frame, &d, &data.layers, &tess, true, head),
        );
    }
    if roles.contains("teeth_lower") {
        built.insert(
            "teeth_lower".to_owned(),
            layers::build_teeth(face, &opening, &frame, &d, &data.layers, &tess, false, jaw),
        );
    }
    if roles.contains("tongue") {
        built.insert(
            "tongue".to_owned(),
            layers::build_tongue(face, &opening, &frame, &d, &data.layers, &tess, jaw),
        );
    }

    let clearance_report = clearance::verify_and_adjust(face, &frame, &d, &data.clearance, &mut built, &data.motion);

    let report = json!({
        "design": d,
        "tessellation": tess,
        "meta": frame.meta(&d),
        "clearance": clearance_report,
    });
    Ok((built, report))
}
