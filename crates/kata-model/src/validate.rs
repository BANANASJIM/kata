use std::collections::BTreeSet;

use serde_json::{Value, json};

use crate::{Anchor, Attribute, Mesh, Skeleton, Step, Values};

/// One named field of a part, borrowed.
pub enum Field<'a> {
    Points(&'a [[f32; 3]]),
    Uvs(&'a [[f32; 2]]),
    Indices(&'a [[u32; 3]]),
    Joints(&'a crate::SkinRows<u16>),
    Weights(&'a crate::SkinRows<f32>),
    Attribute(&'a Attribute),
    Faces(&'a [u32]),
    Sizes(&'a [u32]),
    PointIds(&'a [u64]),
    FaceIds(&'a [u64]),
    Anchor(&'a Anchor),
    Layer(i32),
    Flag(bool),
    Material(&'a str),
    Recipe(&'a [std::sync::Arc<Step>]),
}

impl Field<'_> {
    #[must_use]
    pub fn json(&self) -> Value {
        match self {
            Field::Points(rows) => json!(rows),
            Field::Uvs(rows) => json!(rows),
            Field::Indices(rows) => json!(rows),
            Field::Joints(rows) => json!(rows.iter().collect::<Vec<_>>()),
            Field::Weights(rows) => json!(rows.iter().collect::<Vec<_>>()),
            Field::Attribute(attribute) => {
                let width = attribute.width.max(1);
                let rows = match &attribute.values {
                    Values::F32(values) => json!(values.chunks(width).collect::<Vec<_>>()),
                    Values::I32(values) => json!(values.chunks(width).collect::<Vec<_>>()),
                };
                json!({"level": attribute.level, "carry": attribute.carry, "rows": rows, "edges": attribute.edges})
            }
            Field::Faces(rows) | Field::Sizes(rows) => json!(rows),
            Field::PointIds(rows) | Field::FaceIds(rows) => json!(rows),
            Field::Anchor(anchor) => json!(anchor),
            Field::Layer(layer) => json!(layer),
            Field::Flag(on) => json!(on),
            Field::Material(name) => json!(name),
            Field::Recipe(steps) => crate::recipe::describe(steps),
        }
    }

    /// Rows per vertex, for the fields that have one row for each.
    fn vertex_rows(&self) -> Option<usize> {
        match self {
            Field::Points(rows) => Some(rows.len()),
            Field::Uvs(rows) => Some(rows.len()),
            Field::Joints(rows) => Some(rows.len()),
            Field::Weights(rows) => Some(rows.len()),
            Field::PointIds(rows) => Some(rows.len()),
            _ => None,
        }
    }
}

impl Mesh {
    /// Every present field under its name, like `morphs.blink.positions`, in a fixed order.
    #[must_use]
    pub fn fields(&self) -> Vec<(String, Field<'_>)> {
        let mut fields = vec![
            ("positions".to_owned(), Field::Points(&self.positions)),
            ("indices".to_owned(), Field::Indices(&self.indices)),
        ];
        let mut put = |name: String, field| fields.push((name, field));
        if let Some(c) = &self.polygon_sizes {
            put("polygon_sizes".into(), Field::Sizes(c));
        }
        if let Some(c) = &self.point_ids {
            put("point_ids".into(), Field::PointIds(c));
        }
        if let Some(c) = &self.face_ids {
            put("face_ids".into(), Field::FaceIds(c));
        }
        if let Some(c) = &self.normals {
            put("normals".into(), Field::Points(c));
        }
        if let Some(c) = &self.uvs {
            put("uvs".into(), Field::Uvs(c));
        }
        if let Some(c) = &self.joints {
            put("joints".into(), Field::Joints(c));
        }
        if let Some(c) = &self.weights {
            put("weights".into(), Field::Weights(c));
        }
        if let Some(name) = &self.material {
            put("material".into(), Field::Material(name));
        }
        if let Some(layer) = self.layer {
            put("layer".into(), Field::Layer(layer));
        }
        if let Some(on) = self.smooth_grazing {
            put("smooth_grazing".into(), Field::Flag(on));
        }
        if !self.recipe.is_empty() {
            put("recipe".into(), Field::Recipe(&self.recipe));
        }
        for (name, attribute) in &self.attributes {
            put(format!("attributes.{name}"), Field::Attribute(attribute));
        }
        for (name, morph) in &self.morphs {
            put(format!("morphs.{name}.positions"), Field::Points(&morph.positions));
            if let Some(c) = &morph.normals {
                put(format!("morphs.{name}.normals"), Field::Points(c));
            }
        }
        for (name, region) in &self.regions {
            put(format!("regions.{name}"), Field::Faces(region));
        }
        for (name, anchor) in &self.landmarks {
            put(format!("landmarks.{name}"), Field::Anchor(anchor));
        }
        fields
    }

    /// The first inconsistency between the part's columns, as a message.
    pub fn validate(&self) -> Result<(), String> {
        let vertices = self.positions.len();
        let faces = self.indices.len();
        if let Some(&index) = self
            .indices
            .iter()
            .flatten()
            .max()
            .filter(|&&index| index as usize >= vertices)
        {
            return Err(format!(
                "indices reference vertex {index}; valid vertices are 0..{vertices}"
            ));
        }
        if self.joints.is_some() != self.weights.is_some() {
            return Err("joints and weights go together; give both or neither".into());
        }
        if let (Some(j), Some(w)) = (&self.joints, &self.weights)
            && (j.width == 0
                || j.width != w.width
                || !j.values.len().is_multiple_of(j.width)
                || !w.values.len().is_multiple_of(w.width))
        {
            return Err("joints and weights need the same positive row width".into());
        }
        for (name, field) in self.fields() {
            if let Field::Points(rows) = &field
                && name.ends_with("positions")
                && let Some(i) = rows.as_flattened().iter().position(|x| !x.is_finite())
            {
                return Err(format!("{name}[{}][{}] must be finite", i / 3, i % 3));
            }
            if let Some(count) = field.vertex_rows().filter(|&count| count != vertices) {
                return Err(format!(
                    "{name} has {count} rows; positions has {vertices}, so it needs {vertices}"
                ));
            }
        }
        if let Some(sizes) = &self.polygon_sizes {
            self.validate_polygons(sizes)?;
        }
        for (name, attribute) in &self.attributes {
            attribute.validate(name, self)?;
        }
        if let Some(ids) = &self.face_ids {
            let polygons = self.polygon_count();
            if ids.len() != polygons {
                return Err(format!(
                    "face_ids has {} rows; there are {polygons} polygons, so it needs {polygons}",
                    ids.len()
                ));
            }
            let mut sorted = ids.to_vec();
            sorted.sort_unstable();
            if let Some([twice, _]) = sorted.windows(2).find(|pair| pair[0] == pair[1]) {
                return Err(format!("face_ids has {twice} twice; each polygon needs its own ID"));
            }
        }
        for (name, region) in &self.regions {
            if let Some(&face) = region.iter().find(|&&face| face as usize >= faces) {
                return Err(format!(
                    "regions.{name} references face {face}; valid faces are 0..{faces}"
                ));
            }
        }
        for (name, anchor) in &self.landmarks {
            if anchor.face as usize >= faces {
                return Err(format!(
                    "landmarks.{name} is on face {}; valid faces are 0..{faces}",
                    anchor.face
                ));
            }
        }
        Ok(())
    }
}

impl Mesh {
    fn validate_polygons(&self, sizes: &[u32]) -> Result<(), String> {
        let faces = self.indices.len();
        if let Some((polygon, size)) = sizes.iter().enumerate().find(|&(_, &size)| size < 3) {
            return Err(format!(
                "polygon_sizes[{polygon}] is {size}; a polygon has at least 3 corners"
            ));
        }
        let covered: usize = sizes.iter().map(|&size| size as usize - 2).sum();
        if covered != faces {
            return Err(format!(
                "polygon_sizes covers {covered} triangles (n - 2 per polygon); indices has {faces}; give                  polygon_sizes=None to drop the polygons"
            ));
        }
        let mut start = 0;
        for (polygon, &size) in sizes.iter().enumerate() {
            let fan = &self.indices[start..start + size as usize - 2];
            if let Some((offset, pair)) = fan
                .windows(2)
                .enumerate()
                .find(|(_, pair)| pair[1][0] != fan[0][0] || pair[1][1] != pair[0][2])
            {
                let triangle = start + offset + 1;
                return Err(format!(
                    "polygon {polygon} fans from corner {}: triangle {triangle} must start [{}, {}]; got {:?}",
                    fan[0][0], fan[0][0], pair[0][2], pair[1]
                ));
            }
            start += fan.len();
        }
        Ok(())
    }
}

impl Skeleton {
    /// The first inconsistency in the joint columns or the parent forest, as a message.
    pub fn validate(&self) -> Result<(), String> {
        let joints = self.names.len();
        if joints == 0 {
            return Err("a skeleton has at least one joint; give None for no skeleton".into());
        }
        for (name, count) in [
            ("parents", self.parents.len()),
            ("translations", self.translations.len()),
            ("rotations", self.rotations.len()),
            ("scales", self.scales.len()),
            ("inverse_binds", self.inverse_binds.len()),
        ] {
            if count != joints {
                return Err(format!(
                    "skeleton {name} has {count} rows; names has {joints}, so it needs {joints}"
                ));
            }
        }
        if self
            .bind_reference
            .as_ref()
            .is_some_and(|rows| rows.len() != joints || !rows.iter().flatten().flatten().all(|x| x.is_finite()))
        {
            return Err("bind_reference needs one finite matrix per joint".into());
        }
        if let Some((joint, parent)) = self.parents.iter().enumerate().find(|&(joint, &parent)| {
            parent < -1 || usize::try_from(parent).is_ok_and(|parent| parent >= joints || parent == joint)
        }) {
            return Err(format!(
                "joint {joint} has parent {parent}; valid parents are -1 (root) or another joint 0..{joints}"
            ));
        }
        let cyclic = (0..joints).find(|&start| {
            let mut at = start;
            for _ in 0..joints {
                match usize::try_from(self.parents[at]) {
                    Ok(parent) => at = parent,
                    Err(_) => return false,
                }
            }
            true
        });
        if let Some(joint) = cyclic {
            return Err(format!(
                "joint {joint} is its own ancestor; parents must form a forest, ending at -1"
            ));
        }
        let mut seen = BTreeSet::new();
        if let Some(name) = self.names.iter().find(|name| !seen.insert(*name)) {
            return Err(format!("joint name {name} appears twice; joint names must be unique"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_name_every_present_column() {
        let mesh = Mesh {
            material: Some("skin".into()),
            layer: Some(2),
            ..Mesh::default()
        };
        let names: Vec<_> = mesh.fields().into_iter().map(|(name, _)| name).collect();
        assert_eq!(names, ["positions", "indices", "material", "layer"]);
    }

    #[test]
    fn a_column_of_the_wrong_length_is_named() {
        let mesh = Mesh {
            positions: [[0.0; 3]; 2].into(),
            uvs: Some([[0.0; 2]; 3].into()),
            ..Mesh::default()
        };
        assert_eq!(
            mesh.validate().expect_err("uvs is too long"),
            "uvs has 3 rows; positions has 2, so it needs 2"
        );
    }

    fn pentagon(indices: &[[u32; 3]], sizes: &[u32]) -> Mesh {
        Mesh {
            positions: [[0.0; 3]; 6].into(),
            indices: indices.into(),
            polygon_sizes: Some(sizes.into()),
            ..Mesh::default()
        }
    }

    #[test]
    fn polygons_are_fans_of_consecutive_triangles() {
        let mesh = pentagon(&[[0, 1, 2], [0, 2, 3], [0, 3, 4], [4, 3, 5]], &[5, 3]);
        assert_eq!(mesh.validate(), Ok(()));
        let corners: Vec<_> = mesh.polygons().into_iter().map(|polygon| polygon.corners).collect();
        assert_eq!(corners, [vec![0, 1, 2, 3, 4], vec![4, 3, 5]]);
        assert_eq!(mesh.polygons()[1].triangles, 3..4);
        let triangles = Mesh {
            polygon_sizes: None,
            ..mesh
        };
        assert_eq!(triangles.polygons().len(), 4);
    }

    #[test]
    fn a_broken_fan_or_count_is_named() {
        assert_eq!(
            pentagon(&[[0, 1, 2], [0, 3, 4]], &[4]).validate(),
            Err("polygon 0 fans from corner 0: triangle 1 must start [0, 2]; got [0, 3, 4]".into())
        );
        assert!(
            pentagon(&[[0, 1, 2]], &[4])
                .validate()
                .is_err_and(|error| error.contains("covers 2 triangles"))
        );
        assert!(
            pentagon(&[[0, 1, 2]], &[2, 3])
                .validate()
                .is_err_and(|error| error.starts_with("polygon_sizes[0] is 2"))
        );
    }
}
