use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::{Column, Mesh};

/// The element an attribute has one row for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    /// A point, stored on every vertex that copies it.
    #[default]
    Point,
    /// A polygon corner, stored on the vertex the corner uses; seam copies may differ.
    Corner,
    /// A polygon.
    Face,
    /// An edge, keyed by its two point IDs.
    Edge,
    /// The whole part: one row.
    Part,
}

impl Level {
    const fn suffix(self) -> &'static str {
        match self {
            Self::Point => "@point",
            Self::Corner => "@corner",
            Self::Face => "@face",
            Self::Edge => "@edge",
            Self::Part => "@part",
        }
    }
}

/// The column name behind a key of `Mesh::attributes`. Columns of several levels can share a name; the first in `Level`
/// order has it as its key, and the others add their level, as in `color@face`.
#[must_use]
pub fn bare_name(key: &str, level: Level) -> &str {
    key.strip_suffix(level.suffix()).unwrap_or(key)
}

fn level_key(level: Level, name: &str) -> String {
    format!("{name}{}", level.suffix())
}

/// Adds a column under its name in place of the one its level has, and leaves those of other levels.
pub fn insert_column(columns: &mut BTreeMap<String, Attribute>, name: &str, column: Attribute) {
    columns.remove(&level_key(column.level, name));
    let bare = match columns.remove(name) {
        Some(held) if held.level < column.level => {
            columns.insert(level_key(column.level, name), column);
            held
        }
        Some(held) if held.level > column.level => {
            columns.insert(level_key(held.level, name), held);
            column
        }
        _ => column,
    };
    columns.insert(name.to_owned(), bare);
}

impl Mesh {
    fn column_key(&self, level: Level, name: &str) -> Option<String> {
        [name.to_owned(), level_key(level, name)]
            .into_iter()
            .find(|key| self.attributes.get(key).is_some_and(|column| column.level == level))
    }

    /// The strongest resistance on any seam copy of each point. Absent means fully compliant.
    #[must_use]
    pub fn stiffness(&self) -> Option<Cow<'_, [f32]>> {
        let values = self.column(Level::Point, "stiffness")?.as_floats()?;
        let (groups, count) = crate::normals::position_groups(&self.positions);
        if count == values.len() {
            return Some(Cow::Borrowed(values));
        }
        let mut strongest = vec![0_f32; count];
        for (&group, &value) in groups.iter().zip(values) {
            strongest[group] = strongest[group].max(value);
        }
        Some(Cow::Owned(groups.iter().map(|&group| strongest[group]).collect()))
    }

    /// The column of one level by its name.
    #[must_use]
    pub fn column(&self, level: Level, name: &str) -> Option<&Attribute> {
        self.attributes.get(&self.column_key(level, name)?)
    }

    pub fn column_mut(&mut self, level: Level, name: &str) -> Option<&mut Attribute> {
        let key = self.column_key(level, name)?;
        self.attributes.get_mut(&key)
    }

    pub fn remove_column(&mut self, level: Level, name: &str) -> Option<Attribute> {
        let key = self.column_key(level, name)?;
        self.attributes.remove(&key)
    }

    /// The column with one row per vertex: the corner one, whose seam copies may differ, before the point one.
    #[must_use]
    pub fn vertex_column(&self, name: &str) -> Option<&Attribute> {
        [Level::Corner, Level::Point]
            .into_iter()
            .find_map(|level| self.column(level, name))
    }
}

/// How a topology change gives new elements their value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Carry {
    /// The weighted sum of the source rows.
    Linear,
    /// The weighted sum, from sources on the same side of any UV seam only.
    LinearInIsland,
    /// Skin influences summed per joint, the heaviest kept and renormalized.
    Weights,
    /// The value most of the parent elements hold (the heaviest on a tie).
    Majority,
    /// A surviving point keeps its exact row by ID. Split copies must agree. A new point starts at zero.
    KeepId,
    /// Connectivity supplied by the topology operation.
    Topology,
    /// Whole-value metadata retained through an edit.
    Keep,
    /// Metadata belonging to the destination slot.
    Slot,
    /// Both halves of a split edge keep its value; new edges start at zero.
    EdgeSplit,
    /// The op that changes topology generates it, as for IDs.
    Derive,
    /// Dropped and computed again from the new geometry.
    Recompute,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Values {
    F32(Column<f32>),
    I32(Column<i32>),
}

impl Values {
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::I32(values) => values.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Rows `a` and `b` of width `width` hold the same bits.
    #[must_use]
    pub fn same_rows(&self, width: usize, a: usize, b: usize) -> bool {
        let (a, b) = (a * width..(a + 1) * width, b * width..(b + 1) * width);
        match self {
            Self::F32(values) => values[a]
                .iter()
                .zip(&values[b])
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            Self::I32(values) => values[a] == values[b],
        }
    }

    /// The given rows of width `width`, in order.
    #[must_use]
    pub fn select(&self, width: usize, rows: &[usize]) -> Self {
        fn pick<T: Copy>(values: &[T], width: usize, rows: &[usize]) -> Column<T> {
            rows.iter()
                .flat_map(|&row| values[row * width..(row + 1) * width].iter().copied())
                .collect()
        }
        match self {
            Self::F32(values) => Self::F32(pick(values, width, rows)),
            Self::I32(values) => Self::I32(pick(values, width, rows)),
        }
    }

    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::F32(_) => "f32",
            Self::I32(_) => "i32",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Attribute {
    pub level: Level,
    pub carry: Carry,
    pub width: usize,
    pub values: Values,
    /// For edge attributes: the two point IDs of each row's edge, smaller first.
    pub edges: Option<Column<[u64; 2]>>,
}

impl Attribute {
    /// Floats with one row per point, carried linearly: what glTF vertex attributes hold.
    #[must_use]
    pub fn floats(width: usize, values: impl Into<Column<f32>>) -> Self {
        Self {
            level: Level::Point,
            carry: Carry::Linear,
            width,
            values: Values::F32(values.into()),
            edges: None,
        }
    }

    #[must_use]
    pub fn as_floats(&self) -> Option<&[f32]> {
        match &self.values {
            Values::F32(values) => Some(values),
            Values::I32(_) => None,
        }
    }

    #[must_use]
    pub const fn is_per_vertex(&self) -> bool {
        matches!(self.level, Level::Point | Level::Corner)
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        self.values.len() / self.width.max(1)
    }

    /// Point or corner floats of width 1 to 4 with the default carry, which glTF vertex attributes hold as they are.
    #[must_use]
    pub fn is_vertex_floats(&self) -> bool {
        matches!(self.level, Level::Point | Level::Corner)
            && matches!(self.values, Values::F32(_))
            && (1..=4).contains(&self.width)
            && self.edges.is_none()
    }

    /// One source row per point ID. Every split copy must represent the same value.
    pub fn keep_id_rows(&self, name: &str, ids: &[u64]) -> Result<HashMap<u64, usize>, String> {
        let mut rows = HashMap::with_capacity(ids.len());
        for (row, &id) in ids.iter().enumerate() {
            let first = *rows.entry(id).or_insert(row);
            if row != first && !self.values.same_rows(self.width, first, row) {
                return Err(format!("attributes.{name}: split copies of point ID {id} must agree"));
            }
        }
        Ok(rows)
    }

    pub fn validate(&self, name: &str, mesh: &Mesh) -> Result<(), String> {
        let rows = self.rows();
        if self.width == 0 || !self.values.len().is_multiple_of(self.width) {
            return Err(format!(
                "attributes.{name} has {} values for width {}; give whole rows of at least one value",
                self.values.len(),
                self.width
            ));
        }
        if (self.level == Level::Edge) != self.edges.is_some() {
            return Err(format!(
                "attributes.{name}: edge attributes give edges (point ID pairs), other levels do not"
            ));
        }
        let (needed, element) = match self.level {
            Level::Point | Level::Corner => (mesh.positions.len(), "vertices"),
            Level::Face => (mesh.polygon_count(), "polygons"),
            Level::Edge => (self.edges.as_ref().map_or(0, |edges| edges.len()), "edges"),
            Level::Part => (1, "part"),
        };
        if rows != needed {
            return Err(format!(
                "attributes.{name} is {:?}-level with {rows} rows; there are {needed} {element}, so it needs {needed}",
                self.level
            ));
        }
        if let Some(spec) = crate::standard::core_standard().attribute(self.level, name)
            && (spec.finite || spec.minimum.is_some())
        {
            let min = spec.minimum.unwrap_or(f32::NEG_INFINITY);
            let max = spec.maximum.unwrap_or(f32::INFINITY);
            if self.width != 1
                || !self
                    .as_floats()
                    .is_some_and(|rows| rows.iter().all(|v| v.is_finite() && (min..=max).contains(v)))
            {
                return Err(format!("{name} requires one finite float in [{min}, {max}] per point"));
            }
        }
        if self.carry == Carry::KeepId {
            if self.level != Level::Point {
                return Err(format!("attributes.{name}: keep_id requires a point column"));
            }
            if let Some(ids) = &mesh.point_ids {
                self.keep_id_rows(name, ids)?;
            }
        }
        let float_only = matches!(self.carry, Carry::Linear | Carry::LinearInIsland | Carry::Weights);
        if float_only && matches!(self.values, Values::I32(_)) {
            return Err(format!(
                "attributes.{name} holds i32 with carry {:?}; this rule requires floats",
                self.carry
            ));
        }
        Ok(())
    }
}

/// How a vector attribute transforms under deformation or skinning, from `python/kata/core/attributes.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorTransform {
    /// Unit normal vector: rotates by local area/tangent frame or inverse-transpose normal matrix.
    Normal,
    /// Unit tangent vector (width 3 or width 4 xyz + handedness w): rotates by linear tangent frame.
    Tangent,
    /// The way from a point to a place off the surface, such as the centre of an eyeball. Keeps its length.
    Offset,
}

/// How a built-in column of a part carries, derived from `python/kata/core/attributes.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub level: Level,
    pub carry: Carry,
    /// Scale blended rows back to unit length.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unit: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seam_copies_use_the_strongest_stiffness_for_each_position() {
        let mut mesh = Mesh {
            positions: [[0.; 3], [1.; 3], [0.; 3], [1.; 3]].into(),
            point_ids: Some([4, 9, 4, 10].into()),
            ..Mesh::default()
        };
        mesh.attributes
            .insert("stiffness".into(), Attribute::floats(1, [0., 0.5, 1., 0.]));
        let field = mesh.stiffness().expect("point field");
        assert_eq!(&field[..], &[1., 0.5, 1., 0.5]);
    }

    #[test]
    fn material_fields_require_bounded_point_scalars() {
        let mut mesh = Mesh {
            positions: [[0.; 3]; 2].into(),
            ..Mesh::default()
        };
        for (name, good) in [("stiffness", 1.), ("bending_scale", 20.)] {
            mesh.attributes.insert(name.into(), Attribute::floats(1, [0., good]));
            assert!(mesh.validate().is_ok());
            for invalid in [-0.1, f32::NAN, f32::INFINITY] {
                mesh.attributes.insert(name.into(), Attribute::floats(1, [0., invalid]));
                assert!(mesh.validate().is_err());
            }
            mesh.attributes.clear();
        }
        mesh.attributes
            .insert("stiffness".into(), Attribute::floats(1, [0., 1.1]));
        assert!(mesh.validate().is_err());
    }

    #[test]
    fn columns_of_several_levels_share_a_name() {
        let column = |level, value: f32| Attribute {
            level,
            ..Attribute::floats(1, [value])
        };
        for order in [
            [Level::Point, Level::Corner, Level::Face],
            [Level::Face, Level::Corner, Level::Point],
            [Level::Corner, Level::Face, Level::Point],
        ] {
            let mut mesh = Mesh::default();
            for (level, value) in order.into_iter().flat_map(|level| [(level, 1.0), (level, 2.0)]) {
                insert_column(&mut mesh.attributes, "color", column(level, value));
            }
            for level in order {
                insert_column(&mut mesh.attributes, "color", column(level, 3.0));
                assert_eq!(mesh.column(level, "color"), Some(&column(level, 3.0)));
            }
            assert_eq!(
                mesh.attributes.keys().collect::<Vec<_>>(),
                ["color", "color@corner", "color@face"]
            );
            assert_eq!(mesh.attributes["color"].level, Level::Point);
            assert_eq!(mesh.column(Level::Edge, "color"), None);
        }
        assert_eq!(bare_name("color@point", Level::Point), "color");
        assert_eq!(bare_name("color@point", Level::Corner), "color@point");
    }

    #[test]
    fn a_column_replaces_its_own_level_after_the_bare_name_is_free() {
        let column = |level, value: f32| Attribute {
            level,
            ..Attribute::floats(1, [value])
        };
        let mut mesh = Mesh::default();
        insert_column(&mut mesh.attributes, "color", column(Level::Corner, 1.0));
        insert_column(&mut mesh.attributes, "color", column(Level::Face, 1.0));
        assert!(mesh.remove_column(Level::Corner, "color").is_some());
        assert_eq!(mesh.vertex_column("color"), None);
        insert_column(&mut mesh.attributes, "color", column(Level::Face, 2.0));
        assert_eq!(mesh.attributes, [("color".to_owned(), column(Level::Face, 2.0))].into());
    }
}
