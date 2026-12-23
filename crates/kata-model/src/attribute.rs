use std::collections::BTreeMap;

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

/// The column name behind a key of `Mesh::attributes`. Columns of several levels can share a name; the last one packed
/// has it as its key, and the others add their level, as in `color@point`.
#[must_use]
pub fn bare_name(key: &str, level: Level) -> &str {
    key.strip_suffix(level.suffix()).unwrap_or(key)
}

/// Adds a column under its name, moving a column of another level that holds the name to its own key.
pub fn insert_column(columns: &mut BTreeMap<String, Attribute>, name: &str, column: Attribute) {
    if let Some(held) = columns.remove(name)
        && held.level != column.level
    {
        columns.insert(format!("{name}{}", held.level.suffix()), held);
    }
    columns.insert(name.to_owned(), column);
}

impl Mesh {
    /// The column of one level by its name.
    #[must_use]
    pub fn column(&self, level: Level, name: &str) -> Option<&Attribute> {
        self.attributes
            .get(name)
            .filter(|column| column.level == level)
            .or_else(|| self.attributes.get(&format!("{name}{}", level.suffix())))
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

    pub(crate) fn validate(&self, name: &str, mesh: &Mesh) -> Result<(), String> {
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
        let float_only = matches!(self.carry, Carry::Linear | Carry::LinearInIsland | Carry::Weights);
        if float_only && matches!(self.values, Values::I32(_)) {
            return Err(format!(
                "attributes.{name} holds i32 with carry {:?}; integers carry as majority, edge_split, derive or \
                 recompute",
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
    fn columns_of_several_levels_share_a_name() {
        let column = |level, value: f32| Attribute {
            level,
            ..Attribute::floats(1, [value])
        };
        let mut mesh = Mesh::default();
        for (level, value) in [(Level::Point, 1.0), (Level::Corner, 2.0), (Level::Corner, 3.0)] {
            insert_column(&mut mesh.attributes, "color", column(level, value));
        }
        assert_eq!(mesh.attributes.keys().collect::<Vec<_>>(), ["color", "color@point"]);
        assert_eq!(mesh.column(Level::Point, "color"), Some(&column(Level::Point, 1.0)));
        assert_eq!(mesh.column(Level::Corner, "color"), Some(&column(Level::Corner, 3.0)));
        assert_eq!(mesh.column(Level::Face, "color"), None);
        assert_eq!(bare_name("color@point", Level::Point), "color");
        assert_eq!(bare_name("color@point", Level::Corner), "color@point");
    }
}
