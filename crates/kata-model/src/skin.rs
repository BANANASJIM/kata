//! Vertex skin columns. A row spans as many four-component glTF sets as it needs.
use crate::Column;
use std::ops::Index;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SkinRows<T> {
    pub width: usize,
    pub values: Column<T>,
}

impl<T> SkinRows<T> {
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len() / self.width
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn iter(&self) -> std::slice::ChunksExact<'_, T> {
        self.values.chunks_exact(self.width)
    }

    #[must_use]
    pub fn get(&self, i: usize) -> Option<&[T]> {
        self.iter().nth(i)
    }
}

impl<T> Index<usize> for SkinRows<T> {
    type Output = [T];
    fn index(&self, i: usize) -> &Self::Output {
        &self.values[i * self.width..(i + 1) * self.width]
    }
}

impl<T, const N: usize> From<Vec<[T; N]>> for SkinRows<T> {
    fn from(rows: Vec<[T; N]>) -> Self {
        Self {
            width: N,
            values: rows.into_flattened().into(),
        }
    }
}

impl<T, const N: usize> FromIterator<[T; N]> for SkinRows<T> {
    fn from_iter<I: IntoIterator<Item = [T; N]>>(iter: I) -> Self {
        iter.into_iter().collect::<Vec<_>>().into()
    }
}

pub type SkinColumns = (SkinRows<u16>, SkinRows<f32>);

#[must_use]
pub fn skin_columns(rows: Vec<Vec<(u16, f32)>>, minimum: usize) -> SkinColumns {
    let width = rows.iter().map(Vec::len).max().unwrap_or_default().max(minimum);
    let (joints, weights): (Vec<_>, Vec<_>) = rows
        .into_iter()
        .flat_map(|mut row| {
            row.resize(width, (0, 0.));
            row
        })
        .unzip();
    (
        SkinRows {
            width,
            values: joints.into(),
        },
        SkinRows {
            width,
            values: weights.into(),
        },
    )
}

impl<T: Copy + Default> SkinRows<T> {
    #[must_use]
    pub fn quartet(&self, row: usize, set: usize) -> [T; 4] {
        let src = &self[row];
        std::array::from_fn(|slot| src.get(set * 4 + slot).copied().unwrap_or_default())
    }
}

impl<T, const N: usize, const M: usize> From<[[T; N]; M]> for SkinRows<T> {
    fn from(rows: [[T; N]; M]) -> Self {
        Vec::from(rows).into()
    }
}

impl<T: Clone> SkinRows<T> {
    pub fn iter_mut(&mut self) -> std::slice::ChunksExactMut<'_, T> {
        std::sync::Arc::make_mut(&mut self.values).chunks_exact_mut(self.width)
    }
}

impl<'a, T> IntoIterator for &'a SkinRows<T> {
    type Item = &'a [T];
    type IntoIter = std::slice::ChunksExact<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T: Clone> IntoIterator for &'a mut SkinRows<T> {
    type Item = &'a mut [T];
    type IntoIter = std::slice::ChunksExactMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl crate::Step {
    /// Local skin overrides use the same joint table as the visible mesh and saved samples.
    pub fn skin_override(&self) -> Result<Option<SkinColumns>, String> {
        let Some(value) = self.stash.get("skin") else {
            return Ok(None);
        };
        if value == &serde_json::json!([null, null]) {
            return Ok(None);
        }
        serde_json::from_value(value.clone())
            .map(Some)
            .map_err(|e| format!("saved skin: {e}"))
    }

    pub fn set_skin_override(&mut self, joints: Option<&SkinRows<u16>>, weights: Option<&SkinRows<f32>>) {
        self.stash["skin"] = serde_json::json!([joints, weights]);
    }
}
