use std::borrow::Cow;

use crate::Mesh;

/// A deterministic element ID from words that name how the element came to be; order matters.
#[must_use]
pub fn element_id(words: &[u64]) -> u64 {
    words
        .iter()
        .fold(0x9E37_79B9_7F4A_7C15, |id, &word| mix(id ^ mix(word)))
}

const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const POINT: u64 = 0x0070_6f69_6e74;
const FACE: u64 = 0x6661_6365;

impl Mesh {
    /// The ID of each row's point: `point_ids` when given, otherwise one derived from the row number.
    #[must_use]
    pub fn point_keys(&self) -> Cow<'_, [u64]> {
        self.point_ids.as_deref().map_or_else(
            || {
                Cow::Owned(
                    (0..self.positions.len() as u64)
                        .map(|row| element_id(&[POINT, row]))
                        .collect(),
                )
            },
            Cow::Borrowed,
        )
    }

    /// Makes each row a copy of the point at its leader row, where rows that lead themselves keep their derived ID.
    pub fn share_points(&mut self, leaders: &[u32]) {
        self.point_ids = (0_u32..)
            .zip(leaders)
            .any(|(row, &leader)| row != leader)
            .then(|| leaders.iter().map(|&row| element_id(&[POINT, row.into()])).collect());
    }

    /// The ID of each polygon: `face_ids` when given, otherwise one derived from the polygon number.
    #[must_use]
    pub fn face_keys(&self) -> Cow<'_, [u64]> {
        self.face_ids.as_deref().map_or_else(
            || {
                Cow::Owned(
                    (0..self.polygon_count() as u64)
                        .map(|face| element_id(&[FACE, face]))
                        .collect(),
                )
            },
            Cow::Borrowed,
        )
    }

    #[must_use]
    pub fn polygon_count(&self) -> usize {
        self.polygon_sizes
            .as_ref()
            .map_or(self.indices.len(), |sizes| sizes.len())
    }

    /// The polygon each triangle belongs to.
    #[must_use]
    pub fn triangle_polygons(&self) -> Vec<u32> {
        self.polygon_sizes.as_deref().map_or_else(
            || (0..).take(self.indices.len()).collect(),
            |sizes| {
                (0..)
                    .zip(sizes)
                    .flat_map(|(polygon, &size)| std::iter::repeat_n(polygon, size as usize - 2))
                    .collect()
            },
        )
    }

    /// Drops `point_ids` or `face_ids` that no longer have one row per point or polygon, so they derive again;
    /// returns the names dropped.
    pub fn drop_stale_ids(&mut self) -> Vec<&'static str> {
        let mut dropped = Vec::new();
        if self
            .point_ids
            .as_ref()
            .is_some_and(|ids| ids.len() != self.positions.len())
        {
            self.point_ids = None;
            dropped.push("point_ids");
        }
        if self
            .face_ids
            .as_ref()
            .is_some_and(|ids| ids.len() != self.polygon_count())
        {
            self.face_ids = None;
            dropped.push("face_ids");
        }
        dropped
    }
}
