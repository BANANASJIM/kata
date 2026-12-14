//! Shared triangle selection and binary protocol for surface measurements.
use super::{floats, ids};
use kata_model::Mesh;
use std::io::{self, Write};

pub type Word = [u8; 8];

pub fn index(word: Word) -> usize {
    usize::try_from(u64::from_le_bytes(word)).expect("index into input array")
}

pub struct Triangles<'a> {
    mesh: &'a Mesh,
    selected: Option<&'a [u32]>,
}

impl<'a> Triangles<'a> {
    pub fn new(mesh: &'a Mesh, region: Option<&str>) -> Result<Self, String> {
        let selected = region
            .map(|name| {
                mesh.regions
                    .get(name)
                    .map(|r| &r[..])
                    .ok_or_else(|| format!("no region {name}"))
            })
            .transpose()?;
        Ok(Self { mesh, selected })
    }

    pub fn count(&self) -> usize {
        self.selected.map_or(self.mesh.indices.len(), <[u32]>::len)
    }

    pub fn face(&self, i: usize) -> u32 {
        self.selected
            .map_or_else(|| u32::try_from(i).expect("mesh index"), |s| s[i])
    }

    pub fn write(&self, out: &mut impl Write) -> io::Result<()> {
        self.write_points(out)?;
        self.write_indices(out, 0)
    }

    pub fn write_points(&self, out: &mut impl Write) -> io::Result<()> {
        floats(out, self.mesh.positions.iter().flatten().copied().map(f64::from))
    }

    pub fn write_indices(&self, out: &mut impl Write, start: usize) -> io::Result<()> {
        ids(
            out,
            (0..self.count()).flat_map(|i| self.mesh.indices[self.face(i) as usize].map(|x| start + x as usize)),
        )
    }
}
