mod material;
mod morph;
mod place;
mod read;
mod skin;
mod write;

use glam::Mat4;
use gltf::Node;
use gltf::json::mesh::Semantic;
use kata_model::PathError;
use serde::{Deserialize, Serialize};

pub use material::{TextureLookup, index_textures};
pub use read::{part_path, read};
pub use write::{Built, build, build_with_textures, vertex_attributes};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gltf(#[from] gltf::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Path(#[from] PathError),
    #[error("{0}")]
    Unsupported(String),
}

#[derive(Default, Serialize, Deserialize)]
struct MeshExtras {
    #[serde(rename = "targetNames", default, skip_serializing_if = "Vec::is_empty")]
    target_names: Vec<String>,
    #[serde(rename = "KATA_skin_width", default, skip_serializing_if = "Option::is_none")]
    width: Option<usize>,
}

pub const MTOON: &str = "VRMC_materials_mtoon";
const IDENTITY: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d();

const fn core_attribute(name: &Semantic) -> bool {
    matches!(
        name,
        Semantic::Positions | Semantic::Normals | Semantic::TexCoords(0) | Semantic::Joints(_) | Semantic::Weights(_)
    )
}

fn label(node: &Node) -> String {
    node.name()
        .map_or_else(|| format!("#{}", node.index()), |name| format!("{name:?}"))
}
