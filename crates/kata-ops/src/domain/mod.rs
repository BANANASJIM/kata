pub mod anatomy;
pub mod body;
pub mod check;
pub mod deform;
pub mod expression;
pub mod face;
pub mod garment;
pub mod hair;
pub mod history;
pub mod layer;
pub mod mesh;
pub mod param;
pub mod rig;
pub mod sculpt;
pub mod shading;
pub mod skin;
pub mod surface;
pub mod turnaround;
pub mod view;

use crate::Domain;

pub const DOMAINS: &[&Domain] = &[
    &anatomy::DOMAIN,
    &body::DOMAIN,
    &check::DOMAIN,
    &deform::DOMAIN,
    &expression::DOMAIN,
    &face::DOMAIN,
    &garment::DOMAIN,
    &hair::DOMAIN,
    &history::DOMAIN,
    &layer::DOMAIN,
    &mesh::DOMAIN,
    &param::DOMAIN,
    &rig::DOMAIN,
    &sculpt::DOMAIN,
    &shading::DOMAIN,
    &skin::DOMAIN,
    &surface::DOMAIN,
    &turnaround::DOMAIN,
    &view::DOMAIN,
];
