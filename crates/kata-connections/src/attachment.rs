use crate::{Amount, Capture, Connections, Group, Inherit, Kind, Sample, Site, Source};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attachment {
    id: String,
    support: String,
    kind: Kind,
    #[serde(skip_serializing_if = "Option::is_none")]
    weight: Option<Amount>,
    #[serde(skip_serializing_if = "Option::is_none")]
    morphs: Option<Inherit>,
    points: Vec<(u64, Sample)>,
}

impl Connections {
    pub(super) fn into_attachments(mut self) -> Vec<Attachment> {
        self.groups
            .into_iter()
            .map(|group| {
                let points = group
                    .point_ids
                    .into_iter()
                    .map(|id| {
                        let Capture::Sample(sample) = self.sites.remove(&id).expect("captured point").capture else {
                            unreachable!("surface captures use triangle samples")
                        };
                        (id, sample)
                    })
                    .collect();
                Attachment {
                    id: group.id,
                    support: group.support,
                    kind: group.kind,
                    weight: group.weight,
                    morphs: group.morphs,
                    points,
                }
            })
            .collect()
    }

    pub(super) fn from_attachments(attachments: Vec<Attachment>) -> Self {
        let mut links = Self::default();
        for attachment in attachments {
            let ids = attachment.points.iter().map(|(id, _)| *id).collect::<Vec<_>>();
            links.added.push(ids.clone());
            let mut group = Group::new(attachment.id, attachment.support, ids, Source::Explicit);
            group.kind = attachment.kind;
            group.weight = attachment.weight;
            group.morphs = attachment.morphs;
            links.groups.push(group);
            for (id, sample) in attachment.points {
                links.sites.insert(id, Site::new(Capture::Sample(sample)));
            }
        }
        links
    }
}
