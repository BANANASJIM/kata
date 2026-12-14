use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bending {
    pub length_m: f32,
    pub normal_weight: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Strain {
    pub length_m: f32,
    pub ceiling_m: f32,
    pub target: f32,
    pub ratio: [f32; 2],
    pub passes: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bending: Option<Bending>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub settle_m: Option<f32>,
}

impl Strain {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.length_m <= 0.
            || self.ceiling_m < self.length_m
            || self.target <= 0.
            || self.ratio[0] <= 0.
            || self.ratio[0] > 1.
            || self.ratio[1] < 1.
            || self.passes.is_empty()
            || self.passes.contains(&0)
            || self.settle_m.is_some_and(|s| s <= 0.)
        {
            return Err("strain needs positive lengths, ceiling_m >= length_m, positive target and passes, and positive ratio bounds spanning one".into());
        }
        if let Some(b) = &self.bending
            && (b.length_m <= 0. || b.normal_weight < 0.)
        {
            return Err("bending needs positive length_m and nonnegative normal_weight".into());
        }
        Ok(())
    }
}
