use kata_model::OpSpec;

/// A named group of ops that share a subject.
pub struct Domain {
    pub name: &'static str,
    pub summary: &'static str,
    pub ops: &'static [OpSpec],
}
