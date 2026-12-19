use super::{data::Contour, opening::MIN_CHAIN};
use crate::{Error, input};
impl Contour {
    pub fn validate(&self) -> Result<(), Error> {
        self.validate_trace(self)
    }

    pub fn validate_trace(&self, source: &Self) -> Result<(), Error> {
        let (a, b) = (&self.upper, &self.lower);
        for lid in [a, b] {
            if lid.len() < MIN_CHAIN || !lid.iter().flatten().all(|x| x.is_finite()) {
                return Err(input("trace each lid with both corners and an interior point"));
            }
            if lid.windows(2).any(|p| p[0] == p[1]) {
                return Err(input("adjacent points on a lid must be distinct"));
            }
        }
        for (corner, i, j) in [("inner", 0, 0), ("outer", a.len() - 1, b.len() - 1)] {
            if a[i] != b[j] {
                return Err(input(format!(
                    "{corner} corner differs: upper {:?}, lower {:?}. Give both lids the same corners, inner to outer.",
                    source.upper[i], source.lower[j]
                )));
            }
        }
        if a[0][0] >= a[a.len() - 1][0] {
            return Err(input("trace both lids from the inner corner to the outer corner"));
        }
        if let Some(r) = &self.recess {
            if r.upper.len() != a.len()
                || r.lower.len() != b.len()
                || !r.upper.iter().chain(&r.lower).all(|x| x.is_finite())
            {
                return Err(input("give one finite profile coordinate per front point on each lid"));
            }
            if r.upper[0] != 0. || r.lower[0] != 0. || r.upper.last() != r.lower.last() {
                return Err(input("lid recesses must start at zero and agree at the outer corner"));
            }
        }
        let integral = |lid: &[[f64; 2]]| {
            lid.windows(2)
                .map(|p| (p[1][0] - p[0][0]) * (p[1][1] + p[0][1]))
                .sum::<f64>()
        };
        if integral(a) <= integral(b) {
            return Err(input("trace an open eye with the upper lid above the lower"));
        }
        Ok(())
    }
}
