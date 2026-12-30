/// Disjoint sets of the rows `0..n`. The lowest row of a set names it.
pub struct Sets(Vec<usize>);

impl Sets {
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self((0..n).collect())
    }

    pub fn root(&mut self, mut row: usize) -> usize {
        while self.0[row] != row {
            self.0[row] = self.0[self.0[row]];
            row = self.0[row];
        }
        row
    }

    pub fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.root(a), self.root(b));
        if a < b {
            self.0[b] = a;
        } else {
            self.0[a] = b;
        }
    }

    /// The name of the set of every row.
    #[must_use]
    pub fn roots(mut self) -> Vec<u32> {
        (0..self.0.len())
            .map(|row| u32::try_from(self.root(row)).expect("rows fit u32"))
            .collect()
    }
}
