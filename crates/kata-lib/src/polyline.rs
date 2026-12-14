/// Running length along `row`, starting at zero, with `distance` measuring each step.
pub fn arc_lengths<T: Copy>(row: &[T], distance: impl Fn(T, T) -> f32) -> Vec<f32> {
    let mut lengths = vec![0.];
    for pair in row.windows(2) {
        lengths.push(lengths[lengths.len() - 1] + distance(pair[0], pair[1]));
    }
    lengths
}
