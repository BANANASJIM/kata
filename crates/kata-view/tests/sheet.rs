use kata_view::{Tile, sheet};

#[test]
fn lines_join_their_points_under_the_marks() {
    let [line, mark] = [[0, 0, 255, 255], [255, 0, 0, 255]];
    let mut tile = Tile::new([16, 8], &[[0, 0, 0, 255]; 16 * 8]);
    tile.lines = vec![(vec![[1.0, 1.0], [13.0, 1.0], [13.0, 6.0]], line)];
    tile.marks = vec![([13.0, 1.0], mark)];
    let png = sheet(&[tile], 1, 0).expect("a sheet encodes");
    let image = image::load_from_memory(&png).expect("a PNG").to_rgba8();
    let color = |x, y| image.get_pixel(x, y).0;
    assert!((1..13).all(|x| color(x, 1) == line) && (2..=6).all(|y| color(13, y) == line));
    assert_eq!(
        (color(13, 1), color(0, 0), color(5, 4)),
        (mark, [0, 0, 0, 255], [0, 0, 0, 255])
    );
}
