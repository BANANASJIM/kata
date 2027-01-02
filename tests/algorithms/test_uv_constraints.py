"""UV constraints that must hold when packing and sampling multiple islands together."""

from __future__ import annotations

import numpy as np
import pytest

from kata.algorithms import mesh, texture
from kata.core.value import Geometry, Image
from tests.algorithms.test_uv_body_ux import _unit_quad_part as quad


@pytest.mark.parametrize("height", [0.6, 1.0])
def test_symmetric_unwrap_fits_unmatched_island_at_same_scale(height: float) -> None:
    body, _ = mesh.combine(
        center=quad(offset_x=-0.5), extra=quad(width_m=0.15, height_m=0.3, offset_x=3), weld_tolerance_m=None
    )
    out, _ = texture.uv_unwrap(body, symmetric=True, uv_bounds=[0, 0, 1, height])
    uv = out.corner["uv"]
    assert np.all(uv >= 0)
    assert np.all(uv <= [1, height])
    assert uv[:4, 0].mean() == pytest.approx(0.5)
    stats = texture.uv_inspect(out, resolution=256)
    assert stats["min_island_gap"] >= 0.004
    assert stats["overlap_fraction"] == 0
    density = stats["texel_density_by_region"]
    assert density["center"] == pytest.approx(density["extra"], rel=1e-5)


def test_docked_island_avoids_pin_and_refuses_blocked_dock() -> None:
    pin = quad(uv_box=(0.1, 0.1, 0.3, 0.3))
    parts = {"pin": pin, "b": quad()}
    packed, report = texture.uv_pack_atlas(parts, pinned=["pin"], docks={"b": [0, 0, 0.8, 0.8]})
    np.testing.assert_array_equal(packed["pin"].corner["uv"], pin.corner["uv"])
    assert np.all(packed["b"].corner["uv"] <= 0.8)
    assert report["overlaps"] == 0
    assert report["min_gap"] >= 0.008
    with pytest.raises(ValueError, match="pack"):
        texture.uv_pack_atlas(parts, pinned=["pin"], docks={"b": [0.1, 0.1, 0.3, 0.3]})


def test_pins_reserve_the_same_cells_before_and_after_tile_shift() -> None:
    def pack(offset: float) -> dict[str, Geometry]:
        pin = quad(uv_box=(offset + 0.1, 0.1, offset + 0.3, 0.3))
        out, report = texture.uv_pack_atlas({"pin": pin, "b": quad()}, pinned=["pin"], udim={"pin": 1002, "b": 1002})
        assert report["overlaps"] == 0
        assert report["min_gap"] >= 0.008
        return dict(out)

    local, shifted = pack(0), pack(1)
    for key in local:
        np.testing.assert_allclose(local[key].corner["uv"], shifted[key].corner["uv"], atol=1e-6)
        assert np.all(shifted[key].corner["uv"][:, 0] >= 1)


def test_incompatible_pins_are_refused() -> None:
    pin = quad(uv_box=(0.1, 0.1, 0.3, 0.3))
    with pytest.raises(ValueError, match="overlap"):
        texture.uv_pack_atlas({"x": pin, "y": pin}, pinned=["x", "y"])
    with pytest.raises(ValueError, match="margin"):
        texture.uv_pack_atlas({"x": pin, "y": quad(uv_box=(0.305, 0.1, 0.5, 0.3))}, pinned=["x", "y"])
    with pytest.raises(ValueError, match="tile"):
        texture.uv_pack_atlas({"x": quad(uv_box=(0.9, 0.1, 1.3, 0.3))}, pinned=["x"])


@pytest.mark.parametrize("right", [quad(width_m=2, height_m=2), quad(uv_box=(0, 0, 1, 0.25))])
def test_symmetric_pair_reserves_both_footprints(right: Geometry) -> None:
    out, report = texture.uv_pack_atlas({"arm.L": quad(), "arm.R": right}, symmetric=True)
    left_uv, right_uv = out["arm.L"].corner["uv"], out["arm.R"].corner["uv"]
    assert np.all(right_uv >= 0)
    assert np.all(right_uv <= 1)
    assert left_uv[:, 0].min() + right_uv[:, 0].max() == pytest.approx(1)
    assert left_uv[:, 1].min() == pytest.approx(right_uv[:, 1].min())
    assert report["min_gap"] >= 0.008
    assert report["utilization"] <= 1
    td = report["texel_density_by_part"]
    assert td["arm.L"] == pytest.approx(td["arm.R"])


@pytest.mark.parametrize("pinned", [False, True])
def test_symmetric_pair_avoids_obstacle_on_both_sides(*, pinned: bool) -> None:
    box = (0.15, 0.1, 0.45, 0.55) if pinned else (0.4, 0.4, 0.6, 0.6)
    parts = {"arm.L": quad(), "arm.R": quad(), "head": quad(uv_box=box)}
    out, report = texture.uv_pack_atlas(
        parts, symmetric=True, pinned=["head"] if pinned else [], docks=None if pinned else {"head": box}
    )
    left, right = out["arm.L"].corner["uv"], out["arm.R"].corner["uv"]
    assert left[:, 0].min() > 0.5
    np.testing.assert_allclose(left[:, 0] + right[[1, 0, 3, 2], 0], 1)
    np.testing.assert_allclose(left[:, 1], right[:, 1])
    assert report["min_gap"] >= 0.008
    assert report["overlaps"] == 0


@pytest.mark.parametrize("size", [0.2, 0.95])
def test_docks_and_free_islands_share_one_density_scale(size: float) -> None:
    out, report = texture.uv_pack_atlas(
        {"a": quad(), "b": quad()}, docks={"a": [0, 0, size, size]}, weights={"a": 2, "b": 1}
    )
    td = report["texel_density_by_part"]
    assert td["a"] / td["b"] == pytest.approx(2)
    assert np.all(out["a"].corner["uv"] <= size)
    assert report["min_gap"] >= 0.008


@pytest.mark.parametrize("box", [(2.05, 0.05, 2.95, 0.95), (-0.5, -0.5, 1.5, 1.5)])
def test_docks_must_be_tile_local(box: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError, match="tile"):
        texture.uv_pack_atlas({"q": quad()}, docks={"q": box})


def _panel() -> Geometry:
    return Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], [[0, 1, 2, 3], [1, 4, 5, 2]], 4
    )


def test_conflicting_regions_on_continuous_island_require_a_split() -> None:
    panel = _panel().replace(
        corner={"uv": [[0, 1], [0.5, 1], [0.5, 0], [0, 0], [0.5, 1], [1, 1], [1, 0], [0.5, 0]]},
        face={"region/a": [True, False], "region/b": [False, True]},
    )
    with pytest.raises(ValueError, match="split"):
        texture.uv_pack_atlas({"panel": panel}, docks={"a": [0.02, 0.02, 0.48, 0.98], "b": [0.52, 0.02, 0.98, 0.98]})


def test_concave_notch_has_same_clearance_for_every_start_corner() -> None:
    large = [[0.1, 0.9], [0.4, 0.9], [0.4, 0.4], [0.9, 0.4], [0.9, 0.1], [0.1, 0.1]]
    small = [[0.5, 0.55], [0.55, 0.55], [0.55, 0.5], [0.5, 0.5]]
    for shift in range(len(large)):
        uv = large[shift:] + large[:shift] + small
        part = Geometry.polygons([[u, 1 - v, 0] for u, v in uv], list(range(len(uv))), [6, 4]).replace(
            corner={"uv": uv}
        )
        stats = texture.uv_inspect(part, resolution=100)
        assert stats["min_island_gap_px"] == pytest.approx(10)
        assert stats["overlap_fraction"] == 0
        assert stats["flipped_triangles"] == 0
        assert stats["hv_aligned_fraction"] == pytest.approx(1)
        _, report = texture.uv_pack_atlas({"part": part}, pinned=["part"])
        assert report["overlaps"] == 0
        assert report["min_gap"] == pytest.approx(0.1)
        assert report["utilization"] == pytest.approx(0.8**2 - 0.5**2 + 0.05**2)
        assert report["flipped_triangles"] == 0


@pytest.mark.parametrize(("blue_start", "top"), [(63, 32), (42, 36)])
def test_seam_projection_and_filtering_ignore_unrelated_texels(blue_start: int, top: int) -> None:
    def rectangle(x0: int, y0: int, x1: int, y1: int) -> list[list[int]]:
        return [[x0, y1], [x1, y1], [x1, y0], [x0, y0]]

    uv = rectangle(4, 56, 20, 72) + rectangle(40, top, 42, 96)
    panel = _panel().replace(corner={"uv": np.asarray(uv) / 128})
    other = quad(offset_x=3).replace(corner={"uv": np.asarray(rectangle(blue_start, top, 80, 96)) / 128})
    combined, _ = mesh.combine(panel=panel, extra=other, weld_tolerance_m=None)
    px = np.zeros((128, 128, 3), dtype=np.uint8)
    px[56:72, 4:20, 0] = 255
    px[top:96, 40:42, 1] = 255
    px[top:96, blue_start:80, 2] = 255
    image = Image(px, "srgb")
    for part in (panel, combined):
        stitched, _ = texture.uv_bleed(image, part, bleed_px=8)
        np.testing.assert_array_equal(stitched.pixels[64, 20:28], [[0, 255, 0]] * 8)
        plain, _ = texture.uv_bleed(image, part, bleed_px=8, stitch_seams=False)
        np.testing.assert_array_equal(plain.pixels[64, 20:28], [[255, 0, 0]] * 8)


def test_atlas_identifies_collapsed_island() -> None:
    part = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]).replace(corner={"uv": [[0.2, 0.2]] * 3})
    with pytest.raises(ValueError, match=r"tri.*zero UV area"):
        texture.uv_pack_atlas({"tri": part})


@pytest.mark.parametrize("bleed_px", [1.9, np.bool_(1)])
def test_bleed_requires_integer_radius(bleed_px: object) -> None:
    image = Image(np.zeros((8, 8), dtype=np.uint8), "linear")
    with pytest.raises(TypeError, match=r"bleed_px.*integer >= 0"):
        texture.uv_bleed(image, quad(), bleed_px=bleed_px)


def test_existing_pin_tile_is_preserved_without_explicit_assignment() -> None:
    pin = quad(uv_box=(1.1, 1.1, 1.3, 1.3))
    out, report = texture.uv_pack_atlas({"pin": pin, "b": quad()}, pinned=["pin"], udim={"b": 1012})
    assert report["udim_tiles"] == [1012]
    assert report["min_gap"] >= 0.008
    np.testing.assert_array_equal(out["pin"].corner["uv"], pin.corner["uv"])


def test_symmetric_partners_must_be_movable_on_one_tile() -> None:
    parts = {"arm.L": quad(), "arm.R": quad()}
    with pytest.raises(ValueError, match="symmetric pair"):
        texture.uv_pack_atlas(parts, symmetric=True, pinned=["arm.R"])
    with pytest.raises(ValueError, match="symmetric pair"):
        texture.uv_pack_atlas(parts, symmetric=True, udim={"arm.R": 1002})


def test_empty_partner_keeps_local_dilation_instead_of_borrowing_color() -> None:
    uv = [[4, 72], [20, 72], [20, 56], [4, 56], [40, 72], [40.125, 72], [40.125, 56], [40, 56]]
    panel = _panel().replace(corner={"uv": np.asarray(uv) / 128})
    extra = quad(offset_x=3, uv_box=(41 / 128, 56 / 128, 60 / 128, 72 / 128))
    combined, _ = mesh.combine(panel=panel, extra=extra, weld_tolerance_m=None)
    px = np.zeros((128, 128, 3), dtype=np.uint8)
    px[56:72, 4:20, 0] = 255
    px[56:72, 41:60, 2] = 255
    result, report = texture.uv_bleed(Image(px, "srgb"), combined, bleed_px=8)
    np.testing.assert_array_equal(result.pixels[64, 20:28], [[255, 0, 0]] * 8)
    assert report["stitched_pixels"] == 0


def test_concave_seam_matches_triangulation_for_every_start_corner() -> None:
    a = [[8, 80], [24, 80], [24, 24], [68, 24], [68, 8], [8, 8]]
    b = [[92, 80], [120, 80], [120, 24], [92, 24]]
    positions = [[u, 128 - v, 0] for u, v in [*a, [52, 80], [52, 24]]]
    pixels = np.zeros((128, 128, 3), dtype=np.uint8)
    pixels[8:80, 8:24, 0] = pixels[8:24, 24:68, 0] = pixels[24:80, 92:120, 1] = 255
    image = Image(pixels, "srgb")

    def stitch(cells: list[list[int]]) -> Image:
        idx = [i for cell in cells for i in cell]
        uv = np.array([a[k] for k in idx] + b) / 128
        g = Geometry.polygons(positions, [*idx, 1, 6, 7, 2], [*map(len, cells), 4]).replace(corner={"uv": uv})
        out, report = texture.uv_bleed(image, g, bleed_px=8)
        assert isinstance(out, Image)
        assert report["seam_edges"] == 1
        np.testing.assert_array_equal(out.pixels[50, 24:32], [[0, 255, 0]] * 8)
        np.testing.assert_array_equal(out.pixels[50, 84:92], [[255, 0, 0]] * 8)
        assert report["stitched_pixels"] == 999
        return out

    reference = stitch([[0, 1, 2], [0, 2, 5], [5, 2, 3], [5, 3, 4]])
    order = list(range(len(a)))
    for shift in order:
        polygon = stitch([order[shift:] + order[:shift]])
        np.testing.assert_array_equal(polygon.pixels, reference.pixels)


def _sector_strip(count: int, last_direction: tuple[float, float] = (0, 1)) -> Geometry:
    positions = [[i, j, 0] for i in range(count + 1) for j in (0, 1)]
    idx = [k for i in range(count) for k in (2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1)]
    directions = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 0], last_direction])
    uv = np.array([0.5 + direction * r for direction in directions[: count + 1] for r in (0.15, 0.4)])
    return Geometry.polygons(positions, idx, 4).replace(corner={"uv": uv[idx]})


@pytest.mark.parametrize("pinned", [(), ("strip",)])
def test_atlas_rejects_overlap_within_a_continuous_strip(pinned: tuple[str, ...]) -> None:
    for count in (3, 4):
        out, report = texture.uv_pack_atlas({"strip": _sector_strip(count)}, pinned=pinned)
        assert report["islands"] == 1
        assert report["overlaps"] == 0
        assert texture.uv_inspect(out["strip"], resolution=256)["overlap_fraction"] == 0
    for strip in (_sector_strip(5), _sector_strip(5, (1, 1e-5))):
        with pytest.raises(ValueError, match=r"strip.*island 0.*overlap.*cut"):
            texture.uv_pack_atlas({"strip": strip}, pinned=pinned)


def test_atlas_rejects_folded_adjacent_faces() -> None:
    folded = _panel().replace(
        corner={"uv": [[0.1, 0.9], [0.5, 0.9], [0.5, 0.1], [0.1, 0.1], [0.5, 0.9], [0.3, 0.8], [0.3, 0.2], [0.5, 0.1]]}
    )
    with pytest.raises(ValueError, match=r"panel.*island 0.*overlap.*cut"):
        texture.uv_pack_atlas({"panel": folded})


def _region_panel(split: float) -> Geometry:
    return _panel().replace(
        face={"region/a": [True, False], "region/b": [False, True]},
        corner={
            "uv": [
                [0.1, 0.9],
                [0.5, 0.9],
                [0.5, 0.1],
                [0.1, 0.1],
                [0.5 + split, 0.9],
                [0.9, 0.9],
                [0.9, 0.1],
                [0.5 + split, 0.1],
            ]
        },
    )


def test_distinct_region_weights_require_separate_islands() -> None:
    weights = {"a": 3, "b": 1}
    with pytest.raises(ValueError, match=r"weights.*p.*split"):
        texture.uv_pack_atlas({"p": _region_panel(0)}, weights=weights)
    _, report = texture.uv_pack_atlas({"p": _region_panel(0)}, weights={"a": 3, "b": 3})
    assert report["islands"] == 1
    out, _ = texture.uv_pack_atlas({"p": _region_panel(0.1)}, weights=weights)
    density = texture.uv_inspect(out["p"], resolution=256)["texel_density_by_region"]
    assert density["a"] / density["b"] == pytest.approx(3)


@pytest.mark.parametrize("tile", [None, 1012])
def test_pin_preserves_distinct_corners_within_weld_tolerance(tile: int | None) -> None:
    panel = _region_panel(5e-6)
    udim = None if tile is None else {"p": tile}
    out, report = texture.uv_pack_atlas({"p": panel}, pinned=["p"], udim=udim)
    assert report["islands"] == 1
    expected = panel.corner["uv"] if tile is None else panel.corner["uv"] + np.float32(1)
    np.testing.assert_array_equal(out["p"].corner["uv"], expected)
