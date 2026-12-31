"""Ordered patch deformation, shared topology and stable fold addresses."""

import numpy as np
import pytest
from numpy.typing import NDArray

import kata
from kata.algorithms import deform, mesh
from kata.core import packing

_WINDOW = (0.0, 0.2, 0.8, 1.0)


def _grid(xyz: NDArray[np.float64]) -> tuple[kata.Geometry, list[list[int]]]:
    rows, cols, _ = xyz.shape
    cells = [
        [r * cols + c, r * cols + c + 1, (r + 1) * cols + c + 1, (r + 1) * cols + c]
        for r in range(rows - 1)
        for c in range(cols - 1)
    ]
    ids = np.arange(rows * cols, dtype=np.uint64)[::-1] + 2**63
    return (
        kata.Geometry.polygons(xyz.reshape(-1, 3), cells, 4, point_ids=ids, face_ids=np.arange(len(cells)) + 100),
        ids.reshape(rows, cols).tolist(),
    )


def _flat(rows: int = 3, columns: int = 5) -> tuple[kata.Geometry, list[list[int]]]:
    return _grid(np.array([[[x, y, 0.0] for x in range(columns)] for y in range(rows)], dtype=np.float64))


def test_patch_sculpt_moves_non_builder_grid_and_transports_attributes() -> None:
    g, ids = _flat()
    g = g.replace(
        point={"rest": g.point["position"], "morph/lift": np.tile([0, 0, 0.1], (15, 1))},
        corner={"uv": np.arange(32 * 2, dtype=np.float32).reshape(-1, 2)},
        face={"region/panel": np.ones(8, dtype=bool)},
    )
    out, report = deform.patch_sculpt(
        g, patch=ids, window=_WINDOW, radii=(1, 1), height=0.25, slide=0.2, twist_deg=30.0
    )
    delta = out.point["position"] - g.point["position"]
    np.testing.assert_allclose(delta[7], [0.2, 0, 0.25], atol=1e-6)
    offset = 0.5 * (1.0 - 0.103515625)
    np.testing.assert_allclose(delta[6, 2], 0.25 * offset + np.sin(np.radians(30 * offset)), atol=1e-6)
    np.testing.assert_array_equal(delta[[0, 4, 5, 9, 10, 14]], 0)
    np.testing.assert_array_equal(out.point["rest"], out.point["position"])
    np.testing.assert_allclose(out.point["morph/lift"], g.point["morph/lift"], atol=1e-6)
    np.testing.assert_array_equal(out.corner["uv"], g.corner["uv"])
    np.testing.assert_array_equal(out.face["region/panel"], g.face["region/panel"])
    assert packing.polygon_topology_digest(out) == packing.polygon_topology_digest(g)
    assert report["folds"] == []


def test_surface_normals_follow_a_wrap_and_ignore_proxy_normals() -> None:
    angles = np.linspace(-1.2, 1.2, 7)
    g, ids = _grid(np.array([[[np.sin(t), y, np.cos(t)] for t in angles] for y in range(3)]))
    g = g.replace(point={"normal": np.tile([0, 1, 0], (21, 1))})
    args = {"patch": ids, "window": _WINDOW, "radii": (1.0, 1.0), "height": 0.2}
    row, _ = deform.patch_sculpt(g, **args, normal_mode="row")
    surface, _ = deform.patch_sculpt(g, **args)
    base = g.point["position"][8]
    assert row.point["position"][8, 0] == base[0]
    assert surface.point["position"][8, 0] < base[0]
    delta = surface.point["position"][8] - base
    np.testing.assert_allclose(delta / np.linalg.norm(delta), [np.sin(angles[1]), 0, np.cos(angles[1])], atol=1e-6)


def test_edge_crest_can_release_either_side() -> None:
    g, ids = _flat()
    with pytest.raises(ValueError, match="pin_edges=False"):
        deform.patch_sculpt(g, patch=ids, window=_WINDOW, radii=(0.1, 0.1), edge="right")
    left, _ = deform.patch_sculpt(
        g, patch=ids, window=_WINDOW, radii=(0.1, 0.1), edge="left", pin_edges=False, height=0.5
    )
    right, _ = deform.patch_sculpt(
        g, patch=ids, window=_WINDOW, radii=(0.1, 0.1), edge="right", pin_edges=False, height=0.5, peak=(-1, 2)
    )
    with pytest.raises(ValueError, match="peak"):
        deform.patch_sculpt(g, patch=ids, window=_WINDOW, radii=(0.1, 0.1), pin_edges=False, peak=(-1, 2))
    assert left.point["position"][5, 2] == right.point["position"][9, 2] == 0.5
    assert left.point["position"][9, 2] == right.point["position"][5, 2] == 0


def test_named_upstream_exit_moves_but_each_child_holds_the_shared_entry() -> None:
    base, _ = _flat()
    positions = base.point["position"].tolist()
    quads = base.corner["point"].reshape(-1, 4).tolist()
    for root, shift in (([10, 11, 12], -0.1), ([12, 13, 14], 0.1)):
        row = root
        for y in (3, 4):
            next_row = list(range(len(positions), len(positions) + len(root)))
            positions.extend([positions[i][0] + shift * (y - 2), y, 0.0] for i in root)
            quads.extend([row[i], row[i + 1], next_row[i + 1], next_row[i]] for i in range(len(root) - 1))
            row = next_row
    g = kata.Geometry.polygons(positions, quads, 4)
    g, _ = mesh.tag_region(g, "upstream", faces=list(range(8)))
    g, _ = mesh.tag_region(g, "upstream/root", line=[4, 3, 2, 1, 0])
    g, _ = mesh.tag_region(g, "left", faces=[8, 9, 10, 11])
    g, _ = mesh.tag_region(g, "left/root", line=[10, 11, 12])
    g, _ = mesh.tag_region(g, "right", faces=[12, 13, 14, 15])
    g, _ = mesh.tag_region(g, "right/root", line=[12, 13, 14])
    out, _ = deform.patch_sculpt(g, patch="upstream", window=_WINDOW, radii=(1.0, 1.0), domain=(0.0, 0.5), height=0.5)
    assert out.point["position"][12, 2] == 0.5
    child, _ = deform.patch_sculpt(out, patch="left", window=_WINDOW, radii=(1.0, 1.0), height=0.3)
    child, _ = deform.patch_sculpt(child, patch="right", window=_WINDOW, radii=(1.0, 1.0), height=0.3)
    np.testing.assert_array_equal(child.point["position"][10:15], out.point["position"][10:15])
    assert child.point["position"][16, 2] > out.point["position"][16, 2]
    assert child.point["position"][22, 2] > out.point["position"][22, 2]
    assert packing.polygon_topology_digest(child) == packing.polygon_topology_digest(g)
    explicit, _ = deform.patch_sculpt(
        g,
        patch=[list(range(i, i + 5)) for i in (0, 5, 10)],
        window=_WINDOW,
        radii=(1.0, 1.0),
        domain=(0.0, 0.5),
        height=0.5,
    )
    np.testing.assert_array_equal(explicit.point["position"][10:15], g.point["position"][10:15])


def test_collapsed_quad_reports_polygon_and_cell_and_rigid_roll_does_not() -> None:
    g, ids = _flat(2, 2)
    moved, report = deform.patch_sculpt(
        g,
        patch=ids,
        window=_WINDOW,
        radii=(0.25, 0.25),
        domain=(0.25, 0.75),
        edge="left",
        pin_edges=False,
        slide=1.0,
    )
    np.testing.assert_array_equal(moved.point["position"][[0, 2]], moved.point["position"][[1, 3]])
    assert (
        report["folds"]
        == [
            {"face_id": 100, "row": 0, "col": 0, "kind": "collapsed", "layer": "rest"},
        ]
        * 2
    )
    assert report["warnings"]
    rolled, control = deform.patch_sculpt(
        g,
        patch=ids,
        window=_WINDOW,
        radii=(1e9, 1e9),
        domain=(0.25, 0.75),
        pin_edges=False,
        twist_deg=150.0,
    )
    assert rolled.point["position"][1, 0] < rolled.point["position"][0, 0]
    assert control["folds"] == []


def test_rejects_incomplete_named_region_and_non_quad_cells() -> None:
    g, ids = _flat()
    with pytest.raises(ValueError, match="exactly one quad"):
        deform.patch_sculpt(g, patch=[ids[0][:2], ids[2][:2]], window=_WINDOW, radii=(1.0, 1.0))
    g, _ = mesh.tag_region(g, "patch", faces=[100, 107])
    g, _ = mesh.tag_region(g, "patch/root", line=ids[0][:2])
    with pytest.raises(ValueError, match="every face"):
        deform.patch_sculpt(g, patch="patch", window=_WINDOW, radii=(1.0, 1.0))


def test_drifting_asymmetric_crest_uses_mapped_arc_length() -> None:
    g, ids = _grid(np.array([[[x, y, 0.0] for x in range(5)] for y in (0.0, 0.5, 1.0, 2.0)]))
    out, _ = deform.patch_sculpt(
        g,
        patch=ids,
        window=(0.0, 0.1, 0.9, 1.0),
        radii=(0.25, 0.5),
        peak=(0.25, 0.75),
        domain=(0.0, 0.5),
        height=1.0,
        pin_edges=False,
    )
    height = out.point["position"][:, 2].reshape(4, 5)
    assert height[0].tolist() == [0.0] * 5
    assert height[1, 1] == pytest.approx(1.0 - 0.103515625)
    assert height[3, 2] == 1.0
    assert height[3, 1] == 0.0
    assert height[3, 3] == 0.5
