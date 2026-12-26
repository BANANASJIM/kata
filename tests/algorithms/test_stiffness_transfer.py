"""Material stiffness stays bounded during subdivision and consistent at split seams."""

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import body, connect, deform, mesh, sculpt, shape, surface, topology


@pytest.mark.parametrize("field", [[1, 1, 1, 1], [0, 1, 1, 0]])
def test_thirds_preserve_unit_fields_and_linear_ramps(field: list[int]) -> None:
    quad = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], range(4), 4)
    quad = quad.replace(point={"stiffness": field, "bending_scale": np.ones(4)})
    refined, _ = topology.subdivide_region(quad, ids=[0])
    assert len(refined.point["id"]) == 16
    np.testing.assert_array_equal(refined.point["bending_scale"], 1)
    stiffness = refined.point["stiffness"]
    if field[0]:
        np.testing.assert_array_equal(stiffness, 1)
    else:
        x = refined.point["position"][:, 0]
        np.testing.assert_array_max_ulp(stiffness, x, maxulp=1)
        np.testing.assert_array_equal(stiffness[x == 1], 1)
        np.testing.assert_array_equal(stiffness[x == 0], 0)


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("name", ["stiffness", "bending_scale"])
def test_limit_stencils_preserve_unit_fields_exactly(level: int, name: str) -> None:
    cage = surface.subd_cage([[[x, y, 0] for x in range(3)] for y in range(3)])
    view, _ = surface.subd_evaluate(cage.replace(point={name: np.ones(9)}), level=level)
    np.testing.assert_array_equal(view.point[name], 1)


def _seam() -> Geometry:
    return Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        [[0, 1, 2], [3, 4, 5]],
        point_ids=[0, 1, 2, 1, 3, 2],
    ).replace(
        corner={"uv": [[0, 0], [0.4, 0], [0, 1], [1, 0], [1, 1], [0.6, 1]]},
        face={"region/right": [False, True]},
    )


def test_stiffness_paints_every_seam_copy_and_keeps_the_seam_closed() -> None:
    held, report = shape.set_stiffness(_seam(), ids=[1])
    np.testing.assert_array_equal(held.point["stiffness"], [0, 1, 0, 1, 0, 0])
    assert report["modified_points"] == 2
    moved, _ = sculpt.sculpt(held, brush={"grab": [0, 0, 0.1]})
    np.testing.assert_array_equal(moved.point["position"][[1, 3]], held.point["position"][[1, 3]])
    assert moved.point["position"][0, 2] > 0
    released, _ = shape.set_stiffness(held, 0, region="right", mode="replace")
    np.testing.assert_array_equal(released.point["stiffness"], 0)


@pytest.mark.parametrize("edit", ["sculpt", "conform", "rbf", "weld"])
def test_coincident_copies_keep_the_strongest_pin_when_ids_differ(edit: str) -> None:
    sheet = _seam().replace(point={"id": np.arange(6)})
    for copy in (1, 3):
        held, _ = shape.set_stiffness(sheet, ids=[copy])
        if edit == "weld":
            welded, _ = mesh.weld(held)
            np.testing.assert_array_equal(welded.point["stiffness"], [0, 1, 0, 0])
        else:
            moved = _edit(edit, held, sheet, 1)
            np.testing.assert_array_equal(moved.point["position"][[1, 3]], sheet.point["position"][[1, 3]])
            assert moved.point["position"][0, 2] > 0


def test_bending_scale_uses_the_maximum_for_shared_ids_and_for_welded_positions() -> None:
    for scales in ([0.25, 1, 20, 20, 0.5, 1], [0.25, 20, 1, 1, 0.5, 20]):
        seam = _seam().replace(point={"bending_scale": scales})
        np.testing.assert_array_equal(seam.point["bending_scale"], [0.25, 20, 20, 20, 0.5, 20])
        distinct = _seam().replace(point={"id": np.arange(6), "bending_scale": scales})
        welded, _ = mesh.weld(distinct)
        np.testing.assert_array_equal(welded.point["bending_scale"], [0.25, 20, 20, 0.5])


def test_welding_parts_keeps_the_strongest_pin_in_either_order() -> None:
    left = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    right = Geometry.polygons([[1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2])
    pinned, _ = shape.set_stiffness(right.replace(point={"bending_scale": [20, 0.5, 20]}))
    for order in (["left", "right"], ["right", "left"]):
        welded, _ = mesh.combine(left=left, right=pinned, order=order, weld_tolerance_m=1e-5, validate_seams=False)
        assert len(welded.point["id"]) == 4
        np.testing.assert_array_equal(welded.point["stiffness"], np.any(welded.point["position"] != 0, axis=1))
        seam = welded.point["position"].sum(axis=1) == 1
        np.testing.assert_array_equal(welded.point["bending_scale"][seam], 20)


def test_stiffness_rejects_missing_point_tables() -> None:
    with pytest.raises(ValueError, match="geometry"):
        shape.set_stiffness(Geometry())


@pytest.mark.parametrize("near", [Geometry(), [Geometry()]])
def test_stiffness_rejects_missing_target_tables(near: Geometry | list[Geometry]) -> None:
    with pytest.raises(ValueError, match="near"):
        shape.set_stiffness(_seam(), near=near)


def _split_cage() -> tuple[Geometry, Geometry]:
    flat = surface.subd_cage([[[x, y, 0] for x in range(5)] for y in range(5)])
    positions = flat.point["position"].copy()
    positions[12] += [0.25, 0, 0.3]
    column = np.arange(2, 25, 5)
    rows = np.concatenate((np.arange(25), column))
    corners = flat.corner["point"].reshape(-1, 4).copy()
    right = np.arange(16) % 4 >= 2
    uv = positions[corners, :2]
    uv[right, :, 0] += 1
    corners[right] = np.where(corners[right] % 5 == 2, 25 + corners[right] // 5, corners[right])
    split = Geometry.polygons(positions[rows], corners, 4, point_ids=flat.point["id"][rows])
    return split.replace(corner={"uv": uv.reshape(-1, 2)}), flat


def _edit(name: str, cage: Geometry, flat: Geometry, pid: int) -> Geometry:
    raised = flat.replace(point={"position": flat.point["position"] + [0, 0, 0.5]})
    if name == "follow":
        binding = connect.bind(
            cage,
            connections=[{"id": "pull", "point_ids": [pid], "support": "base"}],
            policy={"mode": "soft", "fixed": [int(flat.point["id"][0])]},
            base=flat,
        )
        out, _ = connect.follow(cage, binding, base=raised)
    elif name == "proportion":
        segment = {"name": "bar", "axis": ["a", "b"], "side": [1, 0, 0], "kind": "long", "parts": ["part"]}
        layout = {"landmarks": {"a": [0, 0, 0], "b": [0, 4, 0]}, "segments": [segment], "ends": 0.2}
        moved, _ = body.body_proportion(layout=layout, controls={"length_scale": {"bar": 1.2}}, part=cage)
        out = moved["part"]
    elif name == "fit":
        out, _ = surface.subd_fit(cage, settings={"points": {pid: [2, 2, 0.6]}})
    elif name == "fair":
        out, _ = surface.subd_fair(cage, settings={"vertices": [pid], "fair": 0.2, "hinge": 0, "max_move_m": 0.2})
    elif name == "relax":
        out, _ = deform.surface_relax(cage, flat, iterations=1)
    elif name == "conform":
        out, _ = deform.surface_conform(cage, raised)
    elif name == "rbf":
        src = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        out, _ = deform.rbf_warp(cage, src, src + np.array([0, 0, 0.1]))
    elif name == "stroke":
        out, _ = sculpt.stroke(cage, curve=[[0, 2, 0], [4, 2, 0]], radius_m=2, brush="inflate", depth_m=0.1)
    else:
        out, _ = sculpt.sculpt(cage, brush={"grab": [0, 0, 0.1]})
    assert isinstance(out, Geometry)
    return out


@pytest.mark.parametrize("edit", ["sculpt", "stroke", "relax", "conform", "rbf", "fit", "fair", "proportion", "follow"])
@pytest.mark.parametrize("amount", [1.0, 0.5])
def test_strongest_seam_copy_controls_motion_in_either_order(edit: str, amount: float) -> None:
    cage, flat = _split_cage()
    pid = int(flat.point["id"][12])
    origin = cage.point["position"][12]
    free = _edit(edit, cage, flat, pid)
    target = free.point["position"][free.point["id"] == pid][0]
    assert np.linalg.norm(target - origin) > 0
    expected = origin + (target - origin) * (1 - amount)
    for row in np.flatnonzero(cage.point["id"] == pid):
        stiffness = np.zeros(len(cage.point["id"]))
        stiffness[row] = amount
        result = _edit(edit, cage.replace(point={"stiffness": stiffness}), flat, pid)
        copies = result.point["id"] == pid
        assert copies.any()
        actual = result.point["position"][copies]
        if amount == 1:
            np.testing.assert_array_equal(actual, np.broadcast_to(origin, actual.shape))
        else:
            np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), atol=1e-6)
        np.testing.assert_array_equal(result.point["stiffness"][copies], amount)
