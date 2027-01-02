"""A surface's state names and a part's metadata keys do not select kernel behavior."""

from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from kata import Geometry
from kata.algorithms import layer, mesh
from kata.core import packing
from kata.kernels.mesh.combine import CombineContext, combine_whole
from kata.kernels.mesh.topology import MeshTables
from kata.kernels.stroke import REST, Stroke, Surface
from kata.kernels.stroke.slide import Sliding


def _surface(a: str, b: str, *, together: bool) -> Surface:
    points = np.array([[-3, 0, 0], [3, 0, 0], [3, 10, 0], [-3, 10, 0]]) * 0.001
    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    shift = np.zeros_like(points)
    shift[:2, 2] = 0.001
    states = {a: shift, b: 2 * shift}
    pairs = ((a, b),) if together else ()
    return Surface(points, triangles, states, np.zeros_like(points), co_active=pairs)


def _grids(a: str, b: str, *, together: bool) -> tuple[NDArray[np.float64], ...]:
    surface = _surface(a, b, together=together)
    rest = np.array([[-0.002, 0.009], [0.002, 0.009]])
    poses = {"strip.low": rest - [0, 0.007]}
    stroke = Stroke(surface, rest, poses, np.array([0.001]), None, None, 1.0, 0.0003, 0.0008)
    grids, _, _ = Sliding(stroke).grids()
    return tuple(grids[name] for name in (REST, a, b, "strip.low"))


def test_generic_kernel_state_rename() -> None:
    original = _grids("eye.look_down", "eye.smile", together=True)
    renamed = _grids("gaze.down", "lid.smile", together=True)
    for before, after in zip(original, renamed, strict=True):
        np.testing.assert_array_equal(before, after, strict=True)
    separate = _grids("eye.look_down", "eye.smile", together=False)
    assert np.any(original[-1][..., 2] > separate[-1][..., 2])


def test_layer_strip_treats_renamed_morphs_identically_and_honors_co_active() -> None:
    gaze, smile, blink = "eye.look_down", "eye.smile", "eye.blink"
    surface = _surface(gaze, smile, together=True)
    morphs = {f"morph/{name}": shift for name, shift in surface.states.items()}
    morphs[f"morph/{blink}"] = 2.5 * surface.states[gaze]
    driver = Geometry.polygons(surface.positions, surface.triangles).replace(point=morphs)
    renamed = Geometry.polygons(surface.positions, surface.triangles).replace(
        point={
            "morph/gaze.down": surface.states[gaze],
            "morph/lid.smile": surface.states[smile],
            "morph/lid.shut": 2.5 * surface.states[gaze],
        }
    )
    strip: layer.Stroke = {
        "points": [[-0.002, 0.009], [0.002, 0.009]],
        "width": 0.001,
        "poses": {"strip.low": [[-0.002, 0.002], [0.002, 0.002]]},
    }

    def height(geom: Geometry, pairs: Sequence[Sequence[str]] | None) -> float:
        drawn, _ = layer.layer_strip(geom, strokes={"strip": strip}, co_active=pairs)
        return float(drawn.point["morph/strip.low"][:, 2].max())

    # Without co_active, eye.* names receive no special protocol overlays: identical to empty list and renamed morphs.
    assert height(driver, None) == height(driver, ()) == height(renamed, None)
    assert height(driver, None) < height(driver, [[gaze, smile]]) < height(driver, ((gaze, blink),))
    assert height(driver, [[gaze, smile]]) == height(renamed, [["gaze.down", "lid.smile"]])


@pytest.mark.parametrize(
    "pairs",
    [
        "",
        b"",
        "ab",
        b"ab",
        ["ab"],
        [b"ab"],
        [(1, 2)],
        [("a", 1)],
        [("a",)],
        [("a", "a")],
        [{"a": 1.0}],
        [{"a": 1.0, "b": 0.0}],
        [{"a": True, "b": 1.0}],
        [{"a", "b"}],
        {("a", "b")},
    ],
)
def test_layer_strip_rejects_invalid_co_active(pairs: object) -> None:
    line: layer.Stroke = {"width": 0.01, "points": [[0.1, 0.2], [0.5, 0.2]]}
    with pytest.raises((TypeError, ValueError), match="co_active"):
        layer.layer_strip(_part(0), strokes={"line": line}, co_active=pairs)


def _part(x: int) -> Geometry:
    return Geometry.polygons([[x, 0, 0], [x + 1, 0, 0], [x, 1, 0]], [0, 1, 2])


@pytest.mark.parametrize("key", ["eyes", "pattern", "custom"])
def test_merge_metadata_conflicts_are_reported(key: str) -> None:
    left, right = _part(0), _part(2)
    payload = {key: {"name": "first"}}
    empty, report = mesh.combine(left=left, right=right)
    assert key not in empty.whole
    assert not report["warnings"]
    left = left.replace(whole=payload)
    for other in (right, right.replace(whole=payload)):
        merged, report = mesh.combine(left=left, right=other)
        assert merged.whole[key] == payload[key]
        assert not report["warnings"]
    merged, report = mesh.combine(left=left, right=right.replace(whole={key: {"name": "second"}}))
    assert key not in merged.whole
    assert report["warnings"] == [f"input parts have conflicting whole[{key!r}]; dropped"]


@pytest.mark.parametrize("tag_parts", [False, True])
def test_merge_reports_every_discarded_field(*, tag_parts: bool) -> None:
    left = _part(0).replace(whole={"soft": {"kind": "rigid"}, "smooth_grazing": False, "custom": 1})
    right = _part(2).replace(whole={"smooth_grazing": True, "custom": 2})
    merged, report = mesh.combine(left=left, right=right, tag_parts=tag_parts)
    assert merged.whole == ({"part_tags": ("left", "right")} if tag_parts else {})
    for key in left.whole:
        assert any(f"whole[{key!r}]" in warning for warning in report["warnings"])


@pytest.mark.parametrize(
    ("a", "b"),
    [(True, 1), (0, False), ({"nested": [True]}, {"nested": [1]}), ([{"key": 0}], [{"key": False}])],
)
def test_merge_distinguishes_booleans_from_numbers(a: object, b: object) -> None:
    left, right = _part(0).replace(whole={"custom": a}), _part(2).replace(whole={"custom": b})
    merged, report = mesh.combine(left=left, right=right)
    assert "custom" not in merged.whole
    assert report["warnings"] == ["input parts have conflicting whole['custom']; dropped"]


def test_combine_whole_defaults_to_untagged_pair_assembly() -> None:
    tables = [MeshTables(g.point, g.corner, g.face, g.edge, g.whole) for g in (_part(0), _part(2))]
    ctx = CombineContext(["a", "b"], tables, [], packing.remap_skin_joints, lambda _: np.empty((0, 3), np.float32))
    assert combine_whole(ctx, [{}, {}], (None, None)) == {}
