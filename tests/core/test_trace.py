"""Point history across evaluated reads, including algorithms that derive new IDs."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import connect, curve, deform, mesh, sculpt, shape, surface, texture, topology
from kata.algorithms.source import load
from kata.core import packing
from kata.core.store import Store
from kata.io.native import DiskCache
from kata.kernels.mesh.meet import sources_before_meet
from tests.algorithms.test_seam_boundaries import _tubes
from tests.core import toy

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path


def _ids(c: kata.Character, slot: str) -> list[int]:
    g = c[slot]
    assert isinstance(g, kata.Geometry)
    return list(g.point["id"].tolist())


@pytest.mark.parametrize("derivatives", [True, False])
@pytest.mark.parametrize("mode", ["none", "reachable", "all"])
def test_derived_point_trace_across_cache_and_freeze(
    tmp_path: Path, mode: Literal["none", "reachable", "all"], *, derivatives: bool
) -> None:
    lib = toy.library(tmp_path)
    disk = tmp_path / "disk"
    store = Store(cache=DiskCache(disk, min_write_seconds=0))
    cage = surface.subd_cage([[[x, y, 0] for x in range(5)] for y in range(5)])
    asset = lib.add("a", cage, kind="geometry", **toy.ABOUT)
    c = kata.Character(lib, store=store).apply(load, "cage", id="base", value=asset)
    c = c.apply(toy.shift, "cage", id="far", delta=[0.0] * 24 + [0.15])
    c = c.apply(toy.shift, "cage", id="near", delta=[0.1] + [0.0] * 24)
    c = c.apply(surface.subd_evaluate, "skin", id="limit", cage="cage", level=1, derivatives=derivatives)
    c = c.apply(mesh.mirror, "other", geometry="skin")
    c = c.apply(mesh.combine, "whole", a="skin", b="other", order=["a", "b"])
    new_row = len(_ids(c, "cage"))
    first, opposite = _ids(c, "whole")[new_row :: len(_ids(c, "skin"))]
    data = kata.Data(arrays={"id": np.array([first], np.uint64), "position": [[0, 0, 1]]})
    target = lib.add("edit", data, kind="data", **toy.ABOUT)
    c = c.apply(load, "target", id="data", value=target)
    c = c.apply(shape.place, "whole", result="target", update_normals=False)
    assert first not in _ids(c, "skin")
    assert _ids(c, "skin")[new_row] not in _ids(c, "cage")
    kata.save(c, tmp_path / mode, cache=mode)
    warm = kata.Character(lib, cache=disk).changed(c.recipe)
    assert warm.receipt.recomputed == ()
    for seen in (c, warm, kata.open(tmp_path / mode, lib, cache=False)):
        assert seen.trace("whole", [first], follow_inputs=False) == ["combine", "place"]
        assert seen.trace("whole", [first]) == ["base", "near", "limit", "combine", "place"]
        assert seen.trace("whole", [opposite]) == ["base", "near", "limit", "mirror", "combine"]
        both = seen.trace("whole", [first, opposite, first])
        assert both == ["base", "near", "limit", "mirror", "combine", "place"]
        assert seen.trace("whole", []) == []
        assert seen.trace_details("whole", [first]) == [
            (slot, step, c.sources[step])
            for slot, step in zip(
                ["cage", "cage", "skin", "whole", "whole"], ["base", "near", "limit", "combine", "place"], strict=True
            )
        ]
    frozen = c.freeze("limit").revise("near", delta=2.0)
    kata.save(frozen, tmp_path / "frozen", cache=mode)
    for seen in (frozen, kata.open(tmp_path / "frozen", lib, cache=False)):
        assert seen.trace("whole", [first]) == ["limit", "combine", "place"]
        assert seen.trace("whole", [opposite]) == ["limit", "mirror", "combine"]


def test_welded_rows_include_both_contributors_with_the_same_input_ids(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    quad = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    a = lib.add("left", quad, kind="geometry", **toy.ABOUT)
    b = lib.add("right", toy.moved(quad, quad.point["position"] + [1, 0, 0]), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "A", id="left", value=a).apply(load, "B", id="right", value=b)
    c = c.apply(mesh.combine, "out", order=["b", "a"], a="A", b="B", weld_tolerance_m=1e-5)
    out = c["out"]
    assert isinstance(out, kata.Geometry)
    for pid, (x, _, _) in zip(out.point["id"], out.point["position"], strict=True):
        contributors = {0: ["left"], 1: ["left", "right"], 2: ["right"]}
        assert c.trace("out", [int(pid)]) == [*contributors[int(x)], "combine"]


@kata.algorithm.register(id="toy.stack_points")
def stack_points(parts: tuple[kata.Geometry, ...]) -> kata.Geometry:
    return kata.Geometry(point={k: np.concatenate([part.point[k] for part in parts]) for k in ("id", "position")})


def test_sequence_trace_keeps_historical_horizons_and_all_split_rows(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    high = (1 << 64) - 1
    g = toy.points(1, 2, 3).replace(point={"id": [high, high, 0]})
    asset = lib.add("source", g, kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "A", value=asset)
    c = c.apply(toy.shift, "A", id="one", delta=[1, 0, 0])
    c = c.apply(toy.scale, "B", id="scale", geometry=kata.Live("A"), factor=2)
    c = c.apply(toy.shift, "A", id="two", delta=[0, 1, 0])
    c = c.apply(stack_points, "old", parts=[kata.At("B", "scale"), kata.At("A", "one")])
    c = c.apply(stack_points, "both", parts=[kata.Live("B"), kata.At("B", "scale"), kata.Live("A")])
    assert c.trace("old", [high]) == ["load", "one", "scale", "toy.stack_points"]
    assert c.trace("both", [high]) == ["load", "one", "scale", "two", "toy.stack_points.2"]
    assert c.trace("both", [0]) == ["load", "scale", "toy.stack_points.2"]
    assert c.trace("both", [9]) == []
    assert c.trace("both", [high], follow_inputs=False) == ["toy.stack_points.2"]


@pytest.mark.parametrize("covered", [False, True])
def test_trace_reads_support_ids_from_binding(tmp_path: Path, *, covered: bool) -> None:
    lib = toy.library(tmp_path)
    base = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[50, 60, 70])
    part = kata.Geometry.polygons([[0.1, 0.1, 0.02], [0.6, 0.1, 0.02], [0.1, 0.6, 0.02]], [0, 1, 2])
    c = kata.Character(lib).apply(load, "base", id="src", value=lib.add("base", base, kind="geometry", **toy.ABOUT))
    c = c.apply(load, "part", id="part", value=lib.add("part", part, kind="geometry", **toy.ABOUT))
    cover = {"supports": ["support"], "reach_m": 0.1, "fat_m": 0.01} if covered else None
    c = c.apply(connect.bind, "bound", driven="part", support="base", cover=cover)
    c = c.apply(connect.follow, "out", driven="part", binding="bound", support=kata.Live("base"))
    c = c.apply(toy.shift, "base", delta=0.01)
    assert c.trace("out", [1]) == ["src", "part", "follow", "toy.shift"]
    assert c.trace("out", [1], follow_inputs=False) == ["follow"]
    assert c.trace("out", [50]) == []


@pytest.mark.parametrize("follow_inputs", [True, False])
def test_replacement_removes_a_point_and_rejects_empty_matrices(tmp_path: Path, *, follow_inputs: bool) -> None:
    lib = toy.library(tmp_path)
    first = lib.add("two", toy.points(5, 6), kind="geometry", **toy.ABOUT)
    last = lib.add("one", toy.points(7), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "slot", id="first", value=first)
    c = c.apply(toy.shift, "slot", id="edit", delta=1).apply(load, "slot", id="replace", value=last)
    kata.save(c, tmp_path / "saved", cache="none")
    for seen in (c, kata.open(tmp_path / "saved", lib, cache=False)):
        assert seen.trace("slot", [1], follow_inputs=follow_inputs) == ["first", "edit", "replace"]
        assert seen.trace("slot", [0], follow_inputs=follow_inputs) == ["first", "edit", "replace"]
        assert seen.trace("slot", [3], follow_inputs=follow_inputs) == []
        for shape_ in ((0, 2), (1, 0)):
            with pytest.raises(ValueError, match="1D"):
                seen.trace("slot", np.empty(shape_, dtype=np.uint64), follow_inputs=follow_inputs)


def test_spare_guide_ids_do_not_claim_mesh_points(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    base = surface.subd_cage([[[x, y, 0] for x in range(5)] for y in range(5)])
    base = base.replace(point={"id": np.arange(25)})
    guides = kata.Geometry(
        point={"position": [[0, 2, 0.1], [4, 2, 0.1], [0, 3, 0], [4, 3, 0]], "id": [100, 101, 12, 13]},
        edge={"point": [[0, 1], [2, 3]], "region/draw": [True, False], "region/spare": [False, True]},
    )
    c = kata.Character(lib).apply(load, "grid", id="plate", value=lib.add("base", base, kind="geometry", **toy.ABOUT))
    c = c.apply(load, "guides", id="paths", value=lib.add("guides", guides, kind="geometry", **toy.ABOUT))
    c = c.apply(toy.shift, "guides", id="spare_edit", delta=[0, 0, 0.4, 0])
    c = c.apply(sculpt.stroke, "out", geometry="grid", curve="guides", curve_name="draw", depth_m=0.05, radius_m=1.0)
    c = c.apply(surface.subd_fit, "fit", cage="grid", curves="guides")
    c = c.apply(deform.surface_relax, "relax", geometry="grid", target="fit", iterations=1)
    assert c.trace("out", [12]) == ["plate", "stroke"]
    assert c.trace("fit", [12]) == ["plate", "subd_fit"]
    assert c.trace("relax", [12]) == ["plate", "surface_relax"]


def _two_shells(tmp_path: Path) -> kata.Character:
    lib = toy.library(tmp_path)
    host = kata.Geometry.polygons([[0, 0, 0], [4, 0, 0], [0, 4, 0]], [0, 1, 2])
    part = kata.Geometry.polygons(
        [[0.1, 0.1, 0.02], [0.6, 0.1, 0.02], [0.1, 0.6, 0.02], [1.1, 0.1, 0.02], [1.6, 0.1, 0.02], [1.1, 0.6, 0.02]],
        [[0, 1, 2], [3, 4, 5]],
        point_ids=[10, 11, 12, 20, 21, 22],
    ).replace(point={"region": [1, 1, 1, 1, 1, 1]})
    c = kata.Character(lib, cache=False).apply(
        load, "host", id="host", value=lib.add("host", host, kind="geometry", **toy.ABOUT)
    )
    return c.apply(load, "part", id="part", value=lib.add("part", part, kind="geometry", **toy.ABOUT))


def _follow_parts(tmp_path: Path, policy: dict[str, object]) -> kata.Character:
    c = _two_shells(tmp_path)
    c = c.apply(
        connect.bind,
        "link",
        driven="part",
        base="host",
        connections=[{"id": "spot", "support": "base", "point_ids": [10]}],
        policy=policy,
    )
    return c.apply(connect.follow, "out", driven="part", binding="link", base=kata.Live("host"))


@pytest.mark.parametrize("mode", ["translate", "rigid", "soft", "rigid_per_shell"])
def test_trace_follows_indirect_motion_inside_the_active_policy(tmp_path: Path, mode: str) -> None:
    c = _follow_parts(tmp_path, {"mode": mode})
    moved = c.apply(toy.shift, "host", id="move", delta=0.01)
    kata.save(moved, tmp_path / "saved")
    for seen in (moved, kata.open(tmp_path / "saved", c.library)):
        expected = ["host", "part", "follow", "move"]
        assert toy.xs(seen["out"])[2] == pytest.approx(toy.xs(c["out"])[2] + 0.01)
        assert seen.trace("out", [12]) == expected
        assert seen.trace("out", [12], follow_inputs=False) == ["follow"]
        whole = mode in {"translate", "rigid"}
        assert seen.trace("out", [22]) == (expected if whole else ["part", "follow"])


def test_fixed_points_and_explicit_groups_limit_follow_sources(tmp_path: Path) -> None:
    pinned = _follow_parts(tmp_path, {"mode": "soft", "fixed": [11]})
    assert pinned.trace("out", [11]) == ["part", "follow"]
    assert pinned.trace("out", [12]) == ["host", "part", "follow"]
    grouped = _follow_parts(tmp_path, {"mode": "rigid_per_shell", "group_attr": "region"})
    assert grouped.trace("out", [22]) == ["host", "part", "follow"]


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        ({"mode": "translate", "primary": "other"}, ["part", "second", "follow", "move_b"]),
        ({"mode": "rigid", "primary": "main"}, ["host", "part", "follow", "move_a"]),
        ({"mode": "rigid_per_shell"}, ["part", "second", "follow", "move_b"]),
        ({"mode": "soft"}, ["part", "second", "follow", "move_b"]),
    ],
)
def test_trace_uses_only_participating_supports(tmp_path: Path, policy: dict[str, str], expected: list[str]) -> None:
    base = _two_shells(tmp_path)
    base = base.apply(load, "other", id="second", value=base.library.get("host"))
    connections = [
        {"id": "main", "support": "a", "point_ids": [10]},
        {"id": "other", "support": "b", "point_ids": [20]},
    ]
    c = base.apply(connect.bind, "binding", driven="part", connections=connections, policy=policy, a="host", b="other")
    c = c.apply(connect.follow, "out", driven="part", binding="binding", a="host", b="other")
    c = c.apply(toy.shift, "host", id="move_a", delta=0.02).apply(toy.shift, "other", id="move_b", delta=0.04)
    assert c.trace("out", [22]) == expected


def test_soft_propagation_stops_at_fixed_vertices(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    mesh_data = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        [[0, 1, 2], [2, 1, 3]],
    )
    asset = lib.add("quad", mesh_data, kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "host", value=asset, id="support").apply(load, "mesh", value=asset, id="source")
    c = c.apply(
        connect.bind,
        "bound",
        driven="mesh",
        a="host",
        policy={"fixed": [1, 2]},
        connections=[{"id": "link", "support": "a", "point_ids": [0]}],
    )
    c = c.apply(connect.follow, "out", driven="mesh", binding="bound", a="host")
    moved = c.apply(toy.shift, "host", delta=0.05, id="later")
    assert toy.xs(moved["out"])[1:] == toy.xs(c["out"])[1:]
    assert moved.trace("out", [0]) == ["support", "source", "follow", "later"]
    assert moved.trace("out", [1, 2, 3]) == ["source", "follow"]


@pytest.mark.parametrize("grouped", [True, False])
def test_atlas_output_trace_stays_with_its_named_input(tmp_path: Path, *, grouped: bool) -> None:
    lib = toy.library(tmp_path)
    quad = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4).replace(
        corner={"uv": [[0, 1], [1, 1], [1, 0], [0, 0]]}
    )
    asset = lib.add("quad", quad, kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "A", value=asset, id="left").apply(load, "B", value=asset, id="right")
    c = c.apply(toy.shift, "B", delta=[0.01, 0, 0, 0], id="edit")
    reads = {"a": kata.At("A", "left"), "b": kata.At("B", "edit")}
    c = c.apply(texture.uv_pack_atlas, {"a": "A", "b": "B"}, **({"parts": reads} if grouped else reads))
    kata.save(c, tmp_path / "atlas")
    for seen in (c, kata.open(tmp_path / "atlas", lib)):
        assert seen.trace("A", [0]) == ["left"]
        assert seen.trace("B", [0]) == ["right", "edit"]
        assert seen.trace_details("A", [0]) == [("A", "left", c.sources["left"])]


def test_split_seam_output_trace_ignores_same_ids_in_other_input(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    host, part = _tubes(8, 8)
    part = part.replace(point={"id": host.point["id"]})
    c = kata.Character(lib).apply(load, "a", id="first", value=lib.add("a", host, kind="geometry", **toy.ABOUT))
    c = c.apply(load, "b", id="second", value=lib.add("b", part, kind="geometry", **toy.ABOUT))
    split = c.apply(mesh.stitch_seam, {"host": "H", "part": "P"}, host="a", part="b", mode="keep_split")
    pid = int(host.point["id"][0])
    assert split.trace("H", [pid]) == ["first", "stitch_seam"]
    assert split.trace("P", [pid]) == ["second", "stitch_seam"]
    welded = c.apply(mesh.stitch_seam, {"geometry": "out"}, host="a", part="b")
    ids = _ids(welded, "out")
    assert welded.trace("out", ids[:1]) == ["first", "stitch_seam"]
    assert welded.trace("out", ids[16:17]) == ["first", "second", "stitch_seam"]
    assert welded.trace("out", ids[-1:]) == ["second", "stitch_seam"]


def _joined(
    tmp_path: Path, cloth: kata.Geometry, mode: str, joins: Sequence[Mapping[str, object]]
) -> tuple[kata.Character, kata.Character]:
    lib = toy.library(tmp_path)
    host = kata.Geometry.polygons([[0, 0, 0], [4, 0, 0], [0, 4, 0]], [0, 1, 2])
    c = kata.Character(lib).apply(load, "base", id="support", value=lib.add("base", host, kind="geometry", **toy.ABOUT))
    c = c.apply(load, "part", id="part", value=lib.add("part", cloth, kind="geometry", **toy.ABOUT))
    c = c.apply(
        connect.bind,
        "link",
        driven="part",
        host="base",
        policy={"mode": mode, "meets": joins},
        connections=[{"id": "spot", "support": "host", "point_ids": [10]}],
    )
    c = c.apply(connect.follow, "out", driven="part", binding="link", host=kata.Live("base"))
    moved = c.apply(toy.shift, "base", id="move", delta=0.02)
    return c, moved


@pytest.mark.parametrize("mode", ["soft", "rigid_per_shell"])
@pytest.mark.parametrize(("at", "fade"), [(0.5, 0.01), (0.5, 0.2), (1.0, 0.2), (0.0, 0.2)])
def test_follow_traces_only_the_points_reached_by_seam_closure(
    tmp_path: Path, mode: str, at: float, fade: float
) -> None:
    cloth = kata.Geometry.polygons(
        [
            [0.1, 0.2, 0.02],
            [0.2, 0.2, 0.02],
            [0.1, 0.3, 0.02],
            [0.1, 0.198, 0.02],
            [0.2, 0.198, 0.02],
            [0.1, 0.1, 0.02],
        ],
        [[0, 1, 2], [4, 3, 5]],
        point_ids=[10, 11, 12, 20, 21, 22],
    )
    join = {"a": [10, 11], "b": [20, 21], "at": at, "fade_m": fade}
    c, moved = _joined(tmp_path, cloth, mode, [join])
    change = np.array(toy.xs(moved["out"])) - toy.xs(c["out"])
    np.testing.assert_allclose(change[[0, 1, 3, 4]], 0.02 * (1 - at))
    kata.save(moved, tmp_path / "saved", cache="none")
    for seen in (moved, kata.open(tmp_path / "saved", c.library, cache=False)):
        for pid, dx in zip(_ids(seen, "out"), change, strict=True):
            expected = ["support", "part", "follow", "move"] if dx != 0 else ["part", "follow"]
            assert seen.trace("out", [pid]) == expected, (pid, dx)


def test_follow_traces_through_successive_unequal_meets(tmp_path: Path) -> None:
    cloth = kata.Geometry.polygons(
        [[x + offset, y, 0.02] for offset in range(3) for x, y in [(0.1, 0.1), (0.6, 0.1), (0.1, 0.6)]],
        [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        point_ids=[10, 11, 12, 20, 21, 22, 30, 31, 32],
    )
    joins = [{"a": [10, 11], "b": [20, 21, 22]}, {"a": [21, 22], "b": [30, 31]}]
    c, moved = _joined(tmp_path, cloth, "soft", joins)
    change = np.array(toy.xs(moved["out"])) - toy.xs(c["out"])
    np.testing.assert_allclose(change[-3:], [0.005, 0.005, 0])
    assert moved.trace("out", [30]) == ["support", "part", "follow", "move"]
    assert moved.trace("out", [32]) == ["part", "follow"]


def _arc_recipe(tmp_path: Path, mode: str) -> kata.Character:
    cloth = kata.Geometry.polygons(
        [
            [0.1, 0.2, 0.02],
            [0.2, 0.2, 0.02],
            [0.3, 0.2, 0.02],
            [0.2, 0.3, 0.02],
            [0.1, 0.198, 0.02],
            [0.15, 0.198, 0.02],
            [0.3, 0.198, 0.02],
            [0.15, 0.18, 0.02],
            [0.15, 0.08, 0.02],
        ],
        [[0, 1, 3], [1, 2, 3], [5, 4, 7], [6, 5, 7], [7, 4, 8], [6, 7, 8]],
        point_ids=[10, 11, 12, 13, 20, 21, 22, 23, 24],
    )
    meet = {"a": [10, 11, 12], "b": [20, 21, 22], "at": 0.5, "fade_m": 0.06}
    cloth = cloth.replace(point={"region": [1, 1, 2, 1, 3, 3, 3, 3, 3]})
    return _paired_hosts(tmp_path, mode, cloth, meet, [10, 11, 13])


def _paired_hosts(
    tmp_path: Path, mode: str, cloth: kata.Geometry, meet: Mapping[str, object], base_ids: list[int]
) -> kata.Character:
    lib = toy.library(tmp_path)
    host = kata.Geometry.polygons([[0, 0, 0], [4, 0, 0], [0, 4, 0]], [0, 1, 2])
    asset = lib.add("host", host, kind="geometry", **toy.ABOUT)
    c = kata.Character(lib, cache=False).apply(load, "A", id="A", value=asset)
    c = c.apply(load, "B", id="B", value=asset)
    policy: dict[str, object] = {"mode": mode, "meets": [meet]}
    if mode == "rigid_per_shell":
        policy["group_attr"] = "region"
    c = c.apply(load, "cloth", id="cloth", value=lib.add("cloth", cloth, kind="geometry", **toy.ABOUT))
    links = [
        {"id": "tip", "support": "a", "point_ids": [12]},
        {"id": "base", "support": "b", "point_ids": base_ids},
    ]
    c = c.apply(connect.bind, "link", driven="cloth", a="A", b="B", connections=links, policy=policy)
    warning = pytest.warns(kata.StepWarning, match="rigid groups") if mode == "rigid_per_shell" else nullcontext()
    with warning:
        return c.apply(connect.follow, "out", driven="cloth", binding="link", a=kata.Live("A"), b=kata.Live("B"))


def _trace_variants(c: kata.Character, tmp_path: Path) -> Iterator[kata.Character]:
    yield c
    disk = tmp_path / "disk"
    DiskCache(disk, min_write_seconds=0).update(c.store.cache)
    modes: tuple[Literal["none", "reachable", "all"], ...] = ("none", "reachable", "all")
    for cache in modes:
        folder = tmp_path / cache
        kata.save(c, folder, cache=cache)
        yield kata.open(folder, c.library, cache=False)
        yield kata.open(folder, c.library, cache=disk)


@pytest.mark.parametrize("mode", ["soft", "rigid_per_shell"])
def test_interior_meet_and_fade_trace_the_tip_that_changes_total_length(tmp_path: Path, mode: str) -> None:
    c = _arc_recipe(tmp_path, mode)
    moved = c.apply(toy.shift, "A", id="tip_edit", delta=0.02)
    initial = c["out"]
    assert isinstance(initial, kata.Geometry)
    for seen in _trace_variants(moved, tmp_path):
        out = seen["out"]
        assert isinstance(out, kata.Geometry)
        dx_mm = (out.point["position"] - initial.point["position"])[:, 0] * 1000
        np.testing.assert_allclose(dx_mm, [0, -4.5455, 10, 0, 0, 2.5, 10, 1.3206, 0], atol=1e-4)
        for pid in (11, 21, 23):
            assert seen.trace("out", [pid]) == ["A", "B", "cloth", "follow", "tip_edit"]
        for pid in (10, 13, 20):
            assert seen.trace("out", [pid]) == ["B", "cloth", "follow"]
        for pid in (12, 22):
            assert seen.trace("out", [pid]) == ["A", "cloth", "follow", "tip_edit"]
        assert seen.trace("out", [24]) == ["cloth", "follow"]


@pytest.mark.parametrize(
    ("at", "fade", "affected"),
    [
        (None, 0.0, [12]),
        (0.5, 0.0, [11, 12, 21, 22]),
        (0.5, 0.06, [11, 12, 21, 22, 23]),
        (0.0, 0.06, [12, 21, 22, 23]),
        (1.0, 0.06, [11]),
    ],
)
def test_only_active_seam_samples_trace_arc_length_changes(
    tmp_path: Path, at: float | None, fade: float, affected: list[int]
) -> None:
    c = _arc_recipe(tmp_path, "soft")
    meet = {"a": [10, 11, 12], "b": [20, 21, 22], "at": at, "fade_m": fade}
    c = c.revise(
        "bind",
        connections=[{"id": "tip", "support": "a", "point_ids": [12]}],
        policy={"mode": "soft", "fixed": [10, 11, 13], "meets": [] if at is None else [meet]},
    )
    moved = c.apply(toy.shift, "A", id="tip_edit", delta=0.02)
    ids = _ids(moved, "out")
    assert [pid for pid, x, y in zip(ids, toy.xs(c["out"]), toy.xs(moved["out"]), strict=True) if x != y] == affected
    for seen in _trace_variants(moved, tmp_path):
        assert [pid for pid in ids if "tip_edit" in seen.trace("out", [pid])] == affected


@pytest.mark.parametrize("mode", ["soft", "rigid_per_shell"])
@pytest.mark.parametrize(("radius", "dy"), [(0.0, 0.0), (0.08, 0.0), (0.2, -0.000868295)])
def test_fade_distance_traces_only_the_selected_path(tmp_path: Path, mode: str, radius: float, dy: float) -> None:
    ids = [10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22]
    cloth = kata.Geometry.polygons(
        [[x, y, 0.02] for y in (0.30, 0.25, 0.20, 0.03) for x in (0.1, 0.3)]
        + [[0.1, 0.32, 0.02], [0.3, 0.32, 0.02], [0.1, 0.55, 0.02]],
        [[0, 2, 1], [1, 2, 3], [2, 4, 3], [3, 4, 5], [4, 6, 5], [5, 6, 7], [8, 9, 10]],
        point_ids=ids,
    ).replace(point={"region": [int(pid == 12) for pid in ids]})
    meet = {"a": [10, 11], "b": [20, 21], "at": 0.5, "fade_m": radius}
    c = _paired_hosts(tmp_path, mode, cloth, meet, [pid for pid in ids if pid != 12])
    initial = c["out"]
    assert isinstance(initial, kata.Geometry)
    moved = c.apply(toy.shift, "A", id="mid_edit", delta=0.03)
    expected = ["A", "B", "cloth", "follow", "mid_edit"] if dy else ["B", "cloth", "follow"]
    for seen in _trace_variants(moved, tmp_path):
        out = seen["out"]
        assert isinstance(out, kata.Geometry)
        delta = out.point["position"] - initial.point["position"]
        np.testing.assert_allclose(delta[4], [0, dy, 0], atol=5e-8)
        np.testing.assert_array_equal(delta[[0, 1, 3, 5, 6, 7, 8, 9, 10]], 0)
        assert seen.trace("out", [14]) == expected
        assert [step for _, step, _ in seen.trace_details("out", [14])] == expected
        assert seen.trace("out", [14], follow_inputs=False) == ["follow"]
        assert seen.trace("out", [10, 11, 13, 15, 16, 17, 20, 21, 22]) == ["B", "cloth", "follow"]


@pytest.mark.parametrize(("left_y", "right_y", "parent"), [(0.125, 0.125, 90), (0.0, 0.125, 13), (0.125, 0.0, 90)])
def test_fade_path_prefers_shorter_distance_and_breaks_ties_by_row(left_y: float, right_y: float, parent: int) -> None:
    # Both routes to 15 run through 14. The first row on the left has the larger stable ID.
    part = kata.Geometry.polygons(
        [
            [0, 0, 0],
            [0, -2, 0],
            [-0.125, left_y, 0],
            [0.125, right_y, 0],
            [0, 0.25, 0],
            [0, 0.375, 0],
            [1, 1, 0],
            [0, 0, 1],
            [0, -2, 1],
            [1, 0, 1],
        ],
        [[0, 1, 3], [0, 3, 2], [2, 3, 4], [4, 6, 5], [7, 8, 9]],
        point_ids=[10, 11, 90, 13, 14, 15, 16, 20, 21, 22],
    )
    meet = {"a": [10, 11], "b": [20, 21], "at": 0.5, "gap_m": 0, "fade_m": 0.6}
    mesh = packing.from_geometry(part)
    assert sources_before_meet(mesh, meet, {15}) == {10, parent, 14, 15, 20}
    assert sources_before_meet(mesh, {**meet, "at": 0.0}, {15}) == {15}
    reverse = {**meet, "a": [20, 22, 21], "b": [10, 11]}
    assert sources_before_meet(mesh, reverse, {15, 22}) == {10, 11, parent, 14, 15, 20, 21, 22}


@pytest.mark.parametrize("mode", ["soft", "rigid_per_shell"])
def test_fade_owner_matches_native_float32_distance_for_permuted_components(tmp_path: Path, mode: str) -> None:
    lib = toy.library(tmp_path)
    host = kata.Geometry.polygons([[-1, -1, 0], [2, -1, 0], [-1, 2, 0]], [0, 1, 2])
    cloth = kata.Geometry.polygons(
        [
            [0.03, 0.03, 0.06],
            [-0.06, 0.03, 0.03],
            [0, 0, 0],
            [0.03, 0.07, 0.08],
            [-0.06, 0.07, 0.01],
            [0, 0.16, 0.1],
        ],
        [[0, 1, 2], [4, 3, 5]],
        point_ids=[10, 11, 14, 20, 21, 22],
    ).replace(point={"region": [3, 3, 3, 1, 2, 3]})
    c = kata.Character(lib, cache=False)
    for name, geometry in (("L", host), ("R", host), ("B", host), ("cloth", cloth)):
        c = c.apply(load, name, id=name, value=lib.add(name, geometry, kind="geometry", **toy.ABOUT))
    links = [
        {"id": "left", "support": "l", "point_ids": [20]},
        {"id": "right", "support": "r", "point_ids": [21]},
        {"id": "base", "support": "b", "point_ids": [10, 11, 14, 22]},
    ]
    meet = {"a": [10, 11], "b": [20, 21], "at": 0.5, "fade_m": 0.4}
    policy: dict[str, object] = {"mode": mode, "meets": [meet]}
    if mode == "rigid_per_shell":
        policy["group_attr"] = "region"
    c = c.apply(connect.bind, "link", driven="cloth", connections=links, policy=policy, l="L", r="R", b="B")
    warning = pytest.warns(kata.StepWarning, match="rigid groups") if mode == "rigid_per_shell" else nullcontext()
    with warning:
        c = c.apply(
            connect.follow, "out", driven="cloth", binding="link", l=kata.Live("L"), r=kata.Live("R"), b=kata.Live("B")
        )
    left = c.apply(toy.shift, "L", id="editL", delta=0.01)
    right = c.apply(toy.shift, "R", id="editR", delta=0.01)
    both = left.apply(toy.shift, "R", id="editR", delta=0.01)

    def x_at_14(character: kata.Character) -> float:
        out = character["out"]
        assert isinstance(out, kata.Geometry)
        return float(out.point["position"][2, 0])

    assert x_at_14(left) == x_at_14(c)
    assert x_at_14(right) - x_at_14(c) == pytest.approx(0.00385128, abs=1e-8)
    expected = ["R", "B", "cloth", "follow", "editR"]
    for seen in _trace_variants(both, tmp_path):
        assert x_at_14(seen) == x_at_14(right)
        assert seen.trace("out", [14]) == expected
        assert [step for _, step, _ in seen.trace_details("out", [14])] == expected


def test_trace_follows_topology_edits_end_to_end(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    grid = kata.Geometry.polygons(
        [[float(x), float(y), 0.0] for y in range(4) for x in range(4)],
        [[y * 4 + x, y * 4 + x + 1, (y + 1) * 4 + x + 1, (y + 1) * 4 + x] for y in range(3) for x in range(3)],
        4,
        point_ids=np.arange(16, dtype=np.uint64) + 100,
        face_ids=np.arange(9, dtype=np.uint64) + 700,
    )
    c = kata.Character(lib).apply(load, "cage", id="base", value=lib.add("grid", grid, kind="geometry", **toy.ABOUT))
    # Shift only vertex 105 (row 5) to confirm selective upstream tracing through newly minted vertices.
    delta = [0.0] * 16
    delta[5] = 0.05
    c = c.apply(toy.shift, "cage", id="move_105", delta=delta)
    c = c.apply(topology.ring_insert, "cage", id="cut", edge=(105, 106), fraction=0.5)
    cut_new = [int(pid) for pid in c.reports["cut"]["new_vertices"]]
    cut_mid = next(pid for pid in cut_new if 105 in (c.reports["cut"].get("point_origins", {}).get(str(pid)) or ()))
    c = c.apply(topology.inset, "cage", id="ins", faces=[700], thickness_m=0.1)
    c = c.apply(topology.subdivide_region, "cage", id="sub", ids=[708], levels=1)
    sub_new = int(c.reports["sub"]["new_vertices"][0])
    c = c.apply(topology.edge_slide, "cage", id="slide", vertices=[105, cut_mid], factor=0.2)

    for seen in _trace_variants(c, tmp_path):
        assert seen.trace("cage", [cut_mid]) == ["base", "move_105", "cut", "slide"]
        assert seen.trace("cage", [sub_new]) == ["base", "sub"]
        assert [step for _, step, _ in seen.trace_details("cage", [cut_mid])] == ["base", "move_105", "cut", "slide"]


def test_trace_follows_patch_replace_and_bridge_loops_without_false_attribution(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    grid = kata.Geometry.polygons(
        [[float(x), float(y), 0.0] for y in range(4) for x in range(4)],
        [[y * 4 + x, y * 4 + x + 1, (y + 1) * 4 + x + 1, (y + 1) * 4 + x] for y in range(3) for x in range(3)],
        4,
    )
    inner = kata.Geometry.polygons(
        [[1, 1, 0], [2, 1, 0], [2, 2, 0], [1, 2, 0], [1.5, 1.5, 0]],
        [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        3,
    )
    c = kata.Character(lib).apply(load, "cage", id="base", value=lib.add("grid", grid, kind="geometry", **toy.ABOUT))
    c = c.apply(load, "patch", id="patch_src", value=lib.add("inner", inner, kind="geometry", **toy.ABOUT))
    c = c.apply(toy.shift, "patch", id="edit_patch", delta=[0, 0, 0, 0, 0.05])
    c = c.apply(topology.patch_replace, "stitched", id="stitch", cage="cage", faces=[4], patch="patch", mode="stitch")
    new_interior = int(c.reports["stitch"]["new_vertices"][0])
    # Point 0 on cage collides numerically with point 0 on patch, yet must only trace cage (never patch_src/edit_patch)!
    assert c.trace("stitched", [0]) == ["base", "stitch"]
    assert c.trace("stitched", [new_interior]) == ["base", "patch_src", "edit_patch", "stitch"]

    # bridge_loops traces interior bridge points to both inputs and outside points only to their owner.
    low = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]],
        [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
        4,
    )
    high = kata.Geometry.polygons(
        [[0, 2, 0], [1, 2, 0], [1, 2, 1], [0, 2, 1], [0, 3, 0], [1, 3, 0], [1, 3, 1], [0, 3, 1]],
        [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
        4,
    )
    c2 = kata.Character(lib).apply(load, "low", id="low_src", value=lib.add("low", low, kind="geometry", **toy.ABOUT))
    c2 = c2.apply(load, "high", id="high_src", value=lib.add("high", high, kind="geometry", **toy.ABOUT))
    c2 = c2.apply(topology.bridge_loops, "joined", id="br", a="low", b="high", rows=2)
    bridge_pt = int(c2.reports["br"]["bridge_point_ids"][0])
    assert c2.trace("joined", [0]) == ["low_src", "br"]
    assert c2.trace("joined", [bridge_pt]) == ["low_src", "high_src", "br"]


def test_trace_follows_cap_holes_symmetrize_morph_and_curve_resample(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    # 1. mesh.cap_holes traces newly minted cap centroid back to boundary loop vertices.
    tube = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]],
        [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
        4,
    )
    c = kata.Character(lib).apply(load, "tube", id="base", value=lib.add("tube", tube, kind="geometry", **toy.ABOUT))
    c = c.apply(toy.shift, "tube", id="edit_bottom", delta=[0.05, 0, 0, 0, 0, 0, 0, 0])
    c = c.apply(mesh.cap_holes, "tube", id="cap")
    cap_origins = c.reports["cap"]["cap_point_origins"]
    bottom_cap = next(int(k) for k, parents in cap_origins.items() if 0 in parents)
    top_cap = next(int(k) for k, parents in cap_origins.items() if 0 not in parents)
    assert c.trace("tube", [bottom_cap]) == ["base", "edit_bottom", "cap"]
    assert c.trace("tube", [top_cap]) == ["base", "cap"]

    # 2. shape.symmetrize traces mirrored negative point back to positive-side edit.
    sym_tri = kata.Geometry.polygons(
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        [0, 1, 2],
        point_ids=[10, 20, 30],
    )
    cs = kata.Character(lib).apply(load, "s", id="base", value=lib.add("sym", sym_tri, kind="geometry", **toy.ABOUT))
    cs = cs.apply(toy.shift, "s", id="move_pos", delta=[0.0, 0.0, 0.25])
    cs = cs.apply(shape.symmetrize, "s", id="sym", source="positive", pairs=[[30, 10]])
    for seen in _trace_variants(cs, tmp_path / "sym"):
        assert seen.trace("s", [10]) == ["base", "move_pos", "sym"]
        assert seen.trace("s", [20]) == ["base"]

    # 3. shape.morph traces moved morph vertex to morph input while keeping unmoved vertex on base.
    lifted = sym_tri.replace(point={"position": [[-1.0, 0.0, 0.0], [0.0, 1.5, 0.0], [1.0, 0.0, 0.0]]})
    cm = kata.Character(lib).apply(
        load, "base", id="rest", value=lib.add("m_rest", sym_tri, kind="geometry", **toy.ABOUT)
    )
    cm = cm.apply(load, "target", id="lift_src", value=lib.add("m_lift", lifted, kind="geometry", **toy.ABOUT))
    cm = cm.apply(shape.morph, "morphed", id="add_morph", geometry="base", **{"brow.up": "target"})
    assert cm.trace("morphed", [20]) == ["rest", "lift_src", "add_morph"]
    assert cm.trace("morphed", [10]) == ["rest", "add_morph"]

    # 4. curve.curve_resample traces newly minted interior curve points back to their strand.
    strands = kata.Geometry(
        point={
            "id": [10, 11, 12, 20, 21, 22],
            "position": [[0, 1, 0], [0, 0.5, 0.1], [0, 0, 0], [1, 1, 0], [1, 0.5, 0.1], [1, 0, 0]],
        },
        edge={"point": [[0, 1], [1, 2], [3, 4], [4, 5]]},
        whole={"deliver": False},
    )
    cc = kata.Character(lib).apply(
        load, "guides", id="g_src", value=lib.add("strands", strands, kind="geometry", **toy.ABOUT)
    )
    cc = cc.apply(toy.shift, "guides", id="edit_strand_a", delta=[0, 0.1, 0, 0, 0, 0])
    cc = cc.apply(curve.curve_resample, "guides", id="resamp", count=5)
    out_g = cc["guides"]
    assert isinstance(out_g, kata.Geometry)
    # Find an interior newly minted point on strand A (x near 0) and on strand B (x near 1).
    orig_set = {10, 11, 12, 20, 21, 22}
    strand_a_new = next(
        int(pid)
        for pid, pos in zip(out_g.point["id"].tolist(), out_g.point["position"].tolist(), strict=True)
        if int(pid) not in orig_set and pos[0] < 0.5
    )
    strand_b_new = next(
        int(pid)
        for pid, pos in zip(out_g.point["id"].tolist(), out_g.point["position"].tolist(), strict=True)
        if int(pid) not in orig_set and pos[0] > 0.5
    )
    for seen in _trace_variants(cc, tmp_path / "curve"):
        assert seen.trace("guides", [strand_a_new]) == ["g_src", "edit_strand_a", "resamp"]
        assert seen.trace("guides", [strand_b_new]) == ["g_src", "resamp"]


def test_mirrored_weld_traces_the_original_part_after_reopening(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    lower, upper = _tubes(8, 8)
    left = lower.replace(point={"position": lower.point["position"] + [1, 0, 0]})
    tip = upper.replace(point={"position": upper.point["position"] + [1, 0, 0]})
    right, _ = mesh.mirror(left)
    assert isinstance(right, kata.Geometry)
    base, _ = mesh.combine(a=left, b=right)
    c = kata.Character(lib).apply(load, "core", id="base", value=lib.add("a", base, kind="geometry", **toy.ABOUT))
    c = c.apply(load, "tip", id="end", value=lib.add("b", tip, kind="geometry", **toy.ABOUT))
    c = c.apply(mesh.combine, "whole", base="core", **{"tip.L": "tip"}, stitch="base", mirror=True)
    kata.save(c, tmp_path / "joined")
    reopened = kata.open(tmp_path / "joined", lib, cache=False)
    extracted = reopened.apply(mesh.extract_faces, "right", geometry="whole", part="tip.R")
    assert _ids(extracted, "right") == _ids(c, "tip")
    rim, *_, last = _ids(c, "tip")
    assert extracted.trace("right", [rim]) == ["base", "end", "combine", "extract_faces"]
    assert extracted.trace("right", [last]) == ["end", "combine", "extract_faces"]
