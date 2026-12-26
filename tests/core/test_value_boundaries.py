"""Invalid inputs must fail before they can change an ID, a cached result or a saved recipe."""

from __future__ import annotations

import json
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import mesh, shape, topology, volume
from kata.algorithms.source import load
from kata.algorithms.texture import image_solid
from kata.core import packing, selection, standard, value
from kata.core.packing.ids import edge_keys
from kata.core.recipe import Recipe, Step, Use
from kata.core.store import LIST_OFFLOAD_MIN, Entry, Store, verify_array
from kata.io.native import DiskCache
from tests.core import toy
from tests.core.test_warnings import doubtful

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from numpy.typing import NDArray

_MAX_ID = (1 << 64) - 1
_TRIANGLE = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
_TABLES = {level: standard.GEOMETRY[level] for level in standard.ELEMENTS} | {"joint": standard.JOINT}


@pytest.mark.parametrize(
    ("level", "name", "dtype"),
    [
        (level, name, spec["type"])
        for level, table in _TABLES.items()
        for name, spec in table.items()
        if np.dtype(spec["type"]).kind in "iu"
    ],
)
def test_integer_columns_check_before_cast(level: str, name: str, dtype: str) -> None:
    def column(given: object) -> NDArray[Any]:
        table = (
            kata.Skeleton(joint={name: given}).joint
            if level == "joint"
            else getattr(kata.Geometry(**{level: {name: given}}), level)
        )
        result: NDArray[Any] = table[name]
        return result

    limits = np.iinfo(dtype)
    valid = [limits.min, 0, limits.max]
    for source in (valid, np.array(valid, dtype=object), np.array(valid, dtype=dtype)):
        stored = column(source)
        assert stored.dtype == dtype
        assert stored.tolist() == valid
    empties: tuple[Any, ...] = ([], [[], []], np.empty((0, 4)))
    for empty in empties:
        stored = column(empty)
        assert stored.dtype == dtype
        assert stored.shape == np.shape(empty)
    for bad in (True, np.bool_(0), 1.0, 1.9, 1j, "1", np.timedelta64(1, "ns"), limits.min - 1, limits.max + 1):
        with pytest.raises(ValueError, match=name):
            column([[0, bad]])
        with pytest.raises(ValueError, match=name):
            column(np.array([bad]))


def test_mixed_and_repeated_point_ids() -> None:
    ids = [0, 2**63 + 1, _MAX_ID, _MAX_ID]
    g = kata.Geometry.polygons([*_TRIANGLE, _TRIANGLE[0]], [0, 1, 2], point_ids=ids)
    assert g.point["id"].tolist() == ids
    assert g.replace(point={"id": ids}).point["id"].tolist() == ids
    selected, found = selection.match_ids(g.point["id"], [0, 2**63 + 1, _MAX_ID])
    assert found.all()
    assert g.point["id"][selected].tolist() == ids[:3]


def test_out_of_range_joint_and_boolean_corner() -> None:
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2])
    with pytest.raises(ValueError, match="skin_joint"):
        g.replace(point={"skin_joint": np.full((3, 4), 65536)})
    with pytest.raises(ValueError, match="corners"):
        kata.Geometry.polygons(_TRIANGLE, [0, True, 2])


@pytest.mark.parametrize("bad", [True, np.bool_(1), 1.0, 1.9, -1, "1", 1j, np.timedelta64(1, "ns")])
def test_place_rejects_invalid_result_ids(bad: object) -> None:
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2])
    result = kata.Data(arrays={"id": np.array([bad]), "position": [[7, 8, 9]]})
    with pytest.raises((TypeError, ValueError), match="wanted"):
        shape.place(g, result, update_normals=False)


_INVALID_IDS = (True, np.bool_(1), 1.0, 1.9, -1, 1 << 64, np.timedelta64(1, "ns"))


@pytest.mark.parametrize("bad", _INVALID_IDS)
def test_locate_rejects_invalid_ids(bad: Any) -> None:  # noqa: ANN401
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2], face_ids=[1])
    with pytest.raises((TypeError, ValueError), match="faces"):
        mesh.locate(g, [bad])


@pytest.mark.parametrize("bad", _INVALID_IDS)
def test_landmarks_reject_invalid_ids(bad: Any) -> None:  # noqa: ANN401
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2])
    with pytest.raises((TypeError, ValueError), match="landmark 'tip'"):
        mesh.set_landmarks(g, points={"tip": bad})


@pytest.mark.parametrize("bad", [*_INVALID_IDS, "1"])
def test_trace_rejects_invalid_ids(tmp_path: Path, bad: Any) -> None:  # noqa: ANN401
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    character = kata.Character(lib).apply(load, "part", value=part)
    with pytest.raises(ValueError, match="point_ids"):
        character.trace("part", iter([0, bad]))


def test_selectors_keep_full_width_ids(tmp_path: Path) -> None:
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2], point_ids=[0, _MAX_ID, 2], face_ids=[_MAX_ID])
    assert mesh.locate(g, [_MAX_ID])[0]["faces"] == [_MAX_ID]
    named, _ = mesh.set_landmarks(g, points={"tip": np.uint64(_MAX_ID)})
    assert named.whole["landmarks"]["tip"]["barycentric"] == (0, 1, 0)
    lib = toy.library(tmp_path)
    part = lib.add("part", g, kind="geometry", **toy.ABOUT)
    character = kata.Character(lib).apply(load, "part", value=part)
    assert character.trace("part", iter([_MAX_ID, _MAX_ID])) == ["load"]


def _assert_shared(a: NDArray[Any], b: NDArray[Any]) -> None:
    assert a is not b
    assert np.shares_memory(a, b)
    assert a.__array_interface__["data"][0] == b.__array_interface__["data"][0]


def _view(buffer: NDArray[Any]) -> NDArray[Any]:
    view = buffer[:]
    view.flags.writeable = False
    return view


def test_values_snapshot_readonly_views() -> None:
    buffer = np.array(_TRIANGLE, dtype=np.float32)
    pixels = kata.Image(_view(buffer)).pixels
    translations = kata.Skeleton(joint={"translation": _view(buffer)}).joint["translation"]
    data = kata.Data(arrays={"xyz": _view(buffer)}).arrays["xyz"]
    buffer[:] = 42
    for stored in (pixels, translations, data):
        np.testing.assert_array_equal(stored, _TRIANGLE)
        assert not stored.flags.writeable


def test_geometry_snapshots_views_and_shares_unchanged_columns() -> None:
    positions = np.array(_TRIANGLE, dtype=np.float32)
    corners = np.arange(3, dtype=np.uint32)
    g = kata.Geometry.polygons(_view(positions), _view(corners))
    packed = packing.from_geometry(g)
    positions[:] = 42
    corners[:] = 0
    np.testing.assert_array_equal(g.point["position"], _TRIANGLE)
    np.testing.assert_array_equal(g.corner["point"], [0, 1, 2])
    after = packing.from_geometry(g)
    _assert_shared(packed["indices"], after["indices"])
    np.testing.assert_array_equal(after["indices"], [[0, 1, 2]])
    np.testing.assert_array_equal(after["positions"], _TRIANGLE)
    edited = g.replace(point={"color": np.ones((3, 4))})
    for level in standard.ELEMENTS:
        for name, array in getattr(g, level).items():
            _assert_shared(getattr(edited, level)[name], array)
            assert not array.flags.writeable


def test_recipe_entries_snapshot_nested_inputs_and_thaw_for_json() -> None:
    color = [1, 0, 0]
    parameters = {"color": color}
    ref = {"asset": "sample", "version": 1}
    step = Step("s", "op", parameters=parameters, sequences={"items": (("asset", ref),)}, note={"rgb": color})
    use = Use("u", "shared", parameters=parameters, changes=({"revise": "s", "parameters": parameters},))
    recipe = Recipe(1, 1, (step, use))
    serialized = recipe.to_json()
    fingerprint = step.fingerprint("code", {}, {"s": 0})
    color[0] = 0
    ref["asset"] = "changed"
    assert recipe.to_json() == serialized
    assert step.fingerprint("code", {}, {"s": 0}) == fingerprint
    assert Recipe.from_json(json.loads(json.dumps(serialized))) == recipe
    for field in (
        step.writes,
        step.previous,
        step.at,
        step.live,
        step.sequences,
        step.parameters,
        use.outer,
        use.parameters,
    ):
        assert isinstance(field, MappingProxyType)
    with pytest.raises(TypeError):
        step.note["rgb"][0] = 0
    with pytest.raises(TypeError):
        step.sequences["items"][0][1]["asset"] = "other"
    with pytest.raises(TypeError):
        use.changes[0]["parameters"]["color"][0] = 0
    serialized["entries"][1]["changes"][0]["parameters"]["color"][0] = 0
    assert use.changes[0]["parameters"]["color"] == (1, 0, 0)


def test_frozen_notes_can_be_reused_and_shared(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    note = {"palette": ["red"]}
    c = kata.Character(lib).apply(image_solid, "x", id="paint", width=1, height=1, color=[1, 0, 0], note=note)
    frozen = c.freeze("paint", note=c.steps[0].note)
    shared = frozen.share("palette", include_frozen=True, **toy.ABOUT)
    assert shared.content["frozen"] == {"paint": note}


def test_character_branches_and_cold_rebuild_keep_the_same_input(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    red = kata.Character(lib).apply(image_solid, "x", id="paint", width=1, height=1, color=[1, 0, 0])
    blue = red.revise("paint", color=[0, 0, 1])
    sibling = red.apply(image_solid, "y", width=1, height=1, color=[0, 1, 0])
    with pytest.raises(TypeError):
        red.recipe.entries[0].parameters["color"][0] = 0
    with pytest.raises(TypeError):
        red.values["x"] = blue["x"]  # type: ignore[index]
    rebuilt = kata.Character(lib, red.recipe, cache=False)
    assert value.digest(blue["x"]) != value.digest(red["x"])
    for seen in (red, sibling, sibling.at("paint"), rebuilt):
        image = seen["x"]
        assert isinstance(image, kata.Image)
        assert image.pixels.tolist() == [[[255, 0, 0]]]
    assert rebuilt.store.computed


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (object(), TypeError),
        (kata.Geometry(), TypeError),
        ({1: "s"}, TypeError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (np.float32("-inf"), ValueError),
        (np.complex64(1j), TypeError),
    ],
)
def test_plain_data_names_the_invalid_field(bad: object, error: type[Exception]) -> None:
    nested = {"a": [{"b": bad}]}
    with pytest.raises(error, match=r"\$\.a\[0\]\.b"):
        kata.Data(nested)
    with pytest.raises(error, match=r"\$\.a\[0\]\.b"):
        kata.Geometry(whole=nested)
    with pytest.raises(error, match=r"^\$"):
        kata.Data(bad)


def test_whole_requires_a_mapping() -> None:
    with pytest.raises(TypeError, match=r"^\$.*mapping"):
        kata.Geometry(whole=object())  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["bad", b"bad", bytearray(), {"k": 1}, [1], ["ok", None], {"bad"}])
def test_entry_validates_warnings_on_creation_and_access(bad: object) -> None:
    with pytest.raises(TypeError, match="warnings"):
        Entry({}, {"warnings": bad})
    report: dict[str, object] = {}
    entry = Entry({}, MappingProxyType(report))
    report["warnings"] = bad
    with pytest.raises(TypeError, match="warnings"):
        _ = entry.warnings


def test_entry_accepts_absent_and_string_sequence_warnings() -> None:
    for report in (None, {}, {"warnings": None}, {"other": 1}):
        assert Entry({}, report).warnings == ()
    for warnings in (["a", "b"], ("a", "b")):
        assert Entry({}, {"warnings": warnings}).warnings == ("a", "b")


def test_quad_patch_requires_a_bare_region_name() -> None:
    square = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    sides = [[square[i - 1], point] for i, point in enumerate(square)]
    with pytest.raises(ValueError, match=r"region.*prefix"):
        topology.quad_patch(sides, region="region/test")
    patch, _ = topology.quad_patch(sides, region="test")
    assert patch.face["region/test"].all()


def test_readonly_owners_and_preexisting_aliases() -> None:
    owner = np.array(_TRIANGLE, dtype=np.float32)
    alias = owner.view()
    owner.flags.writeable = False
    g = kata.Geometry.polygons(owner, [0, 1, 2])
    held = (
        g.point["position"],
        kata.Image(owner).pixels,
        kata.Data(arrays={"xyz": owner}).arrays["xyz"],
        kata.Skeleton(joint={"translation": owner}).joint["translation"],
    )
    alias[0, 0] = 42
    for array in held:
        np.testing.assert_array_equal(array, _TRIANGLE)
        with pytest.raises(ValueError, match="WRITEABLE"):
            array.setflags(write=True)
    _assert_shared(g.replace().point["position"], held[0])


def test_pack_plan_survives_uv_owner_alias() -> None:
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]], dtype=np.float32)
    alias = uv.view()
    uv.flags.writeable = False
    g = kata.Geometry.polygons([*_TRIANGLE, [1, 1, 0]], [0, 1, 2, 0, 2, 3]).replace(corner={"uv": uv})
    warm = packing.from_geometry(g)
    alias[3] = [0.25, 0.5]
    cold = packing.from_geometry(g.replace())
    _assert_shared(g.replace().corner["uv"], g.corner["uv"])
    _assert_shared(packing.from_geometry(g)["indices"], warm["indices"])
    np.testing.assert_array_equal(warm["indices"], cold["indices"])
    np.testing.assert_array_equal(warm["positions"], cold["positions"])


def test_store_snapshots_readonly_owner_across_save(tmp_path: Path) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("part", toy.points(0, 1, 2), kind="geometry", **toy.ABOUT)
    owner = np.array([1.0, 2.0, 3.0])
    alias = owner.view()
    owner.flags.writeable = False
    c = kata.Character(lib).apply(load, "M", value=part).apply(toy.shift, "M", delta=owner)
    sha = c.steps[-1].parameters["delta"]["store"]
    alias[0] = 49
    verify_array(sha, c.store.arrays[sha])
    kata.save(c, tmp_path / "saved", cache="none")
    reopened = kata.open(tmp_path / "saved", lib, cache=False)
    assert toy.xs(reopened["M"]) == toy.xs(c["M"]) == [1, 3, 5]
    for seen in (c, reopened):
        with pytest.raises(ValueError, match="WRITEABLE"):
            seen.store.arrays[sha].setflags(write=True)


def test_hand_built_recipe_snapshots_entries_and_raw_arrays() -> None:
    source = np.array([1.0, 2.0])
    step = Step("s", "op", parameters={"params": [source]})
    entries = [step]
    recipe = Recipe(1, 1, entries)  # type: ignore[arg-type]
    entries.clear()
    source[:] = 9
    assert recipe.entries == (step,)
    array = step.parameters["params"][0]
    np.testing.assert_array_equal(array, [1, 2])
    with pytest.raises(ValueError, match="WRITEABLE"):
        array.setflags(write=True)


def test_data_checks_integer_sequences_before_inference() -> None:
    for bad in ([2, True], [np.bool_(0), 2]):
        with pytest.raises((TypeError, ValueError), match="id"):
            kata.Data(arrays={"id": bad})
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2], point_ids=[0, _MAX_ID, 1])
    result = kata.Data(arrays={"id": [0, _MAX_ID], "position": [[2, 0, 1], [3, 1, 0]]})
    assert result.arrays["id"].dtype == np.uint64
    placed, _ = shape.place(g, result)
    assert toy.xs(placed) == [2, 3, 0]


@pytest.mark.parametrize("bad", _INVALID_IDS)
def test_crease_checks_vertices_and_edges(bad: Any) -> None:  # noqa: ANN401
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2])
    with pytest.raises((TypeError, ValueError), match=r"point|vertices"):
        topology.crease(g, vertices=[bad], sharpness=1)
    with pytest.raises((TypeError, ValueError), match="edge"):
        topology.crease(g, edges=[(0, bad)], sharpness=1)


@pytest.mark.parametrize("bad", [True, 1.9, -1])
def test_lookup_tables_and_edge_keys_require_uint64(bad: Any) -> None:  # noqa: ANN401
    ids = np.array([bad])
    wanted = np.array([_MAX_ID if bad == -1 else 1], dtype=np.uint64)
    for lookup in (selection.match_ids, selection.lookup_ids, packing.id_rows):
        with pytest.raises((TypeError, ValueError), match="id"):
            lookup(ids, wanted)
        with pytest.raises((TypeError, ValueError), match=r"ID|id|wanted"):
            lookup(wanted, ids)
    with pytest.raises((TypeError, ValueError), match="id"):
        packing.rows_by_id(ids)
    with pytest.raises((TypeError, ValueError), match="edge"):
        edge_keys(np.array([[bad, bad]]))
    with pytest.raises(ValueError, match="wanted"):
        value.points_differ(None, toy.points(1, 2), (bad,))


def test_id_rows_keeps_mixed_signed_precision_and_structured_keys() -> None:
    ids = np.array([2**53, 2**53 + 1], dtype=np.uint64)
    assert packing.id_rows(ids, np.array([2**53 + 1], dtype=np.int64)).tolist() == [1]
    pairs = edge_keys(np.array([[1, _MAX_ID], [0, 1]], dtype=np.uint64))
    assert packing.id_rows(pairs, pairs[::-1]).tolist() == [1, 0]


@pytest.mark.parametrize(("key", "bad"), [("face", True), ("face", 1.0), ("triangle", False), ("triangle", 0.9)])
def test_landmark_indices_are_exact_integers(key: str, bad: object) -> None:
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2], face_ids=[1])
    anchor = {"face": 1, "triangle": 0, "barycentric": [1, 0, 0], key: bad}
    with pytest.raises(ValueError, match=key):
        packing.anchor_rows(g, [anchor])


@pytest.mark.parametrize("bad", [True, -1, 0.9])
def test_native_anchor_rows_are_checked(bad: object) -> None:
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2])
    with pytest.raises(ValueError, match="face"):
        packing.polygon_anchors(g, [{"face": bad}])


@pytest.mark.parametrize(
    ("key", "raw"),
    [
        ("surface_point_id", [0, 1.9, 2, 3]),
        ("cells", [[1 << 32, 1, 2, 3]]),
        ("cells", [[0, 1, 2, 3 - (1 << 32)]]),
        ("cells", [[0, 1.9, 2, 3]]),
    ],
)
def test_volume_connectivity_is_checked_before_narrowing(key: str, raw: object) -> None:
    g = kata.Geometry.polygons([*_TRIANGLE, [0, 0, 1]], [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    vol, _ = volume.tet_volume(g, cells=[[0, 1, 2, 3]])
    bad = kata.Data(vol.value, {**vol.arrays, key: np.array(raw)})
    with pytest.raises(ValueError, match=key):
        volume.tet_quality(bad, g)
    with pytest.raises(ValueError, match=key):
        volume.tet_quality(bad)


@pytest.mark.parametrize("follow", [[-1, 2**32], [-1, 1.9], [False, True]])
def test_skeleton_follow_is_checked_before_narrowing(follow: object) -> None:
    rig = {
        "names": ["root", "tip"],
        "parents": [-1, 0],
        "translations": np.zeros((2, 3)),
        "rotations": np.zeros((2, 4)),
        "scales": np.ones((2, 3)),
        "inverse_binds": np.repeat(np.eye(4)[None], 2, axis=0),
        "follows": np.array(follow),
    }
    with pytest.raises(ValueError, match="follow"):
        packing.to_skeleton(rig)


@pytest.mark.parametrize("bad", [-1, True, 0.9, 65536])
def test_skin_remap_rejects_invalid_weighted_joint(bad: object) -> None:
    for palette in (("a",), ("b", "a")):
        with pytest.raises(ValueError, match="skin_joint"):
            packing.remap_skin_joints(np.array([[bad]]), np.ones((1, 1), np.float32), ("a",), palette, "test")


def test_skin_remap_checks_destination_and_ignores_unweighted_padding() -> None:
    names = tuple(map(str, range(65537)))
    weights = np.array([[1, 0]], dtype=np.float32)
    joints = np.array([[0, 65535]], dtype=np.uint16)
    with pytest.raises(ValueError, match="skin_joint"):
        packing.remap_skin_joints(joints, weights, (names[-1],), names, "test")
    assert packing.remap_skin_joints(joints, weights, ("a",), ("a",), "test").tolist() == [[0, 0]]


def _split_square() -> kata.Geometry:
    return kata.Geometry.polygons(
        [*_TRIANGLE, _TRIANGLE[1], [1, 1, 0]], [[0, 1, 2], [3, 4, 2]], point_ids=[0, _MAX_ID, 2, _MAX_ID, 3]
    )


def test_trace_compares_every_occurrence_of_a_split_id() -> None:
    g = _split_square()
    for row in (1, 3):
        positions = g.point["position"].copy()
        positions[row, 2] += 1
        assert value.points_differ(g, g.replace(point={"position": positions}), (_MAX_ID,))
    assert value.points_differ(g, g.replace(point={"id": [0, 1, 2, _MAX_ID, 3]}), (_MAX_ID,))


@pytest.mark.parametrize("mode", ["none", "reachable", "all"])
def test_place_and_trace_split_ids_across_save(tmp_path: Path, mode: Literal["none", "reachable", "all"]) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("square", _split_square(), kind="geometry", **toy.ABOUT)
    data = kata.Data(arrays={"id": np.array([_MAX_ID, 8], np.uint64), "position": [[1, 0, 0.025], [0, 0, 0]]})
    result = lib.add("movement", data, kind="data", **toy.ABOUT)
    c = kata.Character(lib, cache=False).apply(load, "M", id="src", value=part)
    split = c.apply(toy.shift, "M", id="first_row", delta=[0, 1, 0, 0, 0])
    edited = split.apply(shape.place, "M", result=result, id="edit", update_normals=False)
    kata.save(edited, tmp_path / mode, cache=mode)
    for seen in (edited, kata.open(tmp_path / mode, toy.library(tmp_path), cache=False)):
        placed = seen["M"]
        assert isinstance(placed, kata.Geometry)
        np.testing.assert_allclose(placed.point["position"][[1, 3], 2], [0.025, 0.025])
        assert seen.trace("M", [_MAX_ID]) == ["src", "first_row", "edit"]
        assert seen.report("edit") == {"moved": 2, "missing": [8]}


@pytest.mark.parametrize("mode", ["none", "reachable", "all"])
def test_public_reports_cannot_poison_warnings(tmp_path: Path, mode: Literal["none", "reachable", "all"]) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("points", toy.points(0, 1), kind="geometry", **toy.ABOUT)
    with pytest.warns(kata.StepWarning, match="clean"):
        c = kata.Character(lib).apply(load, "M", value=part).apply(doubtful, "M", id="test", doubts=["clean"], bulk=1)
    report = c.report("test")
    assert report is not None
    report["warnings"].append(2)
    c.reports["test"]["rows"].append(2)
    c.receipt.reports["test"]["warnings"].append("leaked")
    disk = tmp_path / "disk"
    DiskCache(disk, min_write_seconds=0).update(c.store.cache)
    kata.save(c, tmp_path / mode, cache=mode)
    for seen in (c, kata.open(tmp_path / mode, lib, cache=False), kata.Character(lib, c.recipe, cache=disk)):
        assert seen.report("test") == {"warnings": ["clean"], "rows": [0]}
        assert seen.warnings == ("test: clean",)


def test_invalid_warning_does_not_publish_any_store_state() -> None:
    store = Store()
    report: dict[str, object] = {"warnings": ["valid"]}
    entry = Entry({"out": kata.Data(1)}, report)
    report["warnings"] = "bad"
    with pytest.raises(TypeError, match="warnings"):
        store.put("fp", entry)
    assert not store.cache
    assert not store.warnings
    assert not store.computed


def test_packed_fan_indices_cannot_be_made_writable() -> None:
    g = kata.Geometry.polygons([*_TRIANGLE, [1, 1, 0]], [[0, 1, 3, 2]], 4)
    indices = packing.from_geometry(g)["indices"]
    with pytest.raises(ValueError, match="WRITEABLE"):
        indices.setflags(write=True)


def test_data_mixed_numpy_and_python_integers_preserve_lower_bits() -> None:
    high = 2**53 + 1
    data = kata.Data(arrays={"id": [0, np.uint64(high)]})
    assert data.arrays["id"].tolist() == [0, high]


@pytest.mark.parametrize("mode", ["none", "reachable", "all"])
def test_source_alias_cannot_change_rebuilds(tmp_path: Path, mode: Literal["none", "reachable", "all"]) -> None:
    owner = np.array(_TRIANGLE, dtype=np.float32)
    alias = owner.view()
    owner.flags.writeable = False
    lib = toy.library(tmp_path)
    part = lib.add("part", kata.Geometry.polygons(owner, [0, 1, 2]), kind="geometry", **toy.ABOUT)
    original = kata.Character(lib, cache=False).apply(load, "M", id="src", value=part)
    branch = original.apply(toy.shift, "M", delta=5)
    alias[0, 0] = 42
    disk = tmp_path / "disk"
    DiskCache(disk, min_write_seconds=0).update(original.store.cache)
    kata.save(original, tmp_path / mode, cache=mode)
    reopened = kata.open(tmp_path / mode, toy.library(tmp_path), cache=False)
    cached = kata.open(tmp_path / mode, toy.library(tmp_path), cache=disk)
    for seen in (original, branch.at("src"), reopened, cached):
        assert value.digest(seen["M"]) == part.sha256
        assert toy.xs(seen["M"]) == [0, 1, 0]


@pytest.mark.parametrize("field", ["shape", "strides", "dtype"])
def test_stored_column_metadata_is_immutable(field: str) -> None:
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2])
    column = g.point["position"]
    replacement = {"shape": (1, 9), "strides": (4, 12), "dtype": np.uint32}[field]
    for array in (column, column.view()):
        with pytest.raises((TypeError, ValueError), match=field):
            setattr(array, field, replacement)
    _assert_shared(column, g.replace().point["position"])
    assert column.shape == (3, 3)
    assert column.dtype == np.float32
    np.testing.assert_array_equal(column, _TRIANGLE)


def test_snapshots_forbid_resize_and_writable_views() -> None:
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2])
    source = np.array(_TRIANGLE, dtype=np.float32)
    store = Store()
    sha = store.intern(source)["store"]
    for array in (
        g.point["position"],
        g.point["id"],
        packing.from_geometry(g)["indices"],
        kata.Image(source).pixels,
        kata.Skeleton(joint={"translation": source}).joint["translation"],
        kata.Data(arrays={"x": source}).arrays["x"],
        Step("s", "op", parameters={"x": source}).parameters["x"],
        store.arrays[sha],
    ):
        for seen in (array, array.view()):
            with pytest.raises((TypeError, ValueError), match="resize"):
                seen.resize((1, array.size))
            with pytest.raises(ValueError, match="WRITEABLE"):
                seen.setflags(write=True)
            with pytest.raises(ValueError, match="read-only"):
                seen.flat[0] = 5
        detached = np.asarray(array)
        assert detached is not array
        with pytest.raises(ValueError, match="WRITEABLE"):
            detached.setflags(write=True)


def test_snapshot_numpy_results_are_ordinary_arrays() -> None:
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2])
    points = g.point["position"]
    for result in (points + 1, 2 * points, points @ points.T, np.sin(points), points.sum(axis=0), points.copy()):
        assert type(result) is np.ndarray
        assert result.flags.writeable
    assert isinstance(points.sum(), np.float32)
    assert np.array_equal(points[1:], _TRIANGLE[1:])
    np.testing.assert_array_equal(mesh.vertex_normals(g), [[0, 0, 1]] * 3)


@pytest.mark.parametrize("mode", ["none", "reachable", "all"])
def test_snapshot_metadata_across_reopen(tmp_path: Path, mode: Literal["none", "reachable", "all"]) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("tri", kata.Geometry.polygons(_TRIANGLE, [0, 1, 2]), kind="geometry", **toy.ABOUT)
    src = kata.Character(lib, cache=False).apply(load, "M", id="src", value=part)
    branch = src.apply(toy.shift, "M", delta=1)
    g = src["M"]
    assert isinstance(g, kata.Geometry)
    sibling = g.replace(whole={"label": "alias"})
    _assert_shared(sibling.point["position"], g.point["position"])
    with pytest.raises((ValueError, TypeError), match="resize"):
        g.point["position"].resize((1, 9))
    assert value.digest(g) == part.sha256
    disk = tmp_path / "disk"
    DiskCache(disk, min_write_seconds=0).update(src.store.cache)
    kata.save(src, tmp_path / mode, cache=mode)
    cold = kata.open(tmp_path / mode, toy.library(tmp_path), cache=False)
    warm = kata.open(tmp_path / mode, toy.library(tmp_path), cache=disk)
    for seen in (branch.at("src"), cold, warm):
        item = seen["M"]
        assert isinstance(item, kata.Geometry)
        assert item.point["position"].shape == (3, 3)
        assert value.digest(item) == part.sha256
        with pytest.raises((ValueError, TypeError), match="resize"):
            item.point["position"].resize(9)


@pytest.mark.parametrize("flag", [True, False])
def test_zero_dimensional_boolean_cannot_hide_in_ids(*, flag: bool) -> None:
    with pytest.raises((ValueError, TypeError), match="id"):
        kata.Data(arrays={"id": [0, np.array(flag)]})


def test_zero_dimensional_unsigned_id_keeps_all_bits() -> None:
    ids = [0, np.array(_MAX_ID, dtype=np.uint64)]
    result = kata.Data(arrays={"id": ids, "position": [[1, 0, 0], [2, 0, 0]]})
    assert result.arrays["id"].dtype == np.uint64
    assert result.arrays["id"].tolist() == [0, _MAX_ID]
    g = kata.Geometry.polygons(_TRIANGLE, [0, 1, 2], point_ids=[0, _MAX_ID, 1])
    assert toy.xs(shape.place(g, result)[0]) == [1, 2, 0]


@pytest.mark.parametrize("cells", [[[1 << 32, 1, 2, 3]], [[0, True, 2, 3]], [[0, 1.9, 2, 3]], [[0, -1, 2, 3]]])
def test_tet_volume_checks_original_cell_indices(cells: object) -> None:
    g = kata.Geometry.polygons([*_TRIANGLE, [0, 0, 1]], [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    with pytest.raises(ValueError, match="cells"):
        volume.tet_volume(g, cells=cells)


@pytest.mark.parametrize("bad", [1.9, True, -1, 1 << 64])
def test_surface_digests_require_integer_ids(bad: object) -> None:
    ids = np.array([0, bad, 2], dtype=object)
    with pytest.raises((ValueError, TypeError), match="point_ids"):
        packing.surface_positions_digest(ids, np.array(_TRIANGLE))
    with pytest.raises((ValueError, TypeError), match="point_ids"):
        packing.surface_topology_digest(ids, np.array([[0, 1, 2]]))


@pytest.mark.parametrize("bad", [1.9, True, -1, 1 << 32])
def test_surface_digest_requires_exact_triangle_rows(bad: object) -> None:
    with pytest.raises(ValueError, match="triangles"):
        packing.surface_topology_digest(np.arange(3), np.array([[0, bad, 2]], dtype=object))


def test_store_resolves_plain_arrays_with_independent_metadata() -> None:
    store = Store()
    ref = store.intern(np.array(_TRIANGLE, dtype=np.float32))
    stored = store.arrays[ref["store"]]
    resolved = store.resolve(ref)
    assert type(resolved) is np.ndarray
    assert np.shares_memory(stored, resolved)
    assert not resolved.flags.writeable
    resolved.resize((1, 9))
    assert stored.shape == (3, 3)
    assert store.resolve(ref).shape == (3, 3)
    verify_array(ref["store"], stored)


@pytest.mark.parametrize("stamp", [np.timedelta64(1, "ns"), np.datetime64(1, "ns")])
def test_time_units_cannot_be_lost_in_plain_data_or_large_parameter_lists(stamp: object) -> None:
    with pytest.raises(TypeError, match=r"convert .* to an explicit number"):
        kata.Data({"coordinate": stamp})
    with pytest.raises(TypeError, match=r"convert .* to an explicit number"):
        Store().intern([0] * LIST_OFFLOAD_MIN + [stamp])
