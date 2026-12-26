"""A caller may replace the descriptor of a public array without changing the value behind it."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms.source import load
from kata.algorithms.texture import image_solid
from kata.core import packing, value
from kata.core.recipe import Recipe, Step, Use
from kata.core.store import Store, array_digest, verify_array
from kata.io.native import DiskCache
from tests.core import toy

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Literal

    from numpy.typing import NDArray

    type Mutation = Callable[[NDArray[Any]], None]

_POSITIONS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)


def _resize(array: NDArray[Any]) -> None:
    shape = (1, 9) if array.shape == (3, 3) else (array.size,)
    np.ndarray.resize(array, shape)


def _restore(array: NDArray[Any]) -> None:
    other = np.full(array.shape, 42, dtype=array.dtype)
    state = other.__reduce__()
    assert isinstance(state, tuple)
    array.__setstate__(state[2])


@pytest.mark.parametrize("mutate", [_resize, _restore])
@pytest.mark.parametrize("source", ["geometry", "packed", "image", "data", "joint", "step", "use", "note", "store"])
def test_array_reads_isolate_descriptors(source: str, mutate: Mutation) -> None:
    g = kata.Geometry.polygons(_POSITIONS, [0, 1, 2])
    image = kata.Image(_POSITIONS)
    data = kata.Data(arrays={"x": _POSITIONS})
    skeleton = kata.Skeleton(joint={"translation": _POSITIONS})
    step = Step("s", "op", parameters={"x": [_POSITIONS]}, note=_POSITIONS)
    use = Use("u", "recipe", changes=({"revise": "s", "parameters": {"x": _POSITIONS}},))
    store = Store()
    sha = store.intern(_POSITIONS)["store"]
    readers: dict[str, Callable[[], NDArray[Any]]] = {
        "geometry": lambda: g.point["position"],
        "packed": lambda: packing.from_geometry(g)["indices"],
        "image": lambda: image.pixels,
        "data": lambda: data.arrays["x"],
        "joint": lambda: skeleton.joint["translation"],
        "step": lambda: step.parameters["x"][0],
        "use": lambda: use.changes[0]["parameters"]["x"],
        "note": lambda: step.note,
        "store": lambda: store.arrays[sha],
    }
    read = readers[source]
    exposed = read()
    expected = exposed.copy()
    mutate(exposed)
    np.testing.assert_array_equal(read(), expected)
    assert not read().flags.writeable
    assert read() is not read()
    assert np.shares_memory(read(), read())
    verify_array(sha, store.arrays[sha])


@pytest.mark.parametrize("mutate", [_resize, _restore])
@pytest.mark.parametrize("mode", ["none", "reachable", "all"])
def test_descriptor_edits_leave_cold_and_warm_results_equal(
    tmp_path: Path, mode: Literal["none", "reachable", "all"], mutate: Mutation
) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("tri", kata.Geometry.polygons(_POSITIONS, [0, 1, 2]), kind="geometry", **toy.ABOUT)
    src = kata.Character(lib, cache=False).apply(load, "M", id="src", value=part)
    branch = src.apply(toy.shift, "M", id="shift", delta=1)
    g = src["M"]
    assert isinstance(g, kata.Geometry)
    sibling = g.replace(whole={"label": "sibling"})
    mutate(g.point["position"])
    np.testing.assert_array_equal(sibling.point["position"], _POSITIONS)
    assert value.digest(branch.at("src")["M"]) == part.sha256
    assert value.digest(g) == part.sha256
    disk = tmp_path / "disk"
    DiskCache(disk, min_write_seconds=0).update(src.store.cache)
    kata.save(src, tmp_path / mode, cache=mode)
    for cache in (False, disk):
        reopened = kata.open(tmp_path / mode, toy.library(tmp_path), cache=cache)
        held = reopened["M"]
        assert isinstance(held, kata.Geometry)
        assert value.digest(held) == part.sha256
        mutate(held.point["position"])
        np.testing.assert_array_equal(held.point["position"], _POSITIONS)
        assert value.digest(held) == part.sha256


@pytest.mark.parametrize("mutate", [_resize, _restore])
def test_parameter_descriptor_edits_do_not_corrupt_save(tmp_path: Path, mutate: Mutation) -> None:
    lib = toy.library(tmp_path)
    part = lib.add("points", toy.points(0, 1, 2), kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(load, "M", value=part).apply(toy.shift, "M", delta=np.array([[1, 2, 3]]))
    sha = c.steps[-1].parameters["delta"]["store"]
    mutate(c.store.arrays[sha])
    verify_array(sha, c.store.arrays[sha])
    kata.save(c, tmp_path / "saved", cache="none")
    reopened = kata.open(tmp_path / "saved", lib, cache=False)
    mutate(reopened.store.arrays[sha])
    verify_array(sha, reopened.store.arrays[sha])
    assert toy.xs(reopened["M"]) == [1, 3, 5]


def test_new_value_reads_the_actual_layout_of_a_modified_view() -> None:
    g = kata.Geometry.polygons(_POSITIONS, [0, 1, 2])
    exposed = g.point["position"]
    with pytest.warns(DeprecationWarning, match="strides"):
        np.ndarray.__setattr__(exposed, "strides", exposed.strides[::-1])
    np.testing.assert_array_equal(g.point["position"], _POSITIONS)
    np.testing.assert_array_equal(kata.Data(arrays={"x": exposed}).arrays["x"], _POSITIONS.T)


@pytest.mark.parametrize("kind", ["structured", "void", "subarray_field"])
def test_storage_rejects_record_layouts(kind: str) -> None:
    dtypes = {
        "structured": np.dtype([("u", "<i4"), ("v", "<i4")]),
        "void": np.dtype("V8"),
        "subarray_field": np.dtype([("uv", "<i4", (2,))]),
    }
    raw = np.zeros(2, dtype=dtypes[kind])
    for build in (
        lambda: kata.Data(arrays={"rows": raw}),
        lambda: kata.Geometry(point={"custom": raw}),
        lambda: kata.Image(raw),
        lambda: kata.Skeleton(joint={"custom": raw}),
        lambda: Step("s", "op", parameters={"x": raw}),
        lambda: Use("u", "recipe", parameters={"x": raw}),
        lambda: Store(arrays={"x": raw}),
        lambda: Store().intern(raw),
        lambda: array_digest(raw),
    ):
        with pytest.raises(TypeError, match=r"structured|void"):
            build()


def test_record_fields_cannot_be_renamed_under_a_digest() -> None:
    rows = np.array([(1, 2), (3, 4)], dtype=[("u", "<i4"), ("v", "<i4")])
    swapped = np.array([(1, 2), (3, 4)], dtype=[("v", "<i4"), ("u", "<i4")])
    assert rows.tobytes() == swapped.tobytes()
    assert rows.dtype.str == swapped.dtype.str
    store = Store()
    for raw in (rows, swapped):
        with pytest.raises(TypeError, match="structured"):
            store.intern(raw)
        with pytest.raises(TypeError, match="structured"):
            kata.Data(arrays={"rows": raw})
    rows.dtype.names = ("v", "u")
    with pytest.raises(TypeError, match="structured"):
        store.intern(rows)
    assert not store.arrays


def test_single_field_records_cannot_be_cast_to_an_attribute() -> None:
    raw = np.zeros((3, 3), dtype=[("x", "f4")])
    with pytest.raises(TypeError, match="structured"):
        kata.Geometry(point={"position": raw})


def test_array_tables_compare_by_keys_dtype_shape_and_values() -> None:
    g = kata.Geometry.polygons(_POSITIONS, [0, 1, 2])
    d = kata.Data(arrays={"x": _POSITIONS})
    s = kata.Skeleton(("a", "b"), {"parent": [-1, 0]})
    store = Store()
    store.intern(_POSITIONS)
    other: object = "other"
    for table in (g.point, g.corner, g.face, d.arrays, s.joint, store.arrays):
        same = table
        assert table == same
        assert table == dict(table)
        assert dict(table) == table
        assert (table == other) is False
        assert table != {}
        copy = {k: v.copy() for k, v in table.items()}
        assert table == copy
        copy[next(iter(copy))].flat[0] += 1
        assert table != copy
        assert copy != table
    assert d.arrays != {"x": _POSITIONS.astype(np.float64)}
    assert d.arrays != {"x": _POSITIONS.reshape(-1)}
    assert d.arrays != {"x": _POSITIONS.tolist()}
    assert g.point == g.replace(whole={"tag": "sibling"}).point
    assert g.point != g.replace(point={"position": _POSITIONS + 1}).point
    np.testing.assert_array_equal(g.point["id"] == g.point["id"], [True, True, True])


def test_table_equality_skips_unchanged_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    g = kata.Geometry.polygons(_POSITIONS, [0, 1, 2])
    edited = g.replace(point={"id": [0, 1, 2]})
    compare = np.array_equal
    shapes = []

    def record(a: NDArray[Any], b: NDArray[Any]) -> bool:
        shapes.append(a.shape)
        return compare(a, b)

    monkeypatch.setattr(np, "array_equal", record)
    assert g.point == edited.point
    assert shapes == [(3,)]


@pytest.mark.parametrize("entry_type", [Step, Use])
def test_array_parameters_have_scalar_equality(entry_type: type[Step | Use]) -> None:
    entry = entry_type("id", "op", parameters={"rows": [{"xyz": _POSITIONS}]})
    same = entry
    assert entry == same
    assert entry.parameters == entry.parameters
    assert entry == replace(entry, source=("file.py:1",))
    assert entry == replace(entry, parameters={"rows": [{"xyz": _POSITIONS.copy()}]})
    for changed in (_POSITIONS + 1, _POSITIONS.astype(np.float64), _POSITIONS.reshape(-1)):
        assert entry != replace(entry, parameters={"rows": [{"xyz": changed}]})
    assert Recipe(1, 1, (entry,)) == Recipe(1, 1, (replace(entry),))


def test_array_equality_in_notes_and_use_changes() -> None:
    step = Step("s", "op", note=_POSITIONS)
    use = Use("u", "recipe", changes=({"revise": "s", "parameters": {"a": _POSITIONS}},))
    assert step == replace(step)
    assert step != replace(step, note=_POSITIONS + 1)
    assert use == replace(use)
    assert use != replace(use, changes=({"revise": "s", "parameters": {"a": _POSITIONS + 1}},))


def test_revise_rejects_an_aliased_record_color(tmp_path: Path) -> None:
    c = kata.Character(toy.library(tmp_path), cache=False).apply(
        image_solid, "x", id="paint", width=1, height=1, color=[0, 1, 0]
    )
    rgb = np.array([(1.0, 0.0, 0.0)], dtype=[("r", "f4"), ("g", "f4"), ("b", "f4")])
    with pytest.raises(TypeError, match="structured"):
        c.recipe.revise("paint", parameters={"width": 1, "height": 1, "color": rgb[0]})
    with pytest.raises(TypeError, match="structured"):
        c.revise("paint", color=rgb[0])
    detached = c.revise("paint", color=rgb[0].tolist())
    rgb[0] = (0, 0, 1)
    red = detached["x"]
    assert isinstance(red, kata.Image)
    assert red.pixels.tolist() == [[[255, 0, 0]]]


@pytest.mark.parametrize(
    "record",
    [
        np.void(b"abcd"),
        np.array([(1, 2)], dtype=[("u", "i4"), ("v", "i4")])[0],
        np.array([([1, 2],)], dtype=[("pair", "i4", (2,))])[0],
        np.array([([1, 2],)], dtype=[("pair", object)])[0],
    ],
)
def test_record_scalars_are_rejected_before_conversion(record: np.void) -> None:
    nested = {"items": [record]}
    with pytest.raises(TypeError, match=r"structured|void"):
        Step("s", "op", parameters=nested)
    with pytest.raises(TypeError, match=r"structured|void"):
        Use("u", "shared", changes=({"revise": "s", "parameters": nested},))
    with pytest.raises(TypeError, match=r"structured|void"):
        Store().intern(nested)
    for make in (kata.Data, lambda data: kata.Geometry(whole=data)):
        with pytest.raises(TypeError, match=r"\$\.items\[0\].*(structured|void)"):
            make(nested)


def test_renaming_fields_cannot_change_a_frozen_recipe() -> None:
    rows = np.array([(1, 2)], dtype=[("u", "<i4"), ("v", "<i4")])
    rows.flags.writeable = False
    record = rows[0]
    valid = Step("s", "op", parameters={"u": record["u"]})
    for names in (("u", "v"), ("v", "u")):
        rows.dtype.names = names
        with pytest.raises(TypeError, match="structured"):
            Step("s", "op", note=record)
        with pytest.raises(TypeError, match="structured"):
            Use("u", "shared", parameters={"row": record})
        with pytest.raises(TypeError, match="structured"):
            Step("s", "op", parameters={"keys": {record: 1}})
    assert valid.parameters["u"] == 1


def test_subarray_record_cannot_escape_through_intern() -> None:
    rows = np.array([([1, 2],)], dtype=[("pair", "<i4", (2,))])
    store = Store()
    with pytest.raises(TypeError, match="structured"):
        store.intern(rows[0])
    assert not store.arrays
    ref = store.intern(rows["pair"][0])
    rows["pair"][0, 1] = 99
    assert store.resolve(ref).tolist() == [1, 2]


def test_single_field_scalar_is_checked_before_column_conversion() -> None:
    scalar = np.zeros(1, dtype=[("x", "f4")])[0]
    for given in (scalar, [scalar], np.array([scalar], dtype=object)):
        with pytest.raises(TypeError, match="structured"):
            kata.Geometry(point={"position": given})


@pytest.mark.parametrize("entry_type", [Step, Use])
def test_nan_parameter_mapping_equals_itself(entry_type: type[Step | Use]) -> None:
    entry = entry_type("s", "op", parameters={"items": [{"x": np.array([1, np.nan])}]})
    params = entry.parameters
    same = params
    assert params == same
    assert (params != same) is False
    independent = entry_type("s", "op", parameters={"items": [{"x": np.array([1, np.nan])}]})
    assert params != independent.parameters
