"""Recipe JSON serialization, compact formatting, and Store numeric list auto-offload."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from kata.core.recipe import Recipe, Step, Use, format_json
from kata.core.store import Store, is_ref, refs
from kata.core.value import Data

if TYPE_CHECKING:
    from pathlib import Path


def test_recipe_to_json_hoists_algorithms_and_omits_defaults() -> None:
    s1 = Step(
        id="load",
        algorithm="source.load",
        version=1,
        sha256="a" * 64,
        writes={"value": "B"},
    )
    s2 = Step(
        id="edit",
        algorithm="custom.op",
        version=2,
        sha256="b" * 64,
        writes={"out": "M"},
        parameters={"gain": 2.0},
        previous={"geometry": "M"},
        at={"ref": ("B", "load"), "prev": ("B", None)},
        live={"support": "B"},
        freeze="f" * 64,
        note="",
    )
    s3 = Step(
        id="zero_note",
        algorithm="source.load",
        sha256="a" * 64,
        writes={"value": "C"},
        note=0,
    )
    u1 = Use(id="u_default", recipe="shared/a", sha256="c" * 64)
    u2 = Use(
        id="u_full",
        recipe="shared/b",
        version=3,
        sha256="d" * 64,
        parameters={"lift": 1.0},
        prefix="L",
        outer={"host": "B"},
        changes=({"remove": "old"},),
    )
    recipe = Recipe(attributes=1, protocol=1, entries=(s1, s2, s3, u1, u2))
    payload = recipe.to_json()

    assert (payload["attributes"], payload["protocol"]) == (1, 1)
    assert list(payload["algorithms"].items()) == [
        ("custom.op@2", "b" * 64),
        ("source.load@1", "a" * 64),
    ]

    e1, e2, e3, eu1, eu2 = payload["entries"]
    assert e1 == {"id": "load", "algorithm": "source.load", "writes": {"value": "B"}}
    assert e2 == {
        "id": "edit",
        "algorithm": "custom.op",
        "version": 2,
        "writes": {"out": "M"},
        "parameters": {"gain": 2.0},
        "previous": {"geometry": "M"},
        "at": {"ref": ["B", "load"], "prev": ["B", None]},
        "live": {"support": "B"},
        "freeze": "f" * 64,
        "note": "",
    }
    assert e3 == {"id": "zero_note", "algorithm": "source.load", "writes": {"value": "C"}, "note": 0}
    assert eu1 == {"id": "u_default", "recipe": "shared/a", "sha256": "c" * 64}
    assert eu2 == {
        "id": "u_full",
        "recipe": "shared/b",
        "version": 3,
        "sha256": "d" * 64,
        "parameters": {"lift": 1.0},
        "prefix": "L",
        "outer": {"host": "B"},
        "changes": [{"remove": "old"}],
    }

    assert Recipe.from_json(payload) == recipe


def test_recipe_to_json_preserves_conflicting_step_sha256_override() -> None:
    s1 = Step(id="first", algorithm="op", version=1, sha256="1" * 64, writes={"value": "A"})
    s2 = Step(id="second", algorithm="op", version=1, sha256="2" * 64, writes={"value": "B"})
    s3 = Step(id="third", algorithm="op", version=1, sha256="", writes={"value": "C"})
    s4 = Step(id="fourth", algorithm="op", version=1, sha256="1" * 64, writes={"value": "D"})
    recipe = Recipe(attributes=1, protocol=1, entries=(s1, s2, s3, s4))

    payload = recipe.to_json()
    assert payload["algorithms"] == {"op@1": "1" * 64}
    assert "sha256" not in payload["entries"][0]
    assert payload["entries"][1]["sha256"] == "2" * 64
    assert payload["entries"][2]["sha256"] == ""
    assert "sha256" not in payload["entries"][3]

    assert Recipe.from_json(payload) == recipe


def test_recipe_format_json_one_line_per_entry() -> None:
    empty = Recipe(attributes=1, protocol=1)
    empty_text = format_json(empty.to_json())
    assert empty_text == '{"attributes":1,"protocol":1,"entries":[]}\n'
    assert Recipe.from_json(json.loads(empty_text)) == empty

    recipe = Recipe(
        attributes=1,
        protocol=1,
        entries=(
            Step(id="s1", algorithm="a", sha256="1" * 64, writes={"value": "A"}, note="line1\nline2"),
            Step(id="s2", algorithm="b", sha256="2" * 64, writes={"value": "B"}, previous={"x": "A"}),
        ),
    )
    text = format_json(recipe.to_json())
    assert text.endswith("\n")
    lines = text.splitlines()
    assert len(lines) == 4
    assert (
        lines[0] == f'{{"attributes":1,"protocol":1,"algorithms":{{"a@1":"{"1" * 64}","b@1":"{"2" * 64}"}},"entries":['
    )
    assert lines[1].startswith('{"id":"s1"')
    assert lines[1].endswith("},")
    assert lines[2].startswith('{"id":"s2"')
    assert lines[2].endswith("}")
    assert lines[3] == "]}"
    assert Recipe.from_json(json.loads(text)) == recipe


def test_store_auto_offloads_numeric_lists_and_resolves_losslessly() -> None:
    store = Store()

    i64_1d = [-(1 << 63), (1 << 63) - 1, *range(62)]
    u64_1d = [0, *range(1 << 63, (1 << 63) + 62), (1 << 64) - 1]
    f64_1d = [float(i) * 0.25 for i in range(64)]
    mixed_1d: list[int | float] = [i if i % 2 == 0 else i + 0.5 for i in range(64)]
    i64_2d = [[i, i + 1, i + 2, i + 3] for i in range(16)]
    u64_2d = [[(1 << 63) + r * 8 + c for c in range(8)] for r in range(8)]
    f64_2d = [[float(i), float(i) + 0.5, -float(i)] for i in range(22)]
    raw_arr = np.array([1.0, 2.0], dtype=np.float32)

    params: dict[str, Any] = {
        "i64_1d": i64_1d,
        "u64_1d": u64_1d,
        "f64_1d": f64_1d,
        "mixed_1d": mixed_1d,
        "i64_2d": i64_2d,
        "u64_2d": u64_2d,
        "f64_2d": f64_2d,
        "raw_arr": raw_arr,
    }
    interned = store.intern(params)

    for key, expected_dtype, expected_shape in [
        ("i64_1d", np.int64, (64,)),
        ("u64_1d", np.uint64, (64,)),
        ("f64_1d", np.float64, (64,)),
        ("mixed_1d", np.float64, (64,)),
        ("i64_2d", np.int64, (16, 4)),
        ("u64_2d", np.uint64, (8, 8)),
        ("f64_2d", np.float64, (22, 3)),
    ]:
        ref = interned[key]
        assert is_ref(ref)
        assert ref["as"] == "list"
        stored = store.arrays[ref["store"]]
        assert stored.dtype == expected_dtype
        assert stored.shape == expected_shape
        assert not stored.flags.writeable

    assert is_ref(interned["raw_arr"])
    assert "as" not in interned["raw_arr"]
    assert len(refs(interned)) == 8

    assert not is_ref({"store": "abc", "as": "tuple"})
    assert not is_ref({"store": "abc", "as": "list", "extra": 1})
    assert not is_ref({"store": 123, "as": "list"})

    resolved = store.resolve(interned)
    for key, original in [
        ("i64_1d", i64_1d),
        ("u64_1d", u64_1d),
        ("f64_1d", f64_1d),
        ("i64_2d", i64_2d),
        ("u64_2d", u64_2d),
        ("f64_2d", f64_2d),
    ]:
        assert type(resolved[key]) is list
        assert resolved[key] == original

    assert type(resolved["mixed_1d"]) is list
    assert resolved["mixed_1d"] == [float(x) for x in mixed_1d]
    assert isinstance(resolved["raw_arr"], np.ndarray)
    np.testing.assert_array_equal(resolved["raw_arr"], raw_arr)

    # Resolved list values remain plain Python lists accepted by Data's _freeze_plain.
    frozen_data = Data(value={"u64": resolved["u64_1d"], "pts": resolved["f64_2d"]})
    assert frozen_data.value["u64"][-1] == (1 << 64) - 1
    assert len(frozen_data.value["pts"]) == 22


@pytest.mark.parametrize(
    "value",
    [
        [],
        [[] for _ in range(70)],
        list(range(63)),
        [[float(r * 4 + c) for c in range(4)] for r in range(4)],
        [True, False] * 32,
        [1] * 63 + [True],
        [[i, i + 1] if i % 2 == 0 else [i, i + 1, i + 2] for i in range(30)],
        [1 << 64] * 64,
        [-(1 << 63) - 1] * 64,
        [-1] + [1 << 63] * 63,
        [1.0] + [(1 << 60) + 1] * 63,
        [1.0] * 63 + [float("nan")],
        [1.0] * 63 + [float("inf")],
    ],
)
def test_store_skips_small_bool_ragged_nonfinite_and_bigint_lists(value: list[Any]) -> None:
    store = Store()
    interned = store.intern(value)
    assert store.arrays == {}
    assert refs(interned) == []
    assert isinstance(interned, list)
    assert len(interned) == len(value)


def test_store_sentinel_collision_round_trips_literal_store_dicts(tmp_path: Path) -> None:
    import importlib.util  # noqa: PLC0415

    import kata  # noqa: PLC0415
    from tests.core import toy  # noqa: PLC0415

    store = Store()
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    fake_sha = "a" * 64
    payload = {
        "shop": {"store": "my_shop_name"},
        "sha_like": {"store": fake_sha},
        "sha_list_like": {"store": fake_sha, "as": "list"},
        "literal_key": {"$literal": {"arr": arr, "store": "keep"}},
        "real_arr": arr,
    }
    interned = store.intern(payload)
    assert not is_ref(interned["shop"])
    assert not is_ref(interned["sha_like"])
    assert not is_ref(interned["sha_list_like"])
    assert is_ref(interned["real_arr"])
    # Only the single real ndarray digest appears in refs; none of the literal dicts collide.
    assert len(refs(interned)) == 1
    assert store.missing(interned) == []

    resolved = store.resolve(interned)
    assert resolved["shop"] == {"store": "my_shop_name"}
    assert resolved["sha_like"] == {"store": fake_sha}
    assert resolved["sha_list_like"] == {"store": fake_sha, "as": "list"}
    assert resolved["literal_key"]["$literal"]["store"] == "keep"
    np.testing.assert_array_equal(resolved["literal_key"]["$literal"]["arr"], arr)
    np.testing.assert_array_equal(resolved["real_arr"], arr)

    # Full Character + save/open round-trip with literal {"store": ...} parameter dict.
    lib = toy.library(tmp_path)
    mod_file = tmp_path / "echo_dict.py"
    mod_file.write_text(
        "from kata.core.value import Data\ndef echo_dict(*, cfg) -> Data:\n    return Data(value=cfg)\n"
    )
    spec = importlib.util.spec_from_file_location("echo_dict", mod_file)
    assert spec
    assert spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    echo = kata.algorithm.publish(lib, mod.echo_dict, id="agent/echo_dict", **toy.ABOUT)

    cfg = {"shop": {"store": "my_shop_name"}, "hex": {"store": fake_sha}}
    c = kata.Character(lib).apply(echo, "out", id="run", cfg=cfg)
    assert isinstance(c["out"], Data)
    assert c["out"].to_plain() == cfg

    saved = tmp_path / "saved_sentinel"
    kata.save(c, saved, cache="none")
    reopened = kata.open(saved, lib)
    assert isinstance(reopened["out"], Data)
    assert reopened["out"].to_plain() == cfg


def test_store_intern_isolates_readonly_numpy_views(tmp_path: Path) -> None:
    import kata  # noqa: PLC0415
    from kata.core.store import verify_array  # noqa: PLC0415
    from tests.core import toy  # noqa: PLC0415

    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    v = a.view()
    v.flags.writeable = False

    store = Store()
    ref = store.intern(v)
    assert is_ref(ref)
    sha = ref["store"]
    stored = store.arrays[sha]
    assert not np.shares_memory(stored, a)
    with pytest.raises(ValueError, match="WRITEABLE"):
        stored.setflags(write=True)
    assert stored.flags.c_contiguous
    assert not stored.flags.writeable

    # Mutating the backing array after interning a read-only view must NOT corrupt the store.
    a[1, 0] = 0.25
    verify_array(sha, store.arrays[sha])
    np.testing.assert_array_equal(store.resolve(ref), [[1.0, 2.0], [3.0, 4.0]])

    # End-to-end save/open round-trip stays uncorrupted after caller mutates backing array.
    a2 = np.array([[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    v2 = a2.view()
    v2.flags.writeable = False
    c = toy.bone_and_muscle(tmp_path).apply(toy.shift, "M", id="push", delta=v2[0, :2])
    a2[0, 0] = 999.0
    saved = tmp_path / "saved_view"
    kata.save(c, saved, cache="none")
    reopened = kata.open(saved, c.library)
    assert toy.xs(reopened["M"]) == toy.xs(c["M"])


def test_recipe_from_json_deep_copies_caller_owned_containers() -> None:
    payload: dict[str, Any] = {
        "attributes": 1,
        "protocol": 1,
        "entries": [
            {
                "id": "s1",
                "algorithm": "custom.op",
                "writes": {"out": "M"},
                "parameters": {"nested": {"weights": [1.0, 2.0]}},
                "sequences": {"items": [{"asset": {"asset": "a", "version": 1, "sha256": "1" * 64}}]},
                "note": {"tags": ["initial"]},
            },
            {
                "id": "u1",
                "recipe": "shared/sub",
                "parameters": {"cfg": {"values": [3, 4]}},
                "changes": [{"revise": "inner", "parameters": {"delta": [0.1, 0.2]}}],
            },
        ],
    }
    recipe = Recipe.from_json(payload)
    before = recipe.to_json()

    # Mutate every nested caller-owned dict/list after from_json().
    payload["entries"][0]["parameters"]["nested"]["weights"].append(99.0)
    payload["entries"][0]["parameters"]["extra"] = True
    payload["entries"][0]["sequences"]["items"][0]["asset"]["version"] = 999
    payload["entries"][0]["note"]["tags"].append("mutated")
    payload["entries"][1]["parameters"]["cfg"]["values"].append(99)
    payload["entries"][1]["changes"][0]["parameters"]["delta"][0] = 99.0

    assert recipe.to_json() == before


def test_recipe_replace_and_insert_validation() -> None:
    from kata.core.error import Refused  # noqa: PLC0415

    s1 = Step(id="s1", algorithm="a", writes={"value": "A"})
    s2 = Step(id="s2", algorithm="b", writes={"value": "B"})
    s3 = Step(id="s3", algorithm="c", writes={"value": "C"})
    r = Recipe(attributes=1, protocol=1, entries=(s1, s2))

    # Recipe.replace replaces in place, allows same id or unused id, refuses unknown or colliding ids.
    s2_new = Step(id="s2", algorithm="b2", writes={"value": "B"})
    replaced = r.replace("s2", s2_new)
    assert replaced.entries == (s1, s2_new)
    renamed = r.replace("s2", s3)
    assert renamed.entries == (s1, s3)
    with pytest.raises(Refused, match="no entry 'missing'"):
        r.replace("missing", s3)
    with pytest.raises(Refused, match="already has an entry 's1'"):
        r.replace("s2", Step(id="s1", algorithm="x", writes={"value": "X"}))

    # Recipe.insert supports before= and after= with strict validation.
    assert [e.id for e in r.insert(s3, before="s1").entries] == ["s3", "s1", "s2"]
    assert [e.id for e in r.insert(s3, before="s2").entries] == ["s1", "s3", "s2"]
    assert [e.id for e in r.insert(s3, after="s1").entries] == ["s1", "s3", "s2"]
    assert [e.id for e in r.insert(s3, after="s2").entries] == ["s1", "s2", "s3"]
    with pytest.raises(Refused, match="either 'before' or 'after'"):
        r.insert(s3)
    with pytest.raises(Refused, match="not both"):
        r.insert(s3, before="s1", after="s2")
    with pytest.raises(Refused, match="no entry 'missing'"):
        r.insert(s3, before="missing")
    with pytest.raises(Refused, match="no entry 'missing'"):
        r.insert(s3, after="missing")
    with pytest.raises(Refused, match="already has an entry 's1'"):
        r.insert(Step(id="s1", algorithm="x", writes={"value": "X"}), before="s2")
