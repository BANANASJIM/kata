from pathlib import Path

import numpy as np
import pytest
from examples.supports import motion

import kata
from tests.test_connections import reopen
from tests.test_object_follow import assembly, field, link


def cover(c: kata.Character) -> kata.Character:
    return kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.03}).value


@pytest.mark.parametrize("key", ["coverage", "connections"])
@pytest.mark.parametrize("legacy", [True, False])
def test_kept_displacements_match_the_next_support_move(tmp_path: Path, key: str, *, legacy: bool) -> None:
    c = cover(assembly()) if key == "coverage" else link(assembly(), "end", "base")
    edit = kata.deform(c, displacements={path: [[0, 0.001, 0]] * 4 for path in ("base", "end")})
    file = tmp_path / "kept.kata"
    edit.value.save(file)
    if legacy:
        # Older files kept both outputs without recording their shared edit order.
        order = b'"order":2,'
        data = file.read_bytes()
        assert data.count(order) == 2
        file.write_bytes(data.replace(order, b" " * len(order)))
    saved = kata.load(file)[0]
    step = kata.recipe(saved, "end")["steps"][-1]
    assert step["kept"]
    assert not step["replayable"]
    assert not step["freeze"]
    moved = kata.deform(saved, field(["base"], move=[0, 0.01, 0]))
    delta = (moved.part("end").positions - saved.part("end").positions)[:, 1]
    np.testing.assert_allclose(delta, 0 if legacy else 0.01, atol=1e-7)
    ids = saved.part("end").point_ids.tolist()
    [short] = kata.connections(saved, "base")[key]
    assert short["frozen_count"] == (len(ids) if legacy else 0)
    [picked] = kata.connections(saved, "end", point_ids=ids[1:3])[key]
    assert not picked["paused"]
    assert picked["frozen"] == (ids[1:3] if legacy else [])
    assert picked.get("frozen_by", []) == ([step["step"]] if legacy else [])


@pytest.mark.parametrize("step", ["deform#2", "edit_connection#3"])
def test_placement_includes_a_later_link_across_an_ordered_edit(step: str) -> None:
    shaped = kata.deform(cover(assembly()), field(["end"], move=[0, 0.001, 0]))
    ids = shaped.part("end").point_ids.tolist()
    both = kata.edit_connection(shaped, "end", {"id": "rim", "support": "tip", "point_ids": ids[:2]})
    frozen = kata.revise(both, "end", step, freeze=True)
    blocked = step == "edit_connection#3"
    trace = kata.connections(frozen, "end", point_ids=ids)
    for key in ("connections", "coverage"):
        assert trace[key][0].get("frozen_by", []) == ([step] if blocked else [])
    for support, expected in [("base", [0, 0, 0.01, 0.01]), ("tip", [0.01, 0.01, 0, 0])]:
        moved = kata.deform(frozen, field([support], move=[0, 0.01, 0]))
        delta = (moved.part("end").positions - frozen.part("end").positions)[:, 1]
        np.testing.assert_allclose(delta, 0 if blocked else expected, atol=1e-7)


@pytest.mark.parametrize("key", ["coverage", "connections"])
@pytest.mark.parametrize("whole", [True, False])
def test_frozen_ids_match_the_stationary_sites_after_reload(tmp_path: Path, key: str, *, whole: bool) -> None:
    c = cover(assembly()) if key == "coverage" else link(assembly(), "end", "base")
    [row] = kata.connections(c, "end")[key]
    ids = c.part("end").point_ids.tolist()
    held = ids if whole else ids[:2]
    f = kata.revise(c, "end", row["step"], freeze=True if whole else {"ids": held})
    saved = reopen(f, tmp_path)
    moved = kata.deform(saved, field(["base"], move=[0, 0.01, 0]))
    stationary = np.all(moved.part("end").positions == c.part("end").positions, axis=1)
    assert c.part("end").point_ids[stationary].tolist() == held
    [short] = kata.connections(moved, "base")[key]
    assert short["frozen_count"] == len(held)
    assert "point_ids" not in short
    [picked] = kata.connections(moved, "end", point_ids=ids[1:3])[key]
    assert picked["frozen"] == held[1:3]
    assert picked["frozen_by"] == [row["step"]]
    assert not picked["paused"]
    [shell] = motion(c, moved, "end")
    assert shell["links"][0]["frozen"] == sorted(held)
    live = kata.revise(saved, "end", row["step"], freeze=False)
    assert kata.connections(live, "end", point_ids=ids)[key][0]["frozen"] == []


def test_region_freeze_only_counts_the_selected_points_it_holds() -> None:
    c = assembly()
    shaped = cover(c.with_part("end", c.part("end").replace(regions={"edge": [0]})))
    frozen = kata.revise(shaped, "end", "body_cover#1", freeze={"region": "edge"})
    ids = c.part("end").point_ids.tolist()
    assert kata.connections(frozen, "end")["coverage"][0]["frozen_count"] == 3
    [row] = kata.connections(frozen, "end", point_ids=ids[2:])["coverage"]
    assert row["frozen_count"] == 1
    assert row["frozen"] == ids[2:3]
    [free] = kata.connections(frozen, "end", point_ids=ids[3:])["coverage"]
    assert free["frozen_count"] == 0
    assert "frozen_by" not in free


@pytest.mark.parametrize("link_first", [True, False])
@pytest.mark.parametrize("first", [True, False])
def test_a_whole_freeze_holds_earlier_routes_only(*, link_first: bool, first: bool) -> None:
    c = assembly()
    ids = c.part("end").point_ids.tolist()
    for explicit in (link_first, not link_first):
        if explicit:
            c = kata.edit_connection(c, "end", {"id": "rim", "support": "tip", "point_ids": ids[:2]}).value
        else:
            c = cover(c)
    step = ("edit_connection" if first == link_first else "body_cover") + ("#1" if first else "#2")
    frozen = kata.revise(c, "end", step, freeze=True)
    query = kata.connections(frozen, "end", point_ids=ids)
    assert query["coverage"][0]["frozen"] == ([] if first and link_first else ids)
    assert query["connections"][0]["frozen"] == ([] if first and not link_first else ids[:2])
    moved = kata.deform(frozen, field(["base" if link_first else "tip"], move=[0, 0.01, 0]))
    delta = (moved.part("end").positions - frozen.part("end").positions)[:, 1]
    np.testing.assert_allclose(delta, 0.01 if first else 0, atol=1e-7)


@pytest.mark.parametrize("step", ["body_cover#1", "edit_connection#2"])
def test_partial_freeze_on_either_step_limits_joint_placement(step: str) -> None:
    c = cover(assembly())
    ids = c.part("end").point_ids.tolist()
    both = kata.edit_connection(c, "end", {"id": "rim", "support": "tip", "point_ids": ids[:2]})
    frozen = kata.revise(both, "end", step, freeze={"ids": ids[1:3]})
    query = kata.connections(frozen, "end", point_ids=ids)
    assert query["coverage"][0]["frozen"] == ids[1:3]
    assert query["connections"][0]["frozen"] == ids[1:2]
    assert query["coverage"][0]["suppressed"] == ids[:2]
    for support, expected in [("base", [0, 0, 0, 0.01]), ("tip", [0.01, 0, 0, 0])]:
        moved = kata.deform(frozen, field([support], move=[0, 0.01, 0]))
        np.testing.assert_allclose((moved.part("end").positions - c.part("end").positions)[:, 1], expected, atol=1e-7)
