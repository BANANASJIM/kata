import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_object_follow import assembly, field, link


def twice(warnings: list[str]) -> bool:
    return any("the motions add" in w for w in warnings)


def layered() -> kata.Character:
    return kata.layer_bind(assembly(), "end", {"driver": "base"}).value


def test_a_layer_and_a_connection_on_the_same_part_are_listed_and_warned() -> None:
    c = layered()
    ids = c.part("end").point_ids.tolist()
    edit = kata.edit_connection(c, "end", {"id": "base", "support": "base", "point_ids": ids})
    assert any(
        "layer_bind from base" in w and "connection base on base" in w and "4 points in position" in w
        for w in edit.receipt.warnings
    )
    found = kata.connections(edit.value, "end")
    [layer] = found["others"]
    assert layer["system"] == "layer"
    assert layer["driver"] == "base"
    assert layer["count"] == len(ids)
    assert twice(found["warnings"])
    assert kata.connections(edit.value, "base")["others"] == [layer]
    assert kata.connections(edit.value, "end", point_ids=ids[:2])["others"][0]["count"] == 2
    moved = kata.deform(edit.value, field(["base"], move=[0, 0.01, 0]))
    np.testing.assert_allclose(moved.part("end").positions[:, 1], c.part("end").positions[:, 1] + 0.02, atol=1e-6)


def test_pausing_the_connection_or_removing_its_support_clears_the_warning() -> None:
    c = layered()
    ids = c.part("end").point_ids.tolist()
    linked = kata.edit_connection(c, "end", {"id": "tip", "support": "tip", "point_ids": ids}).value
    paused = kata.edit_connection(linked, "end", {"id": "tip", "paused": True})
    assert not twice(paused.receipt.warnings)
    assert "warnings" not in kata.connections(paused.value, "end")
    moved = kata.deform(paused.value, field(["base"], move=[0, 0.01, 0]))
    np.testing.assert_allclose(moved.part("end").positions[:, 1], c.part("end").positions[:, 1] + 0.01, atol=1e-6)
    assert "warnings" not in kata.connections(linked.without_part("tip"), "end")


def test_a_cover_with_a_layer_is_warned_and_its_pause_clears_it() -> None:
    covered = kata.body_cover(layered(), "end", {"supports": ["base"], "reach_m": 0.03})
    assert any("on base (4 points)" in w and "the motions add" in w for w in covered.receipt.warnings)
    held = kata.edit_connection(covered.value, "end", {"cover": "base", "paused": True}).value
    assert "warnings" not in kata.connections(held, "end")


def test_a_part_that_only_supports_another_is_not_warned() -> None:
    c = link(layered(), "tip", "end")
    assert "warnings" not in kata.connections(c, "end")
    moved = kata.deform(c, field(["base"], move=[0, 0.01, 0]))
    np.testing.assert_allclose(
        moved.part("end").positions[:, 1], layered().part("end").positions[:, 1] + 0.01, atol=1e-6
    )


def test_a_surface_attachment_is_listed_as_recorded_and_not_warned() -> None:
    c = link(assembly(), "tip", "end")
    rows = len(c.part("tip").positions)
    anchors = {"_ANCHOR": np.zeros((rows, 4)), "_OFFSET": np.zeros((rows, 3))}
    attached = c.with_part("tip", c.part("tip").replace(attributes=anchors))
    attached = attached.with_relations({"attachments": [{"part": "tip", "surface": "end"}]})
    found = kata.connections(attached, "tip")
    assert {"system": "surface", "path": "tip", "driver": "end", "count": rows, "recorded": True} in found["others"]
    assert "warnings" not in found


def test_every_joint_pose_and_rigid_attachment_is_listed() -> None:
    joints = {"hinge": {"pivot": [0, 0, 0]}}
    first = kata.joint_pose(assembly(), joints, {"hinge": {"move": [0, 0.01, 0]}}, objects={"hinge": ["end"]}).value
    second = kata.joint_pose(
        first, {"h2": {"pivot": [0, 0, 0]}}, {"h2": {"move": [0, 0.01, 0]}}, objects={"h2": ["tip"]}
    ).value
    [end] = kata.connections(second, "end")["others"]
    assert (end["system"], end["joint"], end["latest"]) == ("joint", "hinge", False)
    [tip] = kata.connections(second, "tip")["others"]
    assert (tip["joint"], tip["latest"]) == ("h2", True)
    rigid = assembly().with_relations({"rigid_attachments": [{"part": "end", "joint": "hinge", "tolerance": 0.001}]})
    [row] = kata.connections(rigid, "end")["others"]
    assert (row["system"], row["joint"]) == ("rigid", "hinge")


def test_a_zero_static_share_still_adds_through_an_inherited_expression() -> None:
    base = assembly().part("base")
    c = assembly().with_part("base", base.replace(morphs={"wave": kata.Morph(np.tile([0, 0.01, 0], (4, 1)))}))
    c = kata.layer_bind(c, "end", {"driver": "base"}).value
    ids = c.part("end").point_ids.tolist()
    still = {"id": "base", "support": "base", "point_ids": ids, "weight": 0}
    assert not twice(kata.edit_connection(c, "end", still).receipt.warnings)
    inherits = kata.edit_connection(c, "end", {**still, "morphs": True})
    assert [w for w in inherits.receipt.warnings if "the motions add" in w] == [
        w for w in inherits.receipt.warnings if "in expression wave" in w
    ]
    assert twice(inherits.receipt.warnings)


def test_cover_sites_taken_over_by_a_connection_or_on_a_paused_support_do_not_count() -> None:
    c = kata.body_cover(layered(), "end", {"supports": ["base"], "reach_m": 0.03}).value
    ids = c.part("end").point_ids.tolist()
    linked = kata.edit_connection(c, "end", {"id": "tip", "support": "tip", "point_ids": ids})
    assert [w for w in linked.receipt.warnings if "the motions add" in w] == [
        w for w in linked.receipt.warnings if "connection tip on tip" in w
    ]
    assert twice(linked.receipt.warnings)
    two = kata.body_cover(layered(), "end", {"supports": ["base", "tip"], "reach_m": 0.03}).value
    rows = {r["support"]: r["count"] for r in kata.connections(two, "end")["coverage"]}
    held = kata.edit_connection(two, "end", {"cover": "tip", "paused": True}).value
    [warning] = kata.connections(held, "end")["warnings"]
    assert f"on base ({rows['base']} points)" in warning
    assert f"both move {rows['base']} points" in warning
    assert "tip (" not in warning


def test_a_selection_counts_only_its_own_shared_points() -> None:
    c = layered()
    ids = c.part("end").point_ids.tolist()
    linked = kata.edit_connection(c, "end", {"id": "base", "support": "base", "point_ids": ids[:2]}).value
    [warning] = kata.connections(linked, "end", point_ids=ids[1:])["warnings"]
    assert "both move 1 point in" in warning
    assert "warnings" not in kata.connections(linked, "end", point_ids=ids[2:])


def test_a_slide_with_a_layer_does_not_add_and_a_pivot_does() -> None:
    c = layered()
    ids = c.part("end").point_ids.tolist()
    for kind, rise in (("slide", 0.01), ("pivot", 0.02)):
        change = {"id": "base", "support": "base", "point_ids": ids, "kind": kind}
        edit = kata.edit_connection(c, "end", change)
        assert twice(edit.receipt.warnings) == (kind == "pivot")
        moved = kata.deform(edit.value, field(["base"], move=[0, 0.01, 0]))
        np.testing.assert_allclose(moved.part("end").positions[:, 1], c.part("end").positions[:, 1] + rise, atol=1e-6)


@pytest.mark.parametrize("policy", ["soft", "rigid"])
def test_a_layer_that_moved_a_slides_points_is_a_candidate_but_not_named(policy: str) -> None:
    # Moving the layer's driver is not a revision of the layer step, so it is not confirmed.
    c = kata.layer_bind(assembly(), "end", {"driver": "tip"}).value
    ids = c.part("end").point_ids.tolist()
    c = kata.edit_connection(c, "end", {"id": "joint", "support": "base", "point_ids": ids, "kind": "slide"}).value
    c = kata.set_follow(c, ["end"], policy).value
    lifted = kata.deform(c, field(["tip"], move=[0, 0.01, 0]))
    np.testing.assert_allclose(lifted.part("end").positions, c.part("end").positions, atol=1e-6)
    [row] = lifted.receipt["replay"]["notes"]["end:edit_connection#1"]["slide_cancelled"]
    assert row["earlier_candidates"] == ["layer_bind#0"]
    assert "earlier_steps" not in row
    np.testing.assert_allclose(row["max_m"], 0.01, atol=1e-6)


def test_a_slide_names_only_the_earlier_steps_that_moved_its_points() -> None:
    c = kata.layer_bind(assembly(), "end", {"driver": "tip"}).value
    c = kata.deform(c, field(["end"], move=[0, 0.002, 0])).value
    ids = c.part("end").point_ids.tolist()
    c = kata.edit_connection(c, "end", {"id": "joint", "support": "base", "point_ids": ids, "kind": "slide"}).value
    step = next(s["step"] for s in kata.recipe(c, "end")["steps"] if s["step"].startswith("deform"))
    revised = kata.revise(c, "end", step, {"field": field(["end"], move=[0, 0.012, 0])})
    [row] = revised.receipt["replay"]["notes"]["end:edit_connection#2"]["slide_cancelled"]
    assert row["earlier_steps"] == [step]
    assert not any("layer_bind from tip" in w for w in revised.receipt.warnings)


def test_a_slide_names_only_the_steps_that_moved_its_own_points() -> None:
    c = assembly()

    def lift(first: float, second: float) -> dict[str, list[list[float]]]:
        return {"end": [[0, first, 0], [0, second, 0], [0, 0, 0], [0, 0, 0]]}

    c = kata.deform(c, displacements=lift(0.002, 0)).value
    c = kata.deform(c, displacements=lift(0, 0.003)).value
    ids = c.part("end").point_ids[:1].tolist()
    c = kata.edit_connection(c, "end", {"id": "joint", "support": "base", "point_ids": ids, "kind": "slide"}).value
    steps = [s["step"] for s in kata.recipe(c, "end")["steps"]]
    first = next(s for s in steps if s.startswith("deform"))
    revised = kata.revise(c, "end", first, {"displacements": lift(0.012, 0)})
    notes = revised.receipt["replay"]["notes"]
    [row] = next(v for k, v in notes.items() if k.startswith("end:edit_connection"))["slide_cancelled"]
    assert row["earlier_steps"] == [first]


def test_a_step_that_moves_its_point_only_along_the_support_is_not_named() -> None:
    def offset(x: float, z: float) -> dict[str, list[list[float]]]:
        return {"end": [[x, z, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]}

    c = kata.deform(assembly(), displacements=offset(0, 0.01)).value
    c = kata.deform(c, displacements=offset(0.0002, 0)).value
    ids = c.part("end").point_ids[:1].tolist()
    c = kata.edit_connection(c, "end", {"id": "joint", "support": "base", "point_ids": ids, "kind": "slide"}).value
    steps = [s["step"] for s in kata.recipe(c, "end")["steps"] if s["step"].startswith("deform")]
    for height in [0.0, 0.02]:
        # The first step is the one revised and its effect along the normal changed.
        revised = kata.revise(c, "end", steps[0], {"displacements": offset(0, height)})
        notes = revised.receipt["replay"]["notes"]
        [row] = next(v for k, v in notes.items() if k.startswith("end:edit_connection"))["slide_cancelled"]
        assert row["earlier_steps"] == [steps[0]]
        assert steps[1] not in row.get("earlier_candidates", [])


def test_an_unrevised_step_beside_a_revised_one_is_only_a_candidate() -> None:
    def offset(height: float) -> dict[str, list[list[float]]]:
        return {"end": [[0, height, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]}

    c = kata.deform(assembly(), displacements=offset(0.01)).value
    c = kata.deform(c, displacements=offset(0.0002)).value
    ids = c.part("end").point_ids[:1].tolist()
    c = kata.edit_connection(c, "end", {"id": "joint", "support": "base", "point_ids": ids, "kind": "slide"}).value
    steps = [s["step"] for s in kata.recipe(c, "end")["steps"] if s["step"].startswith("deform")]
    revised = kata.revise(c, "end", steps[0], {"displacements": offset(0)})
    notes = revised.receipt["replay"]["notes"]
    [row] = next(v for k, v in notes.items() if k.startswith("end:edit_connection"))["slide_cancelled"]
    assert row["earlier_candidates"] == [steps[1]]
    assert row["earlier_steps"] == [steps[0]]
    assert not any(steps[1] in w for w in revised.receipt.warnings if "slide_cancelled" in w)


def test_revising_a_later_step_names_that_step() -> None:
    def offset(height: float) -> dict[str, list[list[float]]]:
        return {"end": [[0, height, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]}

    c = kata.deform(assembly(), displacements=offset(0.0002)).value
    c = kata.deform(c, displacements=offset(0.01)).value
    ids = c.part("end").point_ids[:1].tolist()
    c = kata.edit_connection(c, "end", {"id": "joint", "support": "base", "point_ids": ids, "kind": "slide"}).value
    steps = [s["step"] for s in kata.recipe(c, "end")["steps"] if s["step"].startswith("deform")]
    revised = kata.revise(c, "end", steps[1], {"displacements": offset(0.02)})
    notes = revised.receipt["replay"]["notes"]
    [row] = next(v for k, v in notes.items() if k.startswith("end:edit_connection"))["slide_cancelled"]
    assert row["earlier_steps"] == [steps[1]]


def test_a_later_edit_to_another_point_of_a_revised_step_names_nothing() -> None:
    def offset(height: float, other_x: float = 0) -> dict[str, list[list[float]]]:
        return {"end": [[0, height, 0], [other_x, 0, 0], [0, 0, 0], [0, 0, 0]]}

    c = kata.deform(assembly(), displacements=offset(0.0002)).value
    c = kata.deform(c, displacements=offset(0.01)).value
    ids = c.part("end").point_ids[:1].tolist()
    c = kata.edit_connection(c, "end", {"id": "joint", "support": "base", "point_ids": ids, "kind": "slide"}).value
    steps = [s["step"] for s in kata.recipe(c, "end")["steps"] if s["step"].startswith("deform")]
    c = kata.revise(c, "end", steps[1], {"displacements": offset(0.02)}).value
    revised = kata.revise(c, "end", steps[0], {"displacements": offset(0.0002, 0.001)})
    notes = revised.receipt["replay"]["notes"]
    [row] = next(v for k, v in notes.items() if k.startswith("end:edit_connection"))["slide_cancelled"]
    assert "earlier_steps" not in row
    assert set(row["earlier_candidates"]) == set(steps)
