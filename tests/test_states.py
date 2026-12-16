"""Grids an agent computes itself, in several states, as one part."""

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import kata
from tests.conftest import sample
from tests.helpers import unchanged

Grid = NDArray[np.float64]
TURN = np.arange(12) * 2 * np.pi / 12
LEVELS = np.linspace(0, 0.1, 4)


def tube(radius: float, center: tuple[float, float] = (0.2, 0.0)) -> Grid:
    """Rows climb, columns run so that down cross across faces out."""
    a, y = np.meshgrid(TURN, 1.1 - LEVELS)
    return np.stack([center[0] + radius * np.sin(a), y, center[1] + radius * np.cos(a)], -1)


def normals(part: kata.Part, state: str | None = None) -> NDArray[np.float32]:
    assert part.normals is not None
    if state is None:
        return part.normals
    delta = part.morphs[state].normals
    assert delta is not None
    return part.normals + delta


def build(panels: dict[str, Any], **pattern: Any) -> kata.Part:  # noqa: ANN401
    return kata.surface_panels(sample(), "cloth", {"panels": panels, **pattern}).part("cloth")


def test_closed_ring_and_its_mirror_face_out_in_every_state() -> None:
    uv = np.stack(np.meshgrid(np.arange(13) / 12, LEVELS * 10), -1)
    ring = {"rows": tube(0.03), "states": {"wide": tube(0.06)}, "closed": True, "uvs": uv}
    edit = kata.surface_panels(sample(), "cloth", {"panels": {"a": ring, "b": {**ring, "mirror": True}}})
    part, charts = edit.part("cloth"), edit.receipt["charts"]
    assert charts["b"] == {"start": 52, "rows": 4, "columns": 13}
    assert len(part.indices) == 2 * 2 * 3 * 12
    assert part.uvs is not None
    np.testing.assert_allclose(part.uvs[:52], uv.reshape(-1, 2))
    np.testing.assert_array_equal(part.uvs[52:], part.uvs[:52])
    np.testing.assert_array_equal(part.positions[52:], part.positions[:52] * [-1, 1, 1])
    ids = part.point_ids[:52].reshape(4, 13)
    np.testing.assert_array_equal(ids[:, 0], ids[:, 12])
    assert len(np.unique(part.point_ids)) == 2 * 4 * 12
    for state, radius in ((None, 0.03), ("wide", 0.06)):
        points = part.positions + (part.morphs[state].positions if state else 0)
        for rows, x in ((slice(0, 52), 0.2), (slice(52, 104), -0.2)):
            out = (points[rows] - [x, 0, 0]) * [1, 0, 1] / radius
            assert np.einsum("ni,ni->n", normals(part, state)[rows], out).min() > 0.998
    assert (part.positions[part.indices[:72]] @ [1, 0, 0]).min() > 0
    faces = part.positions[part.indices]
    wound = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    assert (np.einsum("fi,fi->f", wound, normals(part)[part.indices[:, 0]]) > 0).all()
    turned = build({"a": {**ring, "flip": True}})
    np.testing.assert_allclose(normals(turned, "wide"), -normals(part, "wide")[:52], atol=1e-6)


def test_points_merge_only_where_every_state_coincides() -> None:
    ring = tube(0.03, (0.0, 0.0))
    ring[0] = [0, 1.1, 0]
    burst = ring.copy()
    burst[0] = tube(0.03, (0.0, 0.0))[0]
    cap = build({"a": {"rows": ring, "states": {"low": ring - [0, 0.01, 0]}, "closed": True}})
    assert len(cap.indices) == 12 * 5
    assert len(np.unique(cap.point_ids[:13])) == 1
    np.testing.assert_array_equal(normals(cap)[:13], normals(cap)[:1].repeat(13, 0))
    # The tip opens, so its faces and points must survive a flat rest.
    tip = build({"a": {"rows": ring, "states": {"open": burst}, "closed": True}})
    assert len(tip.indices) == 12 * 6
    assert len(np.unique(tip.point_ids[:13])) == 12
    for state in (None, "open"):
        np.testing.assert_allclose(np.linalg.norm(normals(tip, state), axis=1), 1, atol=1e-5)
    # A strip folded flat in one state borrows its normal from the state where it shows.
    folded = tube(0.03)
    folded[0] = folded[1]
    for rows, shown in ((folded, tube(0.03)), (tube(0.03), folded)):
        strip = build({"a": {"rows": rows[:2], "states": {"other": shown[:2]}, "closed": True}})
        for name in (None, "other"):
            np.testing.assert_allclose(np.linalg.norm(normals(strip, name), axis=1), 1, atol=1e-5)


def test_edges_that_touch_in_one_state_keep_their_own_normals() -> None:
    x = np.linspace(-0.02, 0.02, 5)

    def pad(*points: tuple[float, float]) -> Grid:
        return np.stack([np.stack([x, np.full(5, y), np.full(5, z)], -1) for y, z in points])

    upper, lower = pad((1.01, 0), (1.0, 0.01)), pad((1.0, 0.01), (0.99, 0))
    part = build(
        {
            "lower": {"rows": lower, "states": {"open": lower - [0, 0.01, 0]}},
            "upper": {"rows": upper, "states": {"open": upper}},
        }
    )
    np.testing.assert_array_equal(part.positions[:5], part.positions[15:])
    for state in (None, "open"):
        np.testing.assert_allclose(normals(part, state)[:5] @ [0, -1, 1], np.sqrt(2), atol=1e-4)
        np.testing.assert_allclose(normals(part, state)[15:] @ [0, 1, 1], np.sqrt(2), atol=1e-4)
    assert len(np.unique(part.point_ids)) == 20


def test_an_authored_seam_at_the_midline_closes_despite_rounding() -> None:
    a, y = np.meshgrid(np.linspace(0, 2 * np.pi, 13), 1.1 - LEVELS)
    ring = np.stack([0.03 * np.sin(a), y, 0.03 * np.cos(a)], -1)
    assert ring[0, 0, 0] != ring[0, -1, 0]
    part = build({"a": {"rows": ring}})
    np.testing.assert_array_equal(part.positions[::13], part.positions[12::13])
    assert normals(part)[::13, 2].min() > 0.998


def test_joints_states_and_expressions_drive_the_part() -> None:
    base = kata.append_chains(kata.Character(), None, [[("head", [0, 1.5, 0])]])
    base = kata.append_chains(base, "head", [[("eye.L", [0.2, 1.1, 0])]])
    assert base.mapping["bones"] == {"head": "head", "eye.L": "eye.L"}
    fade = np.repeat([0, 0.25, 0.5, 1], 12)
    ring = {"rows": tube(0.03), "states": {"wide": tube(0.06)}, "closed": True}
    panels = {
        "rigid": {**ring, "joint": "eye.L"},
        "soft": {**ring, "joint": {"from": "head", "to": "eye.L", "amount": fade}},
    }
    edit = kata.surface_panels(base, "cloth", {"panels": panels, "thickness": 0.002})
    half = kata.pose(edit, {"name": "half", "expressions": {"wide": 0.5}}).part("cloth")
    np.testing.assert_allclose(np.hypot(half.positions[:52, 0] - 0.2, half.positions[:52, 2]), 0.045, atol=1e-6)
    np.testing.assert_allclose(np.hypot(half.positions[104:156, 0] - 0.2, half.positions[104:156, 2]), 0.043, atol=1e-5)
    turn = {"name": "turn", "bones": {"eye.L": {"axis": [1, 0, 0], "degrees": 90}}}
    moved = kata.evaluate(kata.pose(edit, turn))["cloth"]
    start = edit.part("cloth").positions
    goal = np.stack([start[:, 0], 1.1 - start[:, 2], start[:, 1] - 1.1], -1)
    for rows in (slice(0, 52), slice(104, 156)):
        np.testing.assert_allclose(moved[rows], goal[rows], atol=1e-6)
    blend = np.repeat([0, 0.25, 0.5, 1], 13)[:, None]
    np.testing.assert_allclose(moved[52:104], start[52:104] * (1 - blend) + goal[52:104] * blend, atol=1e-6)
    plain = kata.surface_panels(edit, "cloth", {"panels": {"rigid": {"rows": tube(0.03)}}})
    assert not plain.mapping.get("expressions")


def test_grids_read_back_change_and_return(tmp_path: Path) -> None:
    ring = {"rows": tube(0.03), "states": {"wide": tube(0.06)}, "closed": True}
    pattern = {"panels": {"a": ring, "b": {**ring, "mirror": True, "columns": 6}}}
    edit = kata.surface_panels(sample(), "cloth", pattern)
    edit.value.save(tmp_path / "cloth.glb")
    again, _ = kata.load(tmp_path / "cloth.glb")
    assert unchanged(kata.diff(edit, again))
    part = again.part("cloth")
    assert unchanged(kata.diff(edit, kata.surface_panels(sample(), "cloth", part.recipe["params"]["pattern"])))
    chart = edit.receipt["charts"]["a"]
    place = slice(chart["start"], chart["start"] + chart["rows"] * chart["columns"])
    grid = part.morphs["wide"].positions[place].reshape(chart["rows"], chart["columns"], 3).copy()
    np.testing.assert_allclose(grid[:, :-1], tube(0.06) - tube(0.03), atol=1e-7)
    delta = part.morphs["wide"].positions.copy()
    grid[2:] *= 0.5
    delta[place] = grid.reshape(-1, 3)
    edited = again.with_part("cloth", part.replace(morphs={"wide": kata.Morph(delta)}))
    np.testing.assert_array_equal(edited.part("cloth").morphs["wide"].positions, delta)


def test_seams_join_in_every_state_and_grids_must_match() -> None:
    left = np.stack(np.meshgrid([0, 0.04], [1.6, 1.5]), -1)
    left = np.concatenate([left, np.zeros((2, 2, 1))], -1)
    right = left + np.array([0.06, 0, 0])
    seam = [[{"panel": "a", "edge": "right"}, {"panel": "b", "edge": "left"}]]
    panels = {"a": {"rows": left, "states": {"up": left + np.array([0, 0, 0.02])}}, "b": {"rows": right}}
    part = build(panels, seams=seam)
    for points in (part.positions, part.positions + part.morphs["up"].positions):
        np.testing.assert_array_equal(points[[1, 3]], points[[4, 6]])
    np.testing.assert_allclose(part.morphs["up"].positions[[1, 5], 2], [0.01, 0], atol=1e-7)
    panels["a"]["states"] = {"up": right[:1]}
    with pytest.raises(ValueError, match="a: state up: give one point for each point of rows"):
        build(panels)


def revised(character: kata.Character, panel: dict[str, Any], name: str = "a") -> kata.Edit:
    return kata.revise(character, "cloth", "surface_panels#0", {"pattern": {"panels": {name: panel}}})


def test_revise_matches_a_fresh_call_and_keeps_hand_edits(tmp_path: Path) -> None:
    ring = {"rows": tube(0.03).tolist(), "states": {"wide": tube(0.06).tolist()}, "closed": True}
    other = kata.Part([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], morphs={"grin": kata.Morph(np.ones((3, 3)))})
    base = kata.Character().with_part("face", other)
    base = base.with_mapping({"bones": {}, "expressions": {"happy": [{"part": "face", "morph": "grin", "weight": 1}]}})
    made = kata.surface_panels(base, "cloth", {"panels": {"a": ring}}).value
    part = made.part("cloth")
    points = part.positions.copy()
    points[3] += [0, 0.01, 0]
    edited = made.with_part("cloth", part.replace(positions=points))
    states = {"wide": None, "happy": tube(0.05).tolist(), "tall": tube(0.04).tolist()}
    changed = revised(edited, {"states": states})
    assert changed.receipt.warnings == []
    kept = {name: grid for name, grid in states.items() if grid}
    fresh = kata.surface_panels(base, "cloth", {"panels": {"a": {**ring, "states": kept}}})
    assert changed.mapping == fresh.mapping
    assert set(changed.mapping["expressions"]) == {"happy", "tall"}
    assert [bind["part"] for bind in changed.mapping["expressions"]["happy"]] == ["face", "cloth"]
    moved = changed.part("cloth").positions - fresh.part("cloth").positions
    np.testing.assert_allclose(moved[3], [0, 0.01, 0], atol=1e-6)
    np.testing.assert_allclose(np.delete(moved, 3, 0), 0, atol=1e-7)
    happy = kata.pose(changed, {"name": "happy", "expressions": {"happy": 1}})
    assert not np.array_equal(happy.part("cloth").positions, changed.part("cloth").positions)
    (tmp_path / "out.glb").write_bytes(kata.export(changed, "gltf")[0])
    undone = revised(changed, {"states": {"wide": ring["states"]["wide"], "happy": None, "tall": None}})
    assert undone.mapping == edited.mapping
    again = kata.surface_panels(edited, "cloth", {"panels": {"a": ring}})
    assert any("edit#1" in warning and "revise" in warning for warning in again.receipt.warnings)


def test_merging_goes_by_distance_wherever_points_fall() -> None:
    def strip(gap: float, offset: float) -> Grid:
        return np.array([[[x + offset, y, z] for x, z in ((0, 0), (0.1, 0), (0.1, 0.1), (gap, 0))] for y in (0.1, 0)])

    for offset in np.arange(0, 2e-6, 1.7e-7):
        for rest, state, points in ((4e-7, 4e-7, 6), (4e-7, 4e-6, 8), (4e-6, 4e-7, 8)):
            part = build({"a": {"rows": strip(rest, offset), "states": {"s": strip(state, 2 * offset)}}})
            assert len(np.unique(part.point_ids)) == points
    # Neighbours under 1 um apart must not chain a whole taper into one point.
    x, y = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 0.1, 5))
    taper = np.stack([x * (8e-6 + y), 1 - y, 0 * x], -1)
    part = build({"a": {"rows": taper}})
    np.testing.assert_allclose(part.positions, taper.reshape(-1, 3), atol=1.1e-6)
    assert len(np.unique(part.point_ids[:13])) >= 6
    for start in np.linspace(0, 6, 20, dtype=np.float32):
        a, y = np.meshgrid(start + np.linspace(0, 2 * np.pi, 13, dtype=np.float32), LEVELS.astype(np.float32))
        ring = np.stack([np.float32(0.03) * np.sin(a) + np.float32(0.055), 1.5 - y, np.float32(0.03) * np.cos(a)], -1)
        part = build({"a": {"rows": ring}})
        np.testing.assert_array_equal(part.point_ids[::13], part.point_ids[12::13])
        np.testing.assert_array_equal(normals(part)[::13], normals(part)[12::13])


def test_every_panel_follows_something_or_says_so() -> None:
    ring = {"rows": tube(0.03), "closed": True}
    with pytest.raises(ValueError, match="cloth: b, c: give a joint, as other panels have one, or a skinned body"):
        build({"a": {**ring, "joint": "head"}, "b": ring, "c": ring})
    part = build({"a": {**ring, "joint": "head"}, "b": ring}, body="body")
    assert part.weights is not None
    np.testing.assert_allclose(part.weights.sum(1), 1, atol=1e-6)
    loose = kata.surface_panels(sample(), "cloth", {"panels": {"a": ring}})
    assert any("follows no joint" in warning for warning in loose.receipt.warnings)
    assert kata.surface_panels(kata.Character(), "cloth", {"panels": {"a": ring}}).receipt.warnings == []


def test_joints_resolve_through_the_mapping_or_are_listed() -> None:
    ring = {"rows": tube(0.03), "closed": True}
    rig = kata.append_chains(kata.Character(), None, [[("root", [0, 1, 0]), ("J_Head", [0, 1.5, 0])]])
    base = rig.with_mapping({"bones": {"head": "J_Head"}, "expressions": {}})
    made = [
        kata.surface_panels(base, "cloth", {"panels": {"a": {**ring, "joint": name}}}).part("cloth")
        for name in ("head", "J_Head")
    ]
    for part in made:
        assert part.joints is not None
        assert set(part.joints[:, 0]) == {1}
    with pytest.raises(ValueError, match="a: joint: no joint neck; joints: root, J_Head"):
        kata.surface_panels(base, "cloth", {"panels": {"a": {**ring, "joint": "neck"}}})


def test_ring_uvs_need_a_seam_only_when_they_run_around() -> None:
    ring = {"rows": tube(0.03), "closed": True}
    around = np.stack(np.meshgrid(np.arange(13) / 12, LEVELS * 10), -1)
    with pytest.raises(ValueError, match=r"a: uvs jump back where the ring closes.* Give 13 columns"):
        build({"a": {**ring, "uvs": around[:, :12]}})
    part = build({"a": {**ring, "uvs": around}})
    assert part.uvs is not None
    assert part.uvs[12, 0] == 1
    circled = 0.5 + 0.4 * np.stack([np.sin(TURN), np.cos(TURN)], -1) * (1 - LEVELS[:, None, None] * 10)
    part = build({"a": {**ring, "uvs": circled}})
    assert part.uvs is not None
    np.testing.assert_array_equal(part.uvs[::13], part.uvs[12::13])


def test_amounts_count_the_points_after_columns() -> None:
    ring = {"rows": tube(0.03), "closed": True, "columns": 6}
    mix = {"from": "spine", "to": "head", "amount": np.repeat([0, 0, 1, 1], 6)}
    part = build({"a": {**ring, "joint": mix}})
    assert part.joints is not None
    assert [int(joint) for joint in part.joints[::7, 0]] == [*[part.joints[0, 0]] * 2, *[part.joints[-1, 0]] * 2]
    with pytest.raises(ValueError, match="a: joint: amount has 48 samples; give one number or 24 samples"):
        build({"a": {**ring, "joint": {**mix, "amount": np.zeros(48)}}})
    assert (
        "count the points after columns"
        in kata.spec("surface_panels")["input_schema"]["properties"]["pattern"]["description"]
    )


@pytest.mark.parametrize(("value", "word"), [(np.nan, "nan"), (np.inf, "infinity"), (-np.inf, "infinity")])
def test_numbers_that_are_not_finite_are_located(value: float, word: str) -> None:
    rows = tube(0.03)
    rows[3, 4, 1] = value
    place = re.escape(f"pattern: panels.a.rows[3][4][1] is {word}; give finite numbers")
    with pytest.raises(kata.KataError, match=place) as raised:
        build({"a": {"rows": rows}})
    assert raised.value.target == "pattern.panels.a.rows[3][4][1]"


def test_the_one_line_summary_answers_a_search() -> None:
    line = kata.spec()["ops"]["surface_panels"]
    assert all(word in line for word in ("mesh", "own", "custom", "grids", "states"))
