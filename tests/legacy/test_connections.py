"""A new surface connection needs only two meshes and a selection."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata


def parts() -> kata.Character:
    tile = kata.Part([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    tab = kata.Part([[0.1, 0.1, 0.01], [0.4, 0.1, 0.01], [0.1, 0.4, 0.01]], [[0, 1, 2]])
    return kata.Character().with_part("tile", tile).with_part("tab", tab)


def rim(ch: kata.Character) -> dict[str, Any]:
    return {"id": "rim", "support": "tile", "point_ids": ch.part("tab").point_ids[:2].tolist()}


def reopen(ch: kata.Character, tmp_path: Path) -> kata.Character:
    path = tmp_path / "ordinary.kata"
    ch.save(path)
    return kata.load(path)[0]


def test_bind_plain_parts_then_remove_and_reconnect_after_hand_edits(tmp_path: Path) -> None:
    ch = parts()
    assert not kata.connections(ch, "tab")["connections"]
    link = rim(ch)
    preview = kata.edit_connection(ch, "tab", link, dry_run="exact")
    bound = kata.edit_connection(ch, "tab", link)
    assert not kata.diff(ch, preview).changed
    assert preview.receipt["replay"] == bound.receipt["replay"]
    incoming = kata.connections(bound, "tab", details=True)["connections"]
    assert kata.connections(bound, "tile", details=True)["connections"] == incoming
    [row] = incoming
    assert row["id"] == "rim"
    assert row["path"] == "tab"
    assert row["support"] == "tile"
    assert row["point_ids"] == link["point_ids"]
    assert row["step"] == "edit_connection#1"
    np.testing.assert_allclose(row["positions_m"], ch.part("tab").positions[:2])
    tab = bound.part("tab")
    xyz = tab.positions.copy()
    xyz[2, 2] += 0.015
    opened = reopen(bound.value.with_part("tab", tab.replace(positions=xyz)), tmp_path)
    shift = np.array([0.25, 0.125, 0.5])
    moved = kata.deform(opened, displacements={"tile": [shift.tolist()] * 4})
    np.testing.assert_allclose(moved.part("tab").positions, xyz + shift, atol=1e-6)
    released = kata.edit_connection(moved, "tab", {"detach": True})
    free = reopen(released, tmp_path)
    assert not kata.connections(free, "tab")["connections"]
    assert not kata.connections(free, "tile")["connections"]
    assert not kata.recipe(free, "tile")["read_by"]
    np.testing.assert_allclose(free.part("tab").positions, xyz + shift, atol=1e-6)
    still = kata.deform(free, displacements={"tile": [shift.tolist()] * 4})
    assert not still.receipt["replay"]["rebuilt"]
    np.testing.assert_array_equal(still.part("tab").positions, free.part("tab").positions)
    again = kata.edit_connection(still, "tab", link)
    lifted = kata.deform(again, displacements={"tile": [shift.tolist()] * 4})
    np.testing.assert_allclose(lifted.part("tab").positions, xyz + 2 * shift, atol=1e-6)
    assert lifted.receipt["orphans"] == 0


def test_independent_supports_and_pause_resume_on_plain_meshes(tmp_path: Path) -> None:
    ch = parts()
    ch = ch.with_part("other", ch.part("tile"))
    base = kata.edit_connection(ch, "tab", rim(ch))
    [point] = ch.part("tab").point_ids[:1].tolist()
    split = kata.edit_connection(base, "tab", {"id": "rim", "split": "tip", "point_ids": [point]})
    np.testing.assert_array_equal(split.part("tab").positions, base.part("tab").positions)
    switched = kata.edit_connection(split, "tab", {"id": "tip", "support": "other"})
    assert {row["support"] for row in kata.connections(switched, "tab")["connections"]} == {"tile", "other"}
    paused = kata.edit_connection(switched, "tab", {"id": "tip", "paused": True})
    opened = reopen(paused, tmp_path)
    assert kata.connections(opened, "other")["connections"][0]["paused"]
    assert not kata.recipe(opened, "other")["read_by"]
    moved = kata.deform(opened, displacements={"tile": [[0, 0, 0.125]] * 4, "other": [[0, 0, 0.25]] * 4})
    np.testing.assert_allclose(moved.part("tab").positions[:2, 2], [0.01, 0.135], atol=1e-6)
    resumed = kata.edit_connection(moved, "tab", {"id": "tip", "paused": False})
    np.testing.assert_allclose(resumed.part("tab").positions[:2, 2], [0.26, 0.135], atol=1e-6)
    free = kata.edit_connection(resumed, "tab", {"id": "rim", "detach": True})
    assert not kata.recipe(free, "tile")["read_by"]
    shifted = kata.deform(free, displacements={"other": [[0, 0, 0.125]] * 4})
    np.testing.assert_allclose(shifted.part("tab").positions[:2, 2], [0.385, 0.26], atol=1e-6)


def test_explicit_new_binding_can_drive_another_part_and_detect_cycles(tmp_path: Path) -> None:
    ch = parts()
    ch = ch.with_part("last", ch.part("tab"))
    tri = ch.part("tile").point_ids[:3].tolist()
    point = ch.part("tab").point_ids[:1].tolist()
    link = {"id": "tip", "point_ids": point, "support": "tile", "support_ids": [tri], "bary": [[0.5, 0.25, 0.25]]}
    first = kata.edit_connection(ch, "tab", link)
    np.testing.assert_allclose(first.part("tab").positions[0], [0.5, 0.25, 0], atol=1e-6)
    second = kata.edit_connection(first, "last", {"id": "tip", "point_ids": point, "support": "tab"})
    opened = reopen(second, tmp_path)
    assert {(row["path"], row["support"]) for row in kata.connections(opened, "tab")["connections"]} == {
        ("tab", "tile"),
        ("last", "tab"),
    }
    with pytest.raises(kata.KataError, match="cycle"):
        kata.edit_connection(opened, "tile", {"id": "cycle", "point_ids": tri, "support": "last"})
    moved = kata.deform(opened, displacements={"tile": [[0, 0, 0.125]] * 4})
    assert moved.receipt["replay"]["rebuilt"] == ["tab:edit_connection#1", "last:edit_connection#1"]
    np.testing.assert_allclose(moved.part("last").positions[0, 2], 0.135, atol=1e-6)


def test_missing_support_pauses_only_its_groups_and_allows_individual_repairs(tmp_path: Path) -> None:
    ch = parts()
    ch = ch.with_part("other", ch.part("tile"))
    ids = ch.part("tab").point_ids.tolist()
    base = kata.edit_connection(ch, "tab", rim(ch))
    split = kata.edit_connection(base, "tab", {"id": "rim", "split": "tip", "point_ids": ids[:1]})
    both = kata.edit_connection(split, "tab", {"id": "far", "support": "other", "point_ids": ids[2:]})
    lifted = kata.deform(both, displacements={"tile": [[0, 0, 0.125]] * 4})
    tab = lifted.part("tab")
    xyz = tab.positions.copy()
    xyz[1, 0] += 0.015
    edited = lifted.value.with_part("tab", tab.replace(positions=xyz))
    missing = reopen(edited.without_part("tile"), tmp_path)
    groups = {row["id"]: row for row in kata.connections(missing, "tab", details=True)["connections"]}
    for key in ("tip", "rim"):
        assert groups[key]["paused"]
        assert "tile" in groups[key]["problem"]
    assert not groups["far"]["paused"]
    assert kata.recipe(missing, "other")["read_by"] == ["tab"]
    moved = kata.deform(missing, displacements={"other": [[0, 0, 0.125]] * 4})
    np.testing.assert_allclose(moved.part("tab").positions[:2], xyz[:2], atol=1e-6)
    np.testing.assert_allclose(moved.part("tab").positions[2, 2], xyz[2, 2] + 0.125, atol=1e-6)
    fixed = kata.edit_connection(missing, "tab", {"id": "tip", "support": "other"})
    repaired = kata.edit_connection(fixed, "tab", {"id": "rim", "detach": True})
    np.testing.assert_allclose(repaired.part("tab").positions, xyz, atol=1e-6)
    moved = kata.deform(reopen(repaired, tmp_path), displacements={"other": [[0, 0, 0.125]] * 4})
    np.testing.assert_allclose(moved.part("tab").positions, xyz + np.array([0, 0, 0.125]), atol=1e-6)


def test_details_use_referenced_vertex_when_an_unused_row_shares_its_id() -> None:
    ch = parts()
    tab = ch.part("tab")
    duplicate = kata.Part(
        np.vstack((tab.positions[0], tab.positions)),
        tab.indices + 1,
        point_ids=np.insert(tab.point_ids, 0, tab.point_ids[0]),
    )
    bound = kata.edit_connection(ch.with_part("tab", duplicate), "tab", rim(ch))
    moved = kata.deform(bound, displacements={"tile": [[0, 0, 0.125]] * 4})
    [row] = kata.connections(moved, "tab", details=True)["connections"]
    np.testing.assert_allclose(row["positions_m"], moved.part("tab").positions[1:3])


@pytest.mark.parametrize("detach", [True, False])
@pytest.mark.parametrize("other_shell", [True, False])
def test_rebinding_a_rotated_mesh_matches_a_fresh_binding_of_that_shape(
    tmp_path: Path, *, detach: bool, other_shell: bool
) -> None:
    ch = parts()
    ch = ch.with_part("other", ch.part("tile"))
    if other_shell:
        points = ch.part("tab").positions
        pair = kata.Part(np.vstack((points, points + 0.5)), [[0, 1, 2], [3, 4, 5]])
        ch = ch.with_part("anchor", ch.part("tile")).with_part("tab", pair)
    bound = kata.edit_connection(ch, "tab", rim(ch))
    if other_shell:
        fixed = {"id": "fixed", "support": "anchor", "point_ids": ch.part("tab").point_ids[3:].tolist()}
        bound = kata.edit_connection(bound, "tab", fixed)
    rotation = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    base = ch.part("tile").positions
    turn = base @ rotation.T - base
    rotated = kata.deform(bound, displacements={"tile": turn})
    previous = kata.edit_connection(rotated, "tab", {"id": "rim", "detach": True}) if detach else rotated
    reopened = reopen(previous, tmp_path)
    tab = reopened.part("tab")
    control = ch.with_part("tab", kata.Part(tab.positions, tab.indices, point_ids=tab.point_ids))
    link = {"id": "new" if detach else "rim", "support": "other", "point_ids": tab.point_ids[1:3].tolist()}
    relinked = kata.edit_connection(reopened, "tab", link)
    fresh = kata.edit_connection(control, "tab", link)
    moved = kata.deform(relinked, displacements={"other": turn})
    expected = kata.deform(fresh, displacements={"other": turn})
    np.testing.assert_allclose(moved.part("tab").positions, expected.part("tab").positions, atol=1e-6)
