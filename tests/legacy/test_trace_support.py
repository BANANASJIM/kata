from pathlib import Path

import numpy as np
import pytest
from examples.supports import correspondence, motion

from kata import legacy as kata
from tests.legacy.test_connections import parts, reopen, rim
from tests.legacy.test_object_follow import assembly, field, plate


def test_trace_only_selected_driven_points(tmp_path: Path) -> None:
    c = parts()
    a, b, other = c.part("tab").point_ids.tolist()
    bound = kata.edit_connection(c, "tab", rim(c))
    row = kata.connections(reopen(bound, tmp_path), "tab", point_ids=[b, other])
    assert row["uncaptured"] == [other]
    [patch] = row["connections"]
    assert patch["point_ids"] == [b]
    assert patch["count"] == 1
    assert patch["id"] == "rim"
    full = kata.connections(bound, "tile", details=True)["connections"][0]
    for key in ["faces", "bary", "support_ids", "targets_m", "positions_m"]:
        assert patch[key] == [full[key][1]]
    assert kata.connections(bound, "tab", point_ids=[a])["uncaptured"] == []
    with pytest.raises(kata.KataError, match="point ID"):
        kata.connections(bound, "tab", point_ids=[max(a, b, other) + 1])


def test_trace_follows_captured_triangle_even_when_another_surface_is_nearer(tmp_path: Path) -> None:
    c = assembly().with_part("other", plate(y=-0.01))
    a, b, *rest = c.part("end").point_ids.tolist()
    bound = kata.body_cover(c, "end", {"supports": ["base", "other"], "reach_m": 0.1, "fixed": [a]})
    moved = kata.deform(bound, field(["base"], move=[0, -0.03, 0]))
    current = reopen(moved, tmp_path)
    [cover] = kata.connections(current, "end", point_ids=[a, b])["coverage"]
    assert cover["support"] == "base"
    assert cover["point_ids"] == [a, b]
    assert cover["count"] == 2
    assert cover["fixed"] == [a]
    assert cover["suppressed"] == cover["lost"] == []
    np.testing.assert_allclose(np.array(cover["positions_m"])[:, 1], [0.005, -0.025], atol=1e-7)
    np.testing.assert_allclose(np.array(cover["targets_m"])[:, 1], -0.03)
    p = current.part("base")
    triangles = p.indices[cover["faces"]]
    assert p.point_ids[triangles].tolist() == cover["support_ids"]
    np.testing.assert_allclose(np.einsum("ijk,ij->ik", p.positions[triangles], cover["bary"]), cover["targets_m"])
    [reverse] = kata.connections(current, "base", details=True)["coverage"]
    assert reverse["point_ids"] == [a, b, *rest]
    assert reverse["targets_m"][:2] == cover["targets_m"]
    missing = current.without_part("base")
    [held] = kata.connections(missing, "end", point_ids=[b])["coverage"]
    assert held["paused"]
    assert held["missing_support"]
    assert held["lost"] == []
    assert held["support_ids"] == held["targets_m"] == [None]
    assert held["positions_m"] == cover["positions_m"][1:]


def test_overlap_and_unverified_cover_faces_are_visible() -> None:
    c = assembly()
    a, b = c.part("end").point_ids[:2].tolist()
    bound = kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.03})
    both = kata.edit_connection(bound, "end", {"id": "rim", "support": "base", "point_ids": [a]})
    assert kata.connections(both, "end", point_ids=[a, b])["coverage"][0]["suppressed"] == [a]
    paused = kata.edit_connection(both, "end", {"id": "rim", "paused": True})
    trace = kata.connections(paused, "end", point_ids=[a])
    assert trace["coverage"][0]["suppressed"] == []
    assert trace["connections"][0]["paused"]
    changed = c.part("base").replace(indices=[[0, 2, 3], [0, 1, 2]])
    stale = bound.value.with_part("base", changed)
    [row] = kata.connections(stale, "end", point_ids=[a])["coverage"]
    assert row["lost"] == [a]
    assert row["targets_m"] == row["support_ids"] == [None]


def test_link_and_cover_trace_the_same_sites_when_one_face_changes() -> None:
    c = assembly()
    ids = c.part("end").point_ids.tolist()
    covered = kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.03})
    [capture] = kata.connections(covered, "end", point_ids=ids)["coverage"]
    patch = {k: capture[k] for k in ("point_ids", "support_ids", "bary")}
    both = kata.edit_connection(covered, "end", patch | {"id": "rim", "support": "base", "keep_offset": True}).value
    picked = [ids[1], ids[3]]
    trace = kata.connections(both, "end", point_ids=picked)
    cover = trace["coverage"][0]
    for key in ("point_ids", "faces", "bary", "support_ids", "positions_m", "targets_m"):
        assert trace["connections"][0][key] == cover[key]
    changed = both.part("base").replace(indices=[[0, 3, 2], [0, 2, 3]])
    stale = kata.connections(both.with_part("base", changed), "end", point_ids=picked)
    [link] = stale["connections"]
    assert "changed topology" in link["problem"]
    assert link["support_ids"] == cover["support_ids"]
    assert "targets_m" not in link
    [partial] = stale["coverage"]
    assert partial["lost"] == picked[:1]
    for key in ("support_ids", "targets_m"):
        assert partial[key] == [None, cover[key][1]]


def test_motion_reports_both_ends_and_an_unattached_shell() -> None:
    c = parts()
    tab = c.part("tab")
    two = kata.Part(np.vstack([tab.positions, tab.positions + 2]), [[0, 1, 2], [3, 4, 5]])
    c = c.with_part("tab", two).with_part("other", c.part("tile"))
    a, b = two.point_ids[:2].tolist()
    c = kata.edit_connection(c, "tab", {"id": "a", "support": "tile", "point_ids": [a]}).value
    c = kata.edit_connection(c, "tab", {"id": "b", "support": "other", "point_ids": [b]}).value
    moved = kata.deform(c, displacements={"tile": [[0, 0, 0.125]] * 4})
    attached, free = motion(c, moved, "tab")
    assert attached["peak_m"] == pytest.approx(0.125)
    assert free["peak_m"] == 0
    assert not free["links"]
    one, two_links = attached["links"]
    assert one["peak_m"] == pytest.approx(0.125)
    assert two_links["peak_m"] == 0
    assert one["nearest_m"] == pytest.approx(0.01)
    assert one["min_signed_m"] is None


def test_replacement_proposals_do_not_promote_nearby_or_contested_vertices() -> None:
    c = parts()
    a, b, other = c.part("tab").point_ids.tolist()
    bound = kata.edit_connection(c, "tab", rim(c))
    sample = c.part("tab")
    first, second = correspondence(bound, "tab", sample, {a: other})
    assert first["move_m"] == pytest.approx(0.3)
    assert "contested_by" not in first
    assert second["missing"]
    assert second["support_ids"]
    conflict = correspondence(bound, "tab", sample, {a: other, b: other})
    assert all(x["contested_by"] == [a, b] for x in conflict)


def test_trace_includes_a_shared_step_owned_by_another_part() -> None:
    moved = kata.deform(assembly(), field(["base", "end"], move=[0.01, 0, 0]))
    [key] = moved.part("end").point_ids[:1].tolist()
    trace = kata.connections(moved, "end", point_ids=[key])
    assert trace["uncaptured"] == [key]
    assert trace["groups"] == kata.connections(moved, "end")["groups"]


def test_correspondence_after_a_face_was_removed() -> None:
    c = assembly()
    original = c.part("end")
    ids = original.point_ids.tolist()
    bound = kata.edit_connection(c, "end", {"id": "all", "support": "base", "point_ids": ids})
    part = bound.part("end")
    cut = bound.value.with_part("end", part.replace(indices=[[0, 1, 2]]))
    *kept, unused = correspondence(cut, "end", original, {key: key for key in ids})
    assert len(kept) == 3
    assert all(row["move_m"] == 0 for row in kept)
    assert unused["old"] == ids[-1]
    assert unused["unused"]
    assert "problem" in unused
    assert "move_m" not in unused


@pytest.mark.parametrize("link_first", [False, True])
def test_trace_matches_replay_priority_across_different_supports(*, link_first: bool) -> None:
    c = assembly()
    ids = c.part("tip").point_ids[:2].tolist()
    for explicit in [link_first, not link_first]:
        if explicit:
            c = kata.edit_connection(c, "tip", {"id": "rim", "support": "base", "point_ids": ids}).value
        else:
            c = kata.body_cover(c, "tip", {"supports": ["end"], "reach_m": 0.03}).value
    [row] = kata.connections(c, "end", details=True)["coverage"]
    assert row["suppressed"] == ids
    moved = kata.deform(c, field(["end"], move=[0, 0.01, 0]))
    notes = moved.receipt["replay"]["notes"]
    assert notes[f"tip:{row['step']}"]["suppressed"] == len(ids)
    np.testing.assert_allclose(moved.part("tip").positions[:, 1], [0.01, 0.01, 0.02, 0.02])
    paused = kata.edit_connection(c, "tip", {"id": "rim", "paused": True})
    [held] = kata.connections(paused, "tip", point_ids=ids)["coverage"]
    assert held["suppressed"] == []
