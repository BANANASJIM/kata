"""Fitting several pre-positioned parts to a host with mesh.combine."""

import math

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import mesh, surface, topology
from tests.algorithms.test_stitch_seam import _elliptical_tube


def _tube(levels: list[float], *, sides: int = 8, phase: float = 0.0) -> Geometry:
    tube = _elliptical_tube(sides, levels, phase_rad=phase)
    return tube.replace(point={"position": tube.point["position"] + [1, 0, 0]})


def test_stitch_pairs_shifted_opposed_rims_and_their_mirrors() -> None:
    left = _tube([-0.3, -0.2, -0.1, 0])
    right, _ = mesh.mirror(left)
    assert isinstance(right, Geometry)
    base, _ = mesh.combine(a=left, b=right)
    tip = _tube([0.01, 0.1, 0.2, 0.3, 0.4], phase=math.pi / 2)
    tip, _ = mesh.tag_region(tip, "web.L", faces=tip.face["id"][:2])
    out, report = mesh.combine(base=base, **{"tip.L": tip}, stitch="base", mirror=True)
    assert report["welded_points"] == 16
    assert len(mesh.boundary_loops(out)) == 4
    assert [s["matched_edges"] for s in report["seams"]] == [8, 8]
    assert not report["warnings"]
    assert not len(mesh.symmetry_map(out)["unmatched"])
    np.testing.assert_array_equal(out.point["id"][:64], base.point["id"])
    np.testing.assert_array_equal(out.face["id"][:48], base.face["id"])
    for side in "LR":
        part, _ = mesh.extract_faces(out, part=f"tip.{side}")
        np.testing.assert_array_equal(part.point["id"], tip.point["id"])
        np.testing.assert_array_equal(part.face["id"], tip.face["id"])
        np.testing.assert_array_equal(part.face[f"region/web.{side}"], tip.face["region/web.L"])
        expected = tip if side == "L" else mesh.mirror(tip)[0]
        assert isinstance(expected, Geometry)
        np.testing.assert_array_equal(part.corner["point"], expected.corner["point"])
        np.testing.assert_allclose(part.point["position"][:, [0, 2]], expected.point["position"][:, [0, 2]], atol=1e-6)
        np.testing.assert_array_equal(part.point["position"][-8:], expected.point["position"][-8:])


def test_stitch_counts_name_the_bad_pair() -> None:
    with pytest.raises(ValueError, match=r"base.*cap.*host=8.*part=9"):
        mesh.combine(base=_tube([-0.1, 0]), cap=_tube([0, 0.1], sides=9), stitch="base")


@pytest.mark.parametrize("levels", [(1,), (2,), (1, 1), (2, 1)])
def test_part_numbering_on_subdivision(levels: tuple[int, ...]) -> None:
    tip = _tube([0.01, 0.1, 0.2, 0.3], phase=math.pi / 4)
    tip, _ = mesh.tag_region(tip, "rim", line=tip.point["id"][:8], closed=True)
    base = _tube([-0.3, -0.2, -0.1, 0])
    joined, _ = mesh.combine(base=base, tip=tip, stitch="base")
    view, ref = joined, tip
    for level in levels:
        view, _ = surface.subd_evaluate(view, level=level)
        ref, _ = surface.subd_evaluate(ref, level=level)
    out, info = mesh.extract_faces(view, part="tip")
    np.testing.assert_array_equal(out.point["id"], ref.point["id"])
    np.testing.assert_array_equal(out.face["id"], ref.face["id"])
    np.testing.assert_array_equal(out.corner["point"], ref.corner["point"])
    np.testing.assert_array_equal(view.face["id"][view.face["region/tip"]], info["source_face_ids"])
    assert set(topology.trace_loop(out, "rim")["point_ids"]) == set(topology.trace_loop(ref, "rim")["point_ids"])


def test_smooth_across_the_seam_and_report_a_residual_bend_by_output_id() -> None:
    base = _tube([-0.03, -0.02, -0.01, 0])
    part = _tube([0.008 + 0.01 * row for row in range(9)])
    xyz = part.point["position"].copy()
    xyz[16:24, 0] += 0.01
    xyz[48:56, 0] += 0.04
    part = part.replace(point={"position": xyz})
    joined, report = mesh.combine(stitch="base", base=base, tip=part)
    seam = report["seams"][0]
    fitted, info = mesh.extract_faces(joined, part="tip")
    assert fitted.point["position"][16, 0] < xyz[16, 0]
    np.testing.assert_array_equal(fitted.point["position"][56:], xyz[56:])
    peak = seam["max_turn"]
    assert peak["turn_deg"] < seam["max_turn_before"]["turn_deg"]
    assert peak in seam["sharp_turns"]
    assert peak["turn_deg"] > 45
    assert peak["ring"] == 6
    assert peak["point_id"] in info["source_point_ids"][48:56]
    assert any(str(peak["point_id"]) in warning for warning in report["warnings"])


def test_weld_keeps_the_host_line_separate_from_a_line_inside_the_part() -> None:
    base = _tube([-0.1, 0])
    base, _ = mesh.tag_region(base, "ring", line=base.point["id"][-8:], closed=True)
    part = _tube([0, 0.1, 0.2])
    part, _ = mesh.tag_region(part, "ring", line=part.point["id"][8:16], closed=True)
    joined, _ = mesh.combine(stitch="base", base=base, tip=part)
    assert set(topology.trace_loop(joined, "ring")["point_ids"]) == set(base.point["id"][-8:])
    assert len(topology.trace_loop(joined, "tip/ring")["point_ids"]) == 8
    out, _ = mesh.extract_faces(joined, part="tip")
    assert set(topology.trace_loop(out, "ring")["point_ids"]) == set(part.point["id"][8:16])


def test_a_recovered_host_takes_new_parts_under_the_old_names() -> None:
    base = _tube([-0.1, 0])
    base, _ = mesh.tag_region(base, "ring", line=base.point["id"][-8:], closed=True)
    tip = _tube([0, 0.1, 0.2])
    tip, _ = mesh.tag_region(tip, "ring", line=tip.point["id"][:8], closed=True)
    tip, _ = mesh.tag_region(tip, "nail", faces=tip.face["id"][:2])
    joined, report = mesh.combine(stitch="base", base=base, tip=tip)
    host, _ = mesh.extract_faces(joined, part="base")
    assert host.edge.keys() == base.edge.keys()
    assert host.face.keys() == base.face.keys()
    again, second = mesh.combine(stitch="base", base=host, tip=tip)
    assert second["welded_points"] == report["welded_points"]
    assert again.edge.keys() == joined.edge.keys()
    view, _ = surface.subd_evaluate(joined, level=1)
    refined, _ = mesh.extract_faces(view, part="base")
    assert "region/tip/ring" not in refined.edge
    assert len(topology.trace_loop(refined, "ring")["point_ids"]) == 16


def _shifted(part: Geometry, offset: list[float]) -> Geometry:
    return part.replace(point={"position": part.point["position"] + np.asarray(offset, dtype=np.float32)})


def test_a_misplaced_part_is_named_with_its_distance() -> None:
    base, tip = _tube([-0.3, -0.2, -0.1, 0]), _tube([0, 0.1, 0.2, 0.3])
    width = 2 * np.linalg.norm(base.point["position"][-8:] - base.point["position"][-8:].mean(0), axis=1).mean()
    _, report = mesh.combine(stitch="base", base=base, tip=_shifted(tip, [0, 0.2 * width, 0]))
    assert not report["warnings"]
    _, report = mesh.combine(stitch="base", base=base, tip=_shifted(tip, [0, 0.3 * width, 0]), validate_seams=False)
    assert any(f"seam tip: the rims are {300 * width:.1f} mm apart" in note for note in report["warnings"])
    with pytest.raises(ValueError, match=rf"'base' to 'tip'.*{1100 * width:.1f} mm apart.*Move the part"):
        mesh.combine(stitch="base", base=base, tip=_shifted(tip, [0, 1.1 * width, 0]))


def test_a_crossing_fit_only_suggests_what_combine_can_do() -> None:
    base = _tube([-0.5, *(-0.005 * row for row in range(12, -1, -1))])
    tip = _shifted(_tube([0, 0.1, 0.2]), [0.03, -0.08, 0])
    with pytest.raises(ValueError, match="self-crossing") as error:
        mesh.combine(stitch="base", base=base, tip=tip)
    assert "85.4 mm apart. Move the part" in str(error.value)
    assert "balance" not in str(error.value)


def test_smoothing_moves_no_more_than_the_gap() -> None:
    base, part = _tube([-0.03, -0.02, -0.01, 0]), _tube([0.01 * row for row in range(9)])
    xyz = part.point["position"].copy()
    xyz[16:24, 0] += 0.01
    part = part.replace(point={"position": xyz})
    joined, report = mesh.combine(stitch="base", base=base, tip=part)
    assert report["seams"][0]["moved_m"] == {"base": 0.0, "tip": 0.0}
    np.testing.assert_array_equal(mesh.extract_faces(joined, part="tip")[0].point["position"], xyz)
    gap = 0.001
    joined, report = mesh.combine(stitch="base", base=base, tip=_shifted(part, [0, gap, 0]))
    moved = np.linalg.norm(mesh.extract_faces(joined, part="tip")[0].point["position"] - xyz - [0, gap, 0], axis=1)
    assert gap / 2 < moved.max() < 1.5 * gap
    assert report["seams"][0]["moved_m"]["tip"] == pytest.approx(moved.max(), abs=1e-6)


def test_two_parts_cannot_claim_the_same_rim() -> None:
    tip = _tube([0, 0.1])
    with pytest.raises(ValueError, match="same host opening"):
        mesh.combine(stitch="body", body=_tube([-0.1, 0]), a=tip, b=tip)


def test_generated_normals_follow_both_fits_and_keep_an_unrelated_opening() -> None:
    left = _tube([-0.3, -0.2, -0.1, 0.0])
    right, _ = mesh.mirror(left)
    assert isinstance(right, Geometry)
    base, _ = mesh.combine(a=left, b=right)
    tip = _tube([0.01, 0.1, 0.2, 0.3])
    xyz = tip.point["position"].copy()
    xyz[:, 2] *= 1.6
    tip = tip.replace(point={"position": xyz})
    joined, _ = mesh.combine(stitch="base", base=base, mirror=True, **{"tip.L": tip})
    normals = joined.corner["normal"].reshape(-1, 4, 3)
    a, b = (normals[joined.face[f"region/tip.{side}"]] for side in "LR")
    np.testing.assert_allclose(a, b[:, [0, 3, 2, 1]] * [-1, 1, 1], atol=1e-6)
    np.testing.assert_array_equal(joined.point["position"][:8], left.point["position"][:8])


def test_part_ids_on_a_proximity_weld_restore_landmarks_and_reject_missing_faces() -> None:
    tip = _tube([0, 0.1, 0.2])
    tip, _ = mesh.set_landmarks(tip, points={"end": int(tip.point["id"][-1])})
    out, _ = mesh.combine(base=_tube([-0.2, -0.1, 0]), tip=tip, weld_tolerance_m=0)
    part, _ = mesh.extract_faces(out, part="tip")
    np.testing.assert_array_equal(part.point["id"], tip.point["id"])
    assert part.whole["landmarks"] == tip.whole["landmarks"]
    assert "region/tip" not in part.face
    trimmed, _ = mesh.extract_faces(out, faces=out.face["id"][:-1])
    with pytest.raises(ValueError, match="changed since the weld"):
        mesh.extract_faces(trimmed, part="tip")


@pytest.mark.parametrize("separation", [1, 2, 4])
def test_stitch_leaves_nearby_openings_independent(separation: int) -> None:
    grid = surface.subd_cage([[[x, y, 0] for x in range(13)] for y in range(9)])
    first, second = 4 * 12 + 3, 4 * 12 + 4 + separation
    keep = np.delete(grid.face["id"], [first, second])
    base, _ = mesh.extract_faces(grid, faces=keep)

    def cap(face: int) -> Geometry:
        rim = grid.point["position"][grid.corner["point"].reshape(-1, 4)[face]]
        part: Geometry = surface.subd_cage([rim + np.array([0, 0, z]) for z in (0.2, 1, 2)], closed=True)
        return part

    one, two = cap(first), cap(second)
    alone, _ = mesh.combine(stitch="base", base=base, a=one)
    both, report = mesh.combine(stitch="base", base=base, a=one, b=two)
    assert report["welded_points"] == 8
    for part, cap_mesh in (("a", one), ("b", two)):
        fitted = mesh.extract_faces(both, part=part)[0]
        np.testing.assert_array_equal(fitted.point["position"][:4, :2], cap_mesh.point["position"][:4, :2])
    assert all(not seam["sharp_turns"] for seam in report["seams"])
    left = mesh.extract_faces(alone, part="a")[0]
    right = mesh.extract_faces(both, part="a")[0]
    np.testing.assert_array_equal(left.point["position"], right.point["position"])
    reverse, _ = mesh.combine(stitch="base", base=base, a=one, b=two, order=["base", "b", "a"])
    np.testing.assert_array_equal(
        mesh.extract_faces(both, part="base")[0].point["position"],
        mesh.extract_faces(reverse, part="base")[0].point["position"],
    )
