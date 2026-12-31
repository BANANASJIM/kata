"""Tests for fold-respecting subd_fit fairing, paired-line meets, stiffness safety, and boundary_locks constraints."""

from __future__ import annotations

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import mesh, shape, surface, topology


def _tent_grid(n: int = 7, step: float = 0.01) -> Geometry:
    rows = np.array(
        [[[(x - n // 2) * step, y * step, 0.02 - abs(y - n // 2) * 0.006] for x in range(n)] for y in range(n)],
        dtype=np.float32,
    )
    cage = surface.subd_cage(rows)
    assert isinstance(cage, Geometry)
    return cage


def _lip_pair_mesh(nx: int = 7, ny: int = 3, gap_half: float = 0.003, step: float = 0.01) -> Geometry:
    """Two symmetric opposing quad sheets (upper and lower lip rims) in a single Geometry."""
    upper_rows = np.array(
        [[[(i - nx // 2) * step, gap_half + j * step, 0.0] for i in range(nx)] for j in range(ny)],
        dtype=np.float32,
    )
    lower_rows = np.array(
        [[[(i - nx // 2) * step, -(gap_half + j * step), 0.0] for i in range(nx)] for j in range(ny)],
        dtype=np.float32,
    )
    # Flip lower sheet row order so normals also face +Z.
    upper = surface.subd_cage(upper_rows)
    lower = surface.subd_cage(lower_rows[::-1])
    joined, _ = mesh.combine(upper=upper, lower=lower)
    assert isinstance(joined, Geometry)
    return joined


def test_subd_fit_fair_and_hinge_preserve_authored_fold_curve() -> None:
    cage = _tent_grid(7)
    ids = cage.point["id"].reshape(7, 7)
    ridge_ids = ids[3].tolist()
    ridge_pts = cage.point["position"][3 * 7 : 4 * 7].tolist()
    border_ids = ids[0].tolist() + ids[-1].tolist()

    def run(*, fold: bool) -> float:
        settings = {
            "curves": {"ridge": {"points": ridge_pts, "start": ridge_ids, "fold": fold, "tolerance_m": 0.002}},
            "fixed": border_ids,
            "stages": [{"level": 2, "iterations": 12, "fair": 2.0, "hinge": 2.0, "bend": 0.01, "stretch": 0.002}],
        }
        fitted, report = surface.subd_fit(cage, settings=settings)
        assert report["folded_face_ids"] == []
        pos = fitted.point["position"].reshape(7, 7, 3)
        return float(pos[3, 3, 2] - 0.5 * (pos[2, 3, 2] + pos[4, 3, 2]))

    preserved = run(fold=True)
    washed = run(fold=False)
    assert preserved > 0.0055
    assert preserved > washed + 0.001


def test_subd_fit_meets_seal_with_mirror_and_named_edge_regions() -> None:
    nx, ny = 7, 3
    lips = _lip_pair_mesh(nx=nx, ny=ny, gap_half=0.003)
    pos0 = lips.point["position"]
    # Select rows by coordinates (mesh.combine orders parts alphabetically).
    upper_rim_rows = sorted(np.flatnonzero(np.isclose(pos0[:, 1], 0.003)).tolist(), key=lambda i: float(pos0[i, 0]))
    lower_rim_rows = sorted(np.flatnonzero(np.isclose(pos0[:, 1], -0.003)).tolist(), key=lambda i: float(pos0[i, 0]))
    upper_edges = [[upper_rim_rows[i], upper_rim_rows[i + 1]] for i in range(nx - 1)]
    lower_edges = [[lower_rim_rows[i], lower_rim_rows[i + 1]] for i in range(nx - 1)]
    all_edges = np.array(upper_edges + lower_edges, dtype=np.uint32)
    lips = lips.replace(
        edge={
            "point": all_edges,
            "region/lip_upper": np.array([True] * (nx - 1) + [False] * (nx - 1)),
            "region/lip_lower": np.array([False] * (nx - 1) + [True] * (nx - 1)),
        }
    )
    fixed_rows = np.flatnonzero(np.isclose(np.abs(pos0[:, 1]), 0.023)).tolist()
    fixed_ids = lips.point["id"][fixed_rows].tolist()

    settings = {
        "meets": [{"a": "lip_upper", "b": "lip_lower", "gap_m": 0.0, "tolerance_m": 0.0002, "mode": "seal"}],
        "fixed": fixed_ids,
        "mirror": True,
    }
    fitted, report = surface.subd_fit(lips, settings=settings)
    assert report["folded_face_ids"] == []
    assert "meets" in report
    meet = report["meets"][0]
    assert meet["mode"] == "seal"
    assert meet["crossings"] == 0
    assert meet["max_gap_m"] < 5e-4

    # Verify bilateral symmetry across X=0 on both sealed rims.
    pos = fitted.point["position"]
    for i in range(nx):
        np.testing.assert_allclose(pos[upper_rim_rows[i]], pos[upper_rim_rows[nx - 1 - i]] * [-1, 1, 1], atol=1e-6)
        np.testing.assert_allclose(pos[lower_rim_rows[i]], pos[lower_rim_rows[nx - 1 - i]] * [-1, 1, 1], atol=1e-6)

    # subd_measure also reports meets on the fitted cage.
    measured = surface.subd_measure(fitted, start=lips, settings=settings)
    assert measured["meets"][0]["crossings"] == 0
    assert measured["meets"][0]["max_gap_m"] < 5e-4


@pytest.mark.parametrize(("shape", "n", "paired"), [("lip", 13, True), ("lid", 11, True), ("lip", 7, False)])
def test_clearing_the_cage_does_not_open_a_closed_rim(shape: str, n: int, *, paired: bool) -> None:
    def sheets(count: int, gap: float) -> Geometry:
        u = np.linspace(-1, 1, count)
        rim = 0.8 * np.cos(4 * u) if shape == "lip" else 2 * (1 - u**2)
        sides = {}
        for sign in (1, -1):
            rows = [
                np.column_stack(
                    (18 * u, rim + sign * (gap / 2 + 9 * t), 2 * (1 - u**2) - t**2 * (3 if sign == 1 else 2))
                )
                for t in np.linspace(0, 1, 5)[::sign]
            ]
            sides["upper" if sign == 1 else "lower"] = surface.subd_cage(np.asarray(rows) * 0.001)
        cage, _ = mesh.combine(**sides, order=["upper", "lower"])
        assert isinstance(cage, Geometry)
        return cage

    cage, target = sheets(n, 1.6), sheets(25, 0.0)
    ids = cage.point["id"].reshape(2, 5, n)
    a, b = ids[0, 0].tolist(), ids[1, -1].tolist()
    if paired:
        tolerance = 0.0002
        seal = {"a": a, "b": b, "mode": "seal", "gap_m": 0.0, "tolerance_m": tolerance}
        fitted, report = surface.subd_fit(cage, target, settings={"backend": "cpu", "meets": [seal]})
    else:
        tolerance = 0.00015
        points = sheets(n, 0.0).point["position"][:n].tolist()
        curves = {
            k: {"start": row, "points": points, "tolerance_m": tolerance} for k, row in (("top", a), ("bottom", b))
        }
        fitted, report = surface.subd_fit(cage, target, settings={"backend": "cpu", "mirror": True, "curves": curves})
    skin = surface.subd_evaluate(fitted, level=2)[0]
    p = skin.point["position"][: 10 * n].reshape(2, 5, n, 3)
    gap = np.linalg.norm(p[0, 0] - p[1, -1], axis=1).max()
    assert gap <= tolerance
    if paired:
        assert report["meets"][0]["max_gap_m"] == pytest.approx(gap, abs=1e-8)
        assert not report["crossings"]
    assert report["cage_crossings"]
    assert not len(mesh.intersecting_faces(skin)["crossing"])


def test_subd_fit_meets_clear_enforces_minimum_gap_without_crossing() -> None:
    rows = np.array([[[x * 0.01, y * 0.01, 0.0] for x in range(5)] for y in range(5)], dtype=np.float32)
    rows[2, :, 1] = 0.011  # Close to row 1 (y = 0.010).
    cage = surface.subd_cage(rows)
    ids = cage.point["id"].reshape(5, 5)
    settings = {
        "meets": [{"a": ids[2].tolist(), "b": ids[1].tolist(), "gap_m": 0.005, "tolerance_m": 0.0002, "mode": "clear"}],
        "fixed": ids[0].tolist() + ids[4].tolist(),
    }
    _, report = surface.subd_fit(cage, settings=settings)
    assert report["folded_face_ids"] == []
    meet = report["meets"][0]
    assert meet["mode"] == "clear"
    assert meet["crossings"] == 0
    assert meet["min_signed_gap_m"] >= 0.0045


def test_subd_fit_meets_validation_errors() -> None:
    cage = surface.subd_cage([[[x * 0.01, y * 0.01, 0.0] for x in range(4)] for y in range(4)])
    ids = cage.point["id"].reshape(4, 4)
    with pytest.raises(TypeError, match=r"settings.meets.*must be a sequence"):
        surface.subd_fit(cage, settings={"meets": {"a": ids[0].tolist(), "b": ids[1].tolist()}})
    with pytest.raises(ValueError, match="mode"):
        surface.subd_fit(cage, settings={"meets": [{"a": ids[0].tolist(), "b": ids[1].tolist(), "mode": "glue"}]})
    with pytest.raises(ValueError, match="gap_m"):
        surface.subd_fit(cage, settings={"meets": [{"a": ids[0].tolist(), "b": ids[1].tolist(), "gap_m": -0.01}]})
    # None for gap_m / tolerance_m falls back to defaults without raw float(None) TypeError.
    _, rep = surface.subd_fit(
        cage,
        settings={"meets": [{"a": ids[0].tolist(), "b": ids[1].tolist(), "gap_m": None, "tolerance_m": None}]},
    )
    assert rep["meets"][0]["crossings"] == 0


def test_subd_fit_stiffness_post_step_is_fold_safe_and_boundary_locks_in_constraints() -> None:
    cage = surface.subd_cage([[[x * 0.01, y * 0.01, 0.0] for x in range(5)] for y in range(5)])
    ids = cage.point["id"].reshape(5, 5)
    painted, _ = shape.set_stiffness(cage, 0.9, ids=[int(ids[2, 3])])

    ring = [0, 1, 2, 3, 4, 9, 14, 19, 24, 23, 22, 21, 20, 15, 10, 5]
    edges = np.array([[ring[k], ring[(k + 1) % len(ring)]] for k in range(len(ring))], dtype=np.uint32)
    painted = painted.replace(edge={"point": edges, "region/rim": np.ones(len(edges), dtype=bool)})

    _, report = surface.subd_fit(
        painted,
        settings={"points": {int(ids[2, 2]): [0.029, 0.02, 0.0], int(ids[2, 3]): [0.039, 0.02, 0.0]}},
        boundary_locks={"rim": "planar"},
    )
    assert report["folded_face_ids"] == []
    assert report["constraints"]["satisfied"] is True
    assert report["constraints"]["groups"]["boundary_locks.rim"]["mode"] == "planar"
    assert report["constraints"]["groups"]["boundary_locks.rim"]["violated"] == 0


def test_subd_fit_mirror_mirrors_one_sided_region_settings() -> None:
    n = 7
    rows = np.array(
        [[[(x - 3) * 0.01, y * 0.01, 0.0] for x in range(n)] for y in range(n)],
        dtype=np.float32,
    )
    base = surface.subd_cage(rows)
    n_faces = len(base.face["size"])
    cols = np.arange(n_faces) % (n - 1)
    cage = base.replace(
        face={
            "region/head": np.ones(n_faces, dtype=bool),
            "region/ear.L": cols == 5,
            "region/ear.R": cols == 0,
            "region/eye.L": cols == 4,
            "region/eye.R": cols == 1,
        }
    )
    target = cage.replace(point={"position": cage.point["position"] + np.array([0.0, 0.0, 0.004], dtype=np.float32)})
    ids = cage.point["id"].reshape(n, n)

    # 1. One-sided fair rule under bilateral head fair mirrors identically to both sides.
    fair_one, _ = surface.subd_fit(
        cage,
        settings={
            "mirror": True,
            "points": {int(ids[3, 3]): [0.0, 0.03, 0.005]},
            "stages": [{"level": 2, "iterations": 6, "fair": 2.0}],
            "regions": {"head": {"fair": 2.0}, "ear.L": {"fair": 0.25}},
        },
    )
    fair_both, _ = surface.subd_fit(
        cage,
        settings={
            "mirror": True,
            "points": {int(ids[3, 3]): [0.0, 0.03, 0.005]},
            "stages": [{"level": 2, "iterations": 6, "fair": 2.0}],
            "regions": {"head": {"fair": 2.0}, "ear.L": {"fair": 0.25}, "ear.R": {"fair": 0.25}},
        },
    )
    np.testing.assert_array_equal(fair_one.point["position"], fair_both.point["position"])
    pos_f = fair_one.point["position"].reshape(n, n, 3)
    np.testing.assert_array_equal(pos_f, pos_f[:, ::-1] * [-1, 1, 1])

    # 2. One-sided target-fit weight=0, tolerance_m, target, and feature_regions mirror identically to .R.
    target_one, rep_one = surface.subd_fit(
        cage,
        target,
        settings={
            "backend": "cpu",
            "mirror": True,
            "feature_regions": ["eye.L"],
            "regions": {"ear.L": {"weight": 0.0}, "eye.L": {"target": "eye.L"}},
            "details": True,
        },
    )
    target_both, _ = surface.subd_fit(
        cage,
        target,
        settings={
            "backend": "cpu",
            "mirror": True,
            "feature_regions": ["eye.L", "eye.R"],
            "regions": {
                "ear.L": {"weight": 0.0},
                "ear.R": {"weight": 0.0},
                "eye.L": {"target": "eye.L"},
                "eye.R": {"target": "eye.R"},
            },
        },
    )
    np.testing.assert_array_equal(target_one.point["position"], target_both.point["position"])
    assert rep_one["regions"]["eye.L"]["tolerance_m"] == rep_one["regions"]["eye.R"]["tolerance_m"]
    pos_t = target_one.point["position"].reshape(n, n, 3)
    np.testing.assert_array_equal(pos_t, pos_t[:, ::-1] * [-1, 1, 1])


def _two_sheets() -> Geometry:
    lower = surface.subd_cage([[[x * 0.01, y * 0.01, 0.0] for x in range(5)] for y in range(5)])
    upper = surface.subd_cage([[[x * 0.01 + 0.0035, y * 0.01 + 0.0035, 0.008] for x in range(5)] for y in range(5)])
    cage, _ = mesh.combine(lower=lower, upper=upper)
    assert isinstance(cage, Geometry)
    return cage


def test_curve_pull_keeps_the_cage_clear_of_the_other_sheet() -> None:
    cage = _two_sheets()
    ids = cage.point["id"]
    row = slice(10, 15)
    line = {"start": ids[row].tolist(), "points": [[0, 0.02, 0.006], [0.04, 0.02, 0.006]]}
    fixed = np.delete(ids, row).tolist()
    settings = {"curves": {"ridge": line}, "fixed": fixed, "settle": True, "tolerance_m": 1e-4}
    fitted, report = surface.subd_fit(cage, settings=settings)
    np.testing.assert_array_equal(
        np.delete(fitted.point["position"], row, 0), np.delete(cage.point["position"], row, 0)
    )
    assert np.all((fitted.point["position"][row, 2] > 0.006) & (fitted.point["position"][row, 2] < 0.008))
    assert not len(mesh.intersecting_faces(fitted)["crossing"])
    assert report["cage_crossings"] == report["crossings"] == []
    measured = surface.subd_measure(fitted, start=cage, settings=settings)
    assert measured["curves"]["ridge"]["max_m"] == pytest.approx(report["curves"]["ridge"]["max_m"])


def test_partial_stiffness_keeps_a_control_from_poking_through_the_other_sheet() -> None:
    cage = _two_sheets()
    stiffness = np.zeros(len(cage.point["id"]))
    stiffness[37] = 0.92
    start = cage.replace(point={"stiffness": stiffness})
    target = cage.replace(point={"position": cage.point["position"] + [0, 0, 0.009]})
    settings = {"backend": "cpu", "regions": {key: {"target": key} for key in ("lower", "upper")}}
    fitted, report = surface.subd_fit(start, target, settings=settings)
    z = fitted.point["position"][:, 2]
    assert z[12] == pytest.approx(0.009)
    assert z[12] < z[37] < 0.010
    assert not len(mesh.intersecting_faces(fitted)["crossing"])
    assert report["cage_crossings"] == report["crossings"] == report["folded_face_ids"] == []


def test_subd_fit_and_measure_audit_control_cage_self_intersections() -> None:
    cage = _two_sheets()
    pos0 = cage.point["position"]
    ids0 = cage.point["id"]
    lower_mask = np.isclose(pos0[:, 2], 0.0)
    center_row = int(np.flatnonzero(lower_mask & np.isclose(pos0[:, 0], 0.02) & np.isclose(pos0[:, 1], 0.02))[0])
    center_id = int(ids0[center_row])
    fixed_ids = [int(pid) for pid in ids0 if int(pid) != center_id]

    # Pulling the center limit point to z=4.8 mm while its neighbors stay fixed at z=0 forces its control vertex to
    # overshoot to 9/4 * 4.8 = 10.8 mm past the upper sheet at 8 mm, while the L2 limit surface stays clear below it.
    settings = {
        "points": {center_id: [0.02, 0.02, 0.0048]},
        "fixed": fixed_ids,
        "tolerance_m": 1e-4,
        "settle": True,
    }
    fitted, report = surface.subd_fit(cage, settings=settings)
    assert fitted.point["position"][center_row, 2] > 0.009
    assert report["crossings"] == []
    assert len(report["cage_crossings"]) == 1
    crossing = report["cage_crossings"][0]
    assert crossing["between"] == ["lower", "upper"]
    assert crossing["on_start"] is False
    assert crossing["face_ids"]
    assert set(crossing["face_ids"]) <= set(cage.face["id"].tolist())
    warnings = report.get("warnings", [])
    assert any("the control cage self-intersects where the start does not:" in w for w in warnings)
    assert not any("passes through itself" in w for w in warnings)

    measured = surface.subd_measure(fitted, start=cage, settings=settings)
    assert measured["crossings"] == []
    assert measured["cage_crossings"] == report["cage_crossings"]

    # Starting from the already-crossed cage marks on_start=True and suppresses the new crossing warning.
    _, again = surface.subd_fit(fitted, settings=settings)
    assert again["cage_crossings"][0]["on_start"] is True
    assert not any("control cage self-intersects" in w for w in again.get("warnings", []))


def test_subd_fit_and_measure_warn_on_isolated_off_target_curve_without_conflicts() -> None:
    cage = surface.subd_cage([[[x * 0.01, y * 0.01, 0.0] for x in range(7)] for y in range(7)])
    target = surface.subd_evaluate(cage)[0]
    ids = cage.point["id"].reshape(7, 7)

    def row_spec(row: int, z: float) -> dict[str, object]:
        return {
            "points": [[x * 0.01, row * 0.01, z] for x in range(7)],
            "start": ids[row].tolist(),
            "tolerance_m": 5e-4,
        }

    settings = {
        "backend": "cpu",
        "curves": {
            "row1": row_spec(1, 0.0),
            "row2": row_spec(2, 0.0),
            "row4": row_spec(4, 0.006),
            "row5": row_spec(5, 0.0),
        },
    }
    fitted, report = surface.subd_fit(cage, target, settings=settings)
    assert report["conflicts"] == []
    assert len(report["off_target_curves"]) == 1
    entry = report["off_target_curves"][0]
    assert entry["curve"] == "row4"
    assert entry["off_m"] > 0.005
    assert entry["limit_m"] > 0.0
    assert any("off the target surface" in w and "row4" in w for w in report.get("warnings", []))
    assert not any("or more off it" in w for w in report.get("warnings", []))

    measured = surface.subd_measure(fitted, target, start=cage, settings=settings)
    assert measured["off_target_curves"] == report["off_target_curves"]
    assert any("off the target surface" in w and "row4" in w for w in measured.get("warnings", []))
    measured_no_target = surface.subd_measure(fitted, start=cage, settings=settings)
    assert measured["curves"] == measured_no_target["curves"]


def test_subd_fit_cage_crossings_keeps_symmetric_midline_quads_under_mirror() -> None:
    # 6 columns -> column index 2 strictly straddles x = 0 (x in [-0.005, +0.005]).
    xs_lo = [(i - 2.5) * 0.01 for i in range(6)]
    xs_hi = [(i - 2.5) * 0.0115 for i in range(6)]
    lower = surface.subd_cage([[[x, y * 0.01, 0.0] for x in xs_lo] for y in range(5)])
    upper = surface.subd_cage([[[x, y * 0.01 + 0.0035, 0.008] for x in xs_hi] for y in range(5)])
    cage, _ = mesh.combine(lower=lower, upper=upper)
    assert isinstance(cage, Geometry)

    pos0 = cage.point["position"]
    ids0 = cage.point["id"]
    mid_mask = np.isclose(pos0[:, 2], 0.0) & np.isclose(pos0[:, 1], 0.02) & (np.abs(pos0[:, 0]) < 0.006)
    mid_rows = np.flatnonzero(mid_mask).tolist()
    assert len(mid_rows) == 2
    mid_ids = [int(ids0[r]) for r in mid_rows]
    fixed_ids = [int(pid) for pid in ids0 if int(pid) not in mid_ids]

    for mirror in (False, True):
        points = {mid_ids[0]: [float(pos0[mid_rows[0], 0]), 0.02, 0.0058]}
        if not mirror:
            points[mid_ids[1]] = [float(pos0[mid_rows[1], 0]), 0.02, 0.0058]
        settings = {
            "mirror": mirror,
            "points": points,
            "fixed": fixed_ids,
            "tolerance_m": 1e-4,
            "settle": True,
        }
        fitted, report = surface.subd_fit(cage, settings=settings)
        assert fitted.point["position"][mid_rows[0], 2] > 0.009
        assert report["crossings"] == []
        assert report["cage_crossings"], f"mirror={mirror} dropped midline crossing"
        assert report["cage_crossings"][0]["on_start"] is False
        assert any(
            "the control cage self-intersects where the start does not:" in w for w in report.get("warnings", [])
        )


def test_subd_fit_off_target_curves_face_ownership_and_double_walled_target() -> None:
    cage = surface.subd_cage([[[x * 0.01, y * 0.01, 0.0] for x in range(7)] for y in range(7)])
    ids = cage.point["id"].reshape(7, 7)

    # 1. 1-quad-wide freed strip (face row 3): drawn curve inside strip + rung chain stay silent.
    n_faces = len(cage.face["size"])
    rows_f = np.arange(n_faces) // 6
    striped = cage.replace(face={"region/strip": rows_f == 3})
    target = surface.subd_evaluate(striped)[0]
    drawn_start = surface.curve_fit([[0.01, 0.032, 0.0], [0.03, 0.035, 0.0], [0.05, 0.038, 0.0]], "s")["curve"]
    drawn_goal = surface.curve_fit([[0.01, 0.032, 0.008], [0.03, 0.035, 0.008], [0.05, 0.038, 0.008]], "g")["curve"]
    _, rep_free = surface.subd_fit(
        striped,
        target,
        settings={
            "backend": "cpu",
            "regions": {"strip": {"weight": 0.0}},
            "curves": {
                "drawn_in_strip": {"curve": drawn_goal, "start": drawn_start, "tolerance_m": 5e-4},
                "rung_in_strip": {
                    "points": [[0.03, 0.03, 0.008], [0.03, 0.04, 0.008]],
                    "start": [int(ids[3, 3]), int(ids[4, 3])],
                    "tolerance_m": 5e-4,
                },
                "active_ok": {
                    "points": [[x * 0.01, 0.01, 0.0] for x in range(7)],
                    "start": ids[1].tolist(),
                    "tolerance_m": 5e-4,
                },
            },
        },
    )
    assert rep_free["off_target_curves"] == []
    assert not any("off the target surface" in w for w in rep_free.get("warnings", []))

    # 2. Two active regions with distinct targets (a: feature at z=0, b at z=0.01): curve strictly in b near border.
    split = cage.replace(face={"region/a": rows_f < 3, "region/b": rows_f >= 3})
    sheet_a = surface.subd_evaluate(cage)[0]
    sheet_b = sheet_a.replace(
        point={"position": sheet_a.point["position"] + np.array([0.0, 0.0, 0.01], dtype=np.float32)}
    )
    dual, _ = mesh.combine(sheet_a=sheet_a, sheet_b=sheet_b)
    b_start = surface.curve_fit([[0.01, 0.032, 0.0], [0.03, 0.032, 0.0], [0.05, 0.032, 0.0]], "bs")["curve"]
    b_goal = surface.curve_fit([[0.01, 0.032, 0.01], [0.03, 0.032, 0.01], [0.05, 0.032, 0.01]], "bg")["curve"]
    _, rep_dual = surface.subd_fit(
        split,
        dual,
        settings={
            "backend": "cpu",
            "regions": {"a": {"target": "sheet_a", "feature": True}, "b": {"target": "sheet_b"}},
            "curves": {"near_b": {"curve": b_goal, "start": b_start, "tolerance_m": 5e-4}},
        },
    )
    assert rep_dual["off_target_curves"] == []
    assert not any("off the target surface" in w for w in rep_dual.get("warnings", []))

    # 3. Thin double-walled target (front +Z at z=0, back -Z at z=-4mm): inward curves at -3mm and -5mm are both caught.
    back_wall, _ = mesh.flip_faces(
        sheet_a.replace(point={"position": sheet_a.point["position"] + np.array([0.0, 0.0, -0.004], dtype=np.float32)})
    )
    double_wall, _ = mesh.combine(front=sheet_a, back=back_wall)
    for inward_z in (-0.003, -0.005):
        settings_dw = {
            "backend": "cpu",
            "curves": {
                f"row{r}": {
                    "points": [[x * 0.01, r * 0.01, inward_z if r == 4 else 0.0] for x in range(7)],
                    "start": ids[r].tolist(),
                    "tolerance_m": 5e-4,
                }
                for r in (1, 2, 4, 5)
            },
        }
        fitted_dw, rep_dw = surface.subd_fit(cage, double_wall, settings=settings_dw)
        meas_dw = surface.subd_measure(fitted_dw, double_wall, start=cage, settings=settings_dw)
        for rep in (rep_dw, meas_dw):
            assert [e["curve"] for e in rep["off_target_curves"]] == ["row4"]
            assert rep["off_target_curves"][0]["off_m"] == pytest.approx(abs(inward_z), abs=5e-4)
            assert any("off the target surface" in w and "row4" in w for w in rep.get("warnings", []))

    # 4. Large isolated off-target shifts (+6 mm and +15 mm) on a matched face remain caught.
    for shift_z in (0.006, 0.015):
        settings_shift = {
            "backend": "cpu",
            "curves": {
                f"row{r}": {
                    "points": [[x * 0.01, r * 0.01, shift_z if r == 4 else 0.0] for x in range(7)],
                    "start": ids[r].tolist(),
                    "tolerance_m": 5e-4,
                }
                for r in (1, 2, 4, 5)
            },
        }
        fitted_s, rep_s = surface.subd_fit(cage, sheet_a, settings=settings_shift)
        meas_s = surface.subd_measure(fitted_s, sheet_a, start=cage, settings=settings_shift)
        for rep in (rep_s, meas_s):
            assert [e["curve"] for e in rep["off_target_curves"]] == ["row4"]
            assert rep["off_target_curves"][0]["off_m"] == pytest.approx(shift_z, abs=5e-4)
            assert any("off the target surface" in w and "row4" in w for w in rep.get("warnings", []))


def test_subd_fit_off_target_curves_skips_uncovered_back_on_partial_curved_target() -> None:
    cols, rows, radius = 24, 5, 0.04
    angles = np.linspace(0.0, 2.0 * np.pi, cols, endpoint=False)
    tube_rows = [
        [[radius * float(np.sin(a)), r * 0.02, radius * float(np.cos(a))] for a in angles] for r in range(rows)
    ]
    tube = surface.subd_cage(tube_rows, closed=True)
    ids = tube.point["id"].reshape(rows, cols)
    pos = tube.point["position"].reshape(rows, cols, 3)

    front_pts = pos[:, 0].tolist()
    back_pts = pos[:, cols // 2].tolist()
    for half_deg in (90.0, 100.0):
        arc = np.radians(np.linspace(-half_deg, half_deg, 13))
        arc_rows = [
            [[radius * float(np.sin(a)), r * 0.02, radius * float(np.cos(a))] for a in arc] for r in range(rows)
        ]
        partial_target = surface.subd_evaluate(surface.subd_cage(arc_rows))[0]

        ok_settings = {
            "backend": "cpu",
            "curves": {
                "front": {"points": front_pts, "start": ids[:, 0].tolist(), "tolerance_m": 5e-4},
                "back": {"points": back_pts, "start": ids[:, cols // 2].tolist(), "tolerance_m": 5e-4},
            },
        }
        fitted, rep = surface.subd_fit(tube, partial_target, settings=ok_settings)
        meas = surface.subd_measure(fitted, partial_target, start=tube, settings=ok_settings)
        for result in (rep, meas):
            assert result["off_target_curves"] == []
            assert result["warnings"] == []

        bad_settings = {
            "backend": "cpu",
            "curves": {
                "front": {
                    "points": [[x, y, z + 0.006] for x, y, z in front_pts],
                    "start": ids[:, 0].tolist(),
                    "tolerance_m": 5e-4,
                },
                "back": {"points": back_pts, "start": ids[:, cols // 2].tolist(), "tolerance_m": 5e-4},
            },
        }
        bfit, brep = surface.subd_fit(tube, partial_target, settings=bad_settings)
        bmeas = surface.subd_measure(bfit, partial_target, start=tube, settings=bad_settings)
        for result in (brep, bmeas):
            assert [e["curve"] for e in result["off_target_curves"]] == ["front"]
            assert any("off the target surface" in w and "front" in w for w in result.get("warnings", []))


def test_a_point_pull_keeps_the_fourth_corner_on_its_side_of_the_diagonal() -> None:
    cage = Geometry.polygons([[0, 0, 0], [0.01, 0, 0], [0.01, 0.01, 0], [0, 0.01, 0]], range(4), 4)
    settings = {"points": {0: [0.0052, 0.0052, 0]}, "fixed": [1, 2, 3], "tolerance_m": 0.0001, "settle": True}
    result, report = surface.subd_fit(cage, settings=settings)
    assert result.point["position"][0, 0] > 0.004
    np.testing.assert_array_equal(result.point["position"][1:], cage.point["position"][1:])
    assert report["folded_face_ids"] == []
    assert topology.cage_topology(result)["nonconvex_face_ids"] == []


def test_rows_drawn_to_curves_keep_quads_convex_without_a_target_or_fixed_points() -> None:
    axis = np.linspace(0, 0.04, 5)
    grid = np.array([[[x, y, 0] for x in axis] for y in axis])
    cage = surface.subd_cage(grid)
    ids = cage.point["id"].reshape(5, 5)
    grid[2, 2, :2] += 0.003
    curves = {str(i): {"start": row.tolist(), "points": grid[i].tolist()} for i, row in enumerate(ids)}
    settings = {"curves": curves, "backend": "cpu", "settle": True, "tolerance_m": 0.0003}
    fitted, _ = surface.subd_fit(cage, settings=settings)
    assert fitted.point["position"][12, 1] > 0.021
    assert topology.cage_topology(fitted)["nonconvex_face_ids"] == []
