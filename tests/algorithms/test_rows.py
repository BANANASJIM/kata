from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata.algorithms import curve, hair, mesh, source, surface
from kata.kernels import rows as row_kernel


def _base() -> kata.Geometry:
    g = kata.Geometry.polygons(
        [[x / 10, y / 10, 0] for y in range(5) for x in range(5)],
        [[i, i + 1, i + 6, i + 5] for i in range(20) if i % 5 < 4],
        4,
    )
    result: kata.Geometry = mesh.tag_region(g, "rim", line=[0, 1, 2, 3, 4])[0]
    return result


def _path(rails: kata.Geometry, name: str) -> np.ndarray[Any, Any]:
    pairs = rails.edge["point"][rails.edge[f"region/{name}"]]
    return np.array(rails.point["position"][np.r_[pairs[0, 0], pairs[:, 1]]])


def test_named_start_and_fitted_end_release_and_thin_tips() -> None:
    end = surface.curve_fit([[0, 0.4, 0], [0.4, 0.4, 0]], "end")["curve"]
    rails, _ = surface.surface_trace_guides(
        _base(), rows={"fan": {"start": "rim", "end": end, "count": 4}}, smooth_radius_m=0.002
    )
    seam = _path(rails, "fan/edge/1")
    b = _path(rails, "fan/0/B")
    a = _path(rails, "fan/1/A")
    t = _path(rails, "fan/1/T")
    np.testing.assert_array_equal(a[: len(seam)], seam)
    np.testing.assert_array_equal(b[: len(seam)], seam)
    assert not np.allclose(a[-1], b[-1])
    right = _path(rails, "fan/1/B")
    width = np.linalg.norm(a - right, axis=1)
    height = np.linalg.norm(t - (a + right) / 2, axis=1)
    assert (np.diff(width[-4:]) < 0).all()
    assert (np.diff(height[-4:]) < 0).all()
    assert height[-1] == width[-1] == 0
    m, r = hair.hair_sheet(rails, pairs="named")
    assert len(m.face["size"])
    assert len(r["seams"]) == 3


def test_through_ignores_surface_lift_and_order_only_tilts_the_rims() -> None:
    row = {
        "start": [[0, 0, 0.02], [0.3, 0, 0.02]],
        "through": [[[0, 0.2, 0.12], [0.3, 0.2, 0.12]]],
        "end": [[0, 0.4, 0.02], [0.3, 0.4, 0.02]],
        "count": 3,
        "lift_profile": [0, 0.5, 0],
    }
    g, _ = surface.surface_trace_guides(_base(), rows={"row": row})
    np.testing.assert_allclose(_path(g, "row/edge/1")[-1], [0.1, 0.2, 0.12], atol=1e-6)
    stacked, _ = surface.surface_trace_guides(
        _base(), rows={"fan.L": dict(row, over="next", width_overlap=1.2, asymmetry=0.2)}, mirror=True
    )
    assert "region/fan.L/edge/1" not in stacked.edge
    peaks = [_path(stacked, f"fan.L/{i}/A")[:, 2].max() for i in range(3)]
    np.testing.assert_allclose(peaks, peaks[0])
    assert _path(stacked, "fan.L/1/B")[:, 2].max() > peaks[1]
    assert not np.isclose(_path(stacked, "fan.R/1/A")[0, 0], -_path(stacked, "fan.L/1/A")[0, 0])
    with pytest.raises(ValueError, match="over forms a cycle"):
        surface.surface_trace_guides(_base(), rows={"fan": dict(row, over=[[0, 1], [1, 0]])})


def test_recipe_retrace_changes_pair_count(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path)
    base = lib.add("plane", _base(), kind="geometry", source="test", author="test", license="MIT")
    c = kata.Character(lib).apply(source.load, "support", id="base", value=base)
    row = {"start": "rim", "end": [0.2, 0.4, 0], "count": 3}
    c = c.apply(surface.surface_trace_guides, "lines", id="trace", surface=kata.Live("support"), rows={"row": row})
    c = c.apply(hair.hair_sheet, "locks", id="loft", rails=kata.Live("lines"), pairs="named")
    changed = c.revise("trace", rows={"row": dict(row, count=5)})
    new, old = changed["locks"], c["locks"]
    assert isinstance(new, kata.Geometry)
    assert isinstance(old, kata.Geometry)
    assert set(new.face["curve_index"]) == set(range(5))
    assert set(old.face["curve_index"]) == set(range(3))


def test_fan_from_one_point_and_detached_ends() -> None:
    start = [0.2, 0, 0]
    row = {"start": start, "end": [[0.02, 0.4, 0.08], [0.38, 0.4, 0.08]], "count": 5, "detach_u": 0.55}
    rails, _ = surface.surface_trace_guides(_base(), rows={"fan": row})
    line = _path(rails, "fan/0/A")
    np.testing.assert_allclose(line[0], start, atol=1e-6)
    assert line[-1, 2] == pytest.approx(0.08)
    assert line[-2, 2] > line[-3, 2] > 0
    _, info = hair.hair_sheet(rails, pairs="named")
    assert info["pairs"] == 5


def test_staggered_hem_keeps_the_free_section_when_count_changes() -> None:
    row = {
        "start": [[0, 0, 0.02], [0.3, 0, 0.02]],
        "through": [[[0, 0.1, 0.03], [0.35, 0.1, 0.03]], [[0, 0.2, 0.05], [0.4, 0.2, 0.05]]],
        "end": [[0, 0.35, 0.01], [0.16, 0.295, 0.01], [0.2, 0.4, 0.01], [0.32, 0.3, 0.01]],
        "over": "previous",
        "width_overlap": 1.25,
    }
    for n in (4, 5, 6):
        g, _ = surface.surface_trace_guides(_base(), rows={"fan": dict(row, count=n)})
        _, r = hair.hair_sheet(g, pairs="named")
        assert r["pairs"] == n
        left, right = (_path(g, f"fan/1/{side}") for side in "AB")
        assert (np.diff(np.linalg.norm(left - right, axis=1)[-5:]) < 0).all()


def test_an_overlapping_hem_stays_flat_at_either_count() -> None:
    for count in (4, 24):
        for split in ({}, {"split_u": 1}):
            row = dict(
                start=[[0.05, 0.35, 0], [0.35, 0.35, 0]],
                end=[[0.05, 0.05, 0], [0.35, 0.05, 0]],
                count=count,
                over="next",
                width_overlap=1.3,
                lift_profile=[0],
                **split,
            )
            lines, _ = surface.surface_trace_guides(_base(), rows={"skirt": row})
            skirt, _ = hair.hair_sheet(lines, pairs="named", tip="blunt_cap")
            p = skirt.point["position"]
            hem = np.isclose(p[:, 1], 0.05)
            assert np.ptp(p[hem, 0]) > 0.30
            assert np.ptp(_path(lines, "skirt/0/A")[:, 2]) < 0.0021
            assert np.ptp(_path(lines, f"skirt/{count - 1}/B")[:, 2]) < 0.0021


def test_off_surface_depth_and_mistakes_name_the_fix() -> None:
    row: dict[str, Any] = {"start": [[0.1, 0.1, 0], [0.3, 0.1, 0]], "end": [[0.1, 0.3, 0], [0.3, 0.3, 0]], "count": 4}
    line = [[0.1, 0.2, -0.031], [0.3, 0.2, -0.031]]
    _, r = surface.surface_trace_guides(_base(), rows={"band": dict(row, through=[line])})
    assert any("band/0" in w and "31." in w for w in r["warnings"])
    mistakes: list[tuple[dict[str, Any], str]] = [
        ({"over": "left"}, "over"),
        ({"through": line}, "through"),
        ({"end": row["end"][::-1]}, "direction"),
    ]
    for edit, fragment in mistakes:
        with pytest.raises(ValueError, match=fragment):
            surface.surface_trace_guides(_base(), rows={"band": dict(row, **edit)})
    with pytest.raises(ValueError, match="mirror"):
        surface.surface_trace_guides(_base(), roots=[[0, 0, 0]], mirror=True)


def _ball() -> kata.Geometry:
    around = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    down = np.linspace(0.02, np.pi - 0.02, 33)
    faces = [
        [i * 48 + j, i * 48 + 48 + j, i * 48 + 48 + (j + 1) % 48, i * 48 + (j + 1) % 48]
        for i in range(32)
        for j in range(48)
    ]
    return kata.Geometry.polygons(np.concatenate([_ring(t, around) for t in down]), faces, 4)


def _ring(down: float, around: np.ndarray[Any, Any], radius: float = 0.1) -> np.ndarray[Any, Any]:
    flat = np.sin(down) * np.stack([np.sin(around), np.cos(around)], 1)
    return radius * np.column_stack([flat[:, 0], np.full(len(around), np.cos(down)), flat[:, 1]])


_ROUND = np.linspace(0, 2 * np.pi, 65)


def test_overlap_round_a_ball_stays_as_thick_with_more_strips() -> None:
    """Each strip has one low and one high rim, 2 mm apart, for the first as for the last."""
    for count in (8, 16, 48):
        row = {
            "start": _ring(0.5, _ROUND),
            "end": _ring(1.7, _ROUND),
            "count": count,
            "over": "next",
            "width_overlap": 1.3,
            "lift_profile": [0],
        }
        lines, _ = surface.surface_trace_guides(_ball(), rows={"hem": row}, clearance_m=0.002)
        high = np.array(
            [[np.linalg.norm(_path(lines, f"hem/{i}/{s}"), axis=1).max() for s in "AB"] for i in range(count)]
        )
        np.testing.assert_allclose(high, high[:1].repeat(count, 0), atol=1e-5)
        assert np.ptp(high) == pytest.approx(0.002, abs=2e-4)


@pytest.mark.parametrize("detach", [0.3, 0.7])
def test_a_ring_runs_into_one_point_off_the_surface(detach: float) -> None:
    row = {"start": _ring(1.5, _ROUND), "end": [0, 0.06, -0.13], "count": 12, "detach_u": detach}
    lines, _ = surface.surface_trace_guides(_ball(), rows={"tied": row})
    hair_mesh, report = hair.hair_sheet(lines, pairs="named")
    assert report["pairs"] == len(report["seams"]) == 12
    assert report["seams"]["tied/edge/0"]["paths"] == ["tied/11/B", "tied/0/A"]
    assert np.linalg.norm(hair_mesh.point["position"] - [0, 0.06, -0.13], axis=1).min() < 1e-4


def test_an_end_beyond_the_surface_names_the_strip_the_distance_and_the_way_out() -> None:
    row = {"start": _ring(0.5, _ROUND[:20]), "end": _ring(1.7, _ROUND[:20], radius=0.13), "count": 5}
    _, report = surface.surface_trace_guides(_ball(), rows={"row": row})
    far = [w for w in report["warnings"] if "off the support" in w]
    assert [w.split(":")[0] for w in far] == [f"row/{i}" for i in range(5)]
    assert all("30." in w and "detach_u" in w and "through" in w for w in far)


def test_detached_drawn_row_keeps_a_long_taper_and_turns_only_on_request() -> None:
    def paths(**changes: float) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        row = dict(
            start=[[0.1, 0.05, 0], [0.3, 0.05, 0]],
            end=[[0.1, 0.32, 0.05], [0.3, 0.32, 0.05]],
            count=3,
            over="next",
            width_overlap=1.1,
            detach_u=0.6,
            **changes,
        )
        lines, _ = surface.surface_trace_guides(_base(), rows={"fan": row}, step_m=0.01)
        return _path(lines, "fan/1/A"), _path(lines, "fan/1/B")

    a, b = paths()
    straight = paths(tip_turn_deg=0)
    np.testing.assert_array_equal((a, b), straight)
    widths = np.linalg.norm(a - b, axis=1)
    assert widths[-3] < 0.1 * widths.max()
    assert widths[-1] == 0
    assert not np.array_equal(paths(tip_turn_deg=30)[0], a)


@pytest.mark.parametrize(("count", "overlap"), [(8, False), (9, True), (11, False)])
def test_read_both_sides_of_a_parting(count: int, *, overlap: bool) -> None:
    head = _ball().replace(
        point={"position": (_ball().point["position"] * [0.75, 0.95, 0.95] + [0, 0.115, -0.03]).astype(np.float32)}
    )
    row: dict[str, Any] = {
        "start": [[0, 0.212, 0.008], [0, 0.214, -0.04], [0, 0.202, -0.078]],
        "through": [[[0.086, 0.115, 0.044], [0.104, 0.116, -0.037], [0.07, 0.112, -0.107], [0, 0.105, -0.14]]],
        "end": [[0.075, 0.043, 0.041], [0.093, 0.008, -0.03], [0.048, 0.021, -0.085], [0, 0.035, -0.104]],
        "count": count,
    }
    if overlap:
        row.update(over="next", width_overlap=1.3)
    rails, _ = surface.surface_trace_guides(head, rows={"part.L": row}, mirror=True)
    original, _ = hair.hair_sheet(rails, pairs="named")
    for samples in [12, 20, 30]:
        _, read = surface.extract_strands(original, surface=head, root_direction=(0, 1, 0), samples=samples)
        assert all("over" not in row for row in read["rows"].values())
        rebuilt, _ = surface.surface_trace_guides(head, rows=read["rows"])
        _, loft = hair.hair_sheet(rebuilt, pairs="named")
        assert loft["pairs"] == 2 * count
        if not overlap:
            assert read["joined"]


def test_measured_joined_rims_follow_a_curved_crown() -> None:
    profile = {
        "width_m": [0.04, 0.04, 0.0],
        "across": [[1, 0, 0]] * 3,
        "bias": [0.0] * 3,
        "crest_m": [0.002, 0.002, 0.0],
    }
    row = {
        "start": [[0.18, 0.1, 0.02], [0.22, 0.1, 0.02]],
        "through": [[[0.18, 0.2, 0.08], [0.22, 0.2, 0.08]]],
        "end": [[0.18, 0.3, 0.02], [0.22, 0.3, 0.02]],
        "profiles": [profile, profile],
        "split_u": [0.5],
        "count": 2,
    }
    guides, _ = surface.surface_trace_guides(_base(), rows={"fan": row}, step_m=0.005)
    seam = _path(guides, "fan/edge/1")
    np.testing.assert_allclose(seam[:, 2], 0.08 - 6 * (seam[:, 1] - 0.2) ** 2, atol=1e-6)
    hair.hair_sheet(guides, pairs="named")


def test_a_reversing_section_only_straightens_the_folded_interval() -> None:

    left = np.array([[0.0, y, z] for y, z in [(0, 0), (1, 1), (2, 1), (3, 0.8), (4, 0)]])
    right = left.copy()
    right[:, 0] = [2, 2, 0.5, -0.1, 0]
    row_kernel._limit_overshoot(left, right, 2)  # noqa: SLF001
    np.testing.assert_array_equal(left[:, 2], [0, 1, 1, 0.5, 0])
    np.testing.assert_array_equal(right[:, 0], [2, 2, 0.5, 0.25, 0])


def test_fitted_rim_clears_the_next_crest_on_a_round_support() -> None:
    az = np.radians([0, 11])
    stations = np.array([_ring(t, az) for t in np.radians(np.linspace(20, 120, 20))])
    stations *= np.array([1.06, 1.075])[None, :, None]
    width = np.r_[np.full(19, 0.03), 0]
    row = {
        "start": stations[0].tolist(),
        "through": stations[1:-1].tolist(),
        "end": stations[-1].tolist(),
        "count": 2,
        "profiles": [
            {
                "width_m": width.tolist(),
                "crest_m": (0.18 * width).tolist(),
                "bias": [0] * 20,
                "across": [[np.cos(a), 0, -np.sin(a)]] * 20,
            }
            for a in az
        ],
        "over": [[0, 1]],
    }
    lines, report = surface.surface_trace_guides(_ball(), rows={"lock": row}, step_m=0.007)
    locks, _ = hair.hair_sheet(lines, pairs="named")
    rim = _path(lines, "lock/0/B")[4:-4]
    inside = rim + 0.01 * (_path(lines, "lock/0/A")[4:-4] - rim)
    hit = mesh.ray_hits(locks, inside * 2, -inside)
    assert len(hit["ray"]) == len(inside)
    assert not locks.face["curve_index"][np.isin(locks.face["id"], hit["face_id"])].any()
    assert set(report["layers"]["moved_m"]) == {"lock/0/B"}
    crossing = report["layers"]["crossings"][0]
    assert crossing["rim"] == "lock/0/B"
    assert crossing["under"] == "lock/1"
    assert crossing["depth_m"] > 0
    assert crossing["u"][0] == 0


def test_lay_three_rims_in_one_edit() -> None:
    row = {
        "start": [[0, 0, 0.02], [0.12, 0, 0.02]],
        "end": [[0, 0.2, 0.02], [0.12, 0.2, 0.02]],
        "count": 3,
        "width_overlap": 1.5,
        "crest_m": [0.001],
        "split_u": 0,
    }
    lines, _ = surface.surface_trace_guides(_base(), rows={"fold": row})
    edits = {f"fold/{i}": {"move_m": [[0, 0, 0, (2 - i) * 0.005]]} for i in range(2)}
    raised, _ = curve.curve_edit(lines, edits=edits)
    check = curve.curve_strip_contacts(raised, over=[("fold/0", "fold/1"), ("fold/1", "fold/2")], clearance_m=0.0005)
    assert {g["rim"] for g in check["contacts"]} == {"fold/0/B", "fold/1/B"}
    assert check["contacts"][0]["gap_m"] > 0.004
    pairs = [(hit["rim"], hit["under"]) for hit in check["contacts"]]
    assert curve.curve_strip_contacts(raised, over=pairs[::-1], clearance_m=0.0005)["edits"] == check["edits"]
    fixed, _ = curve.curve_edit(raised, edits=check["edits"])
    loft, _ = hair.hair_sheet(fixed, pairs="named")
    for i in range(2):
        rim = f"fold/{i}/B"
        np.testing.assert_array_equal(_path(fixed, rim)[-1], _path(raised, rim)[-1])
        np.testing.assert_array_equal(_path(fixed, f"fold/{i}/A"), _path(raised, f"fold/{i}/A"))
        edge = _path(fixed, rim)
        hit = mesh.ray_hits(loft, edge[len(edge) // 3][None], [[0, 0, -1]], region=f"fold/{i + 1}/T")
        assert hit["distance"][0] == pytest.approx(0.0005, abs=1e-5)
    with pytest.raises(ValueError, match="cycle"):
        curve.curve_strip_contacts(lines, over=[("fold/0/B", "fold/1"), ("fold/1/A", "fold/0")])
    with pytest.raises(ValueError, match="fold/3"):
        curve.curve_strip_contacts(lines, over=[("fold/3", "fold/0")])
