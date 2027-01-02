"""The measured drawing must be reusable without a reference."""

import json
from typing import Any

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import curve, hair, surface
from kata.kernels import measure_rows, strip_contacts


def _pleats() -> Geometry:
    points: list[list[float]] = []
    faces = []
    for centre in [-0.035, 0, 0.035]:
        start = len(points)
        for y in np.linspace(0, 1, 13):
            points.extend(
                [centre + 0.016 * x * (1 - 0.8 * y**5), 0.2 * (1 - y), 0.02 * y**2 + 0.004 * (1 - abs(x))]
                for x in (-1, 0, 1)
            )
        for row in range(12):
            for side in (0, 1):
                i = start + 3 * row + side
                faces.append([i, i + 3, i + 4, i + 1])
    return Geometry.polygons(points, faces, 4)


def test_measured_profiles_feed_named_loft_and_change_count() -> None:
    original = _pleats()
    drawing, report = surface.extract_strands(original, samples=8, root_direction=[0, 1, 0])
    assert set(drawing) == {"curves"}
    rows = json.loads(json.dumps(report["rows"]))
    assert len(rows) == 1
    row = rows["row0"]
    assert row["count"] == 3
    assert len(row["through"]) == 6
    assert len(row["profiles"]) == 3
    assert len(row["end"]) == 3
    controls = np.asarray([row["start"], *row["through"], row["end"]]).reshape(-1, 3)
    assert not set(map(tuple, controls.astype(np.float32))) & set(map(tuple, original.point["position"]))
    support = Geometry.polygons([[-1, -1, -1], [1, -1, -1], [0, 1, -1]], [[0, 1, 2]])
    for count in (3, 4):
        row["count"] = count
        guides, trace = surface.surface_trace_guides(support, rows=rows)
        assert trace["curves"] == count
        _, loft = hair.hair_sheet(guides, pairs="named")
        assert loft["pairs"] == count


def test_unresolved_instead_of_using_a_whole_reference_as_a_strip() -> None:
    _, report = surface.extract_strands(_pleats(), min_length_m=2)
    assert not report["rows"]
    assert len(report["unresolved"]) == 3


def test_subdividing_one_measured_strip_separates_its_centres() -> None:
    support = _pleats()
    _, report = surface.extract_strands(support, samples=8, root_direction=[0, 1, 0])
    template = report["rows"]["row0"]
    row = {
        "start": template["start"][:1],
        "end": template["end"][:1],
        "through": [line[:1] for line in template["through"]],
        "count": 2,
        "profiles": template["profiles"][:1],
    }
    guides, _ = surface.surface_trace_guides(support, rows={"pair": row})

    def crest(index: int) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
        edges = guides.edge["point"][guides.edge[f"region/pair/{index}/T"]]
        return np.asarray(guides.point["position"][edges[:, 0]])

    assert not np.allclose(crest(0), crest(1))


def test_row_audit_distinguishes_a_gap_from_a_lower_strip_breaking_through() -> None:
    def layer(z: float) -> list[list[float]]:
        return [[0, 0, z], [1, 0, z], [1, 1, z], [0, 1, z]]

    base = Geometry.polygons(layer(0), [[0, 1, 2], [0, 2, 3]])
    ref = Geometry.polygons(layer(0.01) + layer(0.02), [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    actual = Geometry.polygons(layer(0.025), [[0, 1, 2]]).replace(face={"curve_index": np.array([0], dtype=np.int32)})
    read = {
        "inner_to_outer": {},
        "sources": {"fan": [0, 1]},
        "peak_width_m": {"0": 1},
        "unresolved": {},
        "max_deviation": 0.25,
        "max_deviation_m": 0.025,
    }
    loft = {"names": ["fan/0", "fan/1"], "exposed_roots": ["fan/0"]}
    audit = surface.coverage_raycast(base, actual, reference=ref, read=read, loft=loft)["fit"]
    assert audit["tested"] == 2
    assert audit["exposed_roots"] == ["fan/0"]
    assert audit["breakthroughs"] == [{"strip": "fan/0", "over_source": 1, "rays": 1}]
    assert len(audit["exposed_skin"]) == 1
    assert "0" in audit["over_limit"]
    assert not audit["unresolved"]
    assert audit["deviation"]["0"]["width_ratio"] > 0.25


@pytest.mark.parametrize("split_tip", [False, True])
def test_quad_lanes_traced_from_a_triangle_fan_reach_the_open_root(*, split_tip: bool) -> None:
    vertices = [[x, y, z] for y in (0.2, 0.16, 0.12, 0.08, 0.04) for x, z in [(-0.013, 0), (0, 0.004), (0.013, 0)]]
    vertices.append([0, 0, 0])
    triangles = []
    for start in range(0, 12, 3):
        for i in (start, start + 1):
            triangles.extend([[i, i + 3, i + 1], [i + 1, i + 3, i + 4]])
    if split_tip:
        vertices.append(vertices[-1].copy())
    triangles.extend([[12, 15, 13], [13, len(vertices) - 1, 14]])
    g = Geometry.polygons(vertices, triangles)
    _, read = surface.extract_strands(g, root_direction=(0, 1, 0), samples=9)
    trace = read["topology"]["0"]
    assert trace["method"] == "topology"
    assert trace["quad_share"] == pytest.approx(16 / 18)
    assert len(trace["runs"]) == 1
    row = read["rows"]["row0"]
    assert row["start"][0][1] > 0.19
    assert row["end"][0][1] < 0.01
    assert row["profiles"][0]["width_m"][-1] == 0
    assert not np.array_equal(row["end"][0], [0, 0, 0])


def test_final_loft_views_discriminate_bare_skin_and_a_view_through_a_hole() -> None:
    def layer(x0: float, x1: float, z: float) -> list[list[float]]:
        return [[x0, 0, z], [x1, 0, z], [x1, 0.06, z], [x0, 0.06, z]]

    tri = [[0, 1, 2], [0, 2, 3]]
    faces = [*tri, [4, 5, 6], [4, 6, 7]]
    support = Geometry.polygons(layer(-0.04, 0.04, 0), tri)
    ref = Geometry.polygons(layer(-0.04, 0, 0.02) + layer(0, 0.04, 0.02), faces)
    actual = Geometry.polygons(layer(-0.04, -0.003, 0.02) + layer(0.003, 0.04, 0.02), faces).replace(
        face={"curve_index": np.array([0, 0, 1, 1], dtype=np.int32)}
    )
    read = {
        "inner_to_outer": {},
        "sources": {"pair": [0, 1]},
        "rows": {
            "pair": {
                "start": [[-0.02, 0, 0.02], [0.02, 0.06, 0.02]],
                "through": [],
                "end": [[-0.02, 0.06, 0.02], [0.02, 0, 0.02]],
            }
        },
        "peak_width_m": {"0": 0.04, "1": 0.04},
        "max_deviation_m": 0.025,
        "max_deviation": 0.25,
        "unresolved": {},
    }
    loft = {"names": ["pair/0", "pair/1"], "exposed_roots": []}

    def gaps(original: Geometry) -> list[dict[str, Any]]:
        return list(
            surface.coverage_raycast(support, actual, reference=original, read=read, loft=loft, view_pitch_m=0.001)[
                "fit"
            ]["openings"]
        )

    openings = gaps(ref)
    assert openings[0]["pair"] == loft["names"]
    widths = [v["width_m"] for v in openings]
    assert widths == sorted(widths, reverse=True)
    assert max(widths) == pytest.approx(0.006, abs=0.0011)
    for opening in openings:
        left, right = opening["u"].values()
        assert left == pytest.approx([1 - right[1], 1 - right[0]])
    assert any(v["bare"] for v in openings)
    assert not gaps(actual)


def test_rejects_a_broad_fold_before_lofting_and_names_the_piece() -> None:
    points = [[x, y, 0.11 * abs(x)] for y in np.linspace(0, 2, 12) for x in (-1, 0, 1)]
    faces = [[a, a + 1, a + 4, a + 3] for a in range(len(points) - 3) if a % 3 != 2]
    folded = Geometry.polygons(points, faces, 4)
    _, read = surface.extract_strands(folded, root_direction=[0, 1, 0])
    assert not read["rows"]
    assert "Piece 0" in read["unresolved"]["0"]
    assert read["deviation"]["0"]["limit_m"] == 0.025
    assert read["deviation"]["0"]["maximum_m"] > 0.025


def test_short_secondary_sections_are_named(monkeypatch: pytest.MonkeyPatch) -> None:

    line = [np.array([[0, y, 0], [0.02, y, 0]]) for y in np.linspace(0.2, 0, 24)]
    monkeypatch.setattr(measure_rows, "_sections", lambda *_: ([line, line[:3]], 1))
    _, read = surface.extract_strands(_pleats(), persistence_ratio=0.3)
    assert "Short branch" in read["unresolved"]["0.1"]


def test_fitted_rows_name_unsupported_settings_and_return_curve_profiles() -> None:
    support = _pleats()
    out, read = surface.extract_strands(support, root_direction=[0, 1, 0])
    point = out["curves"].point
    assert point["curve_width"].max() > 0
    assert point["curve_thickness"].max() > 0
    np.testing.assert_allclose(np.linalg.norm(point["curve_normal"], axis=1), 1, atol=1e-6)
    rows = read["rows"]
    for key, value in {
        "widths": [1, 1, 1],
        "crest_m": 0.01,
        "bias": 0.2,
        "lift_profile": [0.02],
        "detach_u": 0.6,
        "tip_turn_deg": 20,
        "taper_from": 0.1,
        "asymmetry": 0.2,
        "width_overlap": 1.5,
        "accents": False,
    }.items():
        with pytest.raises(ValueError, match=key):
            surface.surface_trace_guides(support, rows={"r": {**rows["row0"], key: value}})
    for key, value in {"smooth_radius_m": 0.02, "detach_u": 0.2, "lift_profile": [0.01]}.items():
        with pytest.raises(ValueError, match=key):
            surface.surface_trace_guides(support, rows=rows, **{key: value})


def test_a_local_error_keeps_the_strip_and_names_its_interval() -> None:
    original = _pleats()
    _, read = surface.extract_strands(original, root_direction=(0, 1, 0), max_deviation_m=0.002)
    assert read["rows"]
    assert read["repairs"]
    peaks = [v["intervals"][0]["maximum_m"] for v in read["repairs"].values()]
    assert peaks == sorted(peaks, reverse=True)
    for name, repair in read["repairs"].items():
        row, i = name.rsplit("/", 1)
        assert repair["source"] == read["sources"][row][int(i)]
        assert str(repair["source"]) not in read["unresolved"]
        worst = max(repair["intervals"], key=lambda section: section["maximum_m"])
        assert worst["maximum_m"] > 0.002
        assert 0 <= worst["u"][0] < worst["u"][1] <= 1


def test_fitted_warning_points_to_editable_lines() -> None:
    support = Geometry.polygons([[-1, -1, 0.1], [1, -1, 0.1], [0, 1, 0.1]], [[0, 1, 2]])
    _, read = surface.extract_strands(_pleats(), root_direction=(0, 1, 0))
    _, report = surface.surface_trace_guides(support, rows=read["rows"])
    assert report["warnings"]
    for message in report["warnings"]:
        assert "crosswise lines" in message
        assert "lift_profile" not in message
        assert "detach_u" not in message


def test_a_fold_is_reported_even_when_closest_points_are_near() -> None:
    path = np.array([[0.0, 0, 0], [0, 0.01, 0], [0, 0.02, 0]])
    across = np.array([[1.0, 0, 0], [0.6, 0.8, 0], [0.6, 0.8, 0]])
    strip = measure_rows.Strip(0, path, across, np.full(3, 0.04), np.zeros(3), np.zeros(3), 0.02, 1)
    measure_rows.repair_intervals([strip], np.zeros(8), np.zeros(9), 0.025)
    assert strip.repairs == [{"interval": 0, "maximum_m": 0, "fold": True}]


def test_opposing_roots_are_independent_of_the_row_names() -> None:
    def drawing(groups: dict[str, list[int]]) -> dict[str, np.ndarray[Any, Any]]:
        def line(x: float) -> list[list[float]]:
            return [[x if i < 2 else -x, 0.02 * (i % 2), 0] for i in ids]

        rows: dict[str, Any] = {}
        for name, ids in groups.items():
            rows[name] = {
                "start": line(0.0),
                "through": [line(0.04)],
                "end": line(0.08),
                "profiles": [{"width_m": [0.02, 0.02, 0.0], "across": [[0, 1, 0]] * 3} for _ in ids],
                "count": len(ids),
                "split_u": [0.0] * (len(ids) - 1),
                "over": [],
            }
        points = np.array([[0.0, -0.01, 0], [0.0, 0.01, 0], [0.0, 0.03, 0]])
        contacts = strip_contacts.settle(
            rows,
            groups,
            {(0, 2): [(0, 1)], (1, 3): [(1, 2)]},
            points,
            np.array([[0, 1, 2]]),
            np.array([0]),
            np.array([0, 0, -1]),
            0.003,
        )
        assert len(contacts["crossed"]) == 4
        return {str(i): np.array(rows[name]["start"][j]) for name, ids in groups.items() for j, i in enumerate(ids)}

    one = drawing({"same": [0, 1, 2, 3]})
    two = drawing({"right": [0, 1], "left": [2, 3]})
    for key in one:
        np.testing.assert_allclose(one[key], two[key])
    assert one["0"][0] < 0 < one["2"][0]
    assert one["0"][2] < one["2"][2] or one["1"][2] < one["3"][2]


def test_opening_hands_a_rim_edit_to_curve_edit() -> None:
    skin = Geometry.polygons([[-0.1, 0, 0], [0.1, 0, 0], [0.1, 0.2, 0], [-0.1, 0.2, 0]], [[0, 1, 2, 3]], 4)
    ref = Geometry.polygons(
        [[x, y, 0.02] for center in (-0.02, 0.02) for y in (0.2, 0) for x in (center - 0.02, center + 0.02)],
        [[0, 2, 3, 1], [4, 6, 7, 5]],
        4,
    )
    profile = {
        "width_m": [0.032, 0.032, 0.0],
        "crest_m": [0.003, 0.003, 0.0],
        "bias": [0.0] * 3,
        "across": [[1.0, 0, 0]] * 3,
    }
    row = {
        "start": [[-0.02, 0.2, 0.02], [0.02, 0.2, 0.02]],
        "through": [[[-0.02, 0.1, 0.02], [0.02, 0.1, 0.02]]],
        "end": [[-0.02, 0, 0.02], [0.02, 0, 0.02]],
        "count": 2,
        "profiles": [profile, profile],
    }
    read: dict[str, Any] = {
        "rows": {"pair": row},
        "inner_to_outer": {},
        "sources": {"pair": [0, 1]},
        "peak_width_m": {"0": 0.04, "1": 0.04},
        "max_deviation_m": 0.025,
        "max_deviation": 0.25,
        "unresolved": {},
    }
    rails, _ = surface.surface_trace_guides(skin, rows=read["rows"])
    mesh, loft = hair.hair_sheet(rails, pairs="named")
    fit = surface.coverage_raycast(skin, mesh, reference=ref, read=read, loft=loft, guides=rails, view_pitch_m=0.001)[
        "fit"
    ]
    gap = next(g for g in fit["openings"] if g["edits"])
    name, edit = next(iter(gap["edits"].items()))
    assert name.rsplit("/", 1)[0] in gap["pair"]
    moves = np.asarray(edit["move_m"])
    assert (np.diff(moves[:, 0]) > 0).all()
    assert not moves[[0, -1], 1:].any()
    changed, report = curve.curve_edit(rails, edits=gap["edits"])
    assert name in report["changed_lines"]
    hair.hair_sheet(changed, pairs="named")
