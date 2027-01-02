"""The measured drawing must be reusable without a reference."""

import json
from typing import Any

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import hair, surface
from kata.kernels import row_coverage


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
    drawing, report = surface.extract_strands(original, rows=True, samples=8, root_direction=[0, 1, 0])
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
    _, report = surface.extract_strands(_pleats(), rows=True, min_length_m=2)
    assert not report["rows"]
    assert len(report["unresolved"]) == 3


def test_subdividing_one_measured_strip_separates_its_centres() -> None:
    support = _pleats()
    _, report = surface.extract_strands(support, rows=True, samples=8, root_direction=[0, 1, 0])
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
    }
    loft = {"names": ["fan/0", "fan/1"], "exposed_roots": ["fan/0"]}
    audit = surface.coverage_raycast(base, actual, reference=ref, read=read, loft=loft)["fit"]
    assert audit["tested"] == 2
    assert audit["exposed_roots"] == ["fan/0"]
    assert audit["breakthroughs"] == [{"strip": "fan/0", "over_source": 1, "rays": 1}]
    assert len(audit["exposed_skin"]) == 1
    assert "0" in audit["unresolved"]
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
    _, read = surface.extract_strands(g, rows=True, root_direction=(0, 1, 0), samples=9)
    trace = read["topology"]["0"]
    assert trace["method"] == "topology"
    assert trace["quad_share"] == pytest.approx(16 / 18)
    assert len(trace["runs"]) == 1
    row = read["rows"]["row0"]
    assert row["start"][0][1] > 0.19
    assert row["end"][0][1] < 0.01
    assert row["profiles"][0]["width_m"][-1] == 0
    assert not np.array_equal(row["end"][0], [0, 0, 0])


@pytest.mark.parametrize("underlay", [False, True])
def test_widen_only_an_interior_gap_covered_in_the_original(*, underlay: bool) -> None:
    def sheet(x: float, width: float, z: float) -> list[list[float]]:
        return [[x + dx * width, y, z] for y in (0, 1) for dx in (-0.5, 0.5)]

    centers = [-0.52, 0.52, 2.0]
    if underlay:
        centers.append(0)
    z = [0.0] * 3 + ([-0.3] if underlay else [])
    faces = np.vstack([4 * i + np.array([[0, 1, 2], [2, 1, 3]]) for i in range(len(centers))])
    points = np.vstack([sheet(x, 1.04 if i < 2 else 1.0, z[i]) for i, x in enumerate(centers)])
    owner = np.repeat(np.arange(len(centers)), 2)
    row: dict[str, Any] = {
        "start": [[x, 0, z[i]] for i, x in enumerate(centers)],
        "through": [],
        "end": [[x, 1, z[i]] for i, x in enumerate(centers)],
        "profiles": [{"across": [[1, 0, 0]] * 2, "width_m": [1.0, 1.0]} for _ in centers],
        "split_u": [0.0] * (len(centers) - 1),
    }

    def patch(limit: float) -> dict[str, Any]:
        return row_coverage.close_gaps(
            (points, faces),
            owner,
            {"r": row},
            {"r": list(range(len(centers)))},
            origin=np.array([0, 0, -1]),
            overlap=limit,
        )

    dry = patch(1.0)
    assert dry["open_gaps"] == {"r/0": [0], "r/1": [0]}
    assert dry["widened"] == {}
    repaired = patch(1.1)
    assert set(repaired["widened"]) == {"r/0", "r/1"}
    assert repaired["open_gaps"] == {}
    for i in (0, 1):
        change = repaired["widened"][f"r/{i}"]
        assert 1 < change["width_overlap"] <= 1.1
        assert row["profiles"][i]["width_m"] == pytest.approx(np.asarray(change["added_m"]) + 1)
    assert row["profiles"][2]["width_m"] == [1.0, 1.0]
