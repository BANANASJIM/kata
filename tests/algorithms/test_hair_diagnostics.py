"""Hair sweep diagnostics agree with an independent measurement of the output mesh and stay clear of former defects."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import curve, hair, texture
from kata.core import packing
from tests.algorithms import hair_fixtures

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from kata.core.value import Geometry

# An edge between two zones counts for the later one.
ZONES = ["body", "crown", "fork_stitch", "release", "root_cap", "tip"]

Report = dict[str, Any]


class MeshSurvey:
    """Faces, edges and zones of a swept mesh, read from its public columns only."""

    def __init__(self, guides: Geometry, mesh: Geometry, report: Report) -> None:
        self.guides, self.mesh, self.report = guides, mesh, report
        self.position = mesh.point["position"].astype(np.float64)
        self.u = mesh.point["curve_u"]
        self.outer = mesh.face["region/outer"].astype(bool)
        self.strand = mesh.face["curve_index"]
        ends = np.cumsum(mesh.face["size"].astype(np.int64))
        self.corners = np.split(np.arange(ends[-1]), ends[:-1])
        self.points = [mesh.corner["point"][corners] for corners in self.corners]
        area = [self._area_vector(points) for points in self.points]
        self.normals = [a / np.linalg.norm(a) if np.any(a) else None for a in area]
        self.edges: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
        for face, (corners, points) in enumerate(zip(self.corners, self.points, strict=True)):
            for i in range(len(corners)):
                k = (i + 1) % len(corners)
                a, b = (i, k) if points[i] < points[k] else (k, i)
                self.edges[int(points[a]), int(points[b])].append((face, int(corners[a]), int(corners[b])))
        self.outer_points = {int(p) for face in np.flatnonzero(self.outer) for p in self.points[face]}
        self.zones = [self._zone(face) for face in range(len(self.points))]

    def _area_vector(self, points: np.ndarray) -> np.ndarray:
        spokes = self.position[points[1:]] - self.position[points[0]]
        return np.asarray(np.cross(spokes[:-1], spokes[1:]).sum(axis=0))

    def _zone(self, face: int) -> str:
        low, high = self.u[self.points[face]].min(), self.u[self.points[face]].max()
        if high == 0.0:
            # Only the wall beside the notch of an open crown has an edge of the outer wall on an inner face.
            capped = not self.outer[face] and sum(int(p) in self.outer_points for p in self.points[face]) > 1
            return "crown" if self.report.get("parted") and not capped else "root_cap"
        if high == 1.0:
            return "tip"
        for fork in self.report["forks"]:
            junction = np.float32(fork["junction_u"])
            if low < junction <= high:
                return "fork_stitch"
            if junction <= low < np.float32(fork["release_end_u"]):
                return "release"
        opens = (
            np.float32(seam["split_u"]) <= low < np.float32(seam["release_end_u"])
            and self.strand[face] in seam["strands"]
            for seam in self.report.get("seams", [])
        )
        return "release" if any(opens) else "body"

    def max_folds(self) -> dict[str, float]:
        """Largest fold per zone across edges whose two ends shade smoothly."""
        shading = self.mesh.corner["normal"]
        folds: dict[str, float] = {}
        for sides in self.edges.values():
            if len(sides) != 2:
                continue
            (face_a, *corners_a), (face_b, *corners_b) = sides
            normal_a, normal_b = self.normals[face_a], self.normals[face_b]
            # Corners in one smooth group share one averaged normal, bit for bit.
            if normal_a is None or normal_b is None or not np.array_equal(shading[corners_a], shading[corners_b]):
                continue
            angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(normal_a, normal_b)), normal_a @ normal_b))
            zone = max(self.zones[face_a], self.zones[face_b], key=ZONES.index)
            folds[zone] = max(folds.get(zone, 0.0), float(angle))
        return folds

    def inverted_faces(self) -> dict[str, int]:
        """Outer faces per zone that look against the guide's outward direction nearest to them."""
        roots, outward = _guide_outward(self.guides)
        guide_points = self.guides.point["position"]
        counts = dict.fromkeys(self.zones, 0)
        for face in np.flatnonzero(self.outer):
            own = np.flatnonzero(roots == self.strand[face])
            center = self.position[self.points[face]].mean(axis=0)
            nearest = own[np.argmin(np.linalg.norm(guide_points[own] - center, axis=1))]
            spokes = self.position[self.points[face][1:]] - self.position[self.points[face][0]]
            areas = np.cross(spokes[:-1], spokes[1:])
            lengths = np.linalg.norm(areas, axis=1)
            normals = areas[lengths > 0] / lengths[lengths > 0, None]
            opposed = len(normals) == 2 and np.isclose(normals[0] @ normals[1], -1, rtol=np.finfo(np.float32).eps)
            counts[self.zones[face]] += int(opposed or np.any(areas @ outward[nearest] < 0.0))
        return counts

    def open_edges(self) -> list[tuple[int, int]]:
        return [edge for edge, sides in self.edges.items() if len(sides) == 1]


def _guide_outward(guides: Geometry) -> tuple[np.ndarray, np.ndarray]:
    """Return every guide point's strand index and its twisted outward normal."""
    position = guides.point["position"].astype(np.float64)
    edges = guides.edge["point"].astype(np.int64)
    parent = np.full(len(position), -1)
    parent[edges[:, 1]] = edges[:, 0]
    strand = np.zeros(len(position), dtype=np.int64)
    strand[parent < 0] = np.arange(int((parent < 0).sum()))
    tangent = np.zeros_like(position)
    for a, b in edges:
        strand[b] = strand[a]
        step = position[b] - position[a]
        tangent[[a, b]] += step / np.linalg.norm(step)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = guides.point["curve_normal"].astype(np.float64)
    normal -= tangent * (normal * tangent).sum(axis=1, keepdims=True)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    twist = np.radians(guides.point["curve_twist"].astype(np.float64))[:, None]
    return strand, normal * np.cos(twist) + np.cross(tangent, normal) * np.sin(twist)


def _loops(edges: list[tuple[int, int]]) -> int:
    neighbors: dict[int, set[int]] = defaultdict(set)
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    loops = 0
    while neighbors:
        loops += 1
        frontier = [next(iter(neighbors))]
        while frontier:
            frontier.extend(neighbors.pop(frontier.pop(), ()))
    return loops


def _zone(report: Report, name: str) -> Report:
    return next(zone for zone in report["diagnostics"]["zones"] if zone["zone"] == name)


def _extremes(value: object) -> Iterator[Report]:
    if isinstance(value, dict):
        if "curve_u" in value:
            yield value
        for item in value.values():
            yield from _extremes(item)
    elif isinstance(value, list):
        for item in value:
            yield from _extremes(item)


def _uv1_overlap(mesh: Geometry) -> float:
    """Check both UV sets for flips and return the overlapping share of UV1."""
    for uv_set in ("uv", "uv1"):
        stats = texture.uv_inspect(mesh, uv_set=uv_set, resolution=1024)
        assert stats["flipped_triangles"] == 0, uv_set
        assert np.isfinite(stats["stretch_l2"]), uv_set
    return float(stats["overlap_fraction"])


@pytest.mark.parametrize("name", hair_fixtures.NAMES)
def test_zone_folds_and_boundaries_match_an_independent_measurement(name: str) -> None:
    guides, mesh, report = hair_fixtures.sweep(name)
    survey = MeshSurvey(guides, mesh, report)
    zones = {zone["zone"]: zone for zone in report["diagnostics"]["zones"]}
    assert set(zones) == set(survey.zones)

    folds = survey.max_folds()
    for zone, reported in zones.items():
        assert reported["max_fold_deg"]["value"] == pytest.approx(folds.get(zone, 0.0), abs=0.01), zone
    assert {zone: reported["inverted_faces"] for zone, reported in zones.items()} == survey.inverted_faces()
    for reported in zones.values():
        assert (reported["first_inverted"] is None) == (reported["inverted_faces"] == 0)

    assert report["diagnostics"]["open_boundary_edges"] == len(survey.open_edges())
    assert report["diagnostics"]["nonmanifold_edges"] == sum(len(sides) > 2 for sides in survey.edges.values())


@pytest.mark.parametrize("settings", [{"section": "flat"}, {"cap_roots": False}])
def test_open_boundaries_are_counted(settings: dict[str, Any]) -> None:
    guides = hair_fixtures.fork((-0.04, 0.04), 0.0, 0.0)
    mesh, report = hair.hair_cards(guides, **settings)
    edges = MeshSurvey(guides, mesh, report).open_edges()
    assert edges
    assert report["diagnostics"]["open_boundary_edges"] == len(edges)
    assert report["diagnostics"]["open_boundary_loops"] == _loops(edges)


def test_former_defects_are_gone() -> None:
    """Hold each metric that used to show a defect of this geometry to the opposite side.

    In the discrete model the F1 crown folded by 165 degrees with 10 inverted faces, its seams stepped sideways by
    4.3 mm, and the F5 fork folded by 49 degrees behind 75 mm of stitch.
    """
    _, _, parted = hair_fixtures.sweep("f1")
    assert _zone(parted, "crown")["max_fold_deg"]["value"] < 40.0
    assert _zone(parted, "crown")["inverted_faces"] == 0
    # 55 mm between neighbors, released over as much guide in 4 rings.
    assert max(seam["max_lateral_step_m"]["value"] for seam in parted["seams"]) < 1.8e-3

    _, _, short_seam = hair_fixtures.sweep("f2")
    assert short_seam["parting"]["min_owned_seam_len_m"]["value"] > 1e-3
    assert all(len(strands) == 4 for strands in short_seam["parting"]["pole_strands"])
    assert all(zone["inverted_faces"] == 0 for zone in short_seam["diagnostics"]["zones"])

    _, _, forked = hair_fixtures.sweep("f5")
    # A child's own crescent already folds by 40.6 degrees between two strips.
    assert forked["forks"][0]["max_fold_deg"]["value"] < _zone(forked, "body")["max_fold_deg"]["value"] + 0.5
    # The last trunk interval is 60 mm long; the longest edge is a diagonal of it.
    assert 0.060 < forked["forks"][0]["stitch_span_m"] < 0.063

    _, _, threefold = hair_fixtures.sweep("f6")
    assert threefold["forks"][0]["max_fold_deg"]["value"] < _zone(threefold, "body")["max_fold_deg"]["value"] + 0.5
    assert all(zone["inverted_faces"] == 0 for zone in threefold["diagnostics"]["zones"])

    # One strand twice as thick lifts the ridge by 3 mm in all, no longer in one step.
    _, _, uneven = hair_fixtures.sweep("f7")
    assert uneven["parting"]["max_ridge_step_m"]["value"] < 1e-3


@pytest.mark.parametrize("name", hair_fixtures.NAMES)
def test_fixture_uvs_have_no_flips_and_no_overlap(name: str) -> None:
    _, mesh, _ = hair_fixtures.sweep(name)
    assert _uv1_overlap(mesh) == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("name", hair_fixtures.NAMES)
def test_every_extreme_names_a_place_on_the_mesh(name: str) -> None:
    _, mesh, report = hair_fixtures.sweep(name)
    json.dumps(report, allow_nan=False)
    strands = set(mesh.face["curve_index"].tolist())
    extremes = list(_extremes(report))
    assert extremes
    for extreme in extremes:
        # A zone without a smooth edge has no extreme; it reports a flat surface at strand -1.
        assert extreme["strand"] in strands or (extreme["strand"] == -1 and extreme["value"] in {0.0, 180.0})
        assert 0.0 <= extreme["curve_u"] <= 1.0
    assert len(report.get("seams", [])) == report.get("seams_welded", 0)
    assert len(report["forks"]) == report["splits"]


def test_steps_and_turns_of_a_known_guide() -> None:
    """Measure a taper from 40 to 20 mm width and a right-angle bend, whose steps follow by hand."""
    points = [[0.0, 1.0, 0.0], [0.0, 0.9, 0.0], [0.0, 0.8, 0.0]]
    taper = {"points": points, "normal": [0.0, 0.0, 1.0], "width": [0.04, 0.02, 0.02], "thickness": 0.01}
    _, report = hair.hair_cards(hair.hair_guides(guides={"taper": taper}), tip_width=1.0, max_turn_deg=None)
    step = report["diagnostics"]["max_lateral_step_m"]
    assert step["value"] == pytest.approx(0.01, abs=1e-7)
    assert (step["strand"], step["station"], step["curve_u"]) == (0, 0, 0.0)
    assert report["diagnostics"]["max_normal_step_m"]["value"] == pytest.approx(0.0, abs=1e-7)

    bend = {"points": [[0.0, 1.0, 0.0], [0.0, 0.9, 0.0], [0.1, 0.9, 0.0]], "normal": [0.0, 0.0, 1.0]}
    _, report = hair.hair_cards(hair.hair_guides(guides={"bend": bend}), max_turn_deg=None)
    turn = report["diagnostics"]["max_segment_turn_deg"]
    assert turn["value"] == pytest.approx(90.0, abs=1e-4)
    assert (turn["station"], turn["curve_u"]) == (1, pytest.approx(0.5))


@pytest.mark.parametrize("sweep", [hair.hair_cards, hair.hair_canopy])
def test_release_parameters_are_validated(sweep: Callable[..., tuple[Geometry, Report]]) -> None:
    guides = hair_fixtures.fork((-0.04, 0.04), 0.0, 0.0)
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="release_aspect must be finite and positive"):
            sweep(guides, release_aspect=bad)
    for not_finite in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Out of range float values"):
            sweep(guides, release_aspect=not_finite)
    for bad_count in (0, -4, 65):
        with pytest.raises(ValueError, match="release_rings must be"):
            sweep(guides, release_rings=bad_count)
    for bad_type in (True, 4.0, "4"):
        with pytest.raises(TypeError, match="release_rings must be an integer"):
            sweep(guides, release_rings=bad_type)
    with pytest.raises(TypeError, match="release_aspect must be a real number"):
        sweep(guides, release_aspect=True)


def test_a_larger_release_aspect_opens_more_slowly() -> None:
    guides = hair_fixtures.fork((-0.04, 0.04), 0.0, 0.0)
    lengths = [
        hair.hair_cards(guides, release_aspect=aspect)[1]["forks"][0]["release_len_m"] for aspect in (0.5, 1.0, 2.0)
    ]
    assert lengths[1] == pytest.approx(2.0 * lengths[0])
    assert lengths[2] == pytest.approx(2.0 * lengths[1])


def test_a_release_never_snaps_past_a_junction() -> None:
    """Put the split of two neighbors just below a junction, near the end of the release that junction bounds."""
    specs: dict[str, Any] = {
        name: {"points": [[x, y, 0.0] for y in (1.0, 0.75, 0.5, 0.25, 0.0)], "normal": [0.0, 0.0, 1.0], "width": 0.05}
        for name, x in (("s1", 0.06), ("s2", 0.12))
    }
    trunk = {"points": [[0.0, y, 0.0] for y in (1.0, 0.75, 0.5)], "normal": [0.0, 0.0, 1.0], "width": 0.05}
    children = {
        f"child{index}": {
            "parent": "s0",
            "branch_at": 2,
            "points": [[x, 0.25, 0.0], [1.5 * x, 0.0, 0.0]],
            "normal": [0.0, 0.0, 1.0],
            "width": 0.025,
        }
        for index, x in enumerate((-0.02, 0.02))
    }
    guides = hair.hair_guides(guides={"s0": trunk, **specs, **children})
    mesh, report = hair.hair_canopy(guides, split_u=[0.35, 0.51, 0.51], release_aspect=5.0, release_rings=2)
    assert report["forks"][0]["junction_u"] == pytest.approx(0.5, abs=1e-3)
    assert report["seams"][0]["release_end_u"] < report["forks"][0]["junction_u"]
    assert _uv1_overlap(mesh) == 0.0


def test_french_and_dutch_braids_on_curved_spine_sweep_with_zero_inverted_faces() -> None:
    spine = hair.hair_guides(
        guides={
            "french_braid": {
                "points": [
                    [0.0, 1.592, -0.072],
                    [0.0, 1.545, -0.106],
                    [0.0, 1.482, -0.114],
                    [0.0, 1.420, -0.110],
                    [0.0, 1.320, -0.132],
                    [0.0, 1.210, -0.142],
                    [0.0, 1.100, -0.146],
                ],
                "width": 0.032,
                "thickness": 0.011,
                "normal": [0.0, 0.0, -1.0],
            }
        }
    )
    for pattern in ("french", "dutch"):
        for feed_end_u in (None, 0.55):
            braided, _ = curve.curve_braid(
                spine,
                pattern=pattern,
                crossings=7.0,
                width_m=0.034,
                feed_pairs=3,
                feed_end_u=feed_end_u,
            )
            _, report = hair.hair_cards(braided, section="crescent")
            inverted = sum(zone["inverted_faces"] for zone in report["diagnostics"]["zones"])
            assert inverted == 0, f"{pattern} feed_end_u={feed_end_u} produced {inverted} inverted faces"
            assert report["diagnostics"]["open_boundary_edges"] == 0
            assert report["diagnostics"]["nonmanifold_edges"] == 0


def _kinked_lock() -> dict[str, Any]:
    # The inverted area is below the former visibility threshold and the turn alone raises no warning.
    pts = [[0.0, 1.0 - 0.02 * i, 0.0] for i in range(51)]
    pts[10] = [0.006, 0.80, 0.0]
    pts[11] = [0.0, 0.799, 0.0]
    return {"points": pts, "width": 0.012, "thickness": 0.006, "normal": [0.0, 0.0, 1.0]}


@pytest.mark.parametrize(("section", "scale"), [("flat", 1.0), ("crescent", 1.0), ("crescent", 0.002)])
def test_each_polygon_with_a_reversed_fan_triangle_is_counted_once(section: str, scale: float) -> None:
    spec = _kinked_lock()
    for key in ("points", "width", "thickness"):
        spec[key] = np.asarray(spec[key]) * scale
    mesh, report = hair.hair_cards(hair.hair_guides(guides={"kink": spec}), section=section)
    a, b, c = np.moveaxis(mesh.point["position"][packing.triangles(mesh)].astype(float), 1, 0)
    faces = packing.triangle_faces(mesh)
    signed = np.cross(b - a, c - a)[:, 2]
    outer = mesh.face["region/outer"][faces].astype(bool)
    reversed_faces = np.unique(faces[outer & (signed < 0.0)])
    if section == "flat":
        assert len(reversed_faces) == 10
        assert (np.bincount(faces, weights=signed)[reversed_faces] > 0).all()
    else:
        assert len(reversed_faces) < np.count_nonzero(outer & (signed < 0))
    assert sum(z["inverted_faces"] for z in report["diagnostics"]["zones"]) == len(reversed_faces)
    assert any(f"{len(reversed_faces)} inverted faces" in w for w in report["warnings"])


def _ribbon(twist: list[float], sign: int) -> dict[str, Any]:
    return {
        "points": [[0.0, y, 0.0] for y in np.linspace(1.0, 0.0, len(twist))],
        "width": 0.03,
        "normal": [0.0, 0.0, sign],
        "twist": twist,
    }


@pytest.mark.parametrize("start", [0.0, 0.1, 12.7, 45.0])
@pytest.mark.parametrize("sign", [-1, 1])
def test_single_half_turn_folds_a_quad_even_when_its_area_vectors_cancel(start: float, sign: int) -> None:
    step = hair.hair_guides(guides={"step": _ribbon([start] * 2 + [start + 180] * 3, sign)})
    _, report = hair.hair_cards(step, section="flat", tip="blunt_cap")
    zone = _zone(report, "body")
    assert zone["inverted_faces"] == 1
    assert zone["first_inverted"]["curve_u"] == pytest.approx(0.375)
    (warning,) = report["warnings"]
    assert "1 inverted face" in warning


@pytest.mark.parametrize("turn", [0, 90, 180, 360, 720, 1440])
@pytest.mark.parametrize("start", [0.0, 12.7])
def test_smooth_rolls_and_opposed_cards_are_clean(turn: int, start: float) -> None:
    angles = np.linspace(start, start + turn, 65).tolist()
    smooth = hair.hair_guides(guides={"front": _ribbon(angles, 1), "back": _ribbon(angles, -1)})
    for section in ("flat", "crescent", "diamond"):
        _, clean = hair.hair_cards(smooth, section=section, tip="blunt_cap", max_turn_deg=None)
        assert all(z["inverted_faces"] == 0 for z in clean["diagnostics"]["zones"])
        assert clean["warnings"] == []


@pytest.mark.parametrize(("last_y", "collapsed"), [(1.0, 3), (0.0, 2)])
def test_collapsed_triangles_are_reported_separately_from_inversions(last_y: float, collapsed: int) -> None:
    lock = {"points": [[0, 1, 0], [0, 1, 0], [0, last_y, 0]], "width": 0.01, "normal": [0, 0, 1]}
    _, report = hair.hair_cards(hair.hair_guides(guides={"pinch": lock}), section="flat")
    zones = report["diagnostics"]["zones"]
    assert all(z["inverted_faces"] == 0 and z["first_inverted"] is None for z in zones)
    assert sum(z["degenerate_triangles"] for z in zones) == collapsed
    (message,) = report["warnings"]
    assert "strand pinch" in message
    assert "curve_u" in message
    assert f"{collapsed} degenerate triangles" in message


def test_small_inversions_name_the_strand_and_curve_u_in_the_step_warning(tmp_path: Path) -> None:
    guides = {"kink_lock": _kinked_lock()}
    _, report = hair.hair_cards(hair.hair_guides(guides=guides))
    zone = _zone(report, "body")
    assert zone["inverted_faces"] > 0
    (message,) = report["warnings"]
    assert "strand kink_lock" in message
    assert f"{zone['inverted_faces']} inverted faces" in message
    assert f"curve_u {zone['first_inverted']['curve_u']:.3f}" in message

    c = kata.Character(kata.Library(tmp_path)).apply(hair.hair_guides, "guides", guides=guides)
    with pytest.warns(kata.StepWarning, match="inverted faces"):
        c = c.apply(hair.hair_cards, "cards", id="sweep", guides=kata.Live("guides"))
    assert c.warnings == (f"sweep: {message}",)


@pytest.mark.parametrize("count", [2, 5])
def test_fold_warnings_distinguish_strands_with_the_same_region_and_summarize_many(count: int) -> None:
    guides = hair.hair_guides(guides={f"k{i}": _kinked_lock() for i in range(count)})
    common = {"region/lock": np.ones(len(guides.edge["point"]), dtype=bool)}
    guides = guides.replace(edge={f"region/k{i}": None for i in range(count)} | common)
    _, report = hair.hair_cards(guides)
    inverted = sum(zone["inverted_faces"] for zone in report["diagnostics"]["zones"])
    assert inverted > 0
    if count == 2:
        assert len(report["warnings"]) == count
        for i, line in enumerate(report["warnings"]):
            assert f"strand lock #{i}" in line
            assert f"{inverted // count} inverted faces" in line
    else:
        (summary,) = report["warnings"]
        assert f"{inverted} inverted faces" in summary
        assert "strand lock #" in summary
        assert "curve_u" in summary


def test_hair_cards_warns_when_adaptive_subdivision_multiplies_the_span_count() -> None:
    # Tight 6-turn helix (>5x span multiplication under default max_turn_deg=10.0).
    base = hair.hair_guides(
        guides={
            "drill": {"points": [[0.0, 1.0 - i / 37.0, 0.0] for i in range(38)], "width": 0.025, "thickness": 0.007}
        }
    )
    helix, _ = curve.curve_helix(base, radius_m=0.03, turns=6.0)
    _, rep_default = hair.hair_cards(helix, section="crescent")
    _, rep_coarse = hair.hair_cards(helix, section="crescent", max_turn_deg=25.0)
    _, rep_none = hair.hair_cards(helix, section="crescent", max_turn_deg=None)

    subdiv_warnings = [w for w in rep_default["warnings"] if "max_turn_deg" in w]
    assert len(subdiv_warnings) == 1
    assert "max_turn_deg=None" in subdiv_warnings[0]
    assert f"{len(helix.edge['point'])} guide spans" in subdiv_warnings[0]
    assert f"{rep_default['polygons']} polygons" in subdiv_warnings[0]
    assert rep_coarse["warnings"] == []
    assert rep_none["warnings"] == []


def test_hair_cards_warns_when_a_dense_braid_doubles_its_span_count() -> None:
    spine = hair.hair_guides(
        guides={
            "braid": {
                "points": [[0.0, 1.0 - 0.1 * i, 0.0] for i in range(7)],
                "width": 0.032,
                "thickness": 0.011,
                "normal": [0.0, 0.0, -1.0],
            }
        }
    )
    braided, _ = curve.curve_braid(spine, pattern="french", crossings=7.0, width_m=0.034, feed_pairs=3)
    _, braid_10 = hair.hair_cards(braided, section="crescent")
    _, braid_25 = hair.hair_cards(braided, section="crescent", max_turn_deg=25.0)
    _, braid_none = hair.hair_cards(braided, section="crescent", max_turn_deg=None)
    assert any("max_turn_deg" in w and "max_turn_deg=None" in w for w in braid_10["warnings"])
    assert not any("max_turn_deg" in w for w in braid_25["warnings"])
    assert not any("max_turn_deg" in w for w in braid_none["warnings"])


def test_closed_body_winding_does_not_reverse_burial_warnings() -> None:
    points = [[-1, -1, 0], [1, -1, 0], [0, 2, 0], [0, 0, -1]]
    faces = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]])
    guides = hair.hair_guides(
        guides={
            name: {"points": [[0, 0.5, z], [0, 0, z]], "width": 0.02, "normal": [0, 0, 1]}
            for name, z in (("under", -0.015), ("above", 0.015))
        }
    )
    for winding in (faces, faces[:, ::-1]):
        _, report = hair.hair_cards(guides, body=kata.Geometry.polygons(points, winding))
        (message,) = report["warnings"]
        assert "strand under lies inside" in message
