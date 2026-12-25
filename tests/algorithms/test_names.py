"""Named lines and regions: writing them, giving them in place of stable IDs, and keeping them through edits."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import mesh, shading, shape, surface, texture
from kata.algorithms import topology as topo
from kata.core import selection

N = 12
ROWS = 7


def _row(k: int) -> list[int]:
    return list(range(100 + k * N, 100 + (k + 1) * N))


def _tube() -> Geometry:
    """An open tube with its lower rim, a ring half way up, a line along it, and the faces below the ring named."""
    turns = np.arange(N) * 2 * np.pi / N
    points = [[np.cos(a), np.sin(a), 0.4 * k] for k in range(ROWS) for a in turns]
    faces = [
        [k * N + i, k * N + (i + 1) % N, (k + 1) * N + (i + 1) % N, (k + 1) * N + i]
        for k in range(ROWS - 1)
        for i in range(N)
    ]
    ids = np.arange(len(points)) + 100
    tube = Geometry.polygons(points, faces, 4, point_ids=ids, face_ids=np.arange(len(faces)) + 900)
    tube, _ = mesh.tag_region(tube, "rim", line=_row(0), closed=True)
    tube, _ = mesh.tag_region(tube, "ring", line=_row(3), closed=True)
    tube, _ = mesh.tag_region(tube, "side", line=[100 + k * N for k in range(ROWS)])
    tube, report = mesh.tag_region(tube, "below", border=["rim", "ring"])
    assert report["faces"] == 3 * N
    assert isinstance(tube, Geometry)
    return tube


def _lines(geometry: Geometry) -> dict[str, tuple[int, bool]]:
    """Points on each line and whether it closes; a line that broke or doubled raises."""
    found = {}
    for name in ("rim", "ring", "side"):
        rows, closed = selection.region_edge_chain(geometry, name)
        found[name] = (len(rows), closed)
    return found


@pytest.mark.parametrize(
    ("edit", "rim", "ring", "side"),
    [
        (lambda g: topo.roll_in(g, vertices="rim", offsets=[[[0, 0, -0.3]], [[0, 0, -0.6]]]), 12, 12, 7),
        (lambda g: topo.roll_in(g, vertices="rim", close=True), 12, 12, 7),
        (lambda g: topo.inset(g, "below", thickness_m=0.05), 12, 12, 9),
        (lambda g: topo.surface_layer(g, faces="below", offset=[0, 0, 0.1], region="coat"), 12, 12, 7),
        (lambda g: topo.ring_insert(g, edge=(_row(3)[0], _row(3)[1])), 13, 13, 7),
        (lambda g: topo.ring_insert(g, edge=(_row(3)[0], _row(4)[0])), 12, 12, 8),
        (lambda g: topo.bevel(g, vertices="ring", width_m=0.1, segments=2), 12, 12, 9),
        (lambda g: topo.resample(g, vertices="ring", count=14), 12, 14, 7),
        (lambda g: topo.resample(g, vertices="ring", count=10), 12, 10, 7),
        (lambda g: topo.subdivide_region(g, region="below"), 36, 36, 13),
        (lambda g: surface.subd_evaluate(g, level=1), 24, 24, 13),
        (lambda g: surface.surface_shell(g, thickness_m=0.05), 12, 12, 7),
        (mesh.mirror, 12, 12, 7),
    ],
)
def test_a_line_stays_one_line_through_an_edit(edit: Callable[[Geometry], Any], rim: int, ring: int, side: int) -> None:
    done = edit(_tube())
    assert _lines(done[0] if isinstance(done, tuple) else done) == {
        "rim": (rim, True),
        "ring": (ring, True),
        "side": (side, False),
    }


@pytest.mark.parametrize("edit", [topo.ring_remove, lambda g, vertices: topo.bevel(g, vertices=vertices, width_m=0.1)])
def test_a_line_runs_on_where_an_edit_takes_a_point_of_it(edit: Callable[..., Any]) -> None:
    done, _ = edit(_tube(), vertices="ring")
    rows, closed = selection.region_edge_chain(done, "side")
    assert not closed
    kept = {100 + k * N for k in range(ROWS) if k != 3}
    assert kept <= set(done.point["id"][rows].tolist())
    assert not done.edge["region/ring"].any()


def test_new_edges_beside_a_sharp_opening_are_smooth_and_without_a_name() -> None:
    sharp, report = topo.crease(_tube(), sharpness=2, edges="rim")
    assert report["edges"] == N
    done, report = topo.roll_in(sharp, vertices="rim", offsets=[[[0, 0, -0.3]]], close=True)
    creased = done.edge["point"][done.edge["crease"] > 0]
    assert set(done.point["id"][creased].ravel().tolist()) == set(_row(0))
    assert len(creased) == N


def test_names_do_what_stable_ids_do() -> None:
    tube = _tube()
    ring = _row(3)
    pairs = [[a, b] for a, b in zip(ring, ring[1:] + ring[:1], strict=True)]
    below = tube.face["id"][tube.face["region/below"]].tolist()
    marks = {"tip": {"face": 900, "triangle": 0, "barycentric": [0, 1, 0]}}
    marked = tube.replace(whole={"landmarks": marks})

    def same(a: tuple[Geometry, Any], b: tuple[Geometry, Any]) -> None:
        np.testing.assert_array_equal(a[0].point["id"], b[0].point["id"])
        np.testing.assert_array_equal(a[0].point["position"], b[0].point["position"])
        for level in ("edge", "corner"):
            for name, column in getattr(a[0], level).items():
                np.testing.assert_array_equal(column, getattr(b[0], level)[name])

    same(topo.crease(tube, sharpness=2, edges="ring"), topo.crease(tube, sharpness=2, edges=pairs))
    same(topo.crease(tube, sharpness=2, edges=["rim", *pairs]), topo.crease(tube, sharpness=2, edges=["rim", "ring"]))
    same(topo.crease(marked, sharpness=2, vertices=["tip"]), topo.crease(marked, sharpness=2, vertices=[101]))
    same(topo.inset(tube, "below", thickness_m=0.05), topo.inset(tube, below, thickness_m=0.05))
    fair: dict[str, Any] = {"mode": "uniform", "relax": 0.5, "iterations": 2}
    same(shape.fair(tube, ids="ring", **fair), shape.fair(tube, ids=ring, **fair))
    column = [[100 + k * N, 100 + (k + 1) * N] for k in range(ROWS - 1)]
    same(texture.uv_unwrap(tube, seams="side"), texture.uv_unwrap(tube, seams=column))
    assert topo.trace_loop(tube, "ring")["closed"]
    top, _ = mesh.extract_faces(tube, seam="ring", keep_point=_row(5)[0])
    assert len(top.face["id"]) == 3 * N


def test_a_wrong_name_says_what_is_near_and_what_kind_it_is() -> None:
    tube = _tube()
    with pytest.raises(ValueError, match=r"no edge region 'rign'.*did you mean 'ring'\?"):
        topo.crease(tube, sharpness=1, edges="rign")
    with pytest.raises(ValueError, match=r"no region 'bellow'.*did you mean 'below'\?"):
        topo.inset(tube, "bellow", thickness_m=0.1)
    with pytest.raises(ValueError, match=r"'rim' names a line"):
        topo.inset(tube, "rim", thickness_m=0.1)
    with pytest.raises(ValueError, match=r"'below' exists as a face region"):
        topo.crease(tube, sharpness=1, edges="below")
    with pytest.raises(ValueError, match=r"no line or landmark 'sid'; did you mean 'side'\?"):
        topo.crease(tube, sharpness=1, vertices="sid")
    with pytest.raises(ValueError, match="has 12 edges, and one is needed"):
        topo.ring_insert(tube, edge="ring")


def test_a_border_names_the_smaller_side_or_the_one_asked_for() -> None:
    tube = _tube()
    for row, faces in ((1, slice(None, N)), (5, slice(5 * N, None))):
        lined, _ = mesh.tag_region(tube, "cut", line=_row(row), closed=True)
        end, report = mesh.tag_region(lined, "end", border="cut")
        assert report["faces"] == N
        assert end.face["region/end"][faces].all()
    low, _ = mesh.tag_region(tube, "low", border="ring", points=_row(1))
    np.testing.assert_array_equal(low.face["region/low"], tube.face["region/below"])
    high, _ = mesh.tag_region(tube, "high", border="ring", points=_row(5))
    np.testing.assert_array_equal(high.face["region/high"], ~tube.face["region/below"])
    with pytest.raises(ValueError, match="do not close"):
        mesh.tag_region(tube, "x", border="side")
    with pytest.raises(ValueError, match="a line follows the edges"):
        mesh.tag_region(tube, "x", line=[100, 102])
    with pytest.raises(ValueError, match="exactly one"):
        mesh.tag_region(tube, "x", line=[100, 101], faces=[900])


def test_a_named_line_follows_the_direction_of_its_curve() -> None:
    tube = _tube()
    top, low = tube.point["position"][[N * (ROWS - 1), 0]].tolist()
    curve = {"order": ["top", "low"], "controls": {"top": top, "low": low}, "linear": True}
    _, report = topo.curve_bind(tube, vertices="side", curve=curve)
    assert [station["point_id"] for station in report["stations"]] == [100 + k * N for k in reversed(range(ROWS))]


def test_a_list_of_names_is_a_chain_that_knows_whether_it_closes() -> None:
    tube = _tube()
    halves, _ = mesh.tag_region(tube, "front", line=_row(0)[:7])
    halves, _ = mesh.tag_region(halves, "back", line=[*_row(0)[6:], _row(0)[0]])
    alone, _ = topo.ring_remove(tube, vertices="ring")
    for vertices in (["ring"], ("ring",)):
        listed, report = topo.ring_remove(tube, vertices=vertices)
        np.testing.assert_array_equal(listed.point["id"], alone.point["id"])
        assert len(report["after"]["loops"]) == 2
    # Two lines that run on from one another are one opening.
    closed, report = topo.roll_in(halves, vertices=["front", "back"], close=True)
    assert len(report["after"]["loops"]) == 1
    assert len(closed.face["id"]) == len(tube.face["id"]) + 9
    with pytest.raises(ValueError, match="names of lines or point IDs, not both"):
        topo.ring_remove(tube, vertices=[_row(3)[0], "ring"])
    with pytest.raises(ValueError, match="pairs of point IDs"):
        topo.crease(tube, edges=[100, 101], sharpness=1)


@pytest.mark.parametrize("count", [10, 14, 16, 24])
def test_lines_that_share_a_part_of_a_new_spaced_ring_keep_their_places(count: int) -> None:
    lips, _ = mesh.tag_region(_tube(), "upper", line=_row(0)[:7])
    lips, _ = mesh.tag_region(lips, "lower", line=[*_row(0)[6:], _row(0)[0]])
    lips, _ = topo.crease(lips, edges="upper", sharpness=2)
    done, report = topo.resample(lips, vertices="rim", count=count)
    assert not report.get("warnings")
    ends = []
    for name in ("upper", "lower"):
        line, closed = selection.region_edge_polyline(done, name)
        assert not closed
        assert len(line) == count // 2 + 1
        ends.append({tuple(np.round(end, 4)) for end in (line[0], line[-1])})
    assert ends[0] == ends[1]
    np.testing.assert_array_equal(done.edge["crease"] > 0, done.edge["region/upper"])


def test_an_edit_that_breaks_a_line_or_takes_it_says_so() -> None:
    tube, _ = mesh.tag_region(_tube(), "dash", line=_row(0)[2:4])
    _, report = topo.inset(tube, "below", thickness_m=0, depth_m=0.1)
    assert any("into pieces: side" in line for line in report["warnings"])
    _, report = topo.resample(tube, vertices="rim", count=4)
    assert any("no edge of these named lines: dash" in line for line in report["warnings"])
    _, report = topo.ring_remove(tube, vertices="ring")
    assert "warnings" not in report


def test_a_name_takes_one_value_for_all_its_points() -> None:
    tube = _tube()
    ring = _row(3)
    up = [[0.0, 0.0, 0.1]]
    np.testing.assert_array_equal(
        shape.offset(tube, ids="ring", delta=up, frame="world")[0].point["position"],
        shape.offset(tube, ids=ring, delta=up * N, frame="world")[0].point["position"],
    )
    by_name = shape.fair(tube, mode="uniform", relax=0.5, weights={"ids": "ring", "weights": 0.5})[0]
    by_id = shape.fair(tube, mode="uniform", relax=0.5, weights={"ids": ring, "weights": [0.5] * N})[0]
    np.testing.assert_array_equal(by_name.point["position"], by_id.point["position"])
    rising = [[0.0, 0.0, 0.01 * k] for k in range(N)]
    with pytest.raises(ValueError, match="does not say in which order"):
        shape.offset(tube, ids="ring", delta=rising)
    with pytest.raises(ValueError, match="does not say in which order"):
        shape.fair(tube, mode="uniform", relax=0.5, weights={"ids": "ring", "weights": np.linspace(0, 1, N)})
    with pytest.raises(ValueError, match="which the name 'rim' does not say"):
        topo.roll_in(tube, vertices="rim", offsets=[rising])


def test_faces_are_taken_by_name() -> None:
    tube = _tube()
    below = tube.face["id"][tube.face["region/below"]].tolist()
    assert mesh.extract_faces(tube, faces="below")[0].face["id"].tolist() == below
    painted, _ = shading.assign_material(tube, faces="below", material="material/a")
    np.testing.assert_array_equal(painted.face["material"] == 1, tube.face["region/below"])
    cut = [topo.subdivide_region(tube, ids=ids)[0].face["id"].tolist() for ids in ("below", below)]
    assert cut[0] == cut[1]


def test_a_name_that_could_mean_two_things_is_refused() -> None:
    marks = {"side": {"face": 900, "triangle": 0, "barycentric": [1, 0, 0]}}
    tube = _tube().replace(whole={"landmarks": marks})
    fair: dict[str, Any] = {"mode": "uniform", "relax": 0.5}
    with pytest.raises(ValueError, match="both a landmark and a line"):
        shape.fair(tube, ids="side", **fair)
    with pytest.raises(ValueError, match="'below' names faces, and points are needed"):
        shape.fair(tube, ids="below", **fair)
    inside = {"tip": {"face": 900, "triangle": 0, "barycentric": [0.4, 0.3, 0.3]}}
    with pytest.raises(ValueError, match="lies inside a face"):
        shape.fair(tube.replace(whole={"landmarks": inside}), ids="tip", **fair)


def test_tracing_a_line_that_turns_a_corner_is_refused() -> None:
    bent, _ = mesh.tag_region(_tube(), "bent", line=[*_row(3)[:3], _row(4)[2]])
    with pytest.raises(ValueError, match="turns off the edge loop"):
        topo.trace_loop(bent, "bent")
