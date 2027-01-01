"""Tests for `kata.core.selection` weight scattering and stable-ID lookup symmetry."""

from __future__ import annotations

import numpy as np
import pytest

from kata.algorithms import mesh
from kata.core import selection
from kata.core.value import Geometry


def test_resolve_point_weights_mapping_handles_duplicate_table_ids_symmetrically() -> None:
    # Seam copies share stable point ID 10 across rows 0 and 2.
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    geo = Geometry.polygons(points, [0, 1, 3, 2, 1, 3], [3, 3], point_ids=[10, 20, 10, 30])
    mapping = {"ids": [10, 30], "weights": [0.75, 0.25]}

    strict_dense, strict_missing = selection.resolve_point_weights(geo, weights=mapping, allow_missing_mapping=False)
    lenient_dense, lenient_missing = selection.resolve_point_weights(geo, weights=mapping, allow_missing_mapping=True)

    expected = np.array([0.75, 0.0, 0.75, 0.25], dtype=np.float64)
    np.testing.assert_array_equal(strict_dense, expected)
    np.testing.assert_array_equal(lenient_dense, expected)
    assert strict_missing == []
    assert lenient_missing == []

    mapping_with_missing = {"ids": [10, 999], "weights": [0.5, 1.0]}
    with pytest.raises(ValueError, match="unknown weights\\['ids'\\] point ID\\(s\\): \\[999\\]"):
        selection.resolve_point_weights(geo, weights=mapping_with_missing, allow_missing_mapping=False)

    partial_dense, missing = selection.resolve_point_weights(
        geo, weights=mapping_with_missing, allow_missing_mapping=True
    )
    np.testing.assert_array_equal(partial_dense, np.array([0.5, 0.0, 0.5, 0.0], dtype=np.float64))
    assert missing == [999]


def test_region_edge_polyline_open_closed_and_errors() -> None:
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    pids = np.array([100, 101, 102, 103, 104, 105], dtype=np.uint64)
    # Scrambled edge order and mixed orientation to verify deterministic chain reconstruction.
    edges = np.array(
        [
            [2, 1],
            [0, 1],
            [3, 2],
            [0, 3],
            [1, 4],
            [4, 5],
        ],
        dtype=np.uint32,
    )
    geo = Geometry.polygons(pts, [[0, 1, 2, 3]], 4, point_ids=pids).replace(
        face={"region/surface_only": np.array([True])},
        edge={
            "point": edges,
            "region/open_chain": np.array([True, True, True, False, False, False]),
            "region/closed_loop": np.array([True, True, True, True, False, False]),
            "region/t_branch": np.array([True, True, False, False, True, False]),
            "region/disconnected_open": np.array([False, True, False, False, False, True]),
            "region/empty": np.array([False, False, False, False, False, False]),
        },
    )

    open_poly, open_closed = selection.region_edge_polyline(geo, "open_chain")
    assert open_closed is False
    np.testing.assert_allclose(open_poly, [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    # Both bare name and 'region/<name>' produce identical output.
    prefixed_poly, prefixed_closed = selection.region_edge_polyline(geo, "region/open_chain")
    assert prefixed_closed is False
    np.testing.assert_array_equal(prefixed_poly, open_poly)

    loop_poly, loop_closed = selection.region_edge_polyline(geo, "closed_loop")
    assert loop_closed is True
    # Deterministic start at smallest point_id (100 -> row 0), next smaller-ID neighbor (101 -> row 1).
    np.testing.assert_allclose(loop_poly, [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])

    # Duplicate undirected edges in edge table are deduplicated cleanly.
    dup_geo = Geometry.polygons(pts[:3], [[0, 1, 2]], 3, point_ids=pids[:3]).replace(
        edge={
            "point": np.array([[0, 1], [1, 0], [1, 2]], dtype=np.uint32),
            "region/dup": np.array([True, True, True]),
        }
    )
    dup_poly, dup_closed = selection.region_edge_polyline(dup_geo, "dup")
    assert dup_closed is False
    np.testing.assert_allclose(dup_poly, [[0, 0, 0], [1, 0, 0], [1, 1, 0]])

    # Disconnected closed loop + open chain.
    mixed_geo = geo.replace(
        edge={
            "point": edges,
            "region/loop_plus_seg": np.array([True, True, True, True, False, True]),
        }
    )

    with pytest.raises(TypeError, match="must be a str"):
        selection.region_edge_polyline(geo, 123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        selection.region_edge_polyline(geo, "")
    with pytest.raises(ValueError, match="non-empty"):
        selection.region_edge_polyline(geo, "region/")
    with pytest.raises(ValueError, match="no edge region 'missing'"):
        selection.region_edge_polyline(geo, "missing")
    with pytest.raises(ValueError, match="exists as a face region"):
        selection.region_edge_polyline(geo, "surface_only")
    with pytest.raises(ValueError, match="has no selected edges"):
        selection.region_edge_polyline(geo, "empty")
    with pytest.raises(ValueError, match=r"branched.*point ID 101.*degree 3"):
        selection.region_edge_polyline(geo, "t_branch")
    with pytest.raises(ValueError, match="disconnected"):
        selection.region_edge_polyline(geo, "disconnected_open")
    with pytest.raises(ValueError, match="disconnected"):
        selection.region_edge_polyline(mixed_geo, "loop_plus_seg")

    # Degenerate self-loop and zero-length chain errors.
    self_loop = Geometry.polygons(pts[:2], [], point_ids=pids[:2]).replace(
        edge={"point": np.array([[0, 0]], dtype=np.uint32), "region/bad": np.array([True])}
    )
    with pytest.raises(ValueError, match="self-loop"):
        selection.region_edge_polyline(self_loop, "bad")

    zero_len = Geometry.polygons([[0, 0, 0], [0, 0, 0]], [], point_ids=[1, 2]).replace(
        edge={"point": np.array([[0, 1]], dtype=np.uint32), "region/zero": np.array([True])}
    )
    with pytest.raises(ValueError, match="zero total length"):
        selection.region_edge_polyline(zero_len, "zero")


def test_region_edge_polyline_duplicate_ids_missing_ids_and_malformed_points() -> None:
    pts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    # Duplicate point IDs across seam copies: row-index tie-breaker keeps ordering deterministic.
    dup_ids = np.array([42, 42, 42, 42], dtype=np.uint64)
    edges_a = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.uint32)
    edges_b = np.array([[3, 2], [0, 3], [2, 1], [1, 0]], dtype=np.uint32)
    loop_a = Geometry.polygons(pts, [[0, 1, 2, 3]], 4, point_ids=dup_ids).replace(
        edge={"point": edges_a, "region/loop": np.ones(4, dtype=bool)}
    )
    loop_b = Geometry.polygons(pts, [[0, 1, 2, 3]], 4, point_ids=dup_ids).replace(
        edge={"point": edges_b, "region/loop": np.ones(4, dtype=bool)}
    )
    poly_a, closed_a = selection.region_edge_polyline(loop_a, "loop")
    poly_b, closed_b = selection.region_edge_polyline(loop_b, "loop")
    assert closed_a is True
    assert closed_b is True
    np.testing.assert_array_equal(poly_a, poly_b)
    np.testing.assert_allclose(poly_a, pts)

    # Missing point["id"] falls back cleanly to 0..N-1.
    no_id = Geometry(
        point={"position": pts},
        edge={"point": np.array([[2, 1], [1, 0]], dtype=np.uint32), "region/open": np.array([True, True])},
    )
    poly_no_id, closed_no_id = selection.region_edge_polyline(no_id, "open")
    assert closed_no_id is False
    np.testing.assert_allclose(poly_no_id, pts[:3])

    # Missing point["position"], wrong position shape, and mismatched point["id"] length raise clear errors.
    no_pos = Geometry(
        point={"id": np.arange(3, dtype=np.uint64)},
        edge={"point": np.array([[0, 1]], dtype=np.uint32), "region/r": np.array([True])},
    )
    with pytest.raises(ValueError, match="missing point\\['position'\\]"):
        selection.region_edge_polyline(no_pos, "r")

    bad_pos = Geometry(
        point={"position": np.zeros((3, 2), dtype=np.float32)},
        edge={"point": np.array([[0, 1]], dtype=np.uint32), "region/r": np.array([True])},
    )
    with pytest.raises(ValueError, match="shape \\(N, 3\\)"):
        selection.region_edge_polyline(bad_pos, "r")

    bad_id_len = Geometry(
        point={"position": pts, "id": np.arange(2, dtype=np.uint64)},
        edge={"point": np.array([[0, 1]], dtype=np.uint32), "region/r": np.array([True])},
    )
    with pytest.raises(ValueError, match="does not match point\\['position'\\] length"):
        selection.region_edge_polyline(bad_id_len, "r")


def test_region_face_mask_strips_prefix_by_default_and_rejects_empty() -> None:
    pts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    geo = Geometry.polygons(pts, [[0, 1, 2], [0, 2, 3]], 3, point_ids=[10, 20, 30, 40]).replace(
        face={"region/front": np.array([True, False])}
    )

    np.testing.assert_array_equal(selection.region_face_mask(geo, "front"), [True, False])
    np.testing.assert_array_equal(selection.region_face_mask(geo, "region/front"), [True, False])
    np.testing.assert_array_equal(
        selection.region_triangles(geo, "region/front"),
        selection.region_triangles(geo, "front"),
    )
    np.testing.assert_array_equal(
        selection.region_point_mask(geo, "region/front"),
        selection.region_point_mask(geo, "front"),
    )

    # Explicit strip_prefix=False preserves strict unprefixed lookup.
    with pytest.raises(ValueError, match="no region 'region/front'"):
        selection.region_face_mask(geo, "region/front", strip_prefix=False)

    for bad in ("", "region/"):
        with pytest.raises(ValueError, match="non-empty region name"):
            selection.region_face_mask(geo, bad)


def test_lookup_ids_reports_geometry_id_space_context() -> None:
    table = np.array([100, 105, 110, 125], dtype=np.uint64)
    with pytest.raises(
        ValueError,
        match=r"unknown point ID\(s\): \[999\] \(geometry has 4 IDs, range \[100\.\.125\]\)",
    ):
        selection.lookup_ids(table, [999], label="point")

    empty = np.array([], dtype=np.uint64)
    with pytest.raises(
        ValueError,
        match=r"unknown point ID\(s\): \[42\] \(geometry has 0 IDs\)",
    ):
        selection.lookup_ids(empty, [42], label="point")


def test_point_ids_allow_face_regions_ambiguity_and_order_guard() -> None:
    pts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    geo = Geometry.polygons(pts, [[0, 1, 2], [0, 2, 3]], 3, point_ids=[10, 20, 30, 40], face_ids=[1, 2]).replace(
        face={
            "region/front": np.array([True, False]),
            "region/empty": np.array([False, False]),
        },
        edge={
            "point": np.array([[0, 1], [1, 2]], dtype=np.uint32),
            "region/edge_a": np.array([True, False]),
        },
        whole={"landmarks": {"tip": {"face": 2, "triangle": 0, "barycentric": [0.0, 0.0, 1.0]}}},
    )

    # Default allow_face_regions=False preserves existing face-region refusal.
    with pytest.raises(ValueError, match="names faces, and points are needed"):
        selection.point_ids(geo, "front")

    # allow_face_regions=True resolves face regions (bare and prefixed), edge lines, landmarks, and mixed lists.
    assert selection.point_ids(geo, "front", allow_face_regions=True) == [10, 20, 30]
    assert selection.point_ids(geo, "region/front", allow_face_regions=True) == [10, 20, 30]
    assert selection.point_ids(geo, ["edge_a", "tip", "front"], allow_face_regions=True) == [10, 20, 40, 30]

    # Empty face region raises actionable error.
    with pytest.raises(ValueError, match="face region 'empty' has no vertices"):
        selection.point_ids(geo, "empty", allow_face_regions=True)

    # Typo lists available lines, landmarks, and face regions with did_you_mean.
    with pytest.raises(
        ValueError,
        match=r"no line, landmark, or face region 'frnt'; did you mean 'front'\?.*lines:.*landmarks:.*regions:",
    ):
        selection.point_ids(geo, "frnt", allow_face_regions=True)
    with pytest.raises(ValueError, match=r"did you mean 'front'\?"):
        selection.point_ids(geo, "region/frnt", allow_face_regions=True)

    # Bool mixed with names raises TypeError for both point_ids and face_ids.
    with pytest.raises(TypeError, match="integer IDs or names"):
        selection.point_ids(geo, ["front", True], allow_face_regions=True)
    with pytest.raises(TypeError, match="integer IDs or region names"):
        selection.face_ids(geo, ["front", True])

    # Cross-namespace ambiguities are caught cleanly.
    mark_and_face = geo.replace(whole={"landmarks": {"front": {"face": 1, "triangle": 0, "barycentric": [1, 0, 0]}}})
    with pytest.raises(ValueError, match=r"both a landmark and a face region; 'region/front' is the face region"):
        selection.point_ids(mark_and_face, "front", allow_face_regions=True)
    assert selection.point_ids(mark_and_face, "region/front", allow_face_regions=True) == [10, 20, 30]

    line_and_face = geo.replace(edge={"point": np.array([[0, 1]], dtype=np.uint32), "region/front": np.array([True])})
    with pytest.raises(ValueError, match=r"both a line \(edge region\) and a face region"):
        selection.point_ids(line_and_face, "front", allow_face_regions=True)

    all_three = line_and_face.replace(
        whole={"landmarks": {"front": {"face": 1, "triangle": 0, "barycentric": [1, 0, 0]}}}
    )
    with pytest.raises(ValueError, match="matches a landmark, a line, and a face region"):
        selection.point_ids(all_three, "front", allow_face_regions=True)

    # point_ids_of broadcasts uniform values and rejects non-uniform or wrong-length uniform values.
    ids, weights = selection.point_ids_of(geo, "front", 0.5, label="w", allow_face_regions=True)
    assert ids == [10, 20, 30]
    np.testing.assert_array_equal(weights, [0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="does not say in which order"):
        selection.point_ids_of(geo, "front", [0.1, 0.5, 0.9], label="w", allow_face_regions=True)
    for bad_uniform in ([], [0.5, 0.5], [0.5, 0.5, 0.5, 0.5]):
        with pytest.raises(ValueError, match=r"expected 1 value or 3 values"):
            selection.point_ids_of(geo, "front", bad_uniform, label="w", allow_face_regions=True)


def _named_square() -> Geometry:
    return Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        [[0, 1, 2], [0, 2, 3]],
        point_ids=[9, 2, 2**64 - 1, 4],
        face_ids=[50, 60],
    ).replace(
        face={"region/lower": [True, False], "region/upper": [False, True]},
        edge={"point": [[0, 1], [3, 2]], "region/rim": [True, True], "region/bottom": [True, False]},
        whole={"landmarks": {"tip": {"face": 60, "triangle": 0, "barycentric": [0, 0, 1]}}},
    )


def test_nested_selectors_obey_face_region_permission() -> None:
    g = _named_square()
    expr = {"exclude": [{"intersect": ["lower", "bottom"]}]}
    with pytest.raises(ValueError, match="'lower' names faces, and points are needed"):
        selection.point_ids(g, expr, allow_face_regions=False)
    with pytest.raises(ValueError, match="'lower' names faces, and points are needed"):
        selection.point_ids_of(g, expr, 0.5, label="ids")
    expected = [2**64 - 1, 4]
    assert selection.point_ids(g, expr, allow_face_regions=True) == expected
    ids, weights = selection.point_ids_of(g, expr, 0.5, label="ids", allow_face_regions=True)
    assert ids == expected
    np.testing.assert_array_equal(weights, [0.5, 0.5])


def test_set_algebra_on_points_faces_and_undirected_edges() -> None:
    g = _named_square()
    high = (1 << 64) - 1
    assert selection.point_ids(g, {"exclude": ["bottom", "tip"]}) == [high]
    union = {"union": ["lower", "tip", 2], "exclude": [np.uint64(high)]}
    assert selection.point_ids(g, union, allow_face_regions=True) == [9, 2, 4]
    intersection = {"intersect": ["region/upper", "lower"], "exclude": [9]}
    assert selection.point_ids(g, intersection, allow_face_regions=True) == [high]
    nested = {"intersect": [{"union": ["bottom", "tip"]}, {"exclude": [[2, high]]}]}
    assert selection.point_ids(g, nested) == [9, 4]
    assert selection.point_ids(g, {"intersect": ["bottom", "tip"]}) == []
    assert selection.point_ids(g, {"exclude": ["rim"]}) == []
    assert selection.face_ids(g, {"union": ["upper", 50], "exclude": ["lower"]}) == [60]
    assert selection.edge_ids(g, {"intersect": ["rim", [2, 9]]}) == [[2, 9]]
    assert selection.edge_ids(g, {"exclude": ["rim"]}) == [[2, high], [4, 9], [9, high]]
    assert selection.edge_ids(g, {"union": ["bottom"], "exclude": [[9, 2]]}) == []
    ids, weights = selection.point_ids_of(g, nested, 0.5, label="ids")
    assert ids == [9, 4]
    np.testing.assert_array_equal(weights, [0.5, 0.5])
    split = g.replace(point={"id": [9, 2, 9, 4]})
    dense, _ = selection.resolve_point_weights(split, ids={"exclude": [2, 4]})
    np.testing.assert_array_equal(dense, [1, 0, 1, 0])


@pytest.mark.parametrize(
    "expression",
    [
        {},
        {"unknown": ["tip"]},
        {"exclude": "tip"},
        {"union": []},
        {"intersect": None},
        {"union": ["tip"], "exclude": []},
        {"union": ["tip"], "intersect": ["upper"]},
        {"exclude": [None]},
        {"union": [[]]},
        {"union": [{"exclude": ["missing"]}]},
        {"union": [2, True]},
        {"exclude": [np.bool_(0)]},
        {"exclude": [[2, False]]},
        {"intersect": [1.5]},
        {"intersect": [np.inf]},
        {"exclude": [np.nan]},
        {"exclude": [-1]},
        {"union": [2**64]},
        {"union": [123]},
    ],
)
def test_selector_refuses_invalid_operands(expression: object) -> None:
    with pytest.raises((TypeError, ValueError), match="ids"):
        selection.point_ids(_named_square(), expression)


def test_selector_refuses_cycles_and_bad_face_and_edge_operands() -> None:
    g = _named_square()
    cycle: dict[str, object] = {}
    cycle["exclude"] = [cycle]
    with pytest.raises(ValueError, match="cyclic"):
        selection.point_ids(g, cycle)
    with pytest.raises(TypeError, match="faces"):
        selection.face_ids(g, {"exclude": [True]})
    with pytest.raises(TypeError, match="edges"):
        selection.edge_ids(g, {"union": [[2, True]]})


def test_is_selector_check_selector_and_region_name() -> None:
    assert selection.is_selector({"union": ["a"]}) is True
    assert selection.is_selector({"exclude": [1], "extra": 2}) is True
    assert selection.is_selector({}) is False
    assert selection.is_selector({"order": ["a"], "controls": {"a": [0, 0, 0]}}) is False
    assert selection.is_selector({"point_id": 1}) is False
    assert selection.is_selector("a") is False

    selection.check_selector({"union": ["a", "region/b", 1, [2, 3]], "exclude": [{"intersect": ["c", 4]}]}, label="sel")
    cycle: dict[str, object] = {}
    cycle["union"] = [cycle]
    bad_selectors: tuple[dict[str, object], ...] = (
        {},
        {"unknown": ["a"]},
        {"union": ["a"], "intersect": ["b"]},
        {"union": []},
        {"exclude": "a"},
        {"union": [""]},
        {"union": ["region/"]},
        {"union": [" a "]},
        {"union": [True]},
        {"union": [[1, False]]},
        {"union": [-1]},
        {"union": [2**64]},
        {"union": [1.5]},
        {"union": [[]]},
        cycle,
    )
    for bad in bad_selectors:
        with pytest.raises((TypeError, ValueError), match="sel"):
            selection.check_selector(bad, label="sel")

    # edge_pairs=True enforces length-2 uint64 pairs for non-str/non-mapping operands.
    selection.check_selector(
        {"union": ["a", [10, 20]], "exclude": [{"intersect": ["b", [30, 40]]}]}, label="ep", edge_pairs=True
    )
    for bad_edge_sel in (
        {"union": [10, 20]},
        {"union": [[1, 2, 3]]},
        {"union": [[1]]},
        {"exclude": [[1, -2]]},
        {"exclude": [[1, True]]},
    ):
        with pytest.raises((TypeError, ValueError), match="ep"):
            selection.check_selector(bad_edge_sel, label="ep", edge_pairs=True)

    assert selection.region_name("cheek") == "cheek"
    assert selection.region_name("region/cheek") == "cheek"
    with pytest.raises(TypeError, match="my_reg must be a str"):
        selection.region_name(123, label="my_reg")  # type: ignore[arg-type]
    for empty in ("", "   ", "region/", "region/  "):
        with pytest.raises(ValueError, match="my_reg must be a non-empty region name"):
            selection.region_name(empty, label="my_reg")


def test_single_point_id_and_selector_chain_ids() -> None:
    g = _named_square()
    high = (1 << 64) - 1
    assert selection.single_point_id(g, 9) == 9
    assert selection.single_point_id(g, np.uint64(high)) == high
    assert selection.single_point_id(g, "tip") == 4
    assert selection.single_point_id(g, {"intersect": ["lower", "upper"], "exclude": [9]}, allow_face_regions=True) == (
        high
    )
    assert selection.single_point_id(g, {"exclude": ["bottom", "tip"]}) == high

    with pytest.raises(ValueError, match=r"pt: 'bottom' resolved to 2 points, expected 1 \(first IDs: \[9, 2\]\)"):
        selection.single_point_id(g, "bottom", label="pt")
    with pytest.raises(ValueError, match=r"pt: \{'intersect': \['bottom', 'tip'\]\} resolved to 0 points, expected 1$"):
        selection.single_point_id(g, {"intersect": ["bottom", "tip"]}, label="pt")
    with pytest.raises(ValueError, match="names faces"):
        selection.single_point_id(g, {"intersect": ["lower", "upper"]}, allow_face_regions=False)
    for bad_type in (True, np.bool_(0), 1.5, [9], None):
        with pytest.raises(TypeError, match="pt"):
            selection.single_point_id(g, bad_type, label="pt")
    with pytest.raises(ValueError, match="pt"):
        selection.single_point_id(g, -1, label="pt")

    # chain_ids with edge Selector: open chain, closed loop, empty, branched, disconnected.
    ring_geo = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]],
        [[0, 1, 2, 3]],
        4,
        point_ids=[10, 20, 30, 40, 50],
    ).replace(
        edge={
            "point": np.array([[0, 1], [1, 2], [2, 3], [3, 0], [1, 4]], dtype=np.uint32),
            "region/half_a": [True, True, False, False, False],
            "region/half_b": [False, False, True, True, False],
            "region/spur": [False, False, False, False, True],
        }
    )
    closed_ids, is_closed = selection.chain_ids(ring_geo, {"union": ["half_a", "half_b"]}, label="loop")
    assert is_closed is True
    assert closed_ids == [10, 20, 30, 40]
    open_ids, is_open = selection.chain_ids(
        ring_geo, {"union": ["half_a", "half_b"], "exclude": [[40, 10]]}, label="open"
    )
    assert is_open is False
    assert open_ids == [10, 20, 30, 40]
    with pytest.raises(ValueError, match="empty: selector matched no edges"):
        selection.chain_ids(ring_geo, {"intersect": ["half_a", "half_b"]}, label="empty")
    with pytest.raises(ValueError, match="branched"):
        selection.chain_ids(ring_geo, {"union": ["half_a", "spur"]}, label="branch")
    with pytest.raises(ValueError, match="disconnected"):
        selection.chain_ids(ring_geo, {"union": ["half_b", "spur"]}, label="disc")


def _tube(rows: int = 6) -> Geometry:
    """An open tube of square rings, with lines on the second and the last."""
    points = [[x, y, z] for y in range(rows) for x, z in ((0, 0), (1, 0), (1, 1), (0, 1))]
    faces = [
        [4 * y + k, 4 * y + (k + 1) % 4, 4 * y + 4 + (k + 1) % 4, 4 * y + 4 + k]
        for y in range(rows - 1)
        for k in range(4)
    ]
    g = Geometry.polygons(points, faces, 4)
    for name, y in (("low", 1), ("high", rows - 1)):
        g, _ = mesh.tag_region(g, name, line=[4 * y + k for k in range(4)], closed=True)
    return g


def test_a_row_is_counted_from_a_line_toward_another() -> None:
    g = _tube()
    row = {"beside": "low", "rows": 2, "toward": "high"}
    ids, closed = selection.chain_ids(g, row)
    assert closed
    assert sorted(ids) == [12, 13, 14, 15]
    assert sorted(selection.point_ids(g, row)) == sorted(ids)
    named, report = mesh.tag_region(g, "middle", line=row)
    assert report["edges"] == 4
    assert sorted(selection.point_ids(named, "middle")) == sorted(ids)
    with pytest.raises(ValueError, match=r"row 5 from 'low' toward 'high'.*take 4 or fewer"):
        selection.chain_ids(g, row | {"rows": 7})
    with pytest.raises(ValueError, match="whole number"):
        selection.chain_ids(g, row | {"rows": 0})
    with pytest.raises(ValueError, match="a row takes"):
        selection.chain_ids(g, {"beside": "low", "rows": 1})
    open_line, _ = mesh.tag_region(g, "side", line=[4, 8, 12])
    with pytest.raises(ValueError, match="all the way round"):
        selection.chain_ids(open_line, row | {"beside": "side"})
