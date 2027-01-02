import itertools
import json
import multiprocessing
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import kata
from kata.algorithms import mesh, rig, simulate, skin, source, surface
from kata.core.algorithm import registered
from kata.core.value import Data, Geometry, Skeleton
from tests.core import toy


def test_influence_limits_follow_the_weight_format() -> None:
    for step in ("skin_fit", "skin_compress", "transfer_weights"):
        assert kata.spec(step)["parameters"]["limit"]["range"] == "[1, 4]"
    assert kata.spec("bind_chains")["parameters"]["max_influences"]["range"] == ">= 1"
    assert kata.spec("smooth_weights")["parameters"]["limit"]["range"] == ">= 1"
    with pytest.raises(ValueError, match=r"limit.*skin_compress.*\[1, 4\].*got 5"):
        skin.skin_compress(weighted(), limit=5)
    with pytest.raises(ValueError, match=r"transform_iterations.*fit_bone_transforms.*2147483647"):
        skin.fit_bone_transforms(sheet(), skeleton(), joints=["tip"], transform_iterations=2**31)


def test_skin_fit_checks_strain_fields_before_running_the_solver() -> None:
    assert registered("skin_fit").spec["schemas"]["SkinBending"]["normal_weight"]["range"] == ">= 0"
    strain = {"length_m": 0.1, "ceiling_m": 0.1, "target": 1, "ratio": (1, 1), "passes": [1]}
    settings: dict[str, Any] = {"strain": {**strain, "bending": {"length_m": 0.1, "normal_weight": -1}}}
    with pytest.raises(ValueError, match=r"strain.bending.normal_weight.*skin_fit.*>= 0"):
        skin.skin_fit(sheet(), skeleton(), joints=["tip"], **settings)


def test_corrective_cutoff_retains_the_precision_of_the_supplied_scalar() -> None:
    s = skeleton()
    g = Geometry.polygons([[0, 0, 0]], []).replace(point={"skin_joint": [[0]], "skin_weight": [[1.0]]})
    sample = skin.skin_sample(g.replace(point={"position": [[0, 0, 0.01]]}), s)
    out, report = skin.skin_correctives(g, s, lift=sample, threshold_m=np.float64(0.0100000001))
    assert report["active_points"]["lift"] == 0
    np.testing.assert_array_equal(out.point["morph/lift"], [[0, 0, 0]])
    _, equal = skin.skin_correctives(g, s, lift=sample, threshold_m=np.float32(0.01))
    assert equal["active_points"]["lift"] == 1


@pytest.mark.gpu
def test_skin_fit_accepts_a_range_of_strain_passes() -> None:
    g, s = weighted(), skeleton()
    strain: skin.SkinStrain = {
        "length_m": 0.02,
        "ceiling_m": 0.04,
        "target": 1,
        "ratio": (0.75, 1.25),
        "passes": range(1, 3),
    }
    _, report = skin.skin_fit(g, s, joints=s.names, strain=strain, bind=skin.skin_sample(g, s))
    assert report["sweeps"] == 3


def sheet() -> Geometry:
    return Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 2], [1, 3, 2]], point_ids=[40, 10, 20, 80]
    ).replace(face={"region/right": [False, True]})


def skeleton() -> Skeleton:
    result: Skeleton = rig.append_chains(chains=[[("root", [0, 0, 0]), ("tip", [1, 0, 0])]])
    return result


def weighted() -> Geometry:
    return sheet().replace(point={"skin_joint": [[0], [0], [1], [1]], "skin_weight": [[1.0]] * 4})


def test_projection_and_transfer_keep_original_triangle_numbers() -> None:
    g = weighted()
    hit = skin.closest_points(g, [[0, 0, 1]], region="right")
    assert hit["triangle"].tolist() == [1]
    np.testing.assert_allclose(hit["point"], [[0.5, 0.5, 0]])
    assert np.isnan(hit["signed_distance"]).all()
    transferred, report = skin.transfer_weights(sheet(), g, region="right", limit=1)
    assert report["max_dropped_weight"] == pytest.approx(0.5)
    np.testing.assert_array_equal(transferred.point["skin_joint"][:, 0], [0, 0, 1, 1])
    np.testing.assert_allclose(transferred.point["skin_weight"][:, 0], 1)


def test_closest_points_tell_the_sides_of_an_open_surface() -> None:
    # A ridge of two walls, whose points along the ridge are double, as at a texture seam.
    ridge = Geometry.polygons(
        [[-1, 0, -1], [0, 0, 0], [0, 2, 0], [-1, 2, -1], [0, 0, 0], [1, 0, -1], [1, 2, -1], [0, 2, 0]],
        [[0, 1, 2, 3], [4, 5, 6, 7]],
        4,
    )
    points = np.array([[0, 1, 0.5], [0, 1, -0.5], [0.5, 1, 0.5], [2, 1, -2], [0, 3, 0.5]])
    found = skin.closest_points(ridge, points)
    np.testing.assert_allclose(
        found["signed_distance"], [0.5, -np.sqrt(0.125), np.sqrt(0.5), np.nan, np.nan], atol=1e-6
    )
    np.testing.assert_allclose(found["distance"][3:], [np.sqrt(2), np.sqrt(1.25)], atol=1e-6)


def test_faces_on_one_another_that_face_both_ways_have_no_side() -> None:
    at = [[x, y, 0.1 * x * y] for y in range(4) for x in range(4)]
    quads = np.array([[i, i + 1, i + 5, i + 4] for i in (0, 1, 2, 4, 5, 6, 8, 9, 10)])
    points = np.array([[1.4, 1.6, 1.0], [2.3, 2.6, -1.0], [9, 1, 0]])

    def sides(faces: Any, size: int = 4) -> Any:  # noqa: ANN401
        found = skin.closest_points(Geometry.polygons(at, faces, size), points)
        return np.sign(found["signed_distance"])

    triangles = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    for faces, size in ((quads, 4), (triangles, 3)):
        np.testing.assert_array_equal(sides(faces, size), [1, -1, np.nan])
        # The same faces twice are one surface, and with the back of each the two sides are alike.
        np.testing.assert_array_equal(sides(np.concatenate([faces, faces]), size), [1, -1, np.nan])
        np.testing.assert_array_equal(sides(np.concatenate([faces, faces[:, ::-1]]), size), [np.nan] * 3)
        # Only where they lie on one another.
        np.testing.assert_array_equal(sides(np.concatenate([faces, faces[-1:, ::-1]]), size), [1, np.nan, np.nan])


def test_paint_stable_ids_and_tie_order() -> None:
    rows = Data([{"point": 10, "weights": {"tip": 3, "root": 3}}]).value
    g = weighted()
    painted = skin.skin_paint(g, skeleton(), rows=rows)
    np.testing.assert_array_equal(painted.point["skin_joint"][1], [0, 1])
    np.testing.assert_allclose(painted.point["skin_weight"][1], [0.5, 0.5])
    assert g.point["skin_weight"].shape == (4, 1)
    for bad in (rows + rows, [{"point": 0, "weights": {"tip": 1}}], [{"point": 10, "weights": {"tip": -1}}]):
        with pytest.raises(ValueError, match="point"):
            skin.skin_paint(g, skeleton(), rows=bad)


def test_sample_explicit_matrices_and_rest() -> None:
    g = sheet()
    s = skeleton()
    sample = skin.skin_sample(g, s, rest=s)
    np.testing.assert_allclose(sample.arrays["matrices"], np.tile(np.eye(4), (2, 1, 1)))
    solved = Data(arrays={"id": g.point["id"][::-1], "position": g.point["position"][::-1]})
    explicit = skin.skin_sample(solved, matrices={"tip": np.eye(4), "root": np.eye(4)}, importance=[1, 2, 3, 4])
    np.testing.assert_array_equal(explicit.arrays["id"], [80, 20, 10, 40])
    with pytest.raises(ValueError, match="matrices"):
        skin.skin_sample(g, s, matrices={})
    with pytest.raises(ValueError, match="pose"):
        skin.pose_skin(g, s, pose=Data({}), morphs={})


@pytest.mark.gpu
def test_pose_applies_morph_before_turn_and_bakes_directions() -> None:
    s = skeleton()
    posed = rig.pose_skeleton(s, turns={"root": {"axis": [0, 0, 1], "degrees": 90}})
    g = weighted().replace(
        point={"morph/lift": [[1, 0, 0]] * 4, "outline_normal": [[1, 0, 0]] * 4},
        corner={"normal": [[1, 0, 0]] * 6, "shading_normal": [[1, 0, 0]] * 6},
    )
    pose = Data({"morphs": [{"slot": "a", "morph": "lift", "weight": 2}, {"slot": "b", "morph": "lift", "weight": 3}]})
    out = skin.pose_skin(g, posed, pose=pose, part="a", bake=True)
    np.testing.assert_allclose(out.point["position"][0], [0, 2, 0], atol=1e-6)
    for column in (
        out.point["outline_normal"],
        out.corner["normal"],
        out.corner["shading_normal"],
        out.point["morph/lift"],
    ):
        np.testing.assert_allclose(column, np.tile([0, 1, 0], (len(column), 1)), atol=1e-6)
    unchanged = skin.pose_skin(g, posed, rest=posed)
    np.testing.assert_allclose(unchanged.point["position"], g.point["position"], atol=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not os.environ.get("VK_ADD_DRIVER_FILES"), reason="Requires Pixi's Lavapipe driver")
def test_pose_skin_on_lavapipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The compute device is cached for the life of the process.
    monkeypatch.setenv("VK_DRIVER_FILES", os.environ["VK_ADD_DRIVER_FILES"])
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    process = multiprocessing.get_context("spawn").Process(
        target=test_pose_applies_morph_before_turn_and_bakes_directions
    )
    process.start()
    process.join()
    assert process.exitcode == 0


@pytest.mark.parametrize("bad", [-0.01, 1.0, 1.1, np.nan, np.inf, -np.inf, False, True, np.False_])
def test_compress_rejects_invalid_min_weight(bad: float) -> None:
    with pytest.raises(TypeError if isinstance(bad, bool | np.bool_) else ValueError, match="min_weight"):
        skin.skin_compress(weighted(), min_weight=bad)


@pytest.mark.gpu
def test_compress_keeps_a_split_sheet_closed_when_posed() -> None:
    left = [0.3, 0.25, 0.2, 0.126, 0.124]
    right = [0.3, 0.25, 0.2, 0.124, 0.126]
    g = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        [[0, 1, 2], [3, 5, 4]],
    ).replace(
        point={"skin_joint": [[0, 1, 2, 3, 4]] * 6, "skin_weight": [left] * 3 + [right] * 3},
        corner={"uv": [[0, 0], [0.4, 0], [0, 1], [1, 0], [1, 1], [0.6, 1]]},
    )
    rest = rig.append_chains(chains=[[(str(i), [i, 0, 0])] for i in range(5)])
    posed = rig.pose_skeleton(rest, transforms={"3": {"move": [0, 0, 1]}, "4": {"move": [0, 0, -1]}})

    def max_gap(geometry: Geometry) -> float:
        points = skin.pose_skin(geometry, posed).point["position"]
        return float(np.linalg.norm(points[1:3] - points[3:5], axis=1).max())

    separate, report = skin.skin_compress(g, weld_seams=False)
    assert max_gap(separate) > 0.01
    assert report["seam_groups_welded"] == report["seam_vertices_welded"] == 0

    welded, report = skin.skin_compress(g)
    assert max_gap(welded) == 0.0
    for name in ("skin_joint", "skin_weight"):
        assert welded.point[name][1:3].tobytes() == welded.point[name][3:5].tobytes()
        np.testing.assert_array_equal(welded.point[name][[0, 5]], separate.point[name][[0, 5]])
    np.testing.assert_array_equal(welded.point["skin_joint"][1], [0, 1, 2, 3])
    np.testing.assert_array_equal(welded.corner["uv"], g.corner["uv"])
    assert report["seam_groups_welded"] == 2
    assert report["seam_vertices_welded"] == 4
    np.testing.assert_allclose(report["mass"], 1, atol=1e-6)
    np.testing.assert_allclose(report["dropped"], [0.124, 0.124, 0.124, 0.126, 0.126, 0.124])


def closed_mouth(*, cut_lips: bool) -> tuple[Geometry, list[tuple[str, int, int]]]:
    """Two lips that touch along y = 0 and go on into the mouth, and the name (lip, row, column) of each point.

    A seam runs down the middle of the upper lip. With `cut_lips` one also runs along the line where the lips meet, and
    parts each lip from its inside. The copies of a point differ a little in weight.
    """
    profile = [(2.0, 0.0), (1.0, 0.0), (0.0, 0.3), (0.3, -1.0), (0.5, -2.0)]
    line, middle, columns = 2, 2, 5
    copies: dict[tuple[str, int, int, bool, bool], int] = {}
    faces = []
    for lip in ("upper", "lower"):
        for row, column in itertools.product(range(len(profile) - 1), range(columns - 1)):
            face = [
                copies.setdefault(
                    (
                        lip,
                        r,
                        c,
                        lip == "upper" and c == middle and column >= middle,
                        cut_lips and r == line and row >= line,
                    ),
                    len(copies),
                )
                for r, c in ((row, column), (row + 1, column), (row + 1, column + 1), (row, column + 1))
            ]
            faces.append(face if lip == "upper" else face[::-1])
    names = [key[:3] for key in copies]
    side = {"upper": 1.0, "lower": -1.0}
    jaw = [
        (0.1 if lip == "upper" else 0.13 + 0.4 * min(column, columns - 1 - column)) + 0.004 * (right + inside)
        for lip, _, column, right, inside in copies
    ]
    lips = Geometry.polygons([[c, side[lip] * profile[r][0], profile[r][1]] for lip, r, c in names], faces, 4)
    weights = [[1 - share, share] for share in jaw]
    return lips.replace(point={"skin_joint": [[0, 1]] * len(names), "skin_weight": weights}), names


@pytest.mark.gpu
@pytest.mark.parametrize("cut_lips", [False, True])
def test_compress_closes_seams_and_leaves_closed_lips_apart(*, cut_lips: bool) -> None:
    lips, names = closed_mouth(cut_lips=cut_lips)
    packed, report = skin.skin_compress(lips)

    def jaw(g: Geometry) -> dict[tuple[str, int, int], list[float]]:
        found: dict[tuple[str, int, int], list[float]] = {}
        for name, share in zip(names, (g.point["skin_weight"] * (g.point["skin_joint"] == 1)).sum(1), strict=True):
            found.setdefault(name, []).append(float(share))
        return found

    before, after = jaw(lips), jaw(packed)
    assert max(map(np.ptp, before.values())) > 0.003
    for name, shares in after.items():
        assert len(set(shares)) == 1
        assert min(before[name]) - 1e-6 <= shares[0] <= max(before[name]) + 1e-6
    copied = [len(shares) for shares in before.values() if len(shares) > 1]
    assert (report["seam_groups_welded"], report["seam_vertices_welded"]) == (len(copied), sum(copied))


def limb_and_flat_lips() -> tuple[Geometry, Skeleton, dict[str, NDArray[np.int64]]]:
    """A limb with a seam down its length and beside it two flat
    lips that meet with their borders, the lower one ever more on the jaw from the corners to the middle. Then the rows
    of the points on the seam and on the borders of the lips, one side after the other."""
    rest: Skeleton = rig.append_chains(chains=[[("head", [0, 0, 0]), ("jaw", [1, 0, 0])]])
    around, rings, columns = 12, 21, 9
    angle = 2 * np.pi * np.arange(around + 1) / around
    along = np.repeat(np.linspace(0, 2, rings), around + 1)
    limb = np.stack([along, np.tile(0.2 * np.cos(angle), rings), np.tile(0.2 * np.sin(angle), rings)], axis=1)
    limb_jaw = np.clip((along - 0.9 + 0.3 * np.tile(np.sin(angle), rings)) / 0.2, 0, 1)
    across = np.linspace(-1, 1, columns)
    lips = np.array([[x, 2 + side * h, 0] for side in (1, -1) for h in (0, 0.5) for x in across])
    lips_jaw = np.concatenate([np.zeros(2 * columns), np.tile(1 - np.abs(across), 2)])

    def grid(first: int, rows: int, width: int, *, flip: bool = False) -> list[list[int]]:
        quads = [
            [first + r * width + c for r, c in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
            for i, j in itertools.product(range(rows - 1), range(width - 1))
        ]
        return [quad[::-1] for quad in quads] if flip else quads

    start = len(limb)
    faces = [
        *grid(0, rings, around + 1),
        *grid(start, 2, columns, flip=True),
        *grid(start + 2 * columns, 2, columns),
    ]
    jaw = np.concatenate([limb_jaw, lips_jaw])
    both = Geometry.polygons(np.concatenate([limb, lips]), faces, 4).replace(
        point={"skin_joint": [[0, 1]] * len(jaw), "skin_weight": np.stack([1 - jaw, jaw], axis=1)},
        whole={"joints": rest.names},
    )
    rows = np.arange(start).reshape(rings, -1)
    border = start + np.arange(columns)
    return both, rest, {"seam": rows[:, [0, -1]].T.ravel(), "lips": np.concatenate([border, border + 2 * columns])}


def opened_seam_and_flat_lips() -> tuple[Geometry, Skeleton, dict[str, NDArray[np.int64]]]:
    both, rest, rows = limb_and_flat_lips()
    smoothed, _ = skin.smooth_weights(both, rest, ids=np.arange(rows["lips"].min()), iterations=10, weld_seams=False)
    return smoothed, rest, rows


def jaw_share(g: Geometry, rows: NDArray[np.int64]) -> NDArray[np.float64]:
    """What two sides of a border have on the jaw, one row for each side."""
    share = (np.asarray(g.point["skin_weight"], float) * (np.asarray(g.point["skin_joint"]) == 1)).sum(1)
    return np.asarray(share[rows].reshape(2, -1))


@pytest.mark.parametrize("iterations", [1, 10, 30])
def test_smooth_weights_keeps_a_split_cylinder_closed_and_lips_apart(iterations: int) -> None:
    g, rest, rows = limb_and_flat_lips()
    seam, lips = rows["seam"], rows["lips"]
    smoothed, report = skin.smooth_weights(g, rest, iterations=iterations)
    assert np.ptp(jaw_share(smoothed, seam), axis=0).max() == 0
    assert np.max(np.abs(jaw_share(smoothed, seam) - jaw_share(g, seam))) > 0
    assert np.ptp(jaw_share(smoothed, lips), axis=0).max() > 0.25
    assert set(report["seams_undecided"]) == set(lips.reshape(2, -1)[:, 1:-1].flat)
    assert "weld_seams" in report["warnings"][0]
    np.testing.assert_array_equal(smoothed.corner["point"], g.corner["point"])
    np.testing.assert_array_equal(smoothed.point["id"], g.point["id"])


def test_smoothing_counts_each_polygon_neighbor_once_across_a_cut() -> None:
    g = Geometry.polygons(
        [[x, y, 0] for x in (0, 1, 1, 2) for y in (0, 1)],
        [[0, 2, 3, 1], [4, 6, 7, 5]],
        4,
        point_ids=list(range(10, 18)),
    ).replace(
        point={"skin_joint": [[0]] * 6 + [[1]] * 2, "skin_weight": [[1.0]] * 8},
        corner={"uv": np.arange(16).reshape(8, 2) / 16},
    )
    s = skeleton()
    out, report = skin.smooth_weights(g, s, ids=[12, 13, 14, 15], iterations=1, relax=1)
    # One neighbor to either side and one along the cut. No diagonal and no second copy of the latter.
    np.testing.assert_allclose(out.point["skin_weight"][2:6, 1], 1 / 3)
    np.testing.assert_array_equal(out.corner["uv"], g.corner["uv"])
    assert report["smoothed_points"] == report["seam_vertices_welded"] == 4
    assert report["seam_groups_welded"] == 2
    assert report["max_weight_delta"] == pytest.approx(1 / 3)
    held, report = skin.smooth_weights(g, s, ids=[14, 15])
    np.testing.assert_array_equal(held.point["skin_weight"], g.point["skin_weight"])
    np.testing.assert_array_equal(held.point["skin_joint"], g.point["skin_joint"])
    assert report["smoothed_points"] == 0
    _, report = skin.smooth_weights(g, s, weld_seams=[12, 13])
    assert report["seams_undecided"] == [12, 13, 14, 15]
    assert "only one side" in report["warnings"][0]


def test_smoothing_takes_the_same_seam_selection_as_compression() -> None:
    g, rest, rows = opened_seam_and_flat_lips()
    seam, lips = rows["seam"], rows["lips"]
    split, _ = skin.smooth_weights(g, rest, weld_seams=False)
    assert np.ptp(jaw_share(split, seam), axis=0).max() > 0.2
    for selection in (seam.tolist(), {"exclude": lips.tolist()}):
        fixed, report = skin.smooth_weights(g, rest, weld_seams=selection)
        assert np.ptp(jaw_share(fixed, seam), axis=0).max() == 0
        np.testing.assert_array_equal(jaw_share(fixed, lips), jaw_share(split, lips))
        assert report["seams_undecided"] == []
    joined, _ = skin.smooth_weights(g, rest, weld_seams=True)
    assert np.ptp(jaw_share(joined, lips), axis=0).max() == 0


@pytest.mark.parametrize("cut_lips", [False, True])
def test_smoothing_shares_the_cuts_through_each_lip_but_not_the_mouth(*, cut_lips: bool) -> None:
    lips, names = closed_mouth(cut_lips=cut_lips)
    out, _ = skin.smooth_weights(lips, skeleton(), iterations=10)
    shares = (out.point["skin_weight"] * (out.point["skin_joint"] == 1)).sum(1)
    for name in set(names):
        assert np.ptp([v for key, v in zip(names, shares, strict=True) if key == name]) == 0
    assert shares[names.index(("lower", 2, 2))] - shares[names.index(("upper", 2, 2))] > 0.2


@pytest.mark.parametrize("cut_lips", [False, True])
@pytest.mark.parametrize("smooth_iters", [0, 3])
def test_geodesic_binding_cannot_walk_across_closed_lips(smooth_iters: int, *, cut_lips: bool) -> None:
    g, names = closed_mouth(cut_lips=cut_lips)
    rest = rig.append_chains(
        chains=[
            [("root", [0, 0, 0])],
            [("top", [0, 1, 0]), ("top_end", [4, 1, 0])],
            [("low", [0, -1, 0]), ("low_end", [4, -1, 0])],
        ]
    )
    bound, _ = skin.bind_chains(
        g,
        rest,
        chains=[["top", "top_end"], ["low", "low_end"]],
        root_joint="root",
        metric="geodesic",
        root_blend_m=0,
        falloff_m=1.2,
        smooth_iters=smooth_iters,
    )
    low = (bound.point["skin_weight"] * (bound.point["skin_joint"] == rest.names.index("low"))).sum(1)
    np.testing.assert_array_equal(low, [lip == "lower" for lip, _, _ in names])


@pytest.mark.gpu
def test_compress_asks_when_a_border_can_be_a_seam_or_a_mouth() -> None:
    g, _, rows = opened_seam_and_flat_lips()
    given = {name: jaw_share(g, at) for name, at in rows.items()}
    assert np.abs(np.diff(given["seam"], axis=0)).max() > 0.2
    assert np.abs(np.diff(given["lips"], axis=0)).max() == 1

    # Nobody said what they are, so both stay as they are, and the report asks.
    out, report = skin.skin_compress(g)
    for name, at in rows.items():
        np.testing.assert_allclose(jaw_share(out, at), given[name], atol=0.005)
    assert "near (0, 2000, 0) mm" in report["warnings"][0]
    assert set(report["seams_undecided"]) < {*rows["seam"].tolist(), *rows["lips"].tolist()}

    for told in (rows["seam"].tolist(), {"exclude": rows["lips"].tolist()}):
        out, report = skin.skin_compress(g, weld_seams=told)
        assert np.ptp(jaw_share(out, rows["seam"]), axis=0).max() == 0
        np.testing.assert_allclose(jaw_share(out, rows["lips"]), given["lips"], atol=1e-6)
        assert report["seams_undecided"] == []
        assert report["warnings"] == []

    out, report = skin.skin_compress(g, weld_seams=True)
    assert all(np.ptp(jaw_share(out, at), axis=0).max() == 0 for at in rows.values())
    assert report["warnings"] == []
    out, report = skin.skin_compress(g, weld_seams=False)
    assert report["seam_vertices_welded"] == 0
    assert report["warnings"] == []

    one_side = rows["seam"][: len(rows["seam"]) // 2].tolist()
    _, report = skin.skin_compress(g, weld_seams=one_side)
    assert "only one side" in report["warnings"][0]


@pytest.mark.gpu
def test_compress_takes_the_name_of_the_lips_and_tells_of_points_without_weights() -> None:
    g, _, rows = opened_seam_and_flat_lips()
    lips = rows["lips"].reshape(2, -1)
    line = np.concatenate([np.stack([side[:-1], side[1:]], axis=1) for side in lips])
    named = g.replace(edge={"point": line, "region/lips": np.ones(len(line), bool)})
    out, report = skin.skin_compress(named, weld_seams={"exclude": ["lips"]})
    assert np.ptp(jaw_share(out, rows["seam"]), axis=0).max() == 0
    np.testing.assert_allclose(jaw_share(out, rows["lips"]), jaw_share(g, rows["lips"]), atol=1e-6)
    assert report["warnings"] == []

    weights = np.array(g.point["skin_weight"])
    weights[lips] = 0
    assert not set(skin.skin_compress(g.replace(point={"skin_weight": weights}))[1]["seams_undecided"]) & {*lips.flat}
    weights[lips[0]] = [1, 0]
    _, report = skin.skin_compress(g.replace(point={"skin_weight": weights}))
    assert {*lips.flat} <= set(report["seams_undecided"])
    assert "by 100%" in report["warnings"][0]


@pytest.mark.gpu
def test_compress_leaves_flat_lips_apart_that_follow_other_joints() -> None:
    lips = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, -1, 0], [1, 0, 0]], [[0, 1, 2], [3, 4, 5]]
    ).replace(
        point={"skin_joint": [[0]] * 3 + [[1]] * 3, "skin_weight": np.ones((6, 1))},
        whole={"skin_joints": ["head", "jaw"]},
    )
    out, report = skin.skin_compress(lips, limit=2)
    assert report["seam_vertices_welded"] == 0
    assert report["seams_undecided"] == [0, 1, 3, 5]
    np.testing.assert_array_equal(out.point["skin_joint"][:, 0], [0] * 3 + [1] * 3)


@pytest.mark.gpu
def test_compress_prunes_by_share_before_normalizing() -> None:
    g = sheet().replace(
        point={
            "skin_joint": [[2, 3, 3, 0]] * 4,
            "skin_weight": [[0.93, 0.03, 0.03, 0.01], [93, 3, 3, 1]] * 2,
        }
    )
    packed, report = skin.skin_compress(g, min_weight=0.05)
    np.testing.assert_array_equal(packed.point["skin_joint"], [[2, 3, 0, 0]] * 4)
    np.testing.assert_allclose(packed.point["skin_weight"], [[93 / 99, 6 / 99, 0, 0]] * 4, atol=1e-7)
    np.testing.assert_allclose(report["mass"], [1, 100] * 2)
    np.testing.assert_allclose(report["dropped"], [0.01, 1] * 2)
    assert report["seam_groups_welded"] == report["seam_vertices_welded"] == 0


@pytest.mark.gpu
def test_compress_and_measure_wide_duplicate_rows() -> None:
    g = sheet().replace(point={"skin_joint": [[0, 1, 1, 1, 1]] * 4, "skin_weight": [[0.4, 0.15, 0.15, 0.15, 0.15]] * 4})
    packed, report = skin.skin_compress(g, limit=1)
    assert report["pose_errors"] == []
    np.testing.assert_array_equal(packed.point["skin_joint"][:, 0], 1)
    np.testing.assert_allclose(report["dropped"], 0.4)
    posed = rig.pose_skeleton(skeleton(), transforms={"tip": {"move": [0, 0, 1]}})
    _, report = skin.skin_compress(g, limit=1, lift=posed)
    assert report["pose_errors"][0]["max_m"] == pytest.approx(0.4)


@pytest.mark.gpu
def test_fit_correct_and_report_reordered_solver_rows() -> None:
    g = weighted()
    s = skeleton()
    posed = rig.pose_skeleton(s, transforms={"tip": {"move": [0, 0, 1]}})
    target = g.point["position"] + np.array([0, 0.1, 1])
    data = Data(arrays={"id": g.point["id"][::-1], "position": target[::-1]})
    sample = skin.skin_sample(data, posed, importance=[1, 2, 3, 4])
    fitted, _ = skin.skin_fit(g, s, joints=["tip"], region="right", lift=sample)
    assert fitted.whole["joints"] == s.names
    np.testing.assert_array_equal(fitted.point["skin_joint"][:, 0], [0, 1, 1, 1])
    corrected, _ = skin.skin_correctives(fitted, s, lift=sample)
    actual = skin.pose_skin(corrected, posed, morphs={"lift": 1})
    np.testing.assert_allclose(actual.point["position"], target, atol=1e-6)
    report = skin.skin_report(g, actual, data)
    np.testing.assert_allclose(report["error_m"], 0, atol=1e-6)
    np.testing.assert_allclose(report["stretch"], 1, atol=1e-6)
    assert report["bends"]["edge_point_ids"] == [[10, 20]]


@pytest.mark.gpu
@pytest.mark.solver
def test_solved_sheet_sample_feeds_fit_and_correctives() -> None:
    g = simulate.soften(sheet(), material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0})
    solved, _ = simulate.soft_solve(bodies={"sheet": {"fixed": [40, 10, 20]}}, iterations=50, tolerance_n=1e-6, sheet=g)
    s = skeleton()
    sample = skin.skin_sample(solved["sheet"], s)
    fitted, _ = skin.skin_fit(g, s, joints=["root"], load=sample)
    corrected, _ = skin.skin_correctives(fitted, s, load=sample)
    actual = skin.pose_skin(corrected, s, morphs={"load": 1})
    np.testing.assert_allclose(actual.point["position"], sample.arrays["position"], atol=1e-6)


@pytest.mark.gpu
def test_sample_slot_recomputes_both_consumers(tmp_path: Path) -> None:
    library = kata.Library(tmp_path)
    mesh = library.add("sheet", sheet(), kind="geometry", **toy.ABOUT)
    c = kata.Character(library).apply(source.load, "mesh", id="load", value=mesh)
    c = c.apply(rig.append_chains, "rig", id="build", chains=[[("root", [0, 0, 0])]])
    c = c.apply(skin.skin_sample, "sample", id="sample", target="mesh", skeleton="rig")
    c = c.apply(skin.skin_fit, "mesh", id="fit", skeleton="rig", joints=["root"], lift="sample")
    c = c.apply(skin.skin_correctives, "mesh", id="correct", skeleton="rig", lift="sample")
    c = c.apply(skin.pose_skin, "mesh", id="pose", skeleton="rig", morphs={"lift": 1})
    assert c.steps[-1].previous == {"geometry": "mesh"}
    assert skin.pose_skin.live == {"skeleton"}
    revised = c.revise("sample", importance=[2, 1, 1, 1])
    assert {"sample", "fit", "correct"} <= set(revised.receipt.recomputed)


@pytest.mark.gpu
def test_bend_wraps_across_angle_cut_and_excludes_region_boundary() -> None:
    def fold(degrees: float) -> np.ndarray:
        angle = np.radians(degrees)
        return np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -np.cos(angle), -np.sin(angle)]])

    rest = fold(179)
    g = Geometry.polygons(rest, [[0, 1, 2], [3, 1, 0]], point_ids=[8, 9, 10, 11]).replace(
        face={"region/one": [True, False]}
    )
    bends = skin.skin_report(g, fold(-179), rest)["bends"]
    assert bends["edge_point_ids"] == [[8, 9]]
    assert bends["reference_deg"] == pytest.approx([179])
    assert bends["delta_deg"] == pytest.approx([2], abs=1e-4)
    assert skin.skin_report(g, g, g, region="one")["bends"]["faces"] == []
    flat = rest.copy()
    flat[3] = flat[0]
    assert skin.skin_report(g, flat, g)["bends"]["delta_deg"] == [None]


@pytest.mark.gpu
def test_importance_changes_only_selected_points_and_correctives_ignore_it() -> None:
    g = sheet()
    s = skeleton()
    posed = rig.pose_skeleton(s, transforms={"tip": {"move": [0, 0, 1]}})
    lifted = g.replace(point={"position": g.point["position"] + [0, 0, 1]})
    hold = skin.skin_sample(g, posed)
    lift = skin.skin_sample(lifted, posed, importance=[3, 1, 1, 1])
    fitted, _ = skin.skin_fit(g, s, joints=s.names, hold=hold, lift=lift)
    actual = skin.pose_skin(fitted, posed)
    np.testing.assert_allclose(actual.point["position"][:, 2], [0.75, 0.5, 0.5, 0.5], atol=1e-6)
    corrected, _ = skin.skin_correctives(fitted, s, lift=lift, mask=[1, 0, 1, 0])
    np.testing.assert_allclose(corrected.point["morph/lift"][:, 2], [0.25, 0, 0.5, 0], atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("bake", [False, True])
def test_blended_normals_stay_unit_across_uv_seam(*, bake: bool) -> None:
    uv = [[0, 0], [1, 0], [0, 1], [0, 0], [1, 1], [0, 1]]
    g = sheet().replace(
        point={"skin_joint": [[0, 1]] * 4, "skin_weight": [[0.5, 0.5]] * 4, "outline_normal": [[1, 0, 0]] * 4},
        corner={"normal": [[1, 0, 0]] * 6, "shading_normal": [[1, 0, 0]] * 6, "uv": uv},
    )
    posed = rig.pose_skeleton(skeleton(), turns={"tip": {"axis": [0, 0, 1], "degrees": 90}})
    out = skin.pose_skin(g, posed, bake=bake)
    np.testing.assert_array_equal(out.corner["uv"], g.corner["uv"])
    np.testing.assert_array_equal(out.corner["point"], g.corner["point"])
    np.testing.assert_array_equal(out.point["id"], g.point["id"])
    for normals in (out.corner["normal"], out.corner["shading_normal"], out.point["outline_normal"]):
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(normals[:, 0], normals[:, 1], atol=1e-6)


def test_shading_normal_standard_transfer_and_pose_rigid() -> None:
    from kata.core import packing, standard  # noqa: PLC0415
    from kata.geometry import transfer  # noqa: PLC0415

    spec = standard.attribute(standard.GEOMETRY["corner"], "shading_normal")
    assert {
        "type": "float32",
        "width": 3,
        "transfer": "linear",
        "unit": True,
        "transform": "normal",
    }.items() <= spec.items()

    g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
        corner={"shading_normal": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    )
    packed = packing.from_geometry(g)
    assert packed["attributes"]["shading_normal"]["level"] == "corner"
    assert packed["attributes"]["shading_normal"]["carry"] == "linear"
    rebuilt = packing.to_geometry(packed, g.whole)
    np.testing.assert_array_equal(rebuilt.corner["shading_normal"], g.corner["shading_normal"])

    stencil = {
        "positions": g.point["position"],
        "corner_points": [0, 1, 2],
        "face_sizes": [3],
        "point_ids": g.point["id"],
        "face_ids": g.face["id"],
        "face_parents": [[0]],
        "point_sources": {"offsets": [0, 1, 2, 3], "indices": [0, 1, 2], "weights": [1.0, 1.0, 1.0]},
        "corner_sources": {"offsets": [0, 2, 3, 4], "indices": [0, 1, 1, 2], "weights": [0.5, 0.5, 1.0, 1.0]},
        "point_origins": [[0], [1], [2]],
        "new_region": None,
    }
    carried, dropped = transfer.apply(g, stencil)
    assert dropped == []
    inv_s2 = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(
        carried.corner["shading_normal"], [[inv_s2, inv_s2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], atol=1e-6
    )

    posed = rig.pose_skeleton(skeleton(), turns={"root": {"axis": [0, 0, 1], "degrees": 90}})
    rigid = rig.pose_rigid(g, posed, joint="root")
    np.testing.assert_allclose(rigid.corner["shading_normal"], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-6)


def test_sample_affine_row_allows_one_float32_epsilon() -> None:
    matrix = np.eye(4, dtype=np.float32)
    eps = np.finfo(np.float32).eps
    matrix[3, 3] += eps
    sample = skin.skin_sample(sheet(), matrices={"root": matrix})
    np.testing.assert_array_equal(sample.arrays["matrices"][0], matrix)
    matrix[3, 3] += eps
    with pytest.raises(ValueError, match="affine"):
        skin.skin_sample(sheet(), matrices={"root": matrix})


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_sample_rejects_nonfinite_matrix_and_importance(bad: float) -> None:
    matrix = np.eye(4)
    matrix[0, 3] = bad
    with pytest.raises(ValueError, match="matrices"):
        skin.skin_sample(sheet(), matrices={"root": matrix})
    with pytest.raises(ValueError, match="importance"):
        skin.skin_sample(sheet(), skeleton(), importance=[1, 1, bad, 1])


def test_empty_paint_preserves_unskinned_geometry_and_indices_must_fit_uint16() -> None:
    g = sheet()
    assert skin.skin_paint(g, rows=[]) is g
    for index in (-1, 65536):
        with pytest.raises(ValueError, match="joint"):
            skin.skin_paint(g, rows=[{"point": 40, "weights": {str(index): 1}}])
    all_rows = [{"point": int(pid), "weights": {"65535": 1}} for pid in g.point["id"]]
    painted = skin.skin_paint(g, rows=all_rows)
    assert int(painted.point["skin_joint"][0, 0]) == 65535


def test_skin_paint_and_transfer_write_whole_joints_for_seam_check() -> None:
    s = skeleton()
    lower = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]],
        [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
        4,
    )
    upper = Geometry.polygons(
        [[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1], [0, 2, 0], [1, 2, 0], [1, 2, 1], [0, 2, 1]],
        [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
        4,
    )
    rows = [{"point": i, "weights": {"root": 1.0}} for i in range(8)]
    painted = skin.skin_paint(lower, s, rows=rows)
    assert painted.whole["joints"] == s.names
    transferred, _ = skin.transfer_weights(upper, painted)
    assert transferred.whole["joints"] == s.names
    seam = mesh.seam_check(painted, transferred)
    assert seam["skin"] is not None
    assert seam["skin"]["matched"] is True
    assert seam["compatible"] is True


def test_transfer_clears_stale_joints_and_partial_writes_reject_palette_mismatch() -> None:
    s = skeleton()
    stale = sheet().replace(
        point={"skin_joint": [[0]] * 4, "skin_weight": [[1.0]] * 4},
        whole={"joints": ("stale",)},
    )
    unpaletted_source = weighted()
    transferred, _ = skin.transfer_weights(stale, unpaletted_source)
    assert "joints" not in transferred.whole

    with pytest.raises(ValueError, match="different joint palette"):
        skin.skin_paint(stale, s, rows=[{"point": 40, "weights": {"root": 1.0}}])

    all_rows = [{"point": int(pid), "weights": {"root": 1.0}} for pid in stale.point["id"]]
    repainted = skin.skin_paint(stale, s, rows=all_rows)
    assert repainted.whole["joints"] == s.names

    sample = skin.skin_sample(stale, s)
    with pytest.raises(ValueError, match="different joint palette"):
        skin.skin_fit(stale, s, joints=["root"], region="right", lift=sample)


def _two_block_geometry() -> Geometry:
    pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [3.0, 1.0, 0.0],
        [2.0, 1.0, 0.0],
        [2.0, 0.0, 1.0],
        [3.0, 0.0, 1.0],
        [3.0, 1.0, 1.0],
        [2.0, 1.0, 1.0],
    ]
    cube = [
        [0, 1, 2],
        [0, 2, 3],
        [4, 6, 5],
        [4, 7, 6],
        [0, 4, 5],
        [0, 5, 1],
        [2, 6, 7],
        [2, 7, 3],
        [0, 3, 7],
        [0, 7, 4],
        [1, 5, 6],
        [1, 6, 2],
    ]
    tris = cube + [[a + 8, b + 8, c + 8] for a, b, c in cube]
    return Geometry.polygons(pts, tris)


def _rigid_z(degrees: float, tx: float, ty: float, tz: float) -> np.ndarray:
    rad = np.radians(degrees)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array(
        [[c, -s, 0.0, tx], [s, c, 0.0, ty], [0.0, 0.0, 1.0, tz], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def test_fit_bone_transforms_cold_start_and_fit_weights_false() -> None:
    chain = [("root", [0, 0, 0]), ("primary", [0.5, 0.5, 0.5]), ("helper", [2.5, 0.5, 0.5])]
    s: Skeleton = rig.append_chains(chains=[chain])
    s = rig.append_chains(s, parent="root", chains=[[("unused", [0, 2, 0])]])
    # Initial skin puts 100% weight on primary; helper starts with zero weight.
    g = _two_block_geometry().replace(
        point={
            "skin_joint": np.full((16, 1), 1, dtype=np.uint16),
            "skin_weight": np.ones((16, 1), dtype=np.float32),
        },
        whole={"joints": list(s.names)},
    )
    rest_pts = g.point["position"]

    def make_sample(m_primary: np.ndarray, m_helper: np.ndarray, importance: np.ndarray | None = None) -> Data:
        target = np.empty_like(rest_pts)
        target[:8] = rest_pts[:8] @ m_primary[:3, :3].T + m_primary[:3, 3]
        target[8:] = rest_pts[8:] @ m_helper[:3, :3].T + m_helper[:3, 3]
        mats = {
            "root": np.eye(4, dtype=np.float32),
            "primary": m_primary,
            "helper": m_primary,
            "unused": np.eye(4, dtype=np.float32),
        }
        result: Data = skin.skin_sample(g.replace(point={"position": target}), matrices=mats, importance=importance)
        return result

    primary_a = _rigid_z(20.0, 0.05, 0.0, 0.0)
    helper_a = _rigid_z(-35.0, 0.0, 0.25, 0.15)
    primary_b = _rigid_z(-15.0, -0.05, 0.1, 0.0)
    helper_b = _rigid_z(30.0, 0.1, -0.2, 0.25)
    imp = np.ones(16, dtype=np.float32)
    sample_a = make_sample(primary_a, helper_a, importance=imp)
    sample_b = make_sample(primary_b, helper_b)

    with pytest.raises(ValueError, match="zero skin weight"):
        skin.fit_bone_transforms(g, s, joints=["helper"], fit_weights=False, pose_a=sample_a)

    outputs, report = skin.fit_bone_transforms(g, s, joints=["helper"], pose_a=sample_a, pose_b=sample_b)
    assert report["fitted_joints"] == ["helper"]
    assert report["seeded_joints"] == ["helper"]
    assert report["rmse_m"] < 1e-4
    assert report["rmse_m"] < report["initial_rmse_m"] * 0.05
    assert set(report["per_sample_rmse_m"]) == {"pose_a", "pose_b"}
    assert set(report["per_sample_max_m"]) == {"pose_a", "pose_b"}
    assert "helper" in report["local_transforms"]["pose_a"]

    fitted_geo = outputs["geometry"]
    fitted_a = outputs["pose_a"]
    assert isinstance(fitted_geo, Geometry)
    assert isinstance(fitted_a, Data)
    assert fitted_geo.whole["joints"] == s.names
    assert fitted_a.value["fitted_joints"] == ("helper",)
    assert "importance" in fitted_a.arrays
    np.testing.assert_allclose(fitted_a.arrays["matrices"][1], primary_a, atol=1e-6)
    np.testing.assert_allclose(fitted_a.arrays["matrices"][3], np.eye(4), atol=1e-6)

    # Transform-only refit (fit_weights=False) preserves weights bit-for-bit.
    true_j = np.array([[1]] * 8 + [[2]] * 8, dtype=np.uint16)
    true_w = np.ones((16, 1), dtype=np.float32)
    weighted_geo = g.replace(point={"skin_joint": true_j, "skin_weight": true_w})
    out_t, rep_t = skin.fit_bone_transforms(
        weighted_geo, s, joints=["helper"], fit_weights=False, pose_a=sample_a, pose_b=sample_b
    )
    geo_t = out_t["geometry"]
    assert isinstance(geo_t, Geometry)
    assert rep_t["rmse_m"] < 1e-5
    assert rep_t["seeded_joints"] == []
    np.testing.assert_array_equal(geo_t.point["skin_joint"], true_j)
    np.testing.assert_array_equal(geo_t.point["skin_weight"], true_w)


def test_fit_bone_transforms_region_preserves_outer_vertices_bit_for_bit() -> None:
    # A 4-column quad strip split into triangles: x in {0, 1, 2, 3, 4}, y in {0, 1}.
    pts = [[float(x), float(y), 0.0] for x in range(5) for y in range(2)]
    tris = []
    region_right = []
    for col in range(4):
        i0, i1, i2, i3 = 2 * col, 2 * col + 1, 2 * (col + 1), 2 * (col + 1) + 1
        tris.extend([[i0, i2, i3], [i0, i3, i1]])
        region_right.extend([col == 3, col == 3])
    chain = [("root", [0, 0.5, 0]), ("primary", [2, 0.5, 0]), ("helper", [3.5, 0.5, 0])]
    s: Skeleton = rig.append_chains(chains=[chain])
    orig_j = np.tile([0, 1], (10, 1)).astype(np.uint16)
    orig_w = np.tile([0.37, 0.63], (10, 1)).astype(np.float32)
    g = Geometry.polygons(pts, tris).replace(
        point={"skin_joint": orig_j, "skin_weight": orig_w},
        face={"region/right": region_right},
        whole={"joints": list(s.names)},
    )
    # Move only the right-most column (verts 6, 7, 8, 9) by a rigid transform.
    m_help = _rigid_z(25.0, 0.0, 0.2, 0.1)
    target = g.point["position"].copy()
    target[6:] = target[6:] @ m_help[:3, :3].T + m_help[:3, 3]
    sample = skin.skin_sample(g.replace(point={"position": target}), s)

    outputs, report = skin.fit_bone_transforms(g, s, joints=["helper"], region="right", pose=sample)
    updated = outputs["geometry"]
    assert isinstance(updated, Geometry)
    assert report["seeded_joints"] == ["helper"]
    # Outer vertices (indices 0..5, including 1-ring boundary 4, 5) are untouched bit-for-bit.
    np.testing.assert_array_equal(updated.point["skin_joint"][:6, :2], orig_j[:6])
    np.testing.assert_array_equal(updated.point["skin_weight"][:6, :2], orig_w[:6])
    if updated.point["skin_weight"].shape[1] > 2:
        np.testing.assert_array_equal(updated.point["skin_weight"][:6, 2:], 0.0)

    stale = g.replace(whole={"joints": ("stale",)})
    with pytest.raises(ValueError, match="different joint palette"):
        skin.fit_bone_transforms(stale, s, joints=["helper"], region="right", pose=sample)


def test_fit_bone_transforms_seeds_multiple_colocated_zero_weight_bones() -> None:
    s: Skeleton = rig.append_chains(chains=[[("root", [0, 0, 0]), ("primary", [0.5, 0.5, 0.5])]])
    for name in ("h1", "h2", "h3"):
        s = rig.append_chains(s, parent="primary", chains=[[(name, [2.5, 0.5, 0.5])]])
    g = _two_block_geometry().replace(
        point={
            "skin_joint": np.full((16, 1), 1, dtype=np.uint16),
            "skin_weight": np.ones((16, 1), dtype=np.float32),
        },
        whole={"joints": list(s.names)},
    )
    sample = skin.skin_sample(g, s)
    outputs, report = skin.fit_bone_transforms(g, s, joints=["h1", "h2", "h3"], iterations=2, rest=sample)
    fitted_geo = outputs["geometry"]
    assert isinstance(fitted_geo, Geometry)
    assert report["seeded_joints"] == ["h1", "h2", "h3"]
    assert report["rmse_m"] < 1e-5
    np.testing.assert_allclose(fitted_geo.point["skin_weight"].sum(axis=1), 1.0, atol=1e-5)


@pytest.mark.gpu
def test_fit_bone_transforms_round_trips_through_pose_skeleton_and_pose_skin() -> None:
    chain = [("root", [0, 0, 0]), ("primary", [0.5, 0.5, 0.5]), ("helper", [2.5, 0.5, 0.5])]
    s: Skeleton = rig.append_chains(chains=[chain])
    g = _two_block_geometry().replace(
        point={
            "skin_joint": np.full((16, 1), 1, dtype=np.uint16),
            "skin_weight": np.ones((16, 1), dtype=np.float32),
        },
        whole={"joints": list(s.names)},
    )
    primary_m = _rigid_z(15.0, 0.1, 0.0, 0.0)
    helper_m = _rigid_z(-30.0, 0.0, 0.3, 0.1)
    target = g.point["position"].copy()
    target[:8] = target[:8] @ primary_m[:3, :3].T + primary_m[:3, 3]
    target[8:] = target[8:] @ helper_m[:3, :3].T + helper_m[:3, 3]
    sample = skin.skin_sample(
        g.replace(point={"position": target}),
        matrices={"root": np.eye(4, dtype=np.float32), "primary": primary_m, "helper": primary_m},
    )
    outputs, report = skin.fit_bone_transforms(g, s, joints=["helper"], lift=sample)
    assert report["rmse_m"] < 1e-4
    fitted_geo = outputs["geometry"]
    fitted_sample = outputs["lift"]
    assert isinstance(fitted_geo, Geometry)
    assert isinstance(fitted_sample, Data)
    posed_rig = rig.pose_skeleton(s, sample=fitted_sample)
    skinned = skin.pose_skin(fitted_geo, posed_rig)
    np.testing.assert_allclose(skinned.point["position"], target, atol=1e-4)


@pytest.mark.gpu
def test_skin_correctives_stacked_base_morphs_and_threshold() -> None:
    s = skeleton()
    moved = rig.pose_skeleton(s, transforms={"tip": {"move": [0, 0, 0.5]}})
    posed = rig.pose_skeleton(moved, turns={"tip": {"axis": [0, 0, 1], "degrees": 90}})
    g = weighted().replace(
        point={"morph/base": [[0.0, 0.2, 0.0]] * 4},
        whole={"joints": list(s.names)},
    )
    target_a = skin.pose_skin(g, posed, morphs={"base": 0.5}).point["position"] + np.array(
        [[0.0, 0.0, 0.001], [0.0, 0.0, 0.001], [0.0, 0.0, 0.1], [0.0, 0.0, 0.1]],
        dtype=np.float32,
    )
    target_b = skin.pose_skin(g, posed, morphs={"base": 1.0}).point["position"] + np.array(
        [[0.05, 0.0, 0.0]] * 4,
        dtype=np.float32,
    )
    sample_a = skin.skin_sample(g.replace(point={"position": target_a}), posed)
    sample_b = skin.skin_sample(g.replace(point={"position": target_b}), posed)

    # Flat base_morphs (including numpy float32 scalar) + threshold_m zeroing small deltas.
    corr_flat, rep_flat = skin.skin_correctives(
        g, s, base_morphs={"base": np.float32(0.5)}, threshold_m=0.01, lift=sample_a
    )
    assert rep_flat["morphs"] == ["lift"]
    assert rep_flat["active_points"]["lift"] == 2
    assert rep_flat["max_delta_m"]["lift"] == pytest.approx(0.1, abs=1e-5)
    np.testing.assert_array_equal(corr_flat.point["morph/lift"][:2], 0.0)
    reconstructed = skin.pose_skin(corr_flat, posed, morphs={"base": 0.5, "lift": 1.0})
    np.testing.assert_allclose(reconstructed.point["position"][2:], target_a[2:], atol=1e-5)

    # Per-sample base_morphs under rotation prove rest-space pre-LBS stacking.
    corr_per, rep_per = skin.skin_correctives(
        g, s, base_morphs={"a": {"base": 0.5}, "b": {"base": 1.0}}, a=sample_a, b=sample_b
    )
    assert rep_per["active_points"] == {"a": 4, "b": 4}
    np.testing.assert_allclose(corr_per.point["morph/b"][2:], [[0.0, -0.05, 0.0]] * 2, atol=1e-5)
    np.testing.assert_allclose(
        skin.pose_skin(corr_per, posed, morphs={"base": 0.5, "a": 1.0}).point["position"], target_a, atol=1e-5
    )
    np.testing.assert_allclose(
        skin.pose_skin(corr_per, posed, morphs={"base": 1.0, "b": 1.0}).point["position"], target_b, atol=1e-5
    )


def test_skin_correctives_rejects_invalid_base_morphs_threshold_and_palette() -> None:
    s = skeleton()
    g = weighted().replace(point={"morph/base": [[0.0, 0.1, 0.0]] * 4}, whole={"joints": list(s.names)})
    sample = skin.skin_sample(g, s)
    with pytest.raises(ValueError, match="mix"):
        skin.skin_correctives(g, s, base_morphs={"base": 0.5, "lift": {"base": 0.5}}, lift=sample)
    with pytest.raises(ValueError, match="Unknown sample"):
        skin.skin_correctives(g, s, base_morphs={"other": {"base": 0.5}}, lift=sample)
    with pytest.raises(ValueError, match="Unknown base morph"):
        skin.skin_correctives(g, s, base_morphs={"missing": 0.5}, lift=sample)
    with pytest.raises(TypeError, match=r"base_morphs.*base.*finite real number"):
        skin.skin_correctives(g, s, base_morphs={"base": np.True_}, lift=sample)
    with pytest.raises(ValueError, match="threshold_m"):
        skin.skin_correctives(g, s, threshold_m=-0.01, lift=sample)
    stale = g.replace(whole={"joints": ("stale",)})
    with pytest.raises(ValueError, match="different joint palette"):
        skin.skin_correctives(stale, s, lift=sample)


def test_skin_paint_large_input_performance_and_unknown_joint() -> None:
    import time  # noqa: PLC0415

    n_joints = 64
    chain = [(f"j{i}", [float(i) * 0.01, 0.0, 0.0]) for i in range(n_joints)]
    s: Skeleton = rig.append_chains(chains=[chain])
    n_pts = 10_000
    pts = np.zeros((n_pts, 3), dtype=np.float32)
    ids = np.arange(1000, 1000 + n_pts, dtype=np.uint64)
    g = Geometry.polygons(pts, [], point_ids=ids)

    rows = [
        {"point": int(ids[i]), "weights": {f"j{i % n_joints}": 3.0, f"j{(i + 1) % n_joints}": 1.0}}
        for i in range(n_pts)
    ]
    t0 = time.perf_counter()
    painted = skin.skin_paint(g, s, rows=rows)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert painted.whole["joints"] == s.names
    assert painted.point["skin_joint"].shape == (n_pts, 2)
    np.testing.assert_array_equal(painted.point["skin_joint"][0], [0, 1])
    np.testing.assert_allclose(painted.point["skin_weight"][0], [0.75, 0.25])
    np.testing.assert_array_equal(painted.point["skin_joint"][63], [63, 0])
    np.testing.assert_allclose(painted.point["skin_weight"][63], [0.75, 0.25])

    with pytest.raises(ValueError, match="Unknown joint"):
        skin.skin_paint(g, s, rows=[{"point": 1000, "weights": {"missing": 1.0}}])
    with pytest.raises(ValueError, match="uint16"):
        skin.skin_paint(g, rows=[{"point": 1000, "weights": {"9999999999999999999999999999": 1.0}}])


def test_extend_joints_remaps_palette_preserves_weights_and_rejects_missing() -> None:
    s_small = skeleton()  # ("root", "tip")
    s_big: Skeleton = rig.append_chains(
        chains=[[("extra_a", [0, 1, 0]), ("tip", [1, 0, 0]), ("extra_b", [2, 0, 0]), ("root", [0, 0, 0])]]
    )
    orig_w = np.array([[0.3, 0.7], [1.0, 0.0], [0.25, 0.75], [0.0, 1.0]], dtype=np.float32)
    orig_j = np.array([[0, 1], [0, 1], [1, 0], [0, 1]], dtype=np.uint16)
    g = sheet().replace(point={"skin_joint": orig_j, "skin_weight": orig_w}, whole={"joints": s_small.names})

    extended = skin.extend_joints(g, s_big)
    assert extended.whole["joints"] == s_big.names
    # Weights are preserved bit-for-bit; weighted joint indices remap root->3, tip->1; zero-weight slots become 0.
    np.testing.assert_array_equal(extended.point["skin_weight"], orig_w)
    np.testing.assert_array_equal(extended.point["skin_joint"], [[3, 1], [3, 0], [1, 3], [0, 1]])
    # Idempotent when already matching and clean; cleans dirty zero-weight slots even when palette already matches.
    assert skin.extend_joints(extended, s_big) is extended
    dirty = extended.replace(point={"skin_joint": [[3, 1], [3, 2], [1, 3], [2, 1]]})
    cleaned_same = skin.extend_joints(dirty, s_big)
    np.testing.assert_array_equal(cleaned_same.point["skin_joint"], [[3, 1], [3, 0], [1, 3], [0, 1]])

    # Downstream regional paint succeeds on the extended palette.
    painted = skin.skin_paint(extended, s_big, rows=[{"point": 40, "weights": {"extra_a": 1.0}}])
    assert int(painted.point["skin_joint"][0, 0]) == 0

    # Active weighted joint missing from target skeleton is refused.
    s_missing: Skeleton = rig.append_chains(chains=[[("root", [0, 0, 0])]])
    with pytest.raises(ValueError, match=r"joint\(s\) \['tip'\] that are not in the skeleton"):
        skin.extend_joints(g, s_missing)

    # Dropped joint with strictly zero weight is accepted.
    g_zero_tip = sheet().replace(
        point={"skin_joint": [[0, 1]] * 4, "skin_weight": [[1.0, 0.0]] * 4},
        whole={"joints": s_small.names},
    )
    shrunk = skin.extend_joints(g_zero_tip, s_missing)
    assert shrunk.whole["joints"] == ("root",)
    np.testing.assert_array_equal(shrunk.point["skin_joint"][:, 0], 0)
    np.testing.assert_array_equal(shrunk.point["skin_weight"], g_zero_tip.point["skin_weight"])

    # Unskinned geometry receives whole["joints"]; unpaletted geometry stamps whole["joints"] after range check.
    assert skin.extend_joints(sheet(), s_big).whole["joints"] == s_big.names
    stamped = skin.extend_joints(weighted(), s_big)
    assert stamped.whole["joints"] == s_big.names
    with pytest.raises(ValueError, match="out of range"):
        skin.extend_joints(weighted(), s_missing)

    # Zero-weight slots with out-of-range joint indices are zeroed when whole["joints"] is absent.
    g_oob_zero = sheet().replace(point={"skin_joint": [[0, 99]] * 4, "skin_weight": [[1.0, 0.0]] * 4})
    cleaned = skin.extend_joints(g_oob_zero, s_missing)
    assert cleaned.whole["joints"] == ("root",)
    np.testing.assert_array_equal(cleaned.point["skin_joint"][:, 1], 0)

    # Duplicate joint names on skeleton or geometry.whole["joints"] are rejected.
    dup_skel = Skeleton(("a", "a"), s_small.joint)
    with pytest.raises(ValueError, match="unique"):
        skin.extend_joints(g, dup_skel)
    with pytest.raises(ValueError, match="unique"):
        skin.extend_joints(g.replace(whole={"joints": ("root", "root")}), s_big)


def test_extend_joints_names_every_missing_joint_and_the_steps_that_resolve_them() -> None:
    old: Skeleton = rig.append_chains(chains=[[("root", [0, 0, 0]), ("arm", [1, 0, 0]), ("hand", [2, 0, 0])]])
    new = rig.append_chains(rig.prune_joints(old, keep=["root"]), parent="root", chains=[[("twist", [1, 0, 0])]])
    g = sheet().replace(
        point={"skin_joint": [[0, 1], [1, 2], [2, 0], [0, 0]], "skin_weight": [[0.5, 0.5]] * 3 + [[1.0, 0.0]]},
        whole={"joints": old.names},
    )
    for step in (skin.extend_joints, skin.pose_skin):
        with pytest.raises(ValueError, match=r"\['arm', 'hand'\] that are not in the skeleton") as caught:
            step(g, new)
        assert "extend_joints" not in str(caught.value)
        for fix in ("rig.append_chains", "rig.retarget", "skin.skin_paint"):
            assert fix in str(caught.value)

    # Each step the message names does resolve it.
    added = rig.append_chains(new, parent="twist", chains=[[("arm", [1, 0, 0]), ("hand", [2, 0, 0])]])
    assert skin.extend_joints(g, added).whole["joints"] == added.names
    merged = rig.retarget(g, old, new)
    assert skin.extend_joints(merged, new) is merged
    renamed = rig.rename_joints(old, names={"arm": "elbow"})
    moved = rig.retarget(g, old, renamed, joints={"root": "root", "arm": "elbow", "hand": "hand"})
    np.testing.assert_array_equal(moved.point["skin_weight"].sum(axis=1), 1.0)
    assert moved.whole["joints"] == ("root", "elbow", "hand")
    rows = [{"point": int(pid), "weights": {"twist": 1.0}} for pid in g.point["id"]]
    assert skin.skin_paint(g, new, rows=rows).whole["joints"] == new.names


def test_smooth_weights_uses_original_polygon_adjacency_not_diagonals() -> None:
    s: Skeleton = rig.append_chains(chains=[[("j0", [0, 0, 0]), ("j1", [1, 0, 0]), ("j2", [2, 0, 0])]])
    # Single quad [0, 1, 2, 3]: v0 connects to v1 and v3, NOT diagonal v2.
    g = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        [[0, 1, 2, 3]],
        4,
        point_ids=[10, 20, 30, 40],
    ).replace(
        point={"skin_joint": [[0], [1], [2], [1]], "skin_weight": [[1.0]] * 4},
        whole={"joints": s.names},
    )
    out, report = skin.smooth_weights(g, s, ids=[10], iterations=1, relax=0.5, limit=4)
    assert report["smoothed_points"] == 1
    assert report["max_weight_delta"] == pytest.approx(0.5)
    # v0 averages only with polygon neighbors v1 (j1) and v3 (j1) -> 0.5*j0 + 0.5*j1, zero j2!
    np.testing.assert_array_equal(out.point["skin_joint"][0], [0, 1])
    np.testing.assert_allclose(out.point["skin_weight"][0], [0.5, 0.5])
    # Unselected vertices stay bit-for-bit locked.
    np.testing.assert_array_equal(out.point["skin_joint"][1:, 0], [1, 2, 1])
    np.testing.assert_array_equal(out.point["skin_weight"][1:, 0], [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(out.point["skin_weight"][1:, 1], [0.0, 0.0, 0.0])

    # Degenerate zero-size faces do not corrupt polygon edge adjacency.
    g_degen = Geometry(
        point={
            "id": np.arange(4, dtype=np.uint64),
            "position": g.point["position"],
            "skin_joint": g.point["skin_joint"],
            "skin_weight": g.point["skin_weight"],
        },
        corner={"point": np.array([0, 1, 2, 3], dtype=np.uint32)},
        face={"id": np.arange(3, dtype=np.uint64), "size": np.array([0, 4, 0], dtype=np.uint32)},
        whole={"joints": s.names},
    )
    out_degen, _ = skin.smooth_weights(g_degen, s, ids=[0], iterations=1, relax=0.5, limit=4)
    np.testing.assert_array_equal(out_degen.point["skin_joint"][0], [0, 1])
    np.testing.assert_allclose(out_degen.point["skin_weight"][0], [0.5, 0.5])


def test_smooth_weights_locks_boundary_enforces_limit_and_replays_cold(tmp_path: Path) -> None:
    # 4-column quad strip: vertices (x, y) for x in 0..4, y in 0..1.
    pts = [[float(x), float(y), 0.0] for x in range(5) for y in range(2)]
    quads = [[2 * c, 2 * (c + 1), 2 * (c + 1) + 1, 2 * c + 1] for c in range(4)]
    s: Skeleton = rig.append_chains(chains=[[(f"b{i}", [float(i), 0.0, 0.0]) for i in range(6)]])
    orig_j = np.array([[0, 1]] * 4 + [[2, 3]] * 2 + [[4, 5]] * 4, dtype=np.uint16)
    orig_w = np.array(
        [[0.37, 0.63]] * 4 + [[0.8, 0.2]] * 2 + [[0.19, 0.81]] * 4,
        dtype=np.float32,
    )
    g = Geometry.polygons(pts, quads, 4).replace(
        point={"skin_joint": orig_j, "skin_weight": orig_w},
        face={"region/mid": [False, True, True, False]},
        whole={"joints": s.names},
    )

    # Smooth only middle vertex column (ids 4, 5) with limit=3; boundary vertices 0..3 and 6..9 stay bit-for-bit locked.
    smoothed, report = skin.smooth_weights(g, s, ids=[4, 5], iterations=2, relax=0.5, limit=3)
    assert report["smoothed_points"] == 2
    assert report["max_dropped_weight"] > 0.0
    np.testing.assert_array_equal(smoothed.point["skin_joint"][:4, :2], orig_j[:4])
    np.testing.assert_array_equal(smoothed.point["skin_weight"][:4, :2], orig_w[:4])
    np.testing.assert_array_equal(smoothed.point["skin_weight"][:4, 2:], 0.0)
    np.testing.assert_array_equal(smoothed.point["skin_joint"][6:, :2], orig_j[6:])
    np.testing.assert_array_equal(smoothed.point["skin_weight"][6:, :2], orig_w[6:])
    np.testing.assert_array_equal(smoothed.point["skin_weight"][6:, 2:], 0.0)
    # Selected rows obey limit and sum to 1.
    for row in (4, 5):
        assert int(np.count_nonzero(smoothed.point["skin_weight"][row] > 0)) <= 3
        assert float(smoothed.point["skin_weight"][row].sum()) == pytest.approx(1.0, abs=1e-6)

    # Region smoothing locks vertices outside region faces (verts 0, 1, 8, 9) bit-for-bit.
    reg_out, reg_report = skin.smooth_weights(g, s, region="mid", iterations=3, relax=0.5, limit=4)
    assert reg_report["smoothed_points"] == 6
    for outer_row in (0, 1, 8, 9):
        np.testing.assert_array_equal(reg_out.point["skin_joint"][outer_row, :2], orig_j[outer_row])
        np.testing.assert_array_equal(reg_out.point["skin_weight"][outer_row, :2], orig_w[outer_row])
        np.testing.assert_array_equal(reg_out.point["skin_weight"][outer_row, 2:], 0.0)

    # Validation checks.
    with pytest.raises(ValueError, match="Choose ids or region"):
        skin.smooth_weights(g, s, ids=[4], region="mid")
    with pytest.raises(ValueError, match="Unknown point IDs"):
        skin.smooth_weights(g, s, ids=[999])
    with pytest.raises(ValueError, match="no region"):
        skin.smooth_weights(g, s, region="missing")
    with pytest.raises(ValueError, match="different joint palette"):
        skin.smooth_weights(g.replace(whole={"joints": ("stale",)}), s)

    # Cold replay through Character recipe with cache="none" is bit-for-bit deterministic.
    lib = kata.Library(tmp_path / "lib")
    mesh_asset = lib.add("strip", g.replace(whole={"joints": s.names[:6]}), kind="geometry", **toy.ABOUT)
    s_ext_chains = [[(f"b{i}", [float(i), 0.0, 0.0]) for i in range(6)] + [("extra", [6.0, 0.0, 0.0])]]
    c = kata.Character(lib).apply_steps(
        [
            (source.load, "mesh", {"id": "load", "value": mesh_asset}),
            (rig.append_chains, "rig", {"id": "rig", "chains": s_ext_chains}),
            (skin.extend_joints, "mesh", {"id": "extend", "skeleton": "rig"}),
            (
                skin.smooth_weights,
                "mesh",
                {"id": "smooth", "skeleton": "rig", "ids": [4, 5], "iterations": 3, "limit": 3},
            ),
        ]
    )
    saved = tmp_path / "saved"
    kata.save(c, saved, cache="none")
    replayed = kata.open(saved, lib)
    live_mesh = c["mesh"]
    cold_mesh = replayed["mesh"]
    assert isinstance(live_mesh, Geometry)
    assert isinstance(cold_mesh, Geometry)
    assert cold_mesh.whole["joints"] == live_mesh.whole["joints"]
    np.testing.assert_array_equal(cold_mesh.point["skin_joint"], live_mesh.point["skin_joint"])
    np.testing.assert_array_equal(cold_mesh.point["skin_weight"], live_mesh.point["skin_weight"])


def _curtain_fixture() -> tuple[Geometry, Skeleton, dict[str, Any]]:
    base_skel = rig.append_chains(chains=[[("root", [0.0, 1.0, 0.0]), ("anchor", [0.0, 1.5, 0.0])]])
    curves = Geometry(
        point={
            "id": np.arange(8, dtype=np.uint64),
            "position": np.array(
                [
                    [-0.03, 1.5, 0.0],
                    [-0.03, 1.35, 0.0],
                    [-0.03, 1.2, 0.0],
                    [-0.03, 1.05, 0.0],
                    [0.03, 1.5, 0.0],
                    [0.03, 1.35, 0.0],
                    [0.03, 1.2, 0.0],
                    [0.03, 1.05, 0.0],
                ],
                dtype=np.float32,
            ),
        },
        edge={"point": np.array([[0, 1], [1, 2], [2, 3], [4, 5], [5, 6], [6, 7]], dtype=np.uint32)},
    )
    rigged, _ = rig.cluster_chains(curves, base_skel, parent="anchor", chains={"curtain": {"count": 2, "joints": 4}})
    skel, table = rigged["skeleton"], rigged["chains"]
    assert isinstance(skel, Skeleton)
    assert isinstance(table, Data)
    chains = {name: list(row["joints"]) for name, row in table.value.items()}
    xs = [-0.03, 0.0, 0.03]
    ys = [1.5, 1.35, 1.2, 1.05]
    pts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float32)
    quads = [[r * 3 + c, r * 3 + c + 1, (r + 1) * 3 + c + 1, (r + 1) * 3 + c] for r in range(3) for c in range(2)]
    corners = np.array(quads, dtype=np.uint32).reshape(-1)
    n_pts, n_corners = len(pts), len(corners)
    uv = np.column_stack([(pts[corners, 0] + 0.03) / 0.06, (1.5 - pts[corners, 1]) / 0.45]).astype(np.float32)
    curtain = Geometry.polygons(
        pts,
        corners,
        4,
        point_ids=np.arange(200, 200 + n_pts, dtype=np.uint64),
        face_ids=np.arange(900, 900 + len(quads), dtype=np.uint64),
    ).replace(
        point={
            "rest": pts.copy(),
            "outline_normal": np.tile([[0.0, 0.0, 1.0]], (n_pts, 1)).astype(np.float32),
            "outline_width": np.linspace(1.0, 0.0, n_pts, dtype=np.float32),
            "morph/sway": np.tile([[0.0, 0.0, 0.02]], (n_pts, 1)).astype(np.float32),
        },
        corner={
            "uv": uv,
            "normal": np.tile([[0.0, 0.0, 1.0]], (n_corners, 1)).astype(np.float32),
            "shading_normal": np.tile([[0.0, 0.2, 0.9797959]], (n_corners, 1)).astype(np.float32),
        },
        face={"region/lower": np.array([False, False, True, True, True, True], dtype=bool)},
        whole={"materials": ("material/curtain",), "smooth_grazing": True},
    )
    return curtain, skel, {"chains": chains}


def test_bind_chains_curtain_weights_root_blend_and_attribute_conservation() -> None:
    curtain, skel, cl_rep = _curtain_fixture()
    n_pts = len(curtain.point["id"])
    bound, rep = skin.bind_chains(
        curtain,
        skel,
        chains=cl_rep["chains"],
        root_joint="anchor",
        falloff_m=0.05,
        root_blend_m=0.05,
        smooth_iters=2,
        max_influences=4,
    )
    assert rep["bound_points"] == n_pts
    assert rep["chains"] == 2
    assert rep["max_influences"] == 4

    j_arr, w_arr = bound.point["skin_joint"], bound.point["skin_weight"]
    assert j_arr.shape[1] <= 4
    assert bound.whole["joints"] == skel.names
    np.testing.assert_allclose(w_arr.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(j_arr[w_arr == 0.0] == 0)

    leaf_indices = {skel.names.index(joints[-1]) for joints in cl_rep["chains"].values()}
    assert not (set(j_arr[w_arr > 0.0].tolist()) & leaf_indices)

    anchor_idx = skel.names.index("anchor")
    root_anchor_w = np.array([w_arr[v, j_arr[v] == anchor_idx].sum() for v in (0, 1, 2)])
    tip_anchor_w = np.array([w_arr[v, j_arr[v] == anchor_idx].sum() for v in (9, 10, 11)])
    assert np.all(root_anchor_w > 0.5)
    assert np.all(tip_anchor_w < 0.05)

    left_set = {skel.names.index(n) for k, v in cl_rep["chains"].items() if k == "curtain.L" for n in v[:-1]}
    right_set = {skel.names.index(n) for k, v in cl_rep["chains"].items() if k == "curtain.R" for n in v[:-1]}
    assert sum(float(w) for j, w in zip(j_arr[7], w_arr[7], strict=True) if int(j) in left_set) > 0.2
    assert sum(float(w) for j, w in zip(j_arr[7], w_arr[7], strict=True) if int(j) in right_set) > 0.2

    for col in ("id", "rest", "outline_normal", "outline_width", "morph/sway"):
        np.testing.assert_array_equal(bound.point[col], curtain.point[col])
    for col in ("uv", "normal", "shading_normal"):
        np.testing.assert_array_equal(bound.corner[col], curtain.corner[col])
    np.testing.assert_array_equal(bound.face["size"], curtain.face["size"])
    assert bound.whole["materials"] == ("material/curtain",)
    assert bound.whole["smooth_grazing"] is True


def test_bind_chains_partial_region_and_validation() -> None:
    curtain, skel, cl_rep = _curtain_fixture()
    n_pts = len(curtain.point["id"])
    pre_bound = curtain.replace(
        point={
            "skin_joint": np.zeros((n_pts, 1), dtype=np.uint16),
            "skin_weight": np.ones((n_pts, 1), dtype=np.float32),
        },
        whole={"joints": skel.names},
    )
    partial_out, partial_rep = skin.bind_chains(
        pre_bound,
        skel,
        chains=list(cl_rep["chains"].values()),
        root_joint="anchor",
        region="lower",
    )
    assert partial_rep["bound_points"] == 9
    for v in (0, 1, 2):
        assert partial_out.point["skin_joint"][v, 0] == 0
        assert partial_out.point["skin_weight"][v, 0] == pytest.approx(1.0)
        assert np.all(partial_out.point["skin_weight"][v, 1:] == 0.0)

    with pytest.raises(ValueError, match="falloff_m"):
        skin.bind_chains(curtain, skel, chains=cl_rep["chains"], root_joint="anchor", falloff_m=0.0)
    with pytest.raises(ValueError, match="max_influences"):
        skin.bind_chains(curtain, skel, chains=cl_rep["chains"], root_joint="anchor", max_influences=0)
    with pytest.raises(ValueError, match="at least 2 joints"):
        skin.bind_chains(curtain, skel, chains=[["anchor"]], root_joint="anchor")


def test_bind_chains_fractional_masks_relax_scaling_mean_root_and_validation() -> None:
    curtain, skel, cl_rep = _curtain_fixture()
    n_pts = len(curtain.point["id"])
    anchor_idx = skel.names.index("anchor")

    # 1. Partial/fractional mask on unskinned geometry initializes inactive vertices to root_joint=1.0,
    #    blends fractional mw=0.25 with root_joint, and computes mean_root_weight from finalized active rows.
    frac_w = np.zeros(n_pts, dtype=np.float32)
    frac_w[10] = 0.25
    frac_w[11] = 1.0
    out_exact, _ = skin.bind_chains(
        curtain,
        skel,
        chains=cl_rep["chains"],
        root_joint="anchor",
        falloff_m=0.05,
        root_blend_m=0.0,
        smooth_iters=0,
        max_influences=16,
        weights=frac_w,
    )
    j_e, w_e = out_exact.point["skin_joint"], out_exact.point["skin_weight"]
    assert float(w_e[10, j_e[10] == anchor_idx].sum()) == pytest.approx(0.75, abs=1e-5)

    # With max_influences=4 truncation, renormalized anchor weight rises above 0.75 and report matches finalized rows.
    out_unskinned, rep_unskinned = skin.bind_chains(
        curtain,
        skel,
        chains=cl_rep["chains"],
        root_joint="anchor",
        falloff_m=0.05,
        root_blend_m=0.0,
        smooth_iters=0,
        max_influences=4,
        weights=frac_w,
    )
    j_u, w_u = out_unskinned.point["skin_joint"], out_unskinned.point["skin_weight"]
    assert float(w_u[10, j_u[10] == anchor_idx].sum()) > 0.75
    assert float(w_u[0, j_u[0] == anchor_idx].sum()) == pytest.approx(1.0)
    active_anchor_mean = float(np.mean([w_u[v, j_u[v] == anchor_idx].sum() for v in (10, 11)]))
    assert rep_unskinned["mean_root_weight"] == pytest.approx(active_anchor_mean, abs=1e-5)

    # 2. Tiny fractional mask mw=0.01 with existing_skin and smooth_iters=2 scales Laplacian relax by mw,
    #    keeping prior joint weight close to 1.0 rather than dragging it toward 0.6.
    pre_bound = curtain.replace(
        point={
            "skin_joint": np.zeros((n_pts, 1), dtype=np.uint16),
            "skin_weight": np.ones((n_pts, 1), dtype=np.float32),
        },
        whole={"joints": skel.names},
    )
    tiny_mask = np.ones(n_pts, dtype=np.float32)
    tiny_mask[7] = 0.01
    out_tiny, rep_tiny = skin.bind_chains(
        pre_bound,
        skel,
        chains=cl_rep["chains"],
        root_joint="anchor",
        falloff_m=0.05,
        root_blend_m=0.0,
        smooth_iters=2,
        weights=tiny_mask,
    )
    j_t, w_t = out_tiny.point["skin_joint"], out_tiny.point["skin_weight"]
    prior_root_w = float(w_t[7, j_t[7] == 0].sum())
    assert prior_root_w > 0.97
    final_anchor_mean = float(np.mean([w_t[v, j_t[v] == anchor_idx].sum() for v in range(n_pts)]))
    assert rep_tiny["mean_root_weight"] == pytest.approx(final_anchor_mean, abs=1e-5)

    # 3. Numpy scalar handling and non-finite / negative input rejection.
    np_out, _ = skin.bind_chains(
        curtain,
        skel,
        chains=cl_rep["chains"],
        root_joint="anchor",
        falloff_m=np.float32(0.05),
        root_blend_m=np.float32(0.02),
        smooth_iters=np.int64(1),
        max_influences=np.int32(4),
    )
    np.testing.assert_allclose(np_out.point["skin_weight"].sum(axis=1), 1.0, atol=1e-6)

    with pytest.raises(TypeError, match="smooth_iters"):
        skin.bind_chains(curtain, skel, chains=cl_rep["chains"], root_joint="anchor", smooth_iters=np.True_)
    bad_pos = curtain.point["position"].copy()
    bad_pos[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        skin.bind_chains(
            curtain.replace(point={"position": bad_pos}), skel, chains=cl_rep["chains"], root_joint="anchor"
        )
    bad_w = pre_bound.point["skin_weight"].copy()
    bad_w[0, 0] = -0.5
    with pytest.raises(ValueError, match="finite and >= 0"):
        skin.bind_chains(
            pre_bound.replace(point={"skin_weight": bad_w}),
            skel,
            chains=cl_rep["chains"],
            root_joint="anchor",
            region="lower",
        )


def test_bind_chains_moves_strands_by_the_table_and_no_others() -> None:
    base = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0]), ("anchor", [0.0, 1.5, 0.0])]])
    # Three strips side by side, 2 mm apart, which is far less than the falloff.
    xs = {"front": -0.003, "back": 0.0, "stay": 0.003}
    pts = [[x + side, y, 0.0] for x in xs.values() for side, y in ((0, 1.5), (0.001, 1.5), (0.001, 1.1), (0, 1.1))]
    strips = Geometry.polygons(np.array(pts, dtype=np.float32), np.arange(12), 4).replace(
        face={f"region/{name}": np.arange(3) == k for k, name in enumerate(xs)}
    )
    curves = Geometry(
        point={"id": np.arange(6), "position": [[x, y, 0.0] for x in xs.values() for y in (1.5, 1.1)]},
        edge={"point": [[0, 1], [2, 3], [4, 5]]} | {f"region/{n}": np.arange(3) == k for k, n in enumerate(xs)},
    )
    chains: dict[str, rig.ChainSpec] = {"a": {"strands": "front"}, "b": {"strands": "back"}}
    rigged, report = rig.cluster_chains(curves, base, parent="anchor", chains=chains)
    skel, table = rigged["skeleton"], rigged["chains"]
    assert isinstance(skel, Skeleton)
    assert isinstance(table, Data)
    assert report["still"] == ["stay"]

    def share(bound: Geometry, points: range, joints: set[str]) -> float:
        rows = {skel.names.index(name) for name in joints}
        weight = np.where(np.isin(bound.point["skin_joint"], list(rows)), bound.point["skin_weight"], 0)
        return float(weight[points].sum(axis=1).min())

    bound, told = skin.bind_chains(strips, skel, chains=table, root_blend_m=0.0, smooth_iters=3)
    assert told["still"] == ["stay"]
    for k, name in enumerate("ab"):
        assert share(bound, range(4 * k, 4 * k + 4), set(table.value[name]["joints"])) == pytest.approx(1.0)
    assert share(bound, range(8, 12), {"anchor"}) == 1.0

    # Plain lists of joints go by nearness alone.
    lists = {name: list(row["joints"]) for name, row in table.value.items()}
    near, _ = skin.bind_chains(strips, skel, chains=lists, root_joint="anchor", root_blend_m=0.0)
    assert share(near, range(8, 12), {"anchor"}) == 0.0
    assert share(near, range(4), set(lists["b"])) > 0.2

    # The strands of a part that has none of the names, and a missing root, are said.
    with pytest.raises(ValueError, match="this geometry has the strands"):
        skin.bind_chains(strips.replace(face={"region/front": None, "region/back": None}), skel, chains=table)
    with pytest.raises(ValueError, match="root_joint is needed"):
        skin.bind_chains(strips, skel, chains=lists)


@pytest.mark.gpu
@pytest.mark.parametrize("bake", [False, True])
def test_pose_skin_transforms_curve_normal_on_faceless_curves(*, bake: bool) -> None:
    s = skeleton()
    posed = rig.pose_skeleton(s, turns={"root": {"axis": [0, 0, 1], "degrees": 90}})
    curves = Geometry.polygons([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]], []).replace(
        point={
            "skin_joint": np.zeros((3, 1), dtype=np.uint16),
            "skin_weight": np.ones((3, 1), dtype=np.float32),
            "curve_normal": np.tile([1.0, 0.0, 0.0], (3, 1)).astype(np.float32),
        },
        edge={"point": np.array([[0, 1], [1, 2]], dtype=np.uint32)},
        whole={"joints": s.names},
    )
    out = skin.pose_skin(curves, posed, bake=bake)
    np.testing.assert_allclose(out.point["position"], [[0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 3.0, 0.0]], atol=1e-5)
    np.testing.assert_allclose(out.point["curve_normal"], [[0.0, 1.0, 0.0]] * 3, atol=1e-5)
    np.testing.assert_array_equal(out.edge["point"], curves.edge["point"])


def test_skin_paint_rejects_partial_unskinned_and_pose_skin_rejects_zero_weights() -> None:
    g = sheet()
    s = skeleton()
    with pytest.raises(ValueError, match="zero skin weight"):
        skin.skin_paint(g, s, rows=[{"point": 40, "weights": {"root": 1.0}}])

    # Manually constructed zero-weight rows must be rejected by pose_skin rather than collapsed to origin.
    zero_weighted = g.replace(
        point={
            "skin_joint": np.zeros((4, 1), dtype=np.uint16),
            "skin_weight": np.array([[1.0], [0.0], [0.0], [0.0]], dtype=np.float32),
        },
        whole={"joints": s.names},
    )
    with pytest.raises(ValueError, match="zero total skin_weight"):
        skin.pose_skin(zero_weighted, s)


@pytest.mark.gpu
def test_pose_skin_remaps_whole_joints_palette_and_mirror_roundtrip() -> None:
    # 1. Swapped joint palette ["hair", "root"] vs skeleton ("root", "hair").
    skel: Skeleton = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0]), ("hair", [0.0, 1.0, 0.0])]])
    swapped = sheet().replace(
        point={
            "skin_joint": np.array([[0], [0], [1], [1]], dtype=np.uint16),
            "skin_weight": np.ones((4, 1), dtype=np.float32),
        },
        whole={"joints": ("hair", "root")},
    )
    posed_hair = rig.pose_skeleton(skel, transforms={"hair": {"move": [0.0, 0.0, 2.0]}})
    out = skin.pose_skin(swapped, posed_hair)
    assert out.whole["joints"] == skel.names
    # Points 0, 1 are bound to "hair" (local idx 0) and must move +2 in Z; points 2, 3 are "root" and stay at Z=0.
    np.testing.assert_allclose(out.point["position"][:2, 2], [2.0, 2.0], atol=1e-5)
    np.testing.assert_allclose(out.point["position"][2:, 2], [0.0, 0.0], atol=1e-5)

    # Missing active joint in whole["joints"] raises a clear ValueError.
    missing_palette = swapped.replace(whole={"joints": ("unknown_bone", "root")})
    with pytest.raises(ValueError, match="unknown_bone"):
        skin.pose_skin(missing_palette, posed_hair)

    # 2. mesh.mirror swaps whole["joints"] from ("root", "arm_L", "arm_R") to ("root", "arm_R", "arm_L")
    #    without reindexing skin_joint; pose_skin must move the mirrored arm with arm_R, not arm_L.
    arm_skel: Skeleton = rig.append_chains(
        chains=[
            [("root", [0.0, 0.0, 0.0]), ("arm_L", [1.0, 0.0, 0.0])],
            [("arm_R", [-1.0, 0.0, 0.0])],
        ]
    )
    left_arm = Geometry.polygons(
        [[0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
        [[0, 1, 2]],
    ).replace(
        point={
            "skin_joint": np.full((3, 1), arm_skel.names.index("arm_L"), dtype=np.uint16),
            "skin_weight": np.ones((3, 1), dtype=np.float32),
        },
        whole={"joints": arm_skel.names},
    )
    mirrored = mesh.mirror(left_arm, axis="x")[0]
    assert mirrored.whole["joints"] == ("root", "arm_R", "arm_L")

    posed_right = rig.pose_skeleton(arm_skel, transforms={"arm_R": {"move": [0.0, 0.0, 1.5]}})
    posed_left = rig.pose_skeleton(arm_skel, transforms={"arm_L": {"move": [0.0, 0.0, 1.5]}})
    moved_right = skin.pose_skin(mirrored, posed_right)
    moved_left = skin.pose_skin(mirrored, posed_left)
    np.testing.assert_allclose(moved_right.point["position"][:, 2], 1.5, atol=1e-5)
    np.testing.assert_allclose(moved_left.point["position"][:, 2], 0.0, atol=1e-5)


@pytest.mark.gpu
def test_pose_skin_turns_normals_and_tangents_with_position_morphs() -> None:
    uv = [[0, 0], [1, 0], [0, 1], [0.5, 0], [1, 1], [0, 1]]
    g = sheet().replace(
        point={
            "skin_joint": [[0]] * 4,
            "skin_weight": [[1.0]] * 4,
            "morph/tilt": np.outer(sheet().point["position"][:, 0], [0, 0, 1]),
        },
        corner={
            "uv": uv,
            "normal": [[0, 0, 1]] * 6,
            "shading_normal": [[0, 0, 1]] * 6,
            "tangent": [[1, 0, 0, -1]] * 6,
        },
    )
    out = skin.pose_skin(g, skeleton(), morphs={"tilt": 1.0})
    half = np.sqrt(0.5)
    for name in ("normal", "shading_normal"):
        np.testing.assert_allclose(out.corner[name], [[-half, 0, half]] * 6, atol=1e-6)
    np.testing.assert_allclose(out.corner["tangent"], [[half, 0, half, -1]] * 6, atol=1e-6)
    still = skin.pose_skin(g, skeleton(), morphs={"tilt": 0.0})
    np.testing.assert_array_equal(still.corner["normal"], g.corner["normal"])


def _cyl_mesh(
    cx: float, radius: float, y_bounds: tuple[float, float], *, rings: int, segs: int
) -> tuple[np.ndarray, list[list[int]]]:
    y0, y1 = y_bounds
    pts = [
        [
            cx + radius * np.cos(2.0 * np.pi * s / segs),
            y0 + (y1 - y0) * (r / rings),
            radius * np.sin(2.0 * np.pi * s / segs),
        ]
        for r in range(rings + 1)
        for s in range(segs)
    ]
    tris = []
    for r in range(rings):
        for s in range(segs):
            sn = (s + 1) % segs
            a, b = r * segs + s, r * segs + sn
            c, d = (r + 1) * segs + sn, (r + 1) * segs + s
            tris.extend([[a, d, c], [a, c, b]])
    return np.asarray(pts, dtype=np.float32), tris


def test_transfer_weights_robust_prevents_cross_leg_bleed() -> None:
    # Flared loose shell over a waist cylinder (joint 0) and two leg cylinders (joints 1 and 2).
    p_pelvis, t_pelvis = _cyl_mesh(0.0, 0.20, (0.70, 1.00), rings=3, segs=24)
    p_left, t_left = _cyl_mesh(-0.12, 0.06, (0.0, 0.65), rings=6, segs=16)
    p_right, t_right = _cyl_mesh(0.12, 0.06, (0.0, 0.65), rings=6, segs=16)

    off_l = len(p_pelvis)
    off_r = off_l + len(p_left)
    src_pts = np.vstack([p_pelvis, p_left, p_right])
    src_tris = [
        *t_pelvis,
        *[[v + off_l for v in tri] for tri in t_left],
        *[[v + off_r for v in tri] for tri in t_right],
    ]
    src_j = np.zeros((len(src_pts), 4), dtype=np.uint16)
    src_j[off_l:off_r, 0] = 1
    src_j[off_r:, 0] = 2
    src_w = np.zeros((len(src_pts), 4), dtype=np.float32)
    src_w[:, 0] = 1.0
    source_geom = Geometry.polygons(src_pts, src_tris, 3).replace(
        point={"skin_joint": src_j, "skin_weight": src_w},
        whole={"joints": ("pelvis", "leg_L", "leg_R")},
    )

    rings, segs = 8, 24
    s_pts = [
        [
            (0.205 if (0.25 + 0.70 * (r / rings)) >= 0.72 else 0.205 + (0.72 - (0.25 + 0.70 * (r / rings))) * 0.32)
            * np.cos(2.0 * np.pi * s / segs),
            0.25 + 0.70 * (r / rings),
            (0.205 if (0.25 + 0.70 * (r / rings)) >= 0.72 else 0.205 + (0.72 - (0.25 + 0.70 * (r / rings))) * 0.32)
            * np.sin(2.0 * np.pi * s / segs),
        ]
        for r in range(rings + 1)
        for s in range(segs)
    ]
    s_tris = []
    for r in range(rings):
        for s in range(segs):
            sn = (s + 1) % segs
            a, b = r * segs + s, r * segs + sn
            c, d = (r + 1) * segs + sn, (r + 1) * segs + s
            s_tris.extend([[a, d, c], [a, c, b]])
    flared = Geometry.polygons(np.asarray(s_pts, dtype=np.float32), s_tris, 3)

    # Closest transfer bleeds leg weights into the flared hem; default robust transfer eliminates all leg bleed.
    closest_out, _ = skin.transfer_weights(flared, source_geom, method="closest")
    closest_leg = np.where(
        (closest_out.point["skin_joint"] == 1) | (closest_out.point["skin_joint"] == 2),
        closest_out.point["skin_weight"],
        0.0,
    ).sum(axis=1)
    assert float(closest_leg.max()) > 0.5

    robust_out, report = skin.transfer_weights(flared, source_geom)
    assert robust_out.whole["joints"] == ("pelvis", "leg_L", "leg_R")
    assert report["confident_vertices"] > 0
    assert report["inpainted_vertices"] > 0
    assert report["fallback_vertices"] == 0
    assert 0.0 < report["confidence_ratio"] < 1.0
    assert report["max_inpaint_residual"] < 1e-6
    np.testing.assert_allclose(robust_out.point["skin_weight"].sum(axis=1), 1.0, atol=1e-5)
    assert bool((robust_out.point["skin_weight"] >= 0.0).all())
    robust_leg = np.where(
        (robust_out.point["skin_joint"] == 1) | (robust_out.point["skin_joint"] == 2),
        robust_out.point["skin_weight"],
        0.0,
    ).sum(axis=1)
    assert float(robust_leg.max()) < 1e-5


def test_transfer_weights_robust_opposite_normal_rejection_and_validation() -> None:
    p_torso = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    p_arm = np.array([[0.20, 0.0, 0.0], [0.20, 1.0, 0.0], [0.20, 1.0, 1.0], [0.20, 0.0, 1.0]], dtype=np.float32)
    body = Geometry.polygons(
        np.vstack([p_torso, p_arm]),
        [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
        3,
    ).replace(
        point={
            "skin_joint": np.array([[0], [0], [0], [0], [1], [1], [1], [1]], dtype=np.uint16),
            "skin_weight": np.ones((8, 1), dtype=np.float32),
        },
        whole={"joints": ("torso", "arm")},
    )
    # Sleeve strip normal is -X (matching p_arm): top hugs arm at x=0.19, bottom swings to x=0.02 near torso (+X).
    sleeve = Geometry.polygons(
        [[0.02, 0.0, 0.0], [0.19, 1.0, 0.0], [0.19, 1.0, 1.0], [0.02, 0.0, 1.0]],
        [[0, 1, 2], [0, 2, 3]],
        3,
    )
    sleeve_robust, s_report = skin.transfer_weights(sleeve, body, max_distance_ratio=0.1, max_normal_angle_deg=30.0)
    assert s_report["confident_vertices"] == 2
    assert s_report["inpainted_vertices"] == 2
    np.testing.assert_array_equal(sleeve_robust.point["skin_joint"][:, 0], [1, 1, 1, 1])
    np.testing.assert_allclose(sleeve_robust.point["skin_weight"][:, 0], 1.0, atol=1e-5)

    bad_method: Any = "unknown"
    with pytest.raises(ValueError, match="method"):
        skin.transfer_weights(sleeve, body, method=bad_method)
    with pytest.raises(ValueError, match="max_distance_ratio"):
        skin.transfer_weights(sleeve, body, max_distance_ratio=-0.1)
    with pytest.raises(ValueError, match="max_normal_angle_deg"):
        skin.transfer_weights(sleeve, body, max_normal_angle_deg=200.0)


FINGERS = {"a.02": "a_bend", "b.02": "b_bend", "a.01": "a_root", "b.01": "b_root"}


def _two_fingers() -> tuple[Geometry, Skeleton]:
    """Two square fingers, eight rows long and a hair apart, on a palm of one row."""
    ring = [(0, 0), (0, 1), (1, 1), (1, 0)]
    points: list[list[float]] = []
    quads: list[list[int]] = []
    rows: dict[str, np.ndarray] = {}
    for name, x in (("a", 0.0), ("b", 1.05)):
        first = len(points)
        points += [[x + u, float(y), v] for y in range(9) for u, v in ring]
        rows[name] = np.arange(first, len(points)).reshape(9, 4)
        for low, high in itertools.pairwise(rows[name].tolist()):
            quads += [[low[k], low[(k + 1) % 4], high[(k + 1) % 4], high[k]] for k in range(4)]
    palm = len(points)
    points += [[0, -1, 0], [0, -1, 1], [2.05, -1, 1], [2.05, -1, 0]]
    a, b = rows["a"][0].tolist(), rows["b"][0].tolist()
    quads += [[palm, palm + 1, a[1], a[0]], [palm + 2, palm + 3, b[3], b[2]]]
    quads += [[palm + 1, palm + 2, b[2], b[1]], [palm + 1, b[1], a[2], a[1]]]
    quads += [[palm + 3, palm, a[0], a[3]], [palm + 3, a[3], b[0], b[3]], [a[3], a[2], b[1], b[0]]]
    g = Geometry.polygons(points, quads, 4, point_ids=np.arange(len(points)) + 500)
    for name, at in rows.items():
        g, _ = mesh.tag_region(g, f"{name}_root", line=(at[1] + 500).tolist(), closed=True)
        g, _ = mesh.tag_region(g, f"{name}_bend", line=(at[5] + 500).tolist(), closed=True)
    s = rig.append_chains(chains=[[("hand", [1, -1, 0.5])]])
    chains = [[(f"{n}.01", [x, 1, 0.5]), (f"{n}.02", [x, 5, 0.5])] for n, x in (("a", 0.5), ("b", 1.55))]
    return g, rig.append_chains(s, parent="hand", chains=chains)


def _shares(geometry: Geometry, joint: str) -> np.ndarray:
    held = geometry.point["skin_joint"] == geometry.whole["joints"].index(joint)
    return np.where(held, geometry.point["skin_weight"], 0).sum(axis=1)


def test_bind_lines_blends_by_rows_and_not_by_distance() -> None:
    g, s = _two_fingers()
    bound, report = skin.bind_lines(g, s, lines=FINGERS)
    a = {name: _shares(bound, name)[:36].reshape(9, 4) for name in s.names}
    ramp = [0.0, 0.0, 0.0, 0.0, 0.15625, 0.5, 0.84375, 1.0, 1.0]
    np.testing.assert_allclose(a["a.02"], np.repeat(ramp, 4).reshape(9, 4), atol=1e-6)
    np.testing.assert_allclose(a["a.01"][1:5, 0], [0.5, 0.84375, 1.0, 0.84375], atol=1e-6)
    np.testing.assert_allclose(a["hand"][:3, 0], [0.84375, 0.5, 0.15625], atol=1e-6)
    # The other finger lies a twentieth of a width away and lends nothing.
    assert not a["b.01"][1:].any()
    assert not a["b.02"].any()
    np.testing.assert_allclose(bound.point["skin_weight"].sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(_shares(bound, "hand")[-4:], 1)
    assert report["past"] == {"a.02": 12, "b.02": 12, "a.01": 28, "b.01": 28}
    hard, _ = skin.bind_lines(g, s, lines=FINGERS, rows=0)
    np.testing.assert_allclose(_shares(hard, "a.02")[:36].reshape(9, 4)[:, 0], [0, 0, 0, 0, 0, 0.5, 1, 1, 1])


def test_bind_lines_does_not_care_for_the_order_and_a_bend_of_the_mirror_is_the_same() -> None:
    g, s = _two_fingers()
    bound, _ = skin.bind_lines(g, s, lines=FINGERS, rows=2)
    again, _ = skin.bind_lines(g, s, lines=dict(reversed(FINGERS.items())), rows=2)
    for name in s.names:
        np.testing.assert_allclose(_shares(again, name), _shares(bound, name), atol=1e-6)
    # Between the fingers both roots pull, and neither gets more for coming first.
    np.testing.assert_allclose(_shares(bound, "a.01")[2], _shares(bound, "b.01")[36 + 1], atol=1e-6)


def test_bind_lines_keeps_what_was_painted_before_the_lines() -> None:
    g, s = _two_fingers()
    painted = skin.skin_paint(g, s, rows=[{"point": int(i), "weights": {"b.02": 1}} for i in g.point["id"]])
    bound, _ = skin.bind_lines(painted, s, lines={"a.01": "a_root"})
    np.testing.assert_allclose(_shares(bound, "b.02")[-4:], 1)
    np.testing.assert_allclose(_shares(bound, "a.01")[12:36], 1)
    np.testing.assert_allclose(_shares(bound, "b.02")[4:8], 0.5)


def test_bind_lines_says_what_a_line_lacks() -> None:
    g, s = _two_fingers()
    side, _ = mesh.tag_region(g, "side", line=[500, 504, 508])
    with pytest.raises(ValueError, match=r"lines\['a.01'\].*all the way round"):
        skin.bind_lines(side, s, lines={"a.01": "side"})
    with pytest.raises(ValueError, match="did you mean 'a_bend'"):
        skin.bind_lines(g, s, lines={"a.01": "a_bent"})
    with pytest.raises(
        ValueError, match=r"a\.02 is under a\.01, b\.02 is under b\.01\. Give a\.01 and b\.01 a line too, for hand to"
    ):
        skin.bind_lines(g, s, lines={"a.02": "a_bend", "b.02": "b_bend"})
    with pytest.raises(ValueError, match="unknown joint 'c'"):
        skin.bind_lines(g, s, lines={"c": "a_bend"})
    with pytest.raises(ValueError, match="where it bends"):
        skin.bind_lines(g, s, lines={})


def test_bind_lines_goes_the_way_of_the_children_and_shares_a_line() -> None:
    g, s = _two_fingers()
    # The root of a skeleton can lie on the far side of a joint, as under a foot or over a pelvis.
    chain = rig.append_chains(chains=[[("root", [0.5, 9, 0.5]), ("a.01", [0.5, 1, 0.5]), ("a.02", [0.5, 5, 0.5])]])
    bound, _ = skin.bind_lines(g, chain, lines={"a.01": "a_root"})
    np.testing.assert_allclose(_shares(bound, "a.01")[[0, 4, 32]], [0.15625, 0.5, 1])
    both, _ = skin.bind_lines(g, s, lines={"a.01": "a_root", "b.01": "a_root", "a.02": "a_bend"})
    np.testing.assert_allclose([_shares(both, name)[20] for name in ("a.01", "b.01", "a.02")], [0.25, 0.25, 0.5])


def test_a_finger_gives_nothing_past_the_line_of_the_one_beside_it() -> None:
    g, s = _two_fingers()
    bound, _ = skin.bind_lines(g, s, lines=FINGERS, rows=5)
    assert not _shares(bound, "b.01")[8:36].any()
    assert not _shares(bound, "a.01")[36 + 8 : 72].any()


def _sleeve() -> tuple[Geometry, Skeleton]:
    """An arm of twelve rows, with a cuff of its own over the wrist."""
    ring = {"abcd"[k]: at for k, at in enumerate([(1, 0), (0, -1), (-1, 0), (0, 1)])}
    curves = {
        f"r{y}": {"order": list(ring), "controls": {k: [x, y, z] for k, (x, z) in ring.items()}, "closed": True}
        for y in range(13)
    }
    arm, _ = surface.surface_loft(curves, list(curves), columns=4, rows=1)
    s = rig.append_chains(chains=[[("up", [0, 0, 0]), ("fore", [0, 2, 0]), ("hand", [0, 8, 0]), ("tip", [0, 11, 0])]])
    return arm, rig.twist_chain(s, "fore", "hand")["skeleton"]


ARM_LINES = {"hand": "r8", "twist.fore.01": "r4", "fore": "r2", "twist.fore.02": "r6"}


def test_the_line_further_out_leads_whatever_the_skeleton_says() -> None:
    # Twist joints stand beside the hand, though their lines lie before its own.
    g, s = _sleeve()
    bound, report = skin.bind_lines(g, s, lines=ARM_LINES)
    assert report["warnings"] == []
    at = {"fore": 0, "twist.fore.01": 0, "twist.fore.02": 0, "hand": 0}
    assert report["ahead_m"] == pytest.approx(at, abs=1e-5)
    assert skin.bind_lines(g, s, lines={"hand": "r9"})[1]["ahead_m"] == pytest.approx({"hand": 1}, abs=1e-5)
    led = {name: _shares(bound, name).reshape(13, -1)[:, 0] for name in ("up", *ARM_LINES)}
    np.testing.assert_allclose(led["hand"], [0, 0, 0, 0, 0, 0, 0, 0.16, 0.5, 0.84, 1, 1, 1], atol=0.01)
    for name, middle in (("fore", 3), ("twist.fore.01", 5), ("twist.fore.02", 7)):
        # Half on its own line, most between, half on the next.
        np.testing.assert_allclose(led[name][middle - 1 : middle + 2], [0.5, 0.84 * 0.84, 0.5], atol=0.01)


def _along(geometry: Geometry, joint: str) -> np.ndarray:
    """The share of a joint in each of the thirteen rows of the sleeve."""
    return np.asarray(_shares(geometry, joint).reshape(13, -1)[:, 0])


def test_a_wide_blend_falls_over_a_width_and_up_to_points_that_have_none() -> None:
    g, s = _sleeve()
    wide_by = 2 * float(np.linalg.norm(g.point["position"][0, [0, 2]]))
    wide, report = skin.bind_lines(g, s, lines={"hand": {"all_past": "r8", "widths": 4 / wide_by}})
    ramp = np.clip((np.arange(13) - 4) / 4, 0, 1)
    np.testing.assert_allclose(_along(wide, "hand"), ramp * ramp * (3 - 2 * ramp), atol=0.03)
    assert report["warnings"] == [] if "warnings" in report else True
    even, _ = skin.bind_lines(g, s, lines={"hand": {"all_past": "r8", "none_at": "r4"}})
    np.testing.assert_allclose(_along(even, "hand"), ramp * ramp * (3 - 2 * ramp), atol=0.01)
    both, _ = skin.bind_lines(g, s, lines={"hand": {"all_past": "r8", "widths": 4 / wide_by, "none_at": ["r6", "r10"]}})
    np.testing.assert_allclose(_along(both, "hand")[[6, 7, 8, 10]], [0, 0.5, 1, 1], atol=0.03)
    with pytest.raises(ValueError, match="lies past the line"):
        skin.bind_lines(g, s, lines={"hand": {"all_past": "r8", "none_at": "r10"}})
    wrong: Any = {"hand": {"all_past": "r8", "width": 4.0}}
    with pytest.raises(ValueError, match="has no key 'width'; did you mean 'widths'"):
        skin.bind_lines(g, s, lines=wrong)


def test_a_wide_blend_leaves_a_piece_of_its_own_alone() -> None:
    g, s = _sleeve()
    size = g.corner["point"].reshape(-1, 4)
    button = Geometry.polygons(g.point["position"] * 0.1 + np.array([3, 8, 0], np.float32), size, 4)
    dressed, _ = mesh.combine(arm=g, button=button)
    for blend in ({"widths": 2.0}, {"none_at": "r4"}):
        given: Any = {"hand": {"all_past": "r8", **blend}}
        bound, report = skin.bind_lines(dressed, s, lines=given)
        assert not _shares(bound, "hand")[52:].any()
        assert [piece["points"] for piece in report["apart"]] == [52]


def test_a_wide_blend_says_what_is_wrong() -> None:
    g, s = _sleeve()
    far = rig.append_chains(s, parent="up", chains=[[("other", [9, 2, 0]), ("end", [9, 6, 0])]])
    _, report = skin.bind_lines(g, far, lines={"fore": "r2", "other": {"all_past": "r8", "widths": 1.0}})
    assert any("other: its line r8 does not go round its bone" in told for told in report["warnings"])
    missing: Any = {"hand": {"widths": 1.0}}
    with pytest.raises(ValueError, match="needs 'all_past'"):
        skin.bind_lines(g, s, lines=missing)
    with pytest.raises(ValueError, match="rows are for a hinge"):
        skin.bind_lines(g, s, lines={"hand": {"all_past": "r8", "widths": 1.0}}, rows={"hand": 2})


def test_a_joint_takes_all_past_the_line_it_has_in_common_with_the_joint_above() -> None:
    g, s = _sleeve()
    lines = {"fore": {"all_past": "r8", "widths": 3.0}, "hand": {"all_past": "r8", "widths": 1.0}}
    bound, _ = skin.bind_lines(g, s, lines=lines)
    np.testing.assert_allclose(_along(bound, "hand")[[6, 8, 12]], [0, 1, 1], atol=0.01)
    assert _along(bound, "fore")[6] >= 0.5


def test_rows_of_one_joint_and_a_helper_in_the_middle_of_its_blend() -> None:
    g, s = _sleeve()
    grown = rig.helper_joints(s, helpers={"half.hand": "hand"})["skeleton"]
    lines = {"fore": "r2", "hand": "r8"}
    plain, _ = skin.bind_lines(g, grown, lines=lines, rows={"hand": 3})
    assert _along(plain, "hand")[5] > 0
    assert not _along(skin.bind_lines(g, grown, lines=lines)[0], "hand")[5]
    bound, _ = skin.bind_lines(g, grown, lines=lines, rows={"hand": 3}, helpers={"half.hand": "hand"})
    share = _along(plain, "hand")
    np.testing.assert_allclose(_along(bound, "half.hand"), 2 * share * (1 - share), atol=1e-6)
    np.testing.assert_allclose(_along(bound, "hand"), share**2, atol=1e-6)
    with pytest.raises(ValueError, match="rows are for"):
        skin.bind_lines(g, grown, lines=lines, rows={"hnad": 3})
    with pytest.raises(ValueError, match="helpers follow"):
        skin.bind_lines(g, grown, lines={"hand": "r8"}, helpers={"half.hand": "fore"})


def test_bind_lines_does_both_sides_by_their_names() -> None:
    g, _ = _sleeve()
    for name in ("r2", "r8"):
        g, _ = mesh.tag_region(g, f"{name}.L", line=name)
    left = g.replace(point={"position": g.point["position"] + np.array([3, 0, 0], np.float32)})
    right, _ = mesh.mirror(left)
    assert isinstance(right, Geometry)
    pair, _ = mesh.combine(left=left, right=right)
    arm: list[Any] = ["trunk", ("fore.L", [3, 2, 0]), ("hand.L", [3, 8, 0])]
    s = rig.append_chains(chains=[[("trunk", [0, 0, 0])], arm], mirror=True)
    lines = {"fore.L": "r2.L", "hand.L": {"beside": "r2.L", "rows": 5, "toward": "r8.L"}}
    bound, report = skin.bind_lines(pair, s, lines=lines, rows={"fore.L": 2}, mirror=True)
    assert report["ahead_m"] == pytest.approx({"fore.L": 0, "fore.R": 0, "hand.L": -1, "hand.R": -1}, abs=1e-5)
    half = len(g.point["id"])
    for name in ("fore", "hand"):
        assert _shares(bound, f"{name}.L")[:half].any()
        np.testing.assert_allclose(_shares(bound, f"{name}.R")[half:], _shares(bound, f"{name}.L")[:half], atol=1e-6)
    with pytest.raises(ValueError, match="no name says a side"):
        skin.bind_lines(pair, s, lines={"trunk": "r8.L"}, mirror=True)
    ids: Any = {"hand.L": [int(i) for i in pair.point["id"][32:36]]}
    with pytest.raises(ValueError, match="is on one side"):
        skin.bind_lines(pair, s, lines=ids, mirror=True)


def test_a_line_that_does_not_fit_its_joint_is_told() -> None:
    g, s = _two_fingers()
    swapped = FINGERS | {"a.01": "a_bend", "a.02": "a_root"}
    _, report = skin.bind_lines(g, s, lines=swapped)
    assert [line for line in report["warnings"] if line.startswith("a.02: its line a_root is not past a_bend")]
    crossed = {"a.01": "b_root", "a.02": "b_bend"}
    _, report = skin.bind_lines(g, s, lines=crossed)
    assert sum("does not go round its bone" in line for line in report["warnings"]) == 2
    _, report = skin.bind_lines(g, s, lines=FINGERS)
    assert report["warnings"] == []
    assert report["apart"] == []
    with pytest.raises(ValueError, match="disconnected"):
        skin.bind_lines(g, s, lines={"a.01": ["a_root", "b_root"]})


def test_the_last_bone_of_a_chain_goes_on_ahead() -> None:
    g, _ = _sleeve()
    s = rig.append_chains(chains=[[("fore", [0, 0, 0]), ("twist", [0, 1, 0])]])
    _, report = skin.bind_lines(g, s, lines={"twist": "r9"})
    assert not any("go round its bone" in line for line in report["warnings"])


def test_a_piece_without_a_line_is_told() -> None:
    g, s = _sleeve()
    cuff = Geometry.polygons([[2, 8, 0], [2, 9, 0], [2, 9, 1]], [0, 1, 2], point_ids=[70, 71, 72])
    both, _ = mesh.combine(arm=g, cuff=cuff)
    lines = {joint: next(k[7:] for k in both.edge if k.endswith(line)) for joint, line in ARM_LINES.items()}
    bound, report = skin.bind_lines(both, s, lines=lines)
    assert [piece["points"] for piece in report["apart"]] == [3]
    assert "1 piece(s) that no line is on went whole to up: 3 points" in report["warnings"][0]
    _, report = skin.bind_lines(bound, s, lines=lines)
    assert report["warnings"] == []


def test_bind_lines_looks_at_the_weights_it_is_given() -> None:
    g, s = _sleeve()
    held = np.zeros((len(g.point["id"]), 1), np.uint16)
    weight = np.ones(held.shape, np.float32)
    painted = g.replace(point={"skin_joint": held, "skin_weight": weight}, whole={"joints": s.names})
    weight[-1] = 0.5
    half, report = skin.bind_lines(painted.replace(point={"skin_weight": weight}), s, lines={"fore": "r2"})
    assert "the weights of 1 points summed to other than 1, such as 0.5" in report["warnings"][0]
    np.testing.assert_allclose(half.point["skin_weight"].sum(axis=1), 1, atol=1e-6)
    weight[:] = 0.5
    half, _ = skin.bind_lines(painted.replace(point={"skin_weight": weight}), s, lines={"fore": "r2"})
    np.testing.assert_allclose(_shares(half, "up")[8:12], 0.5)
    weight[3] = 0
    with pytest.raises(ValueError, match=f"1 points have no weight on any joint, such as .{g.point['id'][3]}"):
        skin.bind_lines(painted.replace(point={"skin_weight": weight}), s, lines={"fore": "r2"})
    with pytest.raises(ValueError, match="different joint palette"):
        skin.bind_lines(painted.replace(whole={"joints": s.names[::-1]}), s, lines={"fore": "r2"})
    with pytest.raises(TypeError, match=r"rows.*bind_lines.*integer >= 0.*got 1\.5"):
        skin.bind_lines(g, s, lines={"fore": "r2"}, rows=1.5)
    lone = rig.append_chains(chains=[[("only", [0, 2, 0])]])
    with pytest.raises(ValueError, match="no parent and no child"):
        skin.bind_lines(g, lone, lines={"only": "r2"})


def test_the_side_of_a_line_is_judged_all_along_it() -> None:
    g, s = _two_fingers()
    # The line goes over the palm and up between the fingers, where the other finger stands higher.
    at = g.point["position"].copy()
    at[36:72, 1] += 3
    g, _ = mesh.tag_region(
        g.replace(point={"position": at}), "knuckle", line=[572, 573, 501, 502, 503, 500], closed=True
    )
    bound, _ = skin.bind_lines(g, s, lines={"a.01": "knuckle"}, rows=0)
    led = _shares(bound, "a.01")
    np.testing.assert_allclose(led[4:36], 1)
    np.testing.assert_allclose(led[36:72], 0)


def test_a_line_shared_by_two_bones_of_a_chain_is_told() -> None:
    g, s = _sleeve()
    _, report = skin.bind_lines(g, s, lines={"fore": "r2", "hand": "r2"})
    assert "hand: its line r2 is that of fore above it in the skeleton" in report["warnings"][0]


def test_a_line_on_an_open_edge_is_told() -> None:
    g, s = _sleeve()
    _, report = skin.bind_lines(g, s, lines={"hand": "r12"})
    assert report["past"] == {"hand": 0}
    assert "hand: nothing lies past its line r12" in report["warnings"][0]


@pytest.mark.parametrize(
    ("x", "y", "told"),
    [
        (0.0, 5.5, None),
        (0.5, 6.0, None),
        (0.0, 4.0, "fore 2000.0 mm beyond, 1.5 widths of r6"),
        (0.0, 8.0, "fore 2000.0 mm before, 1.5 widths of r6"),
    ],
)
def test_a_line_far_from_its_joint_is_told_in_widths(x: float, y: float, told: str | None) -> None:
    g, _ = _sleeve()
    s = rig.append_chains(chains=[[("up", [x, 0, 0]), ("fore", [x, y, 0]), ("hand", [x, 11, 0])]])
    _, report = skin.bind_lines(g, s, lines={"fore": "r6"})
    warnings = report.get("warnings", [])
    assert len(warnings) == (told is not None)
    assert told is None or told in warnings[0]


def test_a_joint_that_leads_nowhere_is_refused() -> None:
    g, _ = _sleeve()
    s = rig.append_chains(chains=[[("root", [0, 0, 0]), ("hips", [0, 6, 0]), ("spine", [0, 9, 0])]])
    apart = rig.append_chains(s, parent="hips", chains=[[("leg", [0, 3, 0])]])
    same = rig.append_chains(chains=[[("root", [0, 6, 0]), ("hips", [0, 6, 0])]])
    for skeleton in (apart, same):
        with pytest.raises(ValueError, match=r"lines\['hips'\]: this joint leads nowhere"):
            skin.bind_lines(g, skeleton, lines={"hips": "r6"})


def test_two_limbs_at_once_are_bound_the_way_the_message_says() -> None:
    g, s = _two_fingers()
    bends = {"a.02": "a_bend", "b.02": "b_bend"}
    bound, _ = skin.bind_lines(g, s, lines=bends | {"a.01": "a_root", "b.01": "b_root"})
    np.testing.assert_allclose(_shares(bound, "hand")[-4:], 1)
    joints = ("a.01", "a.02")
    alone = [rig.prune_joints(s, keep=[f"{side}.01", f"{side}.02"]) for side in "ab"]
    apart = Skeleton(
        (*joints, "b.01", "b.02"),
        {k: np.concatenate([one.joint[k] for one in alone]) for k in alone[0].joint}
        | {"parent": np.array([-1, 0, -1, 2], np.int32)},
    )
    with pytest.raises(ValueError, match=r"Paint every point first with skin_paint, and bind_lines goes over it"):
        skin.bind_lines(g, apart, lines=bends)
    first = [
        {"point": int(i), "weights": {"b.01" if 36 <= row < 72 else "a.01": 1}} for row, i in enumerate(g.point["id"])
    ]
    bound, _ = skin.bind_lines(skin.skin_paint(g, apart, rows=first), apart, lines=bends)
    np.testing.assert_allclose(_shares(bound, "a.02")[32:36], 1)
    np.testing.assert_allclose(_shares(bound, "b.02")[68:72], 1)


def test_no_single_edge_tells_the_side_of_a_line() -> None:
    g, s = _two_fingers()
    # The finger leans away from the web, where the other finger rises straighter than it. The walk begins at the web.
    at, ids = g.point["position"].copy(), g.point["id"].copy()
    at[:36, 0] -= 1.5 * at[:36, 1]
    at[36:72, 1] += 3
    ids[[2, 3]] = [1, 2]
    knuckle = [572, 573, 501, 1, 2, 500]
    g, _ = mesh.tag_region(g.replace(point={"position": at, "id": ids}), "knuckle", line=knuckle, closed=True)
    bound, _ = skin.bind_lines(g, s, lines={"a.01": "knuckle"}, rows=0)
    np.testing.assert_allclose(_shares(bound, "a.01")[4:36], 1)
    np.testing.assert_allclose(_shares(bound, "a.01")[36:72], 0)


def test_skin_paint_named_selections_and_joint_error_hints() -> None:
    s = skeleton()
    g = weighted().replace(
        edge={"point": np.array([[0, 1]], dtype=np.uint32), "region/bot_edge": np.array([True])},
        whole={
            "joints": s.names,
            "landmarks": {"corner": {"face": 0, "triangle": 0, "barycentric": [1.0, 0.0, 0.0]}},
        },
    )

    # Face region, prefixed face region, edge line, landmark, and mixed sequence match explicit per-point rows.
    rows_face: list[dict[str, Any]] = [{"point": "right", "weights": {"tip": 0.25, "root": 0.75}}]
    painted_face = skin.skin_paint(g, s, rows=rows_face)
    painted_pref = skin.skin_paint(g, s, rows=[{"point": "region/right", "weights": {"tip": 0.25, "root": 0.75}}])
    painted_ids = skin.skin_paint(
        g,
        s,
        rows=[{"point": pid, "weights": {"tip": 0.25, "root": 0.75}} for pid in (10, 20, 80)],
    )
    assert rows_face[0]["point"] == "right"
    np.testing.assert_array_equal(painted_face.point["skin_joint"], painted_ids.point["skin_joint"])
    np.testing.assert_array_equal(painted_face.point["skin_weight"], painted_ids.point["skin_weight"])
    np.testing.assert_array_equal(painted_pref.point["skin_joint"], painted_ids.point["skin_joint"])
    np.testing.assert_array_equal(painted_pref.point["skin_weight"], painted_ids.point["skin_weight"])

    painted_seq = skin.skin_paint(g, s, rows=[{"point": ["bot_edge", 20], "weights": {"tip": 1.0}}])
    painted_seq_ids = skin.skin_paint(
        g,
        s,
        rows=[{"point": pid, "weights": {"tip": 1.0}} for pid in (40, 10, 20)],
    )
    np.testing.assert_array_equal(painted_seq.point["skin_joint"], painted_seq_ids.point["skin_joint"])
    np.testing.assert_array_equal(painted_seq.point["skin_weight"], painted_seq_ids.point["skin_weight"])

    painted_mark = skin.skin_paint(g, s, rows=[{"point": "corner", "weights": {"tip": 1.0}}])
    painted_mark_id = skin.skin_paint(g, s, rows=[{"point": 40, "weights": {"tip": 1.0}}])
    np.testing.assert_array_equal(painted_mark.point["skin_joint"], painted_mark_id.point["skin_joint"])

    # Duplicate point detection across expanded rows is preserved.
    with pytest.raises(ValueError, match="point"):
        skin.skin_paint(
            g,
            s,
            rows=[{"point": "right", "weights": {"tip": 1.0}}, {"point": 80, "weights": {"root": 1.0}}],
        )

    # Unknown joint lists available joints and suggests close typos.
    with pytest.raises(
        ValueError,
        match=r"Unknown joint 'rot'; did you mean 'root'\?; available joints: \['root', 'tip'\]",
    ):
        skin.skin_paint(g, s, rows=[{"point": 40, "weights": {"rot": 1.0}}])


@pytest.mark.parametrize("method", ["closest", "robust"])
def test_transfer_report_summarizes_actual_distances_and_limits_ids(method: str) -> None:
    count = 2048
    heights = np.linspace(0.0, 1.0, count)
    target = Geometry.polygons(
        np.column_stack((heights * 0, heights * 0, heights)),
        np.empty((0, 3), dtype=int),
        point_ids=np.arange(count) + 100,
    )
    _, report = skin.transfer_weights(target, weighted(), method=method)
    assert not {"point_ids", "distances", "dropped"} & report.keys()
    assert len(json.dumps(report)) < 512
    assert report["p95_distance_m"] == pytest.approx(0.95)
    assert report["max_distance_m"] == pytest.approx(1.0)
    assert report["worst_point_ids"] == target.point["id"][-16:][::-1].tolist()
    assert report["confident_vertices"] + report["inpainted_vertices"] + report["fallback_vertices"] == count


@pytest.mark.gpu
def test_strand_trial_applies_drivers_during_pose_evaluation() -> None:
    # A driven body flap hangs under `root` and rotates with `head` via a driver;
    # when `head` turns, the driven flap swings into a hanging hair strand.
    base = rig.append_chains(
        chains=[
            [
                ("root", [0.0, 1.0, 0.0]),
                ("head", [0.0, 1.1, 0.0]),
                ("strand_0", [0.0, 1.0, -0.15]),
                ("strand_1", [0.0, 0.7, -0.15]),
            ],
        ]
    )
    skel = rig.append_chains(base, parent="root", chains=[[("flap", [0.0, 1.0, 0.0]), ("flap_tip", [0.0, 0.7, 0.0])]])
    table = {"lock": {"joints": ["strand_0", "strand_1"], "parent": "head"}}
    lock = Geometry.polygons([[-0.01, 1.0, -0.15], [0.01, 1.0, -0.15], [0.0, 0.7, -0.15]], [0, 1, 2])
    # Closed box attached to `flap` sitting in front (+Z) at rest, swinging into -Z when `flap` turns 180 deg.
    box = Geometry.polygons(
        [
            [-0.1, 0.65, 0.10],
            [0.1, 0.65, 0.10],
            [0.1, 0.95, 0.10],
            [-0.1, 0.95, 0.10],
            [-0.1, 0.65, 0.20],
            [0.1, 0.65, 0.20],
            [0.1, 0.95, 0.20],
            [-0.1, 0.95, 0.20],
        ],
        [
            0,
            2,
            1,
            0,
            3,
            2,
            4,
            5,
            6,
            4,
            6,
            7,
            0,
            1,
            5,
            0,
            5,
            4,
            2,
            3,
            7,
            2,
            7,
            6,
            0,
            4,
            7,
            0,
            7,
            3,
            1,
            2,
            6,
            1,
            6,
            5,
        ],
    ).replace(
        point={
            "skin_joint": np.full((8, 1), skel.names.index("flap"), dtype=np.uint16),
            "skin_weight": np.ones((8, 1), dtype=np.float32),
        },
        whole={"joints": skel.names},
    )
    bound, _ = skin.bind_chains(lock, skel, chains=table)
    springs, _ = rig.spring_bones(skel, chains=table)
    poses = {"turn": {"head": {"axis": [0, 1, 0], "degrees": 180}}}
    drivers = Data({"flap": {"source": "head", "weight": 1.0}})

    # Without drivers, `flap` stays at +Z while `lock` swings to +Z (wait: lock moves with head to +Z!).
    # With drivers, BOTH `lock` and `flap` rotate 180 deg together (so `flap` stays opposite `lock` -> 0 clipping).
    _, rep_no_drv = skin.strand_trial(bound, skel, spring_bones=springs, chains=table, poses=poses, flap=box)
    _, rep_with_drv = skin.strand_trial(
        bound, skel, spring_bones=springs, chains=table, poses=poses, drivers=drivers, flap=box
    )
    assert "lock" in rep_no_drv["inside"], "without drivers, lock swings into static +Z box"
    assert "lock" not in rep_with_drv["inside"], "with drivers, driven box rotates away with head"


def _slit_skirt_panels(gap_m: float = 0.002) -> tuple[Geometry, Skeleton, dict[str, list[str]]]:
    """Two skirt panels flanking a 2 mm vertical slit at X=0, with one left and one right chain."""
    half = 0.5 * gap_m
    nx, ny = 4, 5
    pts: list[list[float]] = []
    quads: list[list[int]] = []
    for side in (1.0, -1.0):
        base = len(pts)
        for row in range(ny + 1):
            y = 1.0 - 0.5 * (row / ny)
            for col in range(nx + 1):
                x = side * (half + 0.10 * (col / nx))
                pts.append([float(x), float(y), 0.15])
        for row in range(ny):
            for col in range(nx):
                v00 = base + row * (nx + 1) + col
                quads.append([v00, v00 + 1, v00 + nx + 2, v00 + nx + 1])
    mesh = Geometry.polygons(pts, quads, 4)
    skel = rig.append_chains(
        chains=[
            [("pelvis", [0.0, 1.0, 0.0])],
            [("L.01", [0.03, 1.0, 0.15]), ("L.02", [0.03, 0.75, 0.15]), ("L.end", [0.03, 0.5, 0.15])],
            [("R.01", [-0.03, 1.0, 0.15]), ("R.02", [-0.03, 0.75, 0.15]), ("R.end", [-0.03, 0.5, 0.15])],
        ]
    )
    chains = {"L": ["L.01", "L.02", "L.end"], "R": ["R.01", "R.02", "R.end"]}
    return mesh, skel, chains


def test_geodesic_binding_can_keep_two_matching_borders_apart() -> None:
    panels, rest, chains = _slit_skirt_panels(gap_m=0.0)
    faces = panels.corner["point"].reshape(-1, 4).copy()
    faces[len(faces) // 2 :] = faces[len(faces) // 2 :, ::-1]
    panels = panels.replace(corner={"point": faces.ravel()})
    half = len(panels.point["id"]) // 2
    left = rest.names.index("L.01")
    right = rest.names.index("R.01")
    weights = panels.replace(
        point={"skin_joint": [[left]] * half + [[right]] * half, "skin_weight": np.ones((2 * half, 1))}
    )
    settings = {"chains": chains, "root_joint": "pelvis", "metric": "geodesic", "root_blend_m": 0}
    apart, report = skin.bind_chains(weights, rest, **settings)
    assert report["seams_undecided"]
    assert "weld_seams" in report["warnings"][-1]
    assert report["seam_vertices_welded"] == 0
    separate, _ = skin.bind_chains(panels, rest, weld_seams=False, **settings)
    for column in ("skin_joint", "skin_weight"):
        np.testing.assert_array_equal(apart.point[column], separate.point[column])
    joined, report = skin.bind_chains(weights, rest, weld_seams=True, **settings)
    assert report["seam_vertices_welded"] > 0
    np.testing.assert_array_equal(joined.point["skin_weight"][0], joined.point["skin_weight"][half])
    assert (joined.point["skin_joint"][0] == right).any()


def test_bind_chains_geodesic_prevents_cross_slit_bleed_and_is_permutation_deterministic() -> None:
    skirt, skel, chains = _slit_skirt_panels(gap_m=0.002)
    left_joints = {skel.names.index(j) for j in ("L.01", "L.02")}
    right_joints = {skel.names.index(j) for j in ("R.01", "R.02")}

    bound_euc, rep_euc = skin.bind_chains(
        skirt, skel, chains=chains, root_joint="pelvis", metric="euclidean", falloff_m=0.05, root_blend_m=0.02
    )
    bound_geo, rep_geo = skin.bind_chains(
        skirt, skel, chains=chains, root_joint="pelvis", metric="geodesic", falloff_m=0.05, root_blend_m=0.02
    )
    assert rep_euc["metric"] == "euclidean"
    assert rep_geo["metric"] == "geodesic"
    assert bound_geo.point["skin_joint"].shape[1] <= 4
    np.testing.assert_allclose(bound_geo.point["skin_weight"].sum(axis=1), 1.0, atol=1e-6)

    def cross_slit_bleed(bound: Geometry) -> float:
        xs = bound.point["position"][:, 0]
        j_arr = bound.point["skin_joint"]
        w_arr = bound.point["skin_weight"]
        bleed = 0.0
        for v in range(len(xs)):
            opposite = right_joints if xs[v] > 0.0 else left_joints
            opp_w = sum(float(w) for j, w in zip(j_arr[v], w_arr[v], strict=True) if int(j) in opposite)
            bleed = max(bleed, opp_w)
        return bleed

    # Across a 2 mm slit gap, Euclidean bleeds substantially whereas geodesic keeps bleed strictly 0.0.
    assert cross_slit_bleed(bound_euc) > 0.15
    assert cross_slit_bleed(bound_geo) == 0.0

    # Permutation invariance: shuffling vertex and face rows gives identical per-vertex weights.
    rng = np.random.default_rng(7)
    n_pts = len(skirt.point["position"])
    perm = rng.permutation(n_pts)
    inv_perm = np.empty(n_pts, dtype=np.intp)
    inv_perm[perm] = np.arange(n_pts)
    quads = skirt.corner["point"].reshape(-1, 4)
    face_perm = rng.permutation(len(quads))
    perm_quads = inv_perm[quads[face_perm]]
    shuffled = Geometry.polygons(skirt.point["position"][perm], perm_quads, 4)

    bound_shuf, _ = skin.bind_chains(
        shuffled, skel, chains=chains, root_joint="pelvis", metric="geodesic", falloff_m=0.05, root_blend_m=0.02
    )
    for old_v in range(n_pts):
        new_v = int(inv_perm[old_v])
        w0 = dict(
            zip(
                bound_geo.point["skin_joint"][old_v].tolist(),
                bound_geo.point["skin_weight"][old_v].tolist(),
                strict=True,
            )
        )
        w1 = dict(
            zip(
                bound_shuf.point["skin_joint"][new_v].tolist(),
                bound_shuf.point["skin_weight"][new_v].tolist(),
                strict=True,
            )
        )
        for joint_id in set(w0) | set(w1):
            assert w0.get(joint_id, 0.0) == pytest.approx(w1.get(joint_id, 0.0), abs=1e-6)

    # Bad metric and faceless mesh rejection.
    with pytest.raises(ValueError, match=r"'metric'.*one of .*got 'manhattan'"):
        skin.bind_chains(skirt, skel, chains=chains, root_joint="pelvis", metric="manhattan")
    faceless = Geometry.polygons(skirt.point["position"], [])
    with pytest.raises(ValueError, match="geodesic"):
        skin.bind_chains(faceless, skel, chains=chains, root_joint="pelvis", metric="geodesic")


def test_bind_chains_geodesic_welds_uv_seam_twins_and_keeps_half_mm_slit_isolated() -> None:
    # Closed 16x4 tubular skirt with an explicit UV seam split at theta=0 / 2pi (exact 0.0 m twin positions).
    sectors, rings = 16, 4
    cols = sectors + 1
    pts: list[list[float]] = []
    for r in range(rings + 1):
        v = r / rings
        y = 1.0 - 0.45 * v
        rad = 0.14
        for s in range(cols):
            theta = 0.0 if s == sectors else 2.0 * np.pi * (s / sectors)
            pts.append([float(rad * np.sin(theta)), float(y), float(rad * np.cos(theta))])
    quads = [
        [r * cols + s, (r + 1) * cols + s, (r + 1) * cols + s + 1, r * cols + s + 1]
        for r in range(rings)
        for s in range(sectors)
    ]
    uv_cyl = Geometry.polygons(pts, quads, 4)

    ang = np.deg2rad(30.0)
    skel = rig.append_chains(
        chains=[
            [("pelvis", [0.0, 1.0, 0.0])],
            [
                ("cL.01", [float(0.14 * np.sin(ang)), 1.0, float(0.14 * np.cos(ang))]),
                ("cL.02", [float(0.14 * np.sin(ang)), 0.775, float(0.14 * np.cos(ang))]),
                ("cL.end", [float(0.14 * np.sin(ang)), 0.55, float(0.14 * np.cos(ang))]),
            ],
            [
                ("cR.01", [float(-0.14 * np.sin(ang)), 1.0, float(0.14 * np.cos(ang))]),
                ("cR.02", [float(-0.14 * np.sin(ang)), 0.775, float(0.14 * np.cos(ang))]),
                ("cR.end", [float(-0.14 * np.sin(ang)), 0.55, float(0.14 * np.cos(ang))]),
            ],
        ]
    )
    chains = {"L": ["cL.01", "cL.02", "cL.end"], "R": ["cR.01", "cR.02", "cR.end"]}

    bound, _ = skin.bind_chains(
        uv_cyl, skel, chains=chains, root_joint="pelvis", metric="geodesic", falloff_m=0.05, root_blend_m=0.02
    )
    j_arr = bound.point["skin_joint"]
    w_arr = bound.point["skin_weight"]
    for r in range(rings + 1):
        s0 = r * cols
        s16 = r * cols + sectors
        np.testing.assert_array_equal(uv_cyl.point["position"][s0], uv_cyl.point["position"][s16])
        w0 = dict(zip(j_arr[s0].tolist(), w_arr[s0].tolist(), strict=True))
        w16 = dict(zip(j_arr[s16].tolist(), w_arr[s16].tolist(), strict=True))
        for jid in set(w0) | set(w16):
            assert abs(w0.get(jid, 0.0) - w16.get(jid, 0.0)) == 0.0

    # Physical 0.5 mm slit remains strictly unwelded with 0.0 cross-slit bleed.
    slit_half_mm, slit_skel, slit_chains = _slit_skirt_panels(gap_m=0.0005)
    left_joints = {slit_skel.names.index(j) for j in ("L.01", "L.02")}
    right_joints = {slit_skel.names.index(j) for j in ("R.01", "R.02")}
    bound_slit, _ = skin.bind_chains(
        slit_half_mm,
        slit_skel,
        chains=slit_chains,
        root_joint="pelvis",
        metric="geodesic",
        falloff_m=0.05,
        root_blend_m=0.02,
    )
    xs = bound_slit.point["position"][:, 0]
    sj, sw = bound_slit.point["skin_joint"], bound_slit.point["skin_weight"]
    bleed = max(
        sum(
            float(w)
            for j, w in zip(sj[v], sw[v], strict=True)
            if int(j) in (right_joints if xs[v] > 0 else left_joints)
        )
        for v in range(len(xs))
    )
    assert bleed == 0.0
