from pathlib import Path

import numpy as np
import pytest

import kata
from kata.algorithms import mesh, rig, simulate, skin, source
from kata.core.value import Data, Geometry, Skeleton
from tests.core import toy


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
    assert report["dropped"][0] == pytest.approx(0.5)
    np.testing.assert_array_equal(transferred.point["skin_joint"][:, 0], [0, 0, 1, 1])
    np.testing.assert_allclose(transferred.point["skin_weight"][:, 0], 1)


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
    from kata.core import packing, standard, transfer  # noqa: PLC0415

    spec = standard.attribute(standard.GEOMETRY["corner"], "shading_normal")
    assert spec == {"type": "float32", "width": 3, "transfer": "linear", "unit": True}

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
    painted = skin.skin_paint(g, rows=[{"point": 40, "weights": {"65535": 1}}])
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
