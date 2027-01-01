"""Regression checks for rim correspondence, topology and per-corner UV transfer."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import mesh, texture, topology
from kata.core import packing
from tests.algorithms.test_stitch_seam import _apply_matrix_to_geom, _elliptical_tube, _make_similarity_matrix


def _tubes(n: int, m: int, *, gap: float = 0.02, uv: bool = False, phase: float = 0.0) -> tuple[Geometry, Geometry]:
    lower = _elliptical_tube(n, [0, 0.1, 0.2], with_uv=uv)
    upper = _elliptical_tube(
        m, [0.2 + gap, 0.3 + gap, 0.4 + gap], phase_rad=phase, with_uv=uv, point_id_base=500, face_id_base=2000
    )
    return lower, upper


@pytest.mark.parametrize(("n", "m"), [(16, 8), (8, 16), (32, 8), (8, 32)])
@pytest.mark.parametrize("align", ["none", "rigid", "similarity"])
def test_split_rim_correspondence_is_independent_of_start_and_direction(
    n: int, m: int, align: Literal["none", "rigid", "similarity"]
) -> None:
    a, b = _tubes(n, m)
    host, part = a.point["id"][-n:], b.point["id"][:m]
    reference, _ = mesh.stitch_seam(a, b, align=align, mode="keep_split", check_subd=True, transition_rings=0)
    for h, p in [(np.roll(host, 4), part), (host, np.roll(part, 2)), (np.roll(host[::-1], 1), part[::-1])]:
        result, report = mesh.stitch_seam(
            a, b, host_loop=h, part_loop=p, align=align, mode="keep_split", check_subd=True, transition_rings=0
        )
        for side in ("host", "part"):
            np.testing.assert_allclose(result[side].point["position"], reference[side].point["position"], atol=1e-6)
            assert not len(mesh.intersecting_faces(result[side], touch=0)["crossing"])
        assert report["max_gap_after_m"] == pytest.approx(report["subd_gap_m"], abs=1e-6)


def _weighted(tube: Geometry, joint: int) -> Geometry:
    count = len(tube.point["id"])
    return tube.replace(
        point={"skin_joint": np.full((count, 1), joint), "skin_weight": np.ones((count, 1))},
        corner={"normal": np.tile(np.eye(3)[joint], (len(tube.corner["point"]), 1))},
        whole={"joints": ("h", "p")},
    )


@pytest.mark.parametrize(("n", "m"), [(16, 8), (8, 16)])
@pytest.mark.parametrize(("normal", "skin"), [("host", "part"), ("part", "host"), ("average", "blend")])
@pytest.mark.parametrize("balance", [0.0, 0.5, 1.0])
def test_split_rim_honors_position_and_channel_donors(
    n: int, m: int, normal: Literal["host", "part", "average"], skin: Literal["host", "part", "blend"], balance: float
) -> None:
    a, b = _tubes(n, m, uv=True)
    a, b = _weighted(a, 0), _weighted(b, 1)
    b = b.replace(corner={"uv": b.corner["uv"] * [-1, 1]})
    out, report = mesh.stitch_seam(
        a, b, align="none", mode="keep_split", check_subd=True, balance=balance, normal_mode=normal, skin_mode=skin
    )
    if balance == 0:
        np.testing.assert_array_equal(out["host"].point["position"], a.point["position"])
    elif balance == 1:
        np.testing.assert_array_equal(out["part"].point["position"], b.point["position"])
    else:
        np.testing.assert_allclose(out["host"].point["position"][-n:, 1], 0.21, atol=1e-6)
        np.testing.assert_allclose(out["part"].point["position"][:m, 1], 0.21, atol=1e-6)
    assert report["uv_oriented_after"] is True
    assert report["uv_synced"]
    expected = np.array([normal != "part", normal != "host", False], dtype=float)
    expected /= np.linalg.norm(expected)
    for key, count, start in (("host", n, 2 * n), ("part", m, 0)):
        geo = out[key]
        rows = np.arange(start, start + count)
        cn = geo.corner["normal"][np.isin(geo.corner["point"], rows)]
        np.testing.assert_allclose(cn, np.broadcast_to(expected, cn.shape), atol=1e-6)
        weights = geo.point["skin_weight"][rows]
        names = np.asarray(geo.whole["joints"])[geo.point["skin_joint"][rows]]
        h = np.sum(weights * (names == "h"), axis=1)
        np.testing.assert_allclose(h, {"host": 1, "part": 0, "blend": 0.5}[skin], atol=1e-6)


def test_unrepresentable_fine_rim_reports_gap_without_editing_host() -> None:
    a, b = _tubes(16, 8)
    xyz = a.point["position"].copy()
    xyz[-1, 1] += 0.02
    a = a.replace(point={"position": xyz})
    out, report = mesh.stitch_seam(a, b, mode="keep_split", check_subd=True)
    np.testing.assert_array_equal(out["host"].point["position"], xyz)
    assert report["max_gap_after_m"] > 0
    assert any("gap" in warning for warning in report["warnings"])


def test_reversed_faces_are_rejected_but_reversed_ids_are_valid() -> None:
    a, b = _tubes(8, 8)
    backwards = b.replace(corner={"point": b.corner["point"].reshape(-1, 4)[:, ::-1].ravel()})
    with pytest.raises(ValueError, match="winding"):
        mesh.stitch_seam(a, backwards, align="rigid")
    with pytest.raises(ValueError, match="winding"):
        topology.bridge_loops(a, backwards)
    joined, _ = topology.bridge_loops(a, b, loop_a=a.point["id"][-8:][::-1], loop_b=b.point["id"][:8])
    assert not len(mesh.intersecting_faces(joined, touch=0)["crossing"])


@pytest.mark.parametrize("align", ["rigid", "similarity"])
@pytest.mark.parametrize("shape", ["coplanar", "flared", "flat_ring", "mixed"])
def test_winding_survives_tangent_rim_neighbors(shape: str, align: Literal["rigid", "similarity"]) -> None:
    a, b = _tubes(8, 8, gap=0.01)
    xyz = b.point["position"].copy()
    if shape in {"coplanar", "mixed"}:
        xyz[8] = [0.07, 0.21 if shape == "coplanar" else 0.209, 0]
    else:
        xyz[8:16, 1] = 0.21
        xyz[8:16, [0, 2]] *= 1.15
        if shape == "flared":
            xyz[8:16, 1] += 0.05 * (1 - np.cos(np.arange(8) * np.pi / 4))
    upper = b.replace(point={"position": xyz})
    joined, _ = mesh.stitch_seam(a, upper, align=align)
    assert np.ptp(joined["geometry"].point["position"][:, 1]) == pytest.approx(0.4)
    assert not len(mesh.intersecting_faces(joined["geometry"], touch=0)["crossing"])
    reversed_upper = upper.replace(corner={"point": upper.corner["point"].reshape(-1, 4)[:, ::-1].ravel()})
    with pytest.raises(ValueError, match="winding"):
        mesh.stitch_seam(a, reversed_upper, align=align)


def _flat_flange(*, one_ulp: bool = False, dip: float = 0.0) -> tuple[Geometry, Geometry]:
    host, part = _tubes(8, 8, gap=0.01)
    xyz = part.point["position"].copy()
    xyz[8:16, 1] = xyz[0, 1] - dip
    xyz[8:16, [0, 2]] *= 1.15
    if one_ulp:
        xyz[8, 1] = np.nextafter(xyz[8, 1], np.float32(-np.inf))
    return host, part.replace(point={"position": xyz})


def _assert_flange_winding(
    host: Geometry, part: Geometry, align: Literal["rigid", "similarity"], scale: float = 1.0
) -> None:
    reverse, _ = mesh.flip_faces(part)
    for explicit in (False, True):
        host_loop = host.point["id"][-8:] if explicit else None
        part_loop = part.point["id"][:8] if explicit else None
        joined, _ = mesh.stitch_seam(host, part, host_loop=host_loop, part_loop=part_loop, align=align)
        result = joined["geometry"]
        assert np.ptp(result.point["position"][:, 1]) == pytest.approx(0.4 * scale, abs=1e-6 * scale)
        assert not len(mesh.intersecting_faces(result, touch=0)["crossing"])
        with pytest.raises(ValueError, match="winding"):
            mesh.stitch_seam(host, reverse, host_loop=host_loop, part_loop=part_loop, align=align)


@pytest.mark.parametrize("align", ["rigid", "similarity"])
@pytest.mark.parametrize("placement", ["rotated", "translated", "one_ulp"])
def test_flat_flange_winding_is_stable_at_float32_precision(
    align: Literal["rigid", "similarity"], placement: str
) -> None:
    host, part = _flat_flange(one_ulp=placement == "one_ulp")
    if placement == "rotated":
        part = _apply_matrix_to_geom(part, _make_similarity_matrix([0, 0, 1], 3, [0, 0, 0]))
    if placement == "translated":
        part = _apply_matrix_to_geom(part, _make_similarity_matrix([1, 0, 0], 25, [0, 1, 0]))
    _assert_flange_winding(host, part, align)


@pytest.mark.parametrize("align", ["rigid", "similarity"])
@pytest.mark.parametrize("scale", [1 / 16, 1.0, 16.0])
@pytest.mark.parametrize(
    ("axis", "degrees", "shift"),
    [([0, 0, 1], 3, -0.1875), ([0, 0, 1], 3, -0.21875), ([1, 0, 0], 13, -0.1875), ([1, 2, 3], 11, -0.1875)],
)
def test_common_translation_after_storing_rotation_preserves_winding(
    align: Literal["rigid", "similarity"], scale: float, axis: list[float], degrees: int, shift: float
) -> None:
    host, part = _flat_flange()
    # Composing the transforms would round only once and erase the stored rotation error.
    rotated = _apply_matrix_to_geom(part, _make_similarity_matrix(axis, degrees, [0, 0, 0]))

    def placed(g: Geometry) -> Geometry:
        xyz = scale * (g.point["position"].astype(np.float64) + np.array([0, shift, 0]))
        moved = g.replace(point={"position": xyz})
        np.testing.assert_array_equal(moved.point["position"], xyz)
        return moved

    _assert_flange_winding(placed(host), placed(rotated), align, scale)


@pytest.mark.parametrize("align", ["rigid", "similarity"])
@pytest.mark.parametrize("dip", [10e-6, 41e-6, 42e-6, 50e-6, 0.0005, 0.002])
@pytest.mark.parametrize(("scale", "angle", "dy"), [(1.0, 0, 0.0), (0.125, 3, -0.1875), (8.0, 13, -0.21875)])
def test_shallow_lip_cannot_reverse_the_body_side(
    align: Literal["rigid", "similarity"], dip: float, scale: float, angle: int, dy: float
) -> None:
    host, part = _flat_flange(dip=dip)
    turned = _apply_matrix_to_geom(part, _make_similarity_matrix([0, 0, 1], angle, [0, 0, 0]))
    placement = _make_similarity_matrix([0, 0, 1], 0, [0, dy * scale, 0], scale)
    _assert_flange_winding(
        _apply_matrix_to_geom(host, placement), _apply_matrix_to_geom(turned, placement), align, scale
    )


@pytest.mark.parametrize("segments", [2, 4, 8])
def test_subdividing_the_lip_does_not_change_winding(segments: int) -> None:
    host, part = _flat_flange(dip=0.0005)
    xyz = part.point["position"]
    lip = np.linspace(xyz[:8], xyz[8:16], segments + 1).reshape(-1, 3)
    subdivided = _elliptical_tube(8, list(range(segments + 2)), point_id_base=500)
    subdivided = subdivided.replace(point={"position": np.vstack([lip, xyz[16:]])})
    _assert_flange_winding(host, subdivided, "rigid")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("dip", "rise"), [(0.002, 0.002), (0.02, 0.2), (0.002, 0.0)])
def test_fitted_rim_refuses_unresolved_turnbacks(dip: float, rise: float, *, reverse: bool) -> None:
    host, part = _flat_flange(dip=dip)
    xyz = part.point["position"].copy()
    xyz[16:, 1] = xyz[0, 1] + rise
    xyz[16:, [0, 2]] *= 1.3
    part = part.replace(point={"position": xyz})
    if reverse:
        part = part.replace(corner={"point": part.corner["point"].reshape(-1, 4)[:, ::-1].ravel()})
    with pytest.raises(ValueError, match="ambiguous surface winding"):
        mesh.stitch_seam(host, part, part_loop=part.point["id"][:8], align="rigid")


@pytest.mark.parametrize("align", ["rigid", "similarity"])
def test_fitted_lip_must_not_cross_the_host(align: Literal["rigid", "similarity"]) -> None:
    host, part = _flat_flange(dip=0.002)
    xyz = host.point["position"].copy()
    xyz[8:16, 1] = 0.198
    xyz[8:16, [0, 2]] *= 1.25
    host = host.replace(point={"position": xyz})
    assert not len(mesh.intersecting_faces(host, part, touch=0)["crossing"])
    aligned = part.replace(point={"position": part.point["position"] + [0, -0.01, 0]})
    assert len(mesh.intersecting_faces(host, aligned, touch=0)["crossing"])
    with pytest.raises(ValueError, match="crossing"):
        mesh.stitch_seam(host, part, align=align)


def test_crossing_on_a_disconnected_piece_does_not_block_a_clean_join() -> None:
    tube, part = _flat_flange(dip=0.002)
    other = Geometry.polygons([[0, 0.35, 0.002], [0.1, 0.35, 0.002], [0, 0.38, 0.01]], [[0, 1, 2]])
    assert len(mesh.intersecting_faces(other, part, touch=0)["crossing"])
    host, _ = mesh.combine(tube=tube, other=other, order=["tube", "other"])
    tube_ids = host.point["id"][: len(tube.point["id"])]
    _, report = mesh.stitch_seam(host, part, host_loop=tube_ids[-8:], part_loop=part.point["id"][:8], align="rigid")
    assert report["welded_points"] == 8


def _crossings(g: Geometry) -> set[tuple[int, ...]]:
    return set(map(tuple, mesh.intersecting_faces(g, touch=0)["crossing"].tolist()))


def _cuff(sx: float, sz: float) -> tuple[Geometry, Geometry]:
    host = _elliptical_tube(8, [0, 0.1, 0.2])
    host = host.replace(point={"position": host.point["position"] * [sx, 1, sz]})
    part = _elliptical_tube(8, [0.21, 0.23, 0.23, 0.215], point_id_base=500, face_id_base=2000)
    xyz = part.point["position"].copy()
    xyz[16:, [0, 2]] *= 1.025
    return host, part.replace(point={"position": xyz})


@pytest.mark.parametrize("mode", ["weld", "keep_split"])
@pytest.mark.parametrize(
    ("sx", "sz", "align"), [(1.04, 1.04, "rigid"), (1.06, 0.96, "rigid"), (1.06, 0.96, "similarity")]
)
def test_blending_refuses_new_self_crossings_on_either_side(
    mode: Literal["weld", "keep_split"], sx: float, sz: float, align: Literal["rigid", "similarity"]
) -> None:
    host, part = _cuff(sx, sz)
    assert not len(mesh.intersecting_faces(part, touch=0)["crossing"])
    assert not len(mesh.intersecting_faces(host, part, touch=0)["crossing"])
    with pytest.raises(ValueError, match="self-crossing"):
        mesh.stitch_seam(host, part, align=align, mode=mode)
    with pytest.raises(ValueError, match="self-crossing"):
        mesh.stitch_seam(part, host, align=align, mode=mode, balance=1.0)


def test_cuff_crossing_with_a_stationary_face_is_detected() -> None:
    host, part = _cuff(1.04, 1.04)
    with pytest.raises(ValueError, match=r"self-crossing faces 2000 and 2016"):
        mesh.stitch_seam(host, part, align="rigid", transition_rings=0)


def test_clean_cuff_and_inherited_self_crossings_survive_blending() -> None:
    host, part = _cuff(1.0, 1.0)
    out, _ = mesh.stitch_seam(host, part, align="rigid")
    assert not len(mesh.intersecting_faces(out["geometry"], touch=0)["crossing"])

    host, part = _cuff(1.04, 1.04)
    xyz = part.point["position"].copy()
    xyz[:8, [0, 2]] *= 1.041
    crossed = part.replace(point={"position": xyz})
    result, _ = mesh.stitch_seam(host, crossed, align="rigid", mode="keep_split")
    assert set() < _crossings(result["part"]) <= _crossings(crossed)

    xyz = part.point["position"].copy()
    xyz[:8, [0, 2]] *= 1.037
    crossed = part.replace(point={"position": xyz})
    assert len(mesh.intersecting_faces(crossed, touch=0)["crossing"])
    with pytest.raises(ValueError, match="self-crossing"):
        mesh.stitch_seam(host, crossed, align="rigid", mode="keep_split")


def test_unrotated_symmetric_cuff_keeps_exact_identity_rotation_and_zero_planes() -> None:
    host, part = _cuff(1.04, 1.04)
    xyz = part.point["position"].copy()
    xyz[:8, [0, 2]] *= 1.041
    crossed = part.replace(point={"position": xyz})
    result, report = mesh.stitch_seam(host, crossed, align="rigid", mode="keep_split")
    np.testing.assert_array_equal(np.asarray(report["transform"])[:3, :3], np.eye(3))
    zeros = crossed.point["position"][:, [0, 2]] == 0.0
    assert np.any(zeros)
    np.testing.assert_array_equal(result["part"].point["position"][:, [0, 2]][zeros], 0.0)


def test_blending_ignores_existing_crossings_in_disconnected_geometry() -> None:
    host, part = _cuff(1.01, 1.01)
    other = Geometry.polygons(
        [[1, 0, 0], [2, 0, 0], [1, 1, 0], [1.2, 0.2, -1], [1.2, 0.2, 1], [1.5, 1, 0]],
        [[0, 1, 2], [3, 4, 5]],
    )
    assert len(mesh.intersecting_faces(other, touch=0)["crossing"])
    combined, _ = mesh.combine(part=part, other=other, order=["part", "other"])
    result, _ = mesh.stitch_seam(host, combined, part_loop=combined.point["id"][:8], align="rigid", mode="keep_split")
    assert set() < _crossings(result["part"]) <= _crossings(combined)


def test_crossing_with_a_separate_component_is_not_a_self_crossing_of_the_cuff() -> None:
    host, part = _cuff(1.01, 1.01)
    other = Geometry.polygons([[0.0601, 0.211, 0.0001], [0.0609, 0.211, 0.0001], [0.0601, 0.213, 0.0001]], [[0, 1, 2]])
    combined, _ = mesh.combine(part=part, other=other, order=["part", "other"])
    assert not len(mesh.intersecting_faces(combined, touch=0)["crossing"])
    result, _ = mesh.stitch_seam(host, combined, part_loop=combined.point["id"][:8], align="rigid", mode="keep_split")
    introduced = mesh.intersecting_faces(result["part"], touch=0)["crossing"]
    assert len(introduced)
    assert np.all(np.any(introduced == combined.face["id"][-1], axis=1))


def _refined_profile(
    dip: float, outer: float, segment: int, extra: int, *, triangles: bool = False
) -> tuple[Geometry, Geometry]:
    host, part = _flat_flange(dip=dip)
    profile = part.point["position"].copy().reshape(3, 8, 3)
    profile[2, :, 0] *= outer
    profile[2, :, 2] *= outer
    # Subdivide only the existing straight edges. Include a sample close to the start of the body.
    start, end = profile[segment : segment + 2].astype(np.float64)
    params = np.linspace(0.025 if segment else 1 / (extra + 1), 1, extra, endpoint=False)
    inserts = start + params[:, None, None] * (end - start)
    rings = np.concatenate([profile[: segment + 1], inserts, profile[segment + 1 :]])
    refined = _elliptical_tube(8, list(range(len(rings))), point_id_base=500, face_id_base=2000)
    xyz = rings.reshape(-1, 3)
    if triangles:
        return host, Geometry.polygons(xyz, packing.triangles(refined), point_ids=refined.point["id"])
    return host, refined.replace(point={"position": xyz})


@pytest.mark.parametrize("align", ["rigid", "similarity"])
@pytest.mark.parametrize("segment", [0, 1], ids=["lip", "body"])
@pytest.mark.parametrize("extra", [0, 1, 2, 4])
@pytest.mark.parametrize("triangles", [False, True])
def test_straight_edge_refinement_preserves_turnback_and_clearance(
    align: Literal["rigid", "similarity"], segment: int, extra: int, *, triangles: bool
) -> None:
    host, part = _refined_profile(50e-6, 1.0, segment, extra, triangles=triangles)
    _assert_flange_winding(host, part, align)
    host, part = _refined_profile(0.02, 1.3, segment, extra, triangles=triangles)
    flipped, _ = mesh.flip_faces(part)
    for piece in (part, flipped):
        for loop in (None, piece.point["id"][:8]):
            with pytest.raises(ValueError, match="ambiguous surface winding"):
                mesh.stitch_seam(host, piece, align=align, part_loop=loop)


@pytest.mark.parametrize("shape", ["shallow", "thin", "single"])
def test_nearly_tangent_flange_needs_an_informative_next_ring(shape: str) -> None:
    host, part = _flat_flange()
    xyz = part.point["position"].copy()
    if shape == "single":
        xyz[8, 1] -= 5e-5
    else:
        if shape == "thin":
            xyz[8:16, [0, 2]] = xyz[:8, [0, 2]] * 1.005
        xyz[8:16, 1] -= 1e-6
    _assert_flange_winding(host, part.replace(point={"position": xyz}), "rigid")
    xyz[16:, 1] = xyz[0, 1]
    xyz[16:, [0, 2]] *= 1.3
    with pytest.raises(ValueError, match=r"ambiguous.*winding"):
        mesh.stitch_seam(host, part.replace(point={"position": xyz}), part_loop=part.point["id"][:8], align="rigid")


def test_fitted_rim_needs_a_known_surface_side() -> None:
    a, _ = _tubes(8, 8)
    b = _elliptical_tube(8, [0.21, 0.31], point_id_base=500)
    xyz = b.point["position"].copy()
    xyz[8::2, 1] = 0.19
    with pytest.raises(ValueError, match="ambiguous"):
        mesh.stitch_seam(a, b.replace(point={"position": xyz}), part_loop=b.point["id"][:8], align="rigid")


def _uv_bands(n: int, m: int, phase: float = 0.0) -> tuple[Geometry, Geometry]:
    a, b = _tubes(n, m, uv=True, gap=0.1, phase=phase)
    a = a.replace(corner={"uv": a.corner["uv"] * [1, 0.3]})
    b = b.replace(corner={"uv": b.corner["uv"] * [1, 0.3] + [0, 0.7]})
    return a, b


@pytest.mark.parametrize("rows", [1, 2, 4])
@pytest.mark.parametrize(("n", "m"), [(8, 8), (8, 16), (16, 8)])
def test_bridge_retains_uv_cut_on_every_ring(rows: int, n: int, m: int) -> None:
    a, b = _uv_bands(n, m)
    result, _ = topology.bridge_loops(a, b, rows=rows)
    _assert_clean_uv(a, b, result, 1)


def _assert_clean_uv(a: Geometry, b: Geometry, result: Geometry, islands: int) -> None:
    uv = result.corner["uv"]
    old = np.vstack([a.corner["uv"], b.corner["uv"]])
    np.testing.assert_array_equal(uv[: len(old)], old)
    triangles = packing.fan(np.arange(len(uv)), result.face["size"])
    x, y, z = uv[triangles].transpose(1, 0, 2)
    signed_area = np.linalg.det(np.stack((y - x, z - x), axis=1))
    assert np.all(signed_area * signed_area[0] > 0)
    inspect = texture.uv_inspect(result)
    assert inspect["flipped_triangles"] == 0
    assert inspect["overlap_fraction"] == pytest.approx(0)
    assert inspect["islands"] == islands


@pytest.mark.parametrize("phase", [np.pi / 4, -np.pi / 4, np.pi])
def test_staggered_uv_cuts_need_a_route_between_rims(phase: float) -> None:
    a, b = _uv_bands(8, 8, phase)
    with pytest.raises(ValueError, match=r"UV.*row"):
        topology.bridge_loops(a, b, rows=1)
    result, _ = topology.bridge_loops(a, b, rows=2)
    _assert_clean_uv(a, b, result, 1)


def _panels(tube: Geometry, count: int) -> Geometry:
    uv = tube.corner["uv"].copy().reshape(-1, 8, 4, 2)
    panels = np.arange(8) * count // 8
    uv[..., 0] = 0.8 * uv[..., 0] + 0.2 * panels[:, None] / count
    return tube.replace(corner={"uv": uv.reshape(-1, 2)})


@pytest.mark.parametrize(("lower", "upper"), [(2, 2), (4, 4), (2, 4), (4, 2)])
def test_bridge_uv_island_layout_must_span_area(lower: int, upper: int) -> None:
    a, b = _uv_bands(8, 8)
    a, b = _panels(a, lower), _panels(b, upper)
    result, _ = topology.bridge_loops(a, b)
    _assert_clean_uv(a, b, result, min(lower, upper))


@pytest.mark.parametrize("rows", [1, 2])
def test_bridge_uvs_cannot_fold_over_retained_rim_faces(rows: int) -> None:
    a, b = _uv_bands(8, 8)
    low = a.replace(corner={"uv": a.corner["uv"] + [0, 0.7]})
    high = b.replace(corner={"uv": b.corner["uv"] - [0, 0.7]})
    with pytest.raises(ValueError, match=r"UV.*separate.*island"):
        topology.bridge_loops(low, high, rows=rows)
    with pytest.raises(ValueError, match=r"UV.*separate.*island"):
        topology.bridge_loops(*_tubes(16, 12, uv=True), rows=rows)


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_bridge_checks_both_sides_of_the_uv_strip(side: str) -> None:
    a, b = _uv_bands(8, 8)
    if side == "lower":
        a = a.replace(corner={"uv": a.corner["uv"] * [1, -1] + [0, 0.6]})
    else:
        b = b.replace(corner={"uv": b.corner["uv"] * [1, -1] + [0, 1.4]})
    with pytest.raises(ValueError, match=r"UV.*fold"):
        topology.bridge_loops(a, b)


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("half_gap", [0.0009, 0.0001])
def test_bridge_panel_overlap_is_independent_of_raster_samples(rows: int, half_gap: float) -> None:
    for phase in (0.0, np.pi):
        a, b = _tubes(8, 8, gap=0.1, uv=True, phase=phase)
        scale = [1, 0.5 - half_gap]
        lo = _panels(a.replace(corner={"uv": a.corner["uv"] * scale}), 2)
        hi = _panels(b.replace(corner={"uv": b.corner["uv"] * scale + [0, 0.5 + half_gap]}), 2)
        if phase == 0:
            joined, _ = topology.bridge_loops(lo, hi, rows=rows)
            _assert_clean_uv(lo, hi, joined, 2)
        else:
            with pytest.raises(ValueError, match=r"UV.*overlap"):
                topology.bridge_loops(lo, hi, rows=rows)


def test_bridge_rejects_overlapping_panels_even_when_every_cut_connects() -> None:
    a, b = _uv_bands(8, 8, np.pi)
    with pytest.raises(ValueError, match=r"UV.*overlap"):
        topology.bridge_loops(_panels(a, 2), _panels(b, 2), rows=1)


@pytest.mark.parametrize("m", [8, 9])
def test_bridge_rejects_flat_uv_faces_even_when_cuts_match(m: int) -> None:
    a, b = _tubes(8, m, uv=True)
    a = a.replace(corner={"uv": a.corner["uv"] * [1, 0.5]})
    b = b.replace(corner={"uv": b.corner["uv"] * [1, 0.5] + [0, 0.5]})
    with pytest.raises(ValueError, match=r"UV.*area"):
        topology.bridge_loops(a, b, all_quad=False, rows=1)


@pytest.mark.parametrize("rows", [1, 2])
def test_bridge_refuses_coincident_rims(rows: int) -> None:
    with pytest.raises(ValueError, match="weld"):
        topology.bridge_loops(*_tubes(8, 8, gap=0), rows=rows)


def test_zero_length_boundary_edge_is_rejected() -> None:
    a, b = _tubes(8, 8)
    points = b.point["position"].copy()
    points[0] = points[1]
    collapsed = b.replace(point={"position": points})
    with pytest.raises(ValueError, match="zero-length"):
        mesh.stitch_seam(a, collapsed)
    with pytest.raises(ValueError, match="zero-length"):
        topology.bridge_loops(a, collapsed)


def test_self_bridge_refuses_edges_already_in_use() -> None:
    with pytest.raises(ValueError, match="non-manifold"):
        topology.bridge_loops(_elliptical_tube(8, [0, 0.2]), rows=1)


def test_disconnected_fan_at_selected_rim_is_not_a_manifold() -> None:
    a = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1], [0, -1, 0]],
        [[0, 2, 1], [0, 4, 3], [0, 3, 5], [3, 4, 5], [4, 0, 5]],
    )
    b = Geometry.polygons([[0, 0.1, 0], [1, 0.1, 0], [0, 0.1, 1]], [[0, 1, 2]])
    with pytest.raises(ValueError, match=r"pinch|fan"):
        mesh.stitch_seam(a, b)
    with pytest.raises(ValueError, match=r"pinch|fan"):
        topology.bridge_loops(a, b)


@pytest.mark.parametrize("level", ["point", "face"])
def test_bridge_ids_wrap_without_collisions(level: str) -> None:
    a, b = _tubes(8, 8)
    ids = getattr(b, level)["id"].copy()
    ids[:3] = [np.iinfo(np.uint64).max, 0, 2]
    b = b.replace(**{level: {"id": ids}})
    result, report = topology.bridge_loops(a, b)
    old = np.concatenate([getattr(a, level)["id"], ids])
    actual = getattr(result, level)["id"]
    np.testing.assert_array_equal(actual[: len(old)], old)
    assert len(np.unique(actual)) == len(actual)
    assert actual[len(old) :].tolist() == report[f"bridge_{level}_ids"]


def test_rotated_disjoint_uv_island_is_not_realigned_by_stitch() -> None:
    a, b = _tubes(12, 12, gap=0, uv=True)
    b = b.replace(corner={"uv": [3, 2] - b.corner["uv"]})
    check = mesh.seam_check(a, b)
    assert check["compatible"]
    assert check["uv_classification"] == "disjoint_uv_islands"
    parts, report = mesh.stitch_seam(a, b, align="none", mode="keep_split")
    assert report["uv_oriented_after"]
    assert not report["uv_synced"]
    np.testing.assert_array_equal(parts["part"].corner["uv"], b.corner["uv"])


@pytest.mark.parametrize("mode", ["keep_split", "weld"])
@pytest.mark.parametrize("v", [[0.5, 0.25, 0.5, 0.75, 1], [0, 0.25, 0.5, 0.25, 0.5]])
def test_stitch_checks_whole_uv_island_before_reflecting(mode: str, v: list[float]) -> None:
    host = _elliptical_tube(8, [0, 0.1, 0.2], with_uv=True)
    part = _elliptical_tube(8, [0.2, 0.3, 0.4, 0.5, 0.6], with_uv=True, point_id_base=500, face_id_base=2000)
    uv = part.corner["uv"].copy()
    uv[:, 0] += 2
    # Fold a single band while keeping both neighboring UV edges connected.
    uv[:, 1] = np.interp(uv[:, 1], np.linspace(0, 1, len(v)), v)
    part = part.replace(corner={"uv": uv})
    assert texture.uv_inspect(part)["flipped_triangles"] == 16
    parts, report = mesh.stitch_seam(host, part, mode=mode, align="none")
    joined = parts["part" if mode == "keep_split" else "geometry"]
    np.testing.assert_array_equal(joined.corner["uv"][-len(uv) :], uv)
    assert texture.uv_inspect(joined)["flipped_triangles"] == 16
    assert report["uv_oriented_after"] is False
    assert report["uv_flipped_triangles_before"] == 16
    assert report["uv_flipped_triangles_after"] == 16
    assert not report["uv_synced"]
    assert any("16 flipped" in w for w in report["warnings"])


def test_stitch_reflection_only_changes_the_inverted_rim_island() -> None:
    host, part = _tubes(8, 8, gap=0, uv=True)
    uv = part.corner["uv"].copy()
    uv[:32, 0] = 3 - uv[:32, 0]
    part = part.replace(corner={"uv": uv})
    parts, report = mesh.stitch_seam(host, part, align="none", mode="keep_split")
    assert report["uv_synced"]
    assert report["uv_flipped_triangles_before"] == 16
    assert report["uv_flipped_triangles_after"] == 0
    assert texture.uv_inspect(parts["part"])["flipped_triangles"] == 0
    np.testing.assert_array_equal(parts["part"].corner["uv"][32:], uv[32:])


@pytest.mark.parametrize("case", ["shared", "swapped", "folded", "marked"])
def test_weld_shared_uv_edge_checks_swapped_endpoints_and_both_windings(case: str) -> None:
    left = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], range(4), 4)
    right = left.replace(point={"position": left.point["position"] + [1, 0, 0]})
    uv = np.array([[0, 1], [0.5, 1], [0.5, 0], [0, 0]], dtype=np.float32)
    left = left.replace(corner={"uv": uv})
    if case == "marked":
        left = left.replace(edge={"point": [[1, 2]], "seam": [True]})
    if case == "shared":
        other = uv + np.array([0.5, 0])
    elif case == "folded":
        other = uv * [-1, 1] + [0.5, 0]
    else:
        other = [0.5, 1] - uv
    right = right.replace(corner={"uv": other})
    _, report = mesh.combine(left=left, right=right, validate_seams=True, weld_tolerance_m=1e-5)
    seam = report["seams"][0]
    check = mesh.seam_check(left, right, partial=True)
    for result in (seam, check):
        assert result["uv_classification"] == ("disjoint_uv_islands" if case == "marked" else "shared_uv_island")
        assert result["uv_oriented"] == (case in ("shared", "marked"))
    if case == "swapped":
        assert any("UV orientation disagrees along seam" in w for w in report["warnings"])
    elif case == "folded":
        assert any("2 flipped" in w for w in report["warnings"])
    else:
        assert report["warnings"] == []
