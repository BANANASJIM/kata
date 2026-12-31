"""Tests for `deform.surface_conform` (ARAP/Poisson/harmonic surface conforming, clearance, and recipes)."""

import itertools
import shutil
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import DTypeLike

import kata
from kata.algorithms import connect, deform, shape, simulate, source


def _plane_grid(
    dims: tuple[int, int],
    bounds: tuple[tuple[float, float], tuple[float, float]],
    z: float = 0.0,
    *,
    quads: bool = False,
    id_base: int = 0,
) -> kata.Geometry:
    nx, ny = dims
    x_span, y_span = bounds
    xs = np.linspace(x_span[0], x_span[1], nx, dtype=np.float32)
    ys = np.linspace(y_span[0], y_span[1], ny, dtype=np.float32)
    positions = np.array([[x, y, z] for y in ys for x in xs], dtype=np.float32)
    faces: list[list[int]] = []
    for row_y in range(ny - 1):
        for col_x in range(nx - 1):
            a, b = row_y * nx + col_x, row_y * nx + col_x + 1
            c, d = (row_y + 1) * nx + col_x, (row_y + 1) * nx + col_x + 1
            if quads:
                faces.append([a, b, d, c])
            else:
                faces.extend([[a, b, d], [a, d, c]])
    size = 4 if quads else 3
    return kata.Geometry.polygons(
        positions,
        faces,
        size,
        point_ids=np.arange(id_base, id_base + len(positions), dtype=np.uint64),
        face_ids=np.arange(id_base, id_base + len(faces), dtype=np.uint64),
    )


def _curved_support(radius: float = 0.35, nx: int = 13, ny: int = 9, *, id_base: int = 1000) -> kata.Geometry:
    angles = np.linspace(-0.5, 0.5, nx, dtype=np.float64)
    ys = np.linspace(-0.3, 0.3, ny, dtype=np.float64)
    positions = np.array(
        [[radius * np.sin(a), y, radius * (np.cos(a) - 1.0)] for y in ys for a in angles],
        dtype=np.float32,
    )
    tris: list[list[int]] = []
    for row_y in range(ny - 1):
        for col_x in range(nx - 1):
            a, b = row_y * nx + col_x, row_y * nx + col_x + 1
            c, d = (row_y + 1) * nx + col_x, (row_y + 1) * nx + col_x + 1
            tris.extend([[a, b, d], [a, d, c]])
    return kata.Geometry.polygons(
        positions,
        tris,
        3,
        point_ids=np.arange(id_base, id_base + len(positions), dtype=np.uint64),
        face_ids=np.arange(id_base, id_base + len(tris), dtype=np.uint64),
    )


def _append_ring_tris(tris: list[list[int]], base0: int, base1: int, sides: int, *, flip: bool = False) -> None:
    for s in range(sides):
        sn = (s + 1) % sides
        if flip:
            tris.extend([[base0 + s, base1 + s, base0 + sn], [base0 + sn, base1 + s, base1 + sn]])
        else:
            tris.extend([[base0 + s, base1 + s, base1 + sn], [base0 + s, base1 + sn, base0 + sn]])


def _ring_points(radius: float, z: float, sides: int) -> list[list[float]]:
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    return [[float(radius * np.cos(a)), float(radius * np.sin(a)), float(z)] for a in angles]


def _closed_dome(radius: float = 0.12, rings: int = 4, sides: int = 24, *, id_base: int = 0) -> kata.Geometry:
    positions: list[list[float]] = [[0.0, 0.0, radius]]
    for r in range(1, rings + 1):
        phi = (0.5 * np.pi) * r / rings
        positions.extend(_ring_points(radius * np.sin(phi), radius * np.cos(phi), sides))
    back_rings = [1 + (rings - 1) * sides]
    for br in range(1, rings):
        back_rings.append(len(positions))
        positions.extend(_ring_points(radius * (rings - br) / rings, 0.0, sides))
    back_center = len(positions)
    positions.append([0.0, 0.0, 0.0])

    tris: list[list[int]] = [[0, 1 + s, 1 + (s + 1) % sides] for s in range(sides)]
    for r in range(1, rings):
        _append_ring_tris(tris, 1 + (r - 1) * sides, 1 + r * sides, sides)
    back_start = len(tris)
    for outer_base, inner_base in itertools.pairwise(back_rings):
        _append_ring_tris(tris, outer_base, inner_base, sides, flip=True)
    innermost = back_rings[-1]
    tris.extend([[back_center, innermost + (s + 1) % sides, innermost + s] for s in range(sides)])

    back_mask = np.zeros(len(tris), dtype=bool)
    back_mask[back_start:] = True
    return kata.Geometry.polygons(
        np.asarray(positions, dtype=np.float32),
        tris,
        3,
        point_ids=np.arange(id_base, id_base + len(positions), dtype=np.uint64),
        face_ids=np.arange(id_base, id_base + len(tris), dtype=np.uint64),
    ).replace(face={"region/back": back_mask})


def test_surface_conform_spec_reads_support_at_not_live() -> None:
    spec = kata.spec("surface_conform")
    assert spec["kind"] == "step"
    assert spec["inputs"]["support"]["read"] == "at"


@pytest.mark.parametrize("falloff", ["arap", "poisson", "harmonic"])
def test_surface_conform_curved_and_tilted_support_across_falloffs(falloff: str) -> None:
    dome = _closed_dome(id_base=10)
    curved = _curved_support(id_base=1000)
    out, report = deform.surface_conform(dome, curved, region="back", offset_m=0.002, falloff=falloff)
    assert report["falloff"] == falloff
    assert report["folds"]["inverted"] == 0
    assert report["folds"]["collapsed"] == 0
    assert report["support_crossings"] == 0
    assert report["self_crossings"] == 0
    assert report["penetrating"] == 0
    assert report["max_contact_error_m"] < 1e-3
    assert report["min_gap_m"] is not None
    assert report["min_gap_m"] > 0.001
    assert float(out.point["position"][0, 2]) > 0.08

    # Tilted flat support rotates the dome cleanly without folding.
    angle = np.radians(25.0)
    rot = np.array(
        [[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]],
        dtype=np.float32,
    )
    flat = _plane_grid((5, 5), ((-0.5, 0.5), (-0.5, 0.5)), 0.0, id_base=2000)
    tilted = flat.replace(point={"position": flat.point["position"] @ rot.T + [0.0, 0.0, 0.05]})
    out_tilt, tilt_rep = deform.surface_conform(dome, tilted, region="back", offset_m=0.002, falloff=falloff)
    assert tilt_rep["folds"]["inverted"] == 0
    assert tilt_rep["support_crossings"] == 0
    assert tilt_rep["penetrating"] == 0
    assert tilt_rep["max_contact_error_m"] < 1e-3
    assert float(out_tilt.point["position"][0, 0]) > 0.03


def test_surface_conform_preserves_quads_uvs_normals_morphs_and_update_rest() -> None:
    patch = _plane_grid((3, 3), ((-0.1, 0.1), (-0.1, 0.1)), 0.05, quads=True, id_base=50)
    n_pts = len(patch.point["position"])
    n_corners = len(patch.corner["point"])
    # Create an explicit UV seam across the middle column.
    uvs = np.zeros((n_corners, 2), dtype=np.float32)
    uvs[:8, 0] = 0.25
    uvs[8:, 0] = 0.75
    uvs[:, 1] = np.linspace(0.0, 1.0, n_corners, dtype=np.float32)
    normals = np.tile([0.0, 0.0, 1.0], (n_corners, 1)).astype(np.float32)
    morph = np.tile([0.0, 0.0, 0.01], (n_pts, 1)).astype(np.float32)
    patch = patch.replace(
        point={"rest": patch.point["position"].copy(), "morph/puff": morph},
        corner={"uv": uvs, "normal": normals},
        face={"region/patch": np.array([True, False, True, False])},
    )
    support = _curved_support(radius=0.5, id_base=500)

    updated, rep_true = deform.surface_conform(patch, support, offset_m=0.003, update_rest=True)
    assert rep_true["support_crossings"] == 0
    np.testing.assert_array_equal(updated.face["size"], patch.face["size"])
    np.testing.assert_array_equal(updated.point["id"], patch.point["id"])
    np.testing.assert_array_equal(updated.face["id"], patch.face["id"])
    np.testing.assert_array_equal(updated.corner["uv"], uvs)
    np.testing.assert_array_equal(updated.face["region/patch"], patch.face["region/patch"])
    assert "morph/puff" in updated.point
    np.testing.assert_allclose(updated.point["rest"], updated.point["position"], atol=1e-5)

    kept_rest, _ = deform.surface_conform(patch, support, offset_m=0.003, update_rest=False)
    np.testing.assert_array_equal(kept_rest.point["rest"], patch.point["rest"])
    assert not np.allclose(kept_rest.point["position"], patch.point["position"])


def test_surface_conform_local_falloff_support_region_and_disconnected_shell() -> None:
    strip = _plane_grid((11, 3), ((0.0, 1.0), (0.0, 0.2)), 0.0, id_base=100)
    support = _plane_grid((5, 5), ((-0.5, 1.5), (-0.5, 0.5)), 0.1, id_base=500)
    # Tag all faces as region/top to test support_region filtering.
    support = support.replace(face={"region/top": np.ones(len(support.face["size"]), dtype=bool)})
    contacts = [100, 111, 122]
    out, report = deform.surface_conform(
        strip,
        support,
        points=contacts,
        support_region="top",
        offset_m=[0.0, 0.005, 0.0],
        falloff="arap",
        falloff_m=0.45,
        enforce_clearance=False,
    )
    assert report["max_contact_error_m"] < 1e-4
    assert float(out.point["position"][11, 2]) == pytest.approx(0.105, abs=1e-4)
    # Vertices past falloff_m stay strictly at z = 0.
    far_mask = strip.point["position"][:, 0] >= 0.49
    np.testing.assert_array_equal(out.point["position"][far_mask], strip.point["position"][far_mask])

    # When points lists all n_pts in custom order, per-contact offset_m follows points order.
    tri = kata.Geometry.polygons(
        [[0.0, 0.0, 0.2], [0.2, 0.0, 0.2], [0.0, 0.2, 0.2]],
        [0, 1, 2],
        3,
        point_ids=[10, 20, 30],
    )
    ordered_out, _ = deform.surface_conform(tri, support, points=[30, 20, 10], offset_m=[0.01, 0.02, 0.03])
    np.testing.assert_allclose(ordered_out.point["position"][:, 2], [0.13, 0.12, 0.11], atol=1e-4)

    # Second disconnected triangle without contacts is reported in unbound_component_ids.
    two_shells = kata.Geometry.polygons(
        [[0, 0, 0.1], [0.2, 0, 0.1], [0, 0.2, 0.1], [0.5, 0, 0.5], [0.7, 0, 0.5], [0.5, 0.2, 0.5]],
        [[0, 1, 2], [3, 4, 5]],
        3,
        point_ids=[1, 2, 3, 4, 5, 6],
    )
    moved, disc_rep = deform.surface_conform(two_shells, support, points=[1, 2, 3], offset_m=0.0)
    assert disc_rep["unbound_component_ids"] == [4]
    assert any("disconnected" in w for w in disc_rep["warnings"])
    np.testing.assert_array_equal(moved.point["position"][3:], two_shells.point["position"][3:])


def test_surface_conform_connect_follow_soft_bindings_and_recipe_without_cycles(tmp_path: Path) -> None:
    dome = _closed_dome(id_base=10)
    support = _curved_support(id_base=1000)

    # Direct pipeline: surface_conform -> connect.bind -> connect.follow & simulate.soft_bindings.
    conformed, conf_rep = deform.surface_conform(dome, support, region="back", offset_m=0.0, falloff="arap")
    assert conf_rep["max_contact_error_m"] < 1e-3

    back_tris = np.flatnonzero(conformed.face["region/back"])
    back_rows = np.unique(conformed.corner["point"].reshape(-1, 3)[back_tris].ravel())
    back_ids = [int(conformed.point["id"][r]) for r in back_rows]
    binding = connect.bind(
        conformed,
        connections=[{"id": "back", "support": "base", "point_ids": back_ids}],
        base=support,
    )
    soft_bundle, soft_rep = simulate.soft_bindings(tolerance_m=1e-3, dome=binding)
    assert soft_rep["count"] == len(back_ids)
    assert soft_rep["max_distance_m"] < 1e-3
    assert soft_rep["warnings"] == []
    assert soft_bundle.value["attachments"]

    shifted_support = support.replace(point={"position": support.point["position"] + [0.0, 0.05, 0.02]})
    followed, _ = connect.follow(conformed, binding, base=shifted_support)
    np.testing.assert_allclose(followed.point["position"], conformed.point["position"] + [0.0, 0.05, 0.02], atol=5e-4)

    # Recipe without cycles: conform (At support) -> bind -> follow (Live support) -> edit support -> roundtrip.
    lib = kata.Library(tmp_path / "lib")
    dome_a = lib.add("dome", dome, kind="geometry", source="test", author="test", license="MIT")
    sup_a = lib.add("support", support, kind="geometry", source="test", author="test", license="MIT")
    ch = (
        kata.Character(lib)
        .apply(source.load, "support", id="load.support", value=sup_a)
        .apply(source.load, "dome", id="load.dome", value=dome_a)
        .apply(deform.surface_conform, "dome", id="conform", support="support", region="back", offset_m=0.001)
        .apply(
            connect.bind,
            "bind/dome",
            id="bind.dome",
            driven="dome",
            connections=[{"id": "back", "support": "base", "point_ids": back_ids}],
            base="support",
        )
        .apply(connect.follow, "dome", id="follow.dome", binding=kata.At("bind/dome", "bind.dome"), base="support")
    )
    before_shift = ch["dome"]
    assert isinstance(before_shift, kata.Geometry)
    shift_mat = [[1, 0, 0, 0], [0, 1, 0, 0.04], [0, 0, 1, 0], [0, 0, 0, 1]]
    ch2 = ch.apply(shape.transform, "support", id="move.support", matrix=shift_mat)
    assert "follow.dome" in ch2.receipt.recomputed
    assert "conform" not in ch2.receipt.recomputed
    after_shift = ch2["dome"]
    assert isinstance(after_shift, kata.Geometry)
    np.testing.assert_allclose(after_shift.point["position"], before_shift.point["position"] + [0, 0.04, 0], atol=5e-4)

    saved = tmp_path / "saved"
    kata.save(ch2, saved)
    shutil.rmtree(saved / "cache")
    reopened = kata.open(saved, lib)
    again = reopened["dome"]
    assert isinstance(again, kata.Geometry)
    np.testing.assert_array_equal(again.point["position"], after_shift.point["position"])


def test_offset_arrays_follow_the_array_protocol_even_with_a_mask() -> None:
    g = kata.Geometry.polygons([[0, 0, 0.1], [1, 0, 0.1], [0, 1, 0.1]], [0, 1, 2])
    floor = _plane_grid((2, 2), ((-1, 2), (-1, 2)))
    values = [0.01, 0.02, 0.03]

    class Offsets:
        def __array__(self, dtype: DTypeLike | None = None, *, copy: bool | None = None) -> np.ndarray:
            return np.array(values, dtype=dtype, copy=copy)

    for offsets in (Offsets(), np.ma.array(values, mask=[True, False, False])):
        moved, _ = deform.surface_conform(g, floor, offset_m=offsets)
        np.testing.assert_allclose(moved.point["position"][:, 2], values, atol=1e-7)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="offset_m must be finite"):
            deform.surface_conform(g, floor, offset_m=np.ma.array([bad, 0, 0], mask=[True, False, False]))


def test_surface_conform_validation_errors() -> None:
    dome = _closed_dome(id_base=10)
    support = _curved_support(id_base=1000)

    with pytest.raises(ValueError, match="at most one"):
        deform.surface_conform(dome, support, region="back", points=[10])
    with pytest.raises(ValueError, match="no region 'missing'"):
        deform.surface_conform(dome, support, region="missing")
    with pytest.raises(ValueError, match="no region 'missing'"):
        deform.surface_conform(dome, support, support_region="missing")
    with pytest.raises(ValueError, match="unknown contact point ID"):
        deform.surface_conform(dome, support, points=[999999])
    with pytest.raises(ValueError, match="empty"):
        deform.surface_conform(dome, support, points=[])
    with pytest.raises(ValueError, match="offset_m must be finite"):
        deform.surface_conform(dome, support, offset_m=float("nan"))
    with pytest.raises(ValueError, match=r"'falloff'.*one of .*got 'biharmonic'"):
        deform.surface_conform(dome, support, falloff="biharmonic")
    with pytest.raises(ValueError, match=r"falloff_m.*finite real number > 0"):
        deform.surface_conform(dome, support, falloff_m=0.0)
    with pytest.raises(ValueError, match=r"falloff_m.*finite real number > 0"):
        deform.surface_conform(dome, support, falloff_m=-0.1)
    with pytest.raises(ValueError, match="iterations"):
        deform.surface_conform(dome, support, iterations=-1)
