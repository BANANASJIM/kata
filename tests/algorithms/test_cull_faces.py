"""Tests for `mesh.cull_faces`: occlusion culling across open shells, closed volumes, recipes, and attributes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata import At, Live
from kata.algorithms import mesh, source
from kata.core.value import Geometry

if TYPE_CHECKING:
    from pathlib import Path


def _open_cylinder(  # noqa: PLR0913
    radius: float,
    y_range: tuple[float, float],
    *,
    sides: int = 16,
    rings: int = 10,
    offset: tuple[float, float] = (0.0, 0.0),
    id_offset: int = 0,
    flip: bool = False,
    uv_seam: bool = False,
) -> Geometry:
    """Build an outward-facing open quad cylinder along Y (optionally split along a UV seam)."""
    y0, y1 = y_range
    x_offset, z_offset = offset
    ys = np.linspace(y0, y1, rings + 1)
    cols = sides + 1 if uv_seam else sides
    angles = np.linspace(0.0, 2.0 * math.pi, cols, endpoint=uv_seam)
    positions: list[list[float]] = []
    for y in ys:
        for angle in angles:
            x = x_offset + radius * math.cos(angle)
            z = z_offset + radius * math.sin(angle)
            positions.append([x, float(y), z])

    quads: list[list[int]] = []
    for r in range(rings):
        row0 = r * cols
        row1 = (r + 1) * cols
        for c in range(sides):
            nxt = (c + 1) if uv_seam else ((c + 1) % sides)
            # Outward radial winding in right-handed coordinates: (0,0)->(0,1)->(1,1)->(1,0) flipped gives +r.
            quad = [row0 + c, row1 + c, row1 + nxt, row0 + nxt]
            quads.append(list(reversed(quad)) if flip else quad)

    n_pts = len(positions)
    n_faces = len(quads)
    point_ids = np.arange(n_pts, dtype=np.uint64) + np.uint64(id_offset)
    face_ids = np.arange(n_faces, dtype=np.uint64) + np.uint64(id_offset + 10_000)
    return Geometry.polygons(positions, quads, 4, point_ids=point_ids, face_ids=face_ids)


def _closed_box(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    flip: bool = False,
    id_offset: int = 0,
) -> Geometry:
    """Build a watertight outward-wound axis-aligned quad box."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    positions = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ]
    quads = [
        [0, 3, 2, 1],  # -Z
        [4, 5, 6, 7],  # +Z
        [0, 1, 5, 4],  # -Y
        [2, 3, 7, 6],  # +Y
        [0, 4, 7, 3],  # -X
        [1, 2, 6, 5],  # +X
    ]
    if flip:
        quads = [list(reversed(q)) for q in quads]
    return Geometry.polygons(
        positions,
        quads,
        4,
        point_ids=np.arange(8, dtype=np.uint64) + np.uint64(id_offset),
        face_ids=np.arange(6, dtype=np.uint64) + np.uint64(id_offset + 100),
    )


def _uv_sphere(
    *, radius: float, rings: int = 8, sectors: int = 12, center: tuple[float, float, float] = (0, 0, 0)
) -> Geometry:
    """Build a watertight outward-wound triangulated UV sphere."""
    cx, cy, cz = center
    positions: list[list[float]] = [[cx, cy + radius, cz]]
    for r in range(1, rings):
        phi = math.pi * r / rings
        y = cy + radius * math.cos(phi)
        ring_r = radius * math.sin(phi)
        for s in range(sectors):
            theta = 2.0 * math.pi * s / sectors
            positions.append([cx + ring_r * math.cos(theta), y, cz + ring_r * math.sin(theta)])
    south_idx = len(positions)
    positions.append([cx, cy - radius, cz])

    tris: list[list[int]] = []
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([0, 1 + nxt, 1 + s])
    for r in range(rings - 2):
        row0 = 1 + r * sectors
        row1 = row0 + sectors
        for s in range(sectors):
            nxt = (s + 1) % sectors
            tris.append([row0 + s, row0 + nxt, row1 + nxt])
            tris.append([row0 + s, row1 + nxt, row1 + s])
    last_row = 1 + (rings - 2) * sectors
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([last_row + s, last_row + nxt, south_idx])
    return Geometry.polygons(positions, tris, 3)


def _flat_grid(nx: int, ny: int, *, z: float = 0.0, size: float = 1.0, id_offset: int = 0) -> Geometry:
    """Build a flat +Z quad grid spanning `[0, size] x [0, size]`."""
    xs = np.linspace(0.0, size, nx + 1)
    ys = np.linspace(0.0, size, ny + 1)
    positions = [[float(x), float(y), z] for y in ys for x in xs]
    quads = [
        [r * (nx + 1) + c, r * (nx + 1) + c + 1, (r + 1) * (nx + 1) + c + 1, (r + 1) * (nx + 1) + c]
        for r in range(ny)
        for c in range(nx)
    ]
    return Geometry.polygons(
        positions,
        quads,
        4,
        point_ids=np.arange(len(positions), dtype=np.uint64) + np.uint64(id_offset),
        face_ids=np.arange(len(quads), dtype=np.uint64) + np.uint64(id_offset + 1000),
    )


def test_cull_faces_spec_and_search_discoverability() -> None:
    spec = kata.spec("cull_faces")
    assert spec["kind"] == "step"
    assert spec["module"] == "kata.algorithms.mesh"
    assert spec["inputs"]["cover"]["sequence"] is True
    assert "parameter_types" not in spec["inputs"]["cover"]
    assert mesh.cull_faces.accepts_parameter("cover") is False
    assert spec["parameters"]["mode"]["options"] == ["visibility", "rays", "inside"]
    assert "cull_faces" in [entry["id"] for entry in kata.spec(search="cull occluded faces")["steps"][:3]]
    assert "cull_faces" in [entry["id"] for entry in kata.spec(search="hidden skin under clothes")["steps"][:3]]


def test_cull_faces_closed_shells_rays_and_inside_agree_and_respect_clearance() -> None:
    # Inner open cylinder along Y in [0.0, 1.0] (R=0.10), closed outer jacket box spanning Y in [0.25, 0.75].
    torso = _open_cylinder(0.10, (0.0, 1.0), sides=12, rings=10)
    closed_cover = _closed_box((-0.12, 0.25, -0.12), (0.12, 0.75, 0.12))

    culled_rays, rep_rays = mesh.cull_faces(torso, closed_cover, mode="rays", max_distance_m=0.1)
    culled_in, rep_in = mesh.cull_faces(torso, closed_cover, mode="inside")

    assert rep_rays["warnings"] == []
    assert rep_in["warnings"] == []
    assert rep_rays["mode"] == "rays"
    assert rep_in["mode"] == "inside"
    # Rings fully inside y in [0.25, 0.75] are rings 3, 4, 5, 6 (y in [0.3, 0.7]): 4 * 12 = 48 quads.
    assert rep_rays["removed_faces"] == 48
    assert rep_in["removed_faces"] == 48
    assert rep_rays["kept_faces"] == 72
    assert rep_rays["total_faces"] == 120
    assert rep_rays["removed_fraction"] == pytest.approx(48 / 120)
    np.testing.assert_array_equal(culled_rays.face["id"], culled_in.face["id"])
    assert rep_rays["removed_face_ids"] == rep_in["removed_face_ids"]

    # Concentric spheres: test positive clearance_m (safety buffer) and negative clearance_m (poke-through tolerance).
    inner = _uv_sphere(radius=0.10)
    outer = _uv_sphere(radius=0.11)  # 10 mm outside inner

    # clearance_m=0.005 (5 mm < 10 mm gap) -> all occluded in both modes.
    _, rep_buf_ok = mesh.cull_faces(inner, outer, mode="inside", clearance_m=0.005)
    _, rep_ray_ok = mesh.cull_faces(inner, outer, mode="rays", clearance_m=0.005, max_distance_m=0.05)
    assert rep_buf_ok["removed_faces"] == len(inner.face["size"])
    assert rep_ray_ok["removed_faces"] == len(inner.face["size"])

    # clearance_m=0.015 (15 mm > 10 mm gap) -> 0 culled because inner is closer than 15 mm to cover surface.
    kept_in, rep_buf_keep = mesh.cull_faces(inner, outer, mode="inside", clearance_m=0.015)
    kept_ray, rep_ray_keep = mesh.cull_faces(inner, outer, mode="rays", clearance_m=0.015, max_distance_m=0.05)
    assert rep_buf_keep["removed_faces"] == 0
    assert rep_ray_keep["removed_faces"] == 0
    assert len(kept_in.face["size"]) == len(inner.face["size"])
    assert len(kept_ray.face["size"]) == len(inner.face["size"])

    # Slight poke-through: inner sphere (R=0.102) pokes 2 mm outside cover (R=0.100).
    poking = _uv_sphere(radius=0.102)
    tight = _uv_sphere(radius=0.100)
    assert mesh.cull_faces(poking, tight, mode="inside", clearance_m=0.0)[1]["removed_faces"] == 0
    assert mesh.cull_faces(poking, tight, mode="rays", clearance_m=0.0)[1]["removed_faces"] == 0
    # clearance_m=-0.004 tolerates up to 4 mm poke-through -> culls all faces in both modes.
    assert mesh.cull_faces(poking, tight, mode="inside", clearance_m=-0.004)[1]["removed_faces"] == len(
        poking.face["size"]
    )
    assert mesh.cull_faces(poking, tight, mode="rays", clearance_m=-0.004)[1]["removed_faces"] == len(
        poking.face["size"]
    )

    # Exact float32 boundary values (0.05 in rays, 0.01 in inside) must not be dropped by rounding.
    flat = _flat_grid(1, 1, z=0.0, size=0.1)
    exact_ray_cover = _flat_grid(1, 1, z=0.05, size=0.2)
    assert mesh.cull_faces(flat, exact_ray_cover, mode="rays", max_distance_m=0.05)[1]["removed_faces"] == 1
    exact_box = _closed_box((-0.05, -0.05, -0.05), (0.15, 0.15, 0.01))
    assert mesh.cull_faces(flat, exact_box, mode="inside", clearance_m=0.01)[1]["removed_faces"] == 1


def test_cull_faces_open_garment_shell_margin_rings_cone_and_adjacent_limb() -> None:
    torso = _open_cylinder(0.10, (0.0, 1.0), sides=16, rings=10)
    # Single-layer open sleeve covering y in [0.3, 0.7] with 10 mm radial clearance.
    sleeve = _open_cylinder(0.11, (0.3, 0.7), sides=16, rings=4)

    culled, rep = mesh.cull_faces(torso, sleeve, mode="rays")
    assert rep["warnings"] == []
    # Rings 3, 4, 5, 6 (y in [0.3, 0.7]) are completely covered -> 4 * 16 = 64 culled, 96 kept.
    assert rep["removed_faces"] == 64
    assert rep["occluded_faces"] == 64
    assert rep["kept_faces"] == 96
    assert rep["margin_kept_faces"] == 0
    assert len(culled.face["size"]) == 96

    # margin_rings=1 keeps 1 ring tucked inside each sleeve opening (rings 3 & 6) -> only rings 4 & 5 culled (32).
    culled_m1, rep_m1 = mesh.cull_faces(torso, sleeve, mode="rays", margin_rings=1)
    assert rep_m1["removed_faces"] == 32
    assert rep_m1["margin_kept_faces"] == 32
    assert rep_m1["kept_faces"] == 128
    assert len(culled_m1.face["size"]) == 128

    # margin_rings=2 saves the remaining 2 rings as well -> 0 culled + clear warning.
    untouched, rep_m2 = mesh.cull_faces(torso, sleeve, mode="rays", margin_rings=2)
    assert rep_m2["removed_faces"] == 0
    assert untouched is torso
    assert any("margin_rings=2" in w for w in rep_m2["warnings"])

    # Grazing cone: wide sleeve gap (30 mm) with 20 mm overhang; cone_deg=45 shifts 30 mm > 20 mm and keeps rim rings.
    loose_skirt = _open_cylinder(0.13, (0.28, 0.72), sides=16, rings=4)
    _, rep_straight = mesh.cull_faces(torso, loose_skirt, mode="rays", max_distance_m=0.1, cone_deg=0.0)
    _, rep_cone = mesh.cull_faces(torso, loose_skirt, mode="rays", max_distance_m=0.1, cone_deg=45.0)
    assert rep_straight["removed_faces"] == 64  # rings 3..6
    assert rep_cone["removed_faces"] == 32  # rings 4..5 only; rings 3 & 6 visible at 45 deg grazing angle

    # Adjacent exposed limb 20 mm outside the sleeve must NOT be culled under default two_sided=False.
    adjacent_arm = _open_cylinder(0.04, (0.0, 1.0), sides=12, rings=10, offset=(0.17, 0.0))
    arm_out, arm_rep = mesh.cull_faces(adjacent_arm, sleeve, mode="rays", max_distance_m=0.05)
    assert arm_rep["removed_faces"] == 0
    assert arm_out is adjacent_arm
    assert any("front side" in w for w in arm_rep["warnings"])

    # Flipped (inward-wound) sleeve warns under two_sided=False, and culls cleanly with two_sided=True.
    flipped_sleeve = _open_cylinder(0.11, (0.3, 0.7), sides=16, rings=4, flip=True)
    _, flip_rep = mesh.cull_faces(torso, flipped_sleeve, mode="rays", two_sided=False)
    assert flip_rep["removed_faces"] == 0
    assert any("mesh.flip_faces" in w and "two_sided=True" in w for w in flip_rep["warnings"])
    _, two_rep = mesh.cull_faces(torso, flipped_sleeve, mode="rays", two_sided=True)
    assert two_rep["removed_faces"] == 64


def test_cull_faces_multi_cover_and_character_recipe_at_live_replay(tmp_path: Path) -> None:
    torso = _open_cylinder(0.10, (0.0, 1.0), sides=12, rings=10)
    upper = _open_cylinder(0.11, (0.6, 0.9), sides=12, rings=3)
    lower = _open_cylinder(0.11, (0.1, 0.4), sides=12, rings=3)

    # Sequence and keyword multi-cover forms produce bit-identical results.
    out_seq, rep_seq = mesh.cull_faces(torso, [upper, lower], mode="rays")
    out_kw, rep_kw = mesh.cull_faces(torso, upper=upper, lower=lower, mode="rays")
    assert rep_seq["removed_faces"] == 72  # 3 rings upper + 3 rings lower = 6 * 12
    assert rep_seq == rep_kw
    np.testing.assert_array_equal(out_seq.face["id"], out_kw.face["id"])

    # Character recipe with sequence [At, Live], upstream revision, and save/open cold replay.
    lib = kata.Library(tmp_path / "lib")
    torso_a = lib.add("body/torso", torso, kind="geometry", source="test", author="test", license="MIT")
    upper_a = lib.add("garment/upper", upper, kind="geometry", source="test", author="test", license="MIT")
    lower_a = lib.add("garment/lower", lower, kind="geometry", source="test", author="test", license="MIT")
    lower_shorter = _open_cylinder(0.11, (0.2, 0.4), sides=12, rings=2)
    lower_shorter_a = lib.add(
        "garment/lower_short", lower_shorter, kind="geometry", source="test", author="test", license="MIT"
    )

    c = (
        kata.Character(lib)
        .apply(source.load, "body", id="load_body", value=torso_a)
        .apply(source.load, "upper", id="load_upper", value=upper_a)
        .apply(source.load, "lower", id="load_lower", value=lower_a)
        .apply(
            mesh.cull_faces,
            "body/culled",
            id="cull_seq",
            geometry=At("body", "load_body"),
            cover=[At("upper", "load_upper"), Live("lower")],
            mode="rays",
        )
        .apply(
            mesh.cull_faces,
            "body/culled_kw",
            id="cull_kw",
            geometry="body",
            mode="rays",
            top="upper",
            bottom=Live("lower"),
        )
    )
    seq_rep = c.report("cull_seq")
    assert seq_rep is not None
    assert seq_rep["removed_faces"] == 72
    assert c.receipt.reports["cull_kw"]["removed_faces"] == 72

    # Save & cold replay matches direct call bit-for-bit.
    kata.save(c, tmp_path / "saved")
    replayed = kata.open(tmp_path / "saved", lib)
    rep_geom = replayed["body/culled"]
    assert isinstance(rep_geom, Geometry)
    np.testing.assert_array_equal(rep_geom.face["id"], out_seq.face["id"])
    np.testing.assert_array_equal(rep_geom.point["id"], out_seq.point["id"])
    np.testing.assert_array_equal(rep_geom.corner["point"], out_seq.corner["point"])

    # Revising Live("lower") upstream automatically updates both culled outputs.
    c2 = c.revise("load_lower", value=lower_shorter_a)
    assert c2.receipt.reports["cull_seq"]["removed_faces"] == 60  # 3 upper + 2 lower = 5 * 12
    assert c2.receipt.reports["cull_kw"]["removed_faces"] == 60


def test_cull_faces_protect_regions_ids_lines_and_uv_seam_margin_rings() -> None:
    # 6x1 quad strip with a vertical UV seam duplicated along x=0.5 (columns 0..2 and 3..5 touch at x=0.5).
    # Build an open cylinder with uv_seam=True so seam edges have duplicated vertices at identical 3D positions.
    tube = _open_cylinder(0.10, (0.0, 1.0), sides=8, rings=6, uv_seam=True, id_offset=(1 << 62))
    # Sleeve covers y in [0.16, 0.84] -> covers rings 1, 2, 3, 4 (32 faces), leaving rings 0 and 5 visible.
    sleeve = _open_cylinder(0.11, (0.16, 0.84), sides=8, rings=4)

    # Tag ring 2 as face region "chest" and ring-boundary y=0.5 (row 3) as named line "waist_seam".
    ring2_ids = tube.face["id"][2 * 8 : 3 * 8]
    row3_pt_ids = tube.point["id"][3 * 9 : 3 * 9 + 9]
    tagged, _ = mesh.tag_region(tube, "chest", faces=ring2_ids)
    tagged, _ = mesh.tag_region(tagged, "waist_seam", line=row3_pt_ids[:8], closed=False)

    # Protect by face region name.
    out_reg, rep_reg = mesh.cull_faces(tagged, sleeve, mode="rays", protect="chest")
    assert rep_reg["protected_faces"] == 8
    assert set(ring2_ids.tolist()).issubset(set(out_reg.face["id"].tolist()))
    assert rep_reg["removed_faces"] == 24  # 32 occluded - 8 protected

    # Protect by named line ("waist_seam" lies between ring 2 and ring 3 -> protects rings 2 & 3).
    out_line, rep_line = mesh.cull_faces(tagged, sleeve, mode="rays", protect="waist_seam")
    assert rep_line["protected_faces"] == 16
    assert rep_line["removed_faces"] == 16  # rings 1 and 4 only
    assert set(tagged.face["id"][2 * 8 : 4 * 8].tolist()).issubset(set(out_line.face["id"].tolist()))

    # Protect by mixed sequence: face region + explicit high-bit uint64 face ID from ring 1.
    extra_fid = int(tagged.face["id"][8])
    out_mix, rep_mix = mesh.cull_faces(tagged, sleeve, mode="rays", protect=["region/chest", extra_fid])
    assert rep_mix["protected_faces"] == 9
    assert extra_fid in set(out_mix.face["id"].tolist())

    # margin_rings=1 dilates cleanly across an unwelded vertical UV seam between two touching quads.
    split_pts = [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.0],
        [0.5, 0.0, 0.0],  # duplicated seam point at x=0.5
        [1.0, 0.0, 0.0],
        [1.0, 0.5, 0.0],
        [0.5, 0.5, 0.0],  # duplicated seam point at x=0.5
        [1.5, 0.0, 0.0],
        [1.5, 0.5, 0.0],
    ]
    split_strip = Geometry.polygons(split_pts, [[0, 1, 2, 3], [4, 5, 6, 7], [5, 8, 9, 6]], 4, face_ids=[1, 2, 3])
    right_cover = Geometry.polygons(
        [[0.45, -0.1, 0.01], [1.6, -0.1, 0.01], [1.6, 0.6, 0.01], [0.45, 0.6, 0.01]], [[0, 1, 2, 3]], 4
    )
    out_uv_m0, rep_uv_m0 = mesh.cull_faces(split_strip, right_cover, mode="rays", margin_rings=0)
    assert out_uv_m0.face["id"].tolist() == [1]
    assert rep_uv_m0["removed_faces"] == 2
    out_uv_m1, rep_uv_m1 = mesh.cull_faces(split_strip, right_cover, mode="rays", margin_rings=1)
    assert out_uv_m1.face["id"].tolist() == [1, 2]
    assert rep_uv_m1["margin_kept_faces"] == 1

    # protect on a named line along an unwelded UV seam protects faces on BOTH sides of the seam.
    full_cover = Geometry.polygons(
        [[-0.1, -0.1, 0.01], [1.6, -0.1, 0.01], [1.6, 0.6, 0.01], [-0.1, 0.6, 0.01]], [[0, 1, 2, 3]], 4
    )
    seam_tagged = split_strip.replace(
        edge={"point": np.array([[1, 2]], dtype=np.uint32), "region/uv_seam": np.array([True], dtype=bool)}
    )
    out_prot_uv, rep_prot_uv = mesh.cull_faces(seam_tagged, full_cover, mode="rays", protect="uv_seam")
    assert out_prot_uv.face["id"].tolist() == [1, 2]
    assert rep_prot_uv["protected_faces"] == 2

    _, rep_seam = mesh.cull_faces(tagged, sleeve, mode="rays", margin_rings=1)
    assert rep_seam["margin_kept_faces"] == 16  # all 8 faces of ring 1 + all 8 faces of ring 4
    assert rep_seam["removed_faces"] == 16


def test_cull_faces_cover_region_filtering_and_errors() -> None:
    body = _flat_grid(4, 1, z=0.0, size=1.0)  # 4 quads along X in [0, 1]
    cover = _flat_grid(2, 1, z=0.01, size=1.0)  # left quad [0, 0.5], right quad [0.5, 1.0]
    cover = cover.replace(
        face={
            "region/left": np.array([True, False], dtype=bool),
            "region/right": np.array([False, True], dtype=bool),
            "region/empty": np.array([False, False], dtype=bool),
        },
        edge={
            "point": np.array([[0, 1]], dtype=np.uint32),
            "region/hem_edge": np.array([True], dtype=bool),
        },
    )

    out_left, rep_left = mesh.cull_faces(body, cover, mode="rays", cover_region="left")
    assert rep_left["removed_faces"] == 2  # first two quads of body [0, 0.5]
    assert out_left.face["id"].tolist() == body.face["id"][2:].tolist()

    out_both, rep_both = mesh.cull_faces(body, cover, mode="rays", cover_region=["region/left", "right"])
    assert rep_both["removed_faces"] == 4
    assert len(out_both.face["size"]) == 0

    # Multi-cover cover_region spanning two distinct cover geometries.
    cover_a = Geometry.polygons(
        [[0.0, 0.0, 0.01], [0.5, 0.0, 0.01], [0.5, 1.0, 0.01], [0.0, 1.0, 0.01]], [[0, 1, 2, 3]], 4
    ).replace(face={"region/top": np.array([True], dtype=bool)})
    cover_b = Geometry.polygons(
        [[0.5, 0.0, 0.01], [1.0, 0.0, 0.01], [1.0, 1.0, 0.01], [0.5, 1.0, 0.01]], [[0, 1, 2, 3]], 4
    ).replace(face={"region/bottom": np.array([True], dtype=bool)})
    _, rep_multi_reg = mesh.cull_faces(body, [cover_a, cover_b], mode="rays", cover_region=["top", "bottom"])
    assert rep_multi_reg["removed_faces"] == 4

    with pytest.raises(ValueError, match=r"no region 'lft'.*did you mean 'left'.*available:"):
        mesh.cull_faces(body, cover, cover_region="lft")
    with pytest.raises(ValueError, match=r"names a line"):
        mesh.cull_faces(body, cover, cover_region="hem_edge")
    with pytest.raises(ValueError, match=r"matched 0 cover faces"):
        mesh.cull_faces(body, cover, cover_region="empty")


def test_cull_faces_preserves_all_attributes_edges_and_landmarks(tmp_path: Path) -> None:
    # 3-face mixed polygon strip (triangle, quad, quad) with high-bit uint64 IDs and full canonical attributes.
    big_pts = np.arange(8, dtype=np.uint64) + np.uint64((1 << 63) + 10)
    big_faces = np.array([(1 << 63) + 100, (1 << 63) + 200, (1 << 63) + 300], dtype=np.uint64)
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.4, 0.0, 0.0],
            [0.4, 0.2, 0.0],
            [0.2, 0.2, 0.0],
            [0.6, 0.0, 0.0],
            [0.6, 0.2, 0.0],
        ],
        dtype=np.float32,
    )
    # Face 0 (tri): [0, 1, 2] in x in [0, 0.2] -> covered
    # Face 1 (quad): [1, 3, 4, 5] in x in [0.2, 0.4] -> partially uncovered (x=0.4 outside cover) -> kept
    # Face 2 (quad): [3, 6, 7, 4] in x in [0.4, 0.6] -> uncovered -> kept
    g = Geometry.polygons(
        positions,
        [0, 1, 2, 1, 3, 4, 5, 3, 6, 7, 4],
        [3, 4, 4],
        point_ids=big_pts,
        face_ids=big_faces,
    ).replace(
        point={
            "rest": positions + np.array([0.0, 0.0, -0.01], dtype=np.float32),
            "morph/puff": np.arange(24, dtype=np.float32).reshape(8, 3) * 0.001,
            "skin_joint": np.tile([[0, 1]], (8, 1)).astype(np.uint16),
            "skin_weight": np.tile([[0.3, 0.7]], (8, 1)).astype(np.float32),
            "outline_normal": np.tile([[0.0, 0.0, 1.0]], (8, 1)).astype(np.float32),
            "corner_sharpness": np.linspace(0.0, 1.0, 8, dtype=np.float32),
        },
        corner={
            "uv": np.arange(22, dtype=np.float32).reshape(11, 2) * 0.05,
            "normal": np.tile([[0.0, 0.0, 1.0]], (11, 1)).astype(np.float32),
            "shading_normal": np.tile([[0.0, 0.0, 1.0]], (11, 1)).astype(np.float32),
            "tangent": np.tile([[1.0, 0.0, 0.0, 1.0]], (11, 1)).astype(np.float32),
        },
        face={
            "region/covered_part": np.array([True, False, False], dtype=bool),
            "region/visible_part": np.array([False, True, True], dtype=bool),
            "material": np.array([0, 1, 0], dtype=np.uint16),
        },
        edge={
            "point": np.array([[0, 1], [3, 4], [6, 7]], dtype=np.uint32),
            "crease": np.array([1.5, 2.5, 3.5], dtype=np.float32),
            "seam": np.array([True, False, True], dtype=bool),
            "region/culled_line": np.array([True, False, False], dtype=bool),
            "region/kept_line": np.array([False, True, True], dtype=bool),
        },
        whole={
            "joints": ["root", "chest"],
            "materials": ["material/skin", "material/trim"],
            "deliver": True,
            "smooth_grazing": True,
            "landmarks": {
                "dropped_lm": {"face": int(big_faces[0]), "triangle": 0, "barycentric": [0.2, 0.3, 0.5]},
                "kept_lm": {"face": int(big_faces[2]), "triangle": 0, "barycentric": [0.25, 0.25, 0.5]},
            },
        },
    )
    cover = Geometry.polygons(
        [[-0.05, -0.05, 0.01], [0.25, -0.05, 0.01], [0.25, 0.25, 0.01], [-0.05, 0.25, 0.01]],
        [[0, 1, 2, 3]],
        4,
    )

    culled, rep = mesh.cull_faces(g, cover)
    extracted, _ = mesh.extract_faces(g, faces=[int(big_faces[1]), int(big_faces[2])])

    assert rep["removed_faces"] == 1
    assert rep["removed_face_ids"] == [int(big_faces[0])]
    assert rep["warnings"] == []
    assert culled.face["id"].tolist() == [int(big_faces[1]), int(big_faces[2])]
    assert culled.face["size"].tolist() == [4, 4]
    assert culled.face["region/visible_part"].tolist() == [True, True]
    assert culled.face["region/covered_part"].tolist() == [False, False]
    assert culled.face["material"].tolist() == [1, 0]
    # Named lines in edge["region/*"] preserved and remapped identically to extract_faces.
    assert culled.edge["region/kept_line"].tolist() == [True, True]
    assert culled.edge["region/culled_line"].tolist() == [False, False]
    np.testing.assert_array_equal(culled.edge["point"], extracted.edge["point"])
    np.testing.assert_array_equal(culled.edge["crease"], extracted.edge["crease"])
    np.testing.assert_array_equal(culled.edge["seam"], extracted.edge["seam"])
    # Point & corner attributes match extract_faces bit-for-bit.
    for key in (
        "id",
        "position",
        "rest",
        "morph/puff",
        "skin_joint",
        "skin_weight",
        "outline_normal",
        "corner_sharpness",
    ):
        np.testing.assert_array_equal(culled.point[key], extracted.point[key])
    for key in ("point", "uv", "normal", "shading_normal", "tangent"):
        np.testing.assert_array_equal(culled.corner[key], extracted.corner[key])
    # Whole attributes & landmarks filtered cleanly.
    assert culled.whole["joints"] == ("root", "chest")
    assert culled.whole["materials"] == ("material/skin", "material/trim")
    assert "deliver" not in culled.whole
    assert "deliver" not in extracted.whole
    assert culled.whole["smooth_grazing"] is True
    assert set(culled.whole["landmarks"]) == {"kept_lm"}

    # Delivery stays on the slot when the same cut is made in place.
    lib = kata.Library(tmp_path)
    part = lib.add("part", g, kind="geometry", source="test", author="test", license="MIT")
    mask = lib.add("mask", cover, kind="geometry", source="test", author="test", license="MIT")
    edited = kata.Character(lib).apply(source.load, "part", value=part).apply(mesh.cull_faces, "part", cover=mask)
    result = edited["part"]
    assert isinstance(result, Geometry)
    assert result.whole["deliver"] is True
    np.testing.assert_array_equal(result.face["id"], culled.face["id"])

    # removed_face_ids composes directly with mesh.locate on the pre-cull geometry.
    places = mesh.locate(g, rep["removed_face_ids"])
    assert len(places) == 1
    assert places[0]["faces"] == [int(big_faces[0])]
    assert places[0]["regions"] == ["covered_part"]


def test_cull_faces_warnings_and_empty_result_replay(tmp_path: Path) -> None:
    patch = _flat_grid(2, 2, z=0.0, size=0.1)
    # 1. Cover beyond max_distance_m -> 0 culled with actionable distance warning.
    far_cover = _flat_grid(1, 1, z=0.20, size=0.2)
    same, rep_far = mesh.cull_faces(patch, far_cover, mode="rays", max_distance_m=0.05)
    assert same is patch
    assert rep_far["removed_faces"] == 0
    assert any("max_distance_m" in w for w in rep_far["warnings"])

    # Unbounded max_distance_m=None culls it cleanly!
    full_culled, rep_unbounded = mesh.cull_faces(patch, far_cover, mode="rays", max_distance_m=None)
    assert rep_unbounded["removed_faces"] == 4
    assert rep_unbounded["kept_faces"] == 0
    assert rep_unbounded["removed_fraction"] == 1.0
    assert len(full_culled.face["size"]) == 0
    assert len(full_culled.point["position"]) == 0
    assert any("empty geometry" in w for w in rep_unbounded["warnings"])

    # 100%-culled empty geometry survives Character recipe save/open cleanly.
    lib = kata.Library(tmp_path / "lib")
    p_asset = lib.add("p", patch, kind="geometry", source="test", author="test", license="MIT")
    c_asset = lib.add("c", far_cover, kind="geometry", source="test", author="test", license="MIT")
    ch_base = (
        kata.Character(lib)
        .apply(source.load, "p", id="lp", value=p_asset)
        .apply(source.load, "c", id="lc", value=c_asset)
    )
    with pytest.warns(kata.StepWarning, match="empty geometry"):
        ch = ch_base.apply(mesh.cull_faces, "p", id="cull_all", cover="c", mode="rays", max_distance_m=None)
    assert ch.receipt.reports["cull_all"]["kept_faces"] == 0
    kata.save(ch, tmp_path / "empty_saved")
    reopened = kata.open(tmp_path / "empty_saved", lib)
    out_empty = reopened["p"]
    assert isinstance(out_empty, Geometry)
    assert len(out_empty.face["size"]) == 0

    # 2. Open, inconsistently wound, and inward-wound covers emit watertight/winding warnings in mode="inside".
    open_cover = _open_cylinder(0.11, (0.2, 0.8), sides=12, rings=4)
    torso = _open_cylinder(0.10, (0.0, 1.0), sides=12, rings=6)
    _, rep_open_in = mesh.cull_faces(torso, open_cover, mode="inside")
    assert any("watertight closed" in w and "mode='rays'" in w for w in rep_open_in["warnings"])

    inward_box = _closed_box((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2), flip=True)
    _, rep_inward = mesh.cull_faces(patch, inward_box, mode="inside")
    assert any("outward winding" in w and "mesh.flip_faces" in w for w in rep_inward["warnings"])

    good_box = _closed_box((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2))
    flipped_one, _ = mesh.flip_faces(good_box, faces=[int(good_box.face["id"][0])])
    _, rep_mixed_wind = mesh.cull_faces(patch, flipped_one, mode="inside")
    assert any("outward winding" in w for w in rep_mixed_wind["warnings"])

    # 3. Empty (0-face) cover geometry emits warning without crashing.
    empty_cover = Geometry.polygons(np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32), 3)
    same2, rep_empty_cov = mesh.cull_faces(patch, empty_cover)
    assert same2 is patch
    assert rep_empty_cov["removed_faces"] == 0
    assert any("no faces" in w for w in rep_empty_cov["warnings"])


def test_cull_faces_validation_errors() -> None:
    patch = _flat_grid(2, 2, z=0.0, size=0.1)
    cover = _flat_grid(1, 1, z=0.01, size=0.2)
    empty_geom = Geometry.polygons(np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32), 3)

    with pytest.raises(ValueError, match="geometry with faces"):
        mesh.cull_faces(empty_geom, cover)
    with pytest.raises(ValueError, match="at least one cover"):
        mesh.cull_faces(patch)
    with pytest.raises(ValueError, match="at least one cover"):
        mesh.cull_faces(patch, [])
    with pytest.raises(TypeError, match="cover must be"):
        mesh.cull_faces(patch, {})
    with pytest.raises(TypeError, match="cover must be"):
        mesh.cull_faces(patch, {"a": cover})
    with pytest.raises(TypeError, match="cover must be"):
        mesh.cull_faces(patch, "cover")
    with pytest.raises(ValueError, match=r"'mode'.*one of .*got 'invalid'"):
        mesh.cull_faces(patch, cover, mode="invalid")
    with pytest.raises(ValueError, match="max_distance_m"):
        mesh.cull_faces(patch, cover, max_distance_m=-0.01)
    with pytest.raises(ValueError, match="max_distance_m is only valid"):
        mesh.cull_faces(patch, cover, mode="inside", max_distance_m=0.05)
    with pytest.raises(ValueError, match="cone_deg"):
        mesh.cull_faces(patch, cover, cone_deg=90.0)
    with pytest.raises(ValueError, match="cone_deg is only valid"):
        mesh.cull_faces(patch, cover, mode="inside", cone_deg=15.0)
    with pytest.raises(ValueError, match="coverage is only valid"):
        mesh.cull_faces(patch, cover, mode="inside", coverage=0.8)
    with pytest.raises(ValueError, match=r"coverage.*in \(0, 1\]"):
        mesh.cull_faces(patch, cover, mode="visibility", coverage=0.0)
    with pytest.raises(ValueError, match="two_sided is only valid"):
        mesh.cull_faces(patch, cover, mode="inside", two_sided=True)
    with pytest.raises(ValueError, match="must be <= max_distance_m"):
        mesh.cull_faces(patch, cover, mode="rays", clearance_m=0.06, max_distance_m=0.05)
    with pytest.raises(ValueError, match="margin_rings"):
        mesh.cull_faces(patch, cover, margin_rings=-1)
    with pytest.raises(TypeError, match="margin_rings"):
        mesh.cull_faces(patch, cover, margin_rings=True)
    with pytest.raises(TypeError, match="clearance_m"):
        mesh.cull_faces(patch, cover, clearance_m=True)
    with pytest.raises(ValueError, match="no face region or line"):
        mesh.cull_faces(patch, cover, protect="nonexistent")
    with pytest.raises(ValueError, match="unknown face ID"):
        mesh.cull_faces(patch, cover, protect=[999_999])


def test_cull_faces_visibility_bridged_concavity_open_skirt_and_internal_cavity() -> None:
    # 1. Bridged sternum-like V-valley (40 mm deep) behind a flat bodice bridging at z=0.05 (50 mm from floor).
    xs = [-0.08, -0.05, -0.02, 0.0, 0.02, 0.05, 0.08]
    zs = [0.04, 0.04, 0.02, 0.0, 0.02, 0.04, 0.04]
    ys = np.linspace(-0.20, 0.20, 9)
    valley_pts = [[x, float(y), z] for y in ys for x, z in zip(xs, zs, strict=True)]
    nx = len(xs)
    valley_quads = [
        [r * nx + c, r * nx + c + 1, (r + 1) * nx + c + 1, (r + 1) * nx + c]
        for r in range(len(ys) - 1)
        for c in range(nx - 1)
    ]
    valley = Geometry.polygons(valley_pts, valley_quads, 4)
    # Bodice bridges across the valley peaks (x in [-0.12, 0.12], z=0.05): 50 mm gap at valley floor.
    bodice_bridge = Geometry.polygons(
        [[-0.12, -0.25, 0.05], [0.12, -0.25, 0.05], [0.12, 0.25, 0.05], [-0.12, 0.25, 0.05]], [[0, 1, 2, 3]], 4
    )
    # Short normal ray misses the bridged valley floor; default hemisphere visibility + self-occlusion culls it.
    _, rep_short = mesh.cull_faces(valley, bodice_bridge, mode="rays", max_distance_m=0.035)
    _, rep_vis = mesh.cull_faces(valley, bodice_bridge, mode="visibility")
    center_floor_ids = {int(valley.face["id"][r * (nx - 1) + c]) for r in (3, 4) for c in (2, 3)}
    assert center_floor_ids.isdisjoint(set(rep_short["removed_face_ids"]))
    assert center_floor_ids.issubset(set(rep_vis["removed_face_ids"]))

    # 2. Sealed inward-facing cavity (e.g. closed mouth interior) is never culled by an unrelated cover,
    # including with positive clearance_m (cover rays must not teleport past the inner cavity walls).
    cavity = _closed_box((-0.02, -0.02, -0.02), (0.02, 0.02, 0.02), flip=True)
    outer_box = _closed_box((-0.10, -0.10, -0.10), (0.10, 0.10, 0.10))
    for clear in (0.0, 0.02):
        kept_cav, rep_cav = mesh.cull_faces(cavity, outer_box, mode="visibility", clearance_m=clear)
        assert rep_cav["removed_faces"] == 0
        assert kept_cav is cavity

    # 3. Open-bottom flared skirt automatically protects pelvis/thigh faces via escaping downward hemisphere rays.
    body = _open_cylinder(0.09, (0.0, 1.0), sides=20, rings=20)
    fitted_bodice = _open_cylinder(0.105, (0.48, 0.88), sides=20, rings=8)
    ys_sk = np.linspace(0.15, 0.50, 8)
    angles_sk = np.linspace(0.0, 2.0 * math.pi, 20, endpoint=False)
    sk_pts = [
        [(0.105 + 0.38 * (0.50 - float(y))) * math.cos(a), float(y), (0.105 + 0.38 * (0.50 - float(y))) * math.sin(a)]
        for y in ys_sk
        for a in angles_sk
    ]
    sk_quads = [
        [r * 20 + c, (r + 1) * 20 + c, (r + 1) * 20 + ((c + 1) % 20), r * 20 + ((c + 1) % 20)]
        for r in range(len(ys_sk) - 1)
        for c in range(20)
    ]
    flared_skirt = Geometry.polygons(sk_pts, sk_quads, 4)

    _, rep_outfit_vis = mesh.cull_faces(body, [fitted_bodice, flared_skirt], mode="visibility")
    _, rep_outfit_rays = mesh.cull_faces(body, [fitted_bodice, flared_skirt], mode="rays", max_distance_m=0.25)
    # Fitted bodice midsection (rings 12..15, y in [0.60, 0.80]) is culled in visibility mode.
    bodice_mid_ids = set(body.face["id"][12 * 20 : 16 * 20].tolist())
    # Pelvis/upper-thigh rings under the open flared skirt (rings 4..6, y in [0.20, 0.35]) stay protected!
    under_skirt_ids = set(body.face["id"][4 * 20 : 7 * 20].tolist())
    assert bodice_mid_ids.issubset(set(rep_outfit_vis["removed_face_ids"]))
    assert under_skirt_ids.isdisjoint(set(rep_outfit_vis["removed_face_ids"]))
    # Straight radial rays would have culled those under-skirt faces.
    assert under_skirt_ids.issubset(set(rep_outfit_rays["removed_face_ids"]))


def test_cull_faces_tucked_hem_margin_rings_and_tag_only_preview() -> None:
    # Open bodice (y in [0.35, 0.85], 10 rings) tucked 15 cm inside waistband+skirt (y in [0.10, 0.52]).
    bodice = _open_cylinder(0.105, (0.35, 0.85), sides=16, rings=10)
    skirt_wrap = _open_cylinder(0.115, (0.10, 0.52), sides=16, rings=8)

    # Bottom rings 0..2 (y in [0.35, 0.50]) are completely tucked inside skirt_wrap; ring 0 touches the hidden
    # open bottom boundary of bodice, which must NOT seed margin_rings.
    culled_m1, rep_m1 = mesh.cull_faces(bodice, skirt_wrap, mode="rays", margin_rings=1)
    bottom_ring_ids = set(bodice.face["id"][:16].tolist())
    assert bottom_ring_ids.issubset(set(rep_m1["removed_face_ids"]))
    assert rep_m1["removed_faces"] == 32  # rings 0 & 1 culled; only ring 2 saved by visible border at ring 3
    assert rep_m1["margin_kept_faces"] == 16
    assert len(culled_m1.face["size"]) == 128

    # tag_only writes non-destructive preview region without deleting topology.
    tagged, rep_tag = mesh.cull_faces(bodice, skirt_wrap, mode="rays", margin_rings=1, tag_only="cull_preview")
    assert rep_tag["tagged_region"] == "cull_preview"
    assert rep_tag["removed_faces"] == rep_m1["removed_faces"]
    assert rep_tag["removed_face_ids"] == rep_m1["removed_face_ids"]
    assert len(tagged.face["size"]) == len(bodice.face["size"])
    assert len(tagged.point["position"]) == len(bodice.point["position"])
    assert int(tagged.face["region/cull_preview"].sum()) == rep_m1["removed_faces"]
    assert tagged.face["id"][tagged.face["region/cull_preview"]].tolist() == rep_m1["removed_face_ids"]

    # coverage < 1.0 relaxes hemisphere occlusion threshold compared to strict coverage=1.0.
    torso = _open_cylinder(0.10, (0.0, 1.0), sides=16, rings=10)
    sleeve = _open_cylinder(0.11, (0.3, 0.7), sides=16, rings=4)
    _, rep_strict = mesh.cull_faces(torso, sleeve, mode="visibility", coverage=1.0)
    _, rep_relaxed = mesh.cull_faces(torso, sleeve, mode="visibility", coverage=0.5)
    assert rep_relaxed["removed_faces"] >= rep_strict["removed_faces"] > 0


def test_cull_faces_visibility_nonplanar_quads_hourglass_and_sculpted_cylinder() -> None:
    # (a) 1 mm non-planar saddle quad whose arithmetic mean sits behind its fan diagonal.
    saddle = Geometry.polygons(
        [[-0.02, -0.02, 0.001], [0.02, -0.02, -0.001], [0.02, 0.02, 0.001], [-0.02, 0.02, -0.001]],
        [[0, 1, 2, 3]],
        4,
    )
    saddle_cover = Geometry.polygons(
        [[-0.2, -0.2, 0.015], [0.2, -0.2, 0.015], [0.2, 0.2, 0.015], [-0.2, 0.2, 0.015]],
        [[0, 1, 2, 3]],
        4,
    )
    _, rep_saddle = mesh.cull_faces(saddle, saddle_cover, mode="visibility")
    assert rep_saddle["removed_faces"] == 1

    # (b) Smoothly twisted hourglass torso (20 sides x 10 rings): every quad is non-planar with uniform twist.
    sides, rings = 20, 10
    ys = np.linspace(0.0, 1.0, rings + 1)
    base_angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    hg_pts, hg_cov_pts = [], []
    for y in ys:
        r_body = 0.10 - 0.025 * math.sin(math.pi * float(y))
        twist = 0.35 * float(y)
        for a in base_angles:
            th = float(a) + twist
            hg_pts.append([r_body * math.cos(th), float(y), r_body * math.sin(th)])
            hg_cov_pts.append([(r_body + 0.01) * math.cos(th), float(y), (r_body + 0.01) * math.sin(th)])
    quads = [
        [r * sides + c, (r + 1) * sides + c, (r + 1) * sides + ((c + 1) % sides), r * sides + ((c + 1) % sides)]
        for r in range(rings)
        for c in range(sides)
    ]
    hourglass = Geometry.polygons(hg_pts, quads, 4)
    # Cover spans rings 1..9 (y in [0.1, 0.9]), well past interior rings 2..8 (120 quads in rings 2..7).
    hg_cover_quads = [q for r in range(1, rings - 1) for q in quads[r * sides : (r + 1) * sides]]
    hg_cover = Geometry.polygons(hg_cov_pts, hg_cover_quads, 4)
    _, rep_hg = mesh.cull_faces(hourglass, hg_cover, mode="visibility")
    interior_hg_ids = set(hourglass.face["id"][2 * sides : 8 * sides].tolist())
    assert len(interior_hg_ids) == 120
    assert interior_hg_ids.issubset(set(rep_hg["removed_face_ids"]))

    # (c) +/-0.5 mm randomly perturbed sculpted cylinder (16 sides x 9 rings): 5 interior rings = 80/80 culled.
    rng = np.random.default_rng(42)
    sc_sides, sc_rings = 16, 9
    sculpted = _open_cylinder(0.10, (0.0, 0.9), sides=sc_sides, rings=sc_rings)
    pos = sculpted.point["position"].copy()
    radial = np.stack((pos[:, 0], np.zeros(len(pos)), pos[:, 2]), axis=1)
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    pos = (pos + radial * rng.uniform(-0.0005, 0.0005, size=(len(pos), 1))).astype(np.float32)
    sculpted = sculpted.replace(point={"position": pos})
    sculpted_cover = _open_cylinder(0.11, (0.1, 0.8), sides=sc_sides, rings=7)
    _, rep_sc = mesh.cull_faces(sculpted, sculpted_cover, mode="visibility")
    interior_sc_ids = set(sculpted.face["id"][2 * sc_sides : 7 * sc_sides].tolist())
    assert len(interior_sc_ids) == 80
    assert interior_sc_ids.issubset(set(rep_sc["removed_face_ids"]))


def test_cull_faces_tilted_ray_clearance_monotonicity_and_self_wall_guard() -> None:
    # (a) Exact ray-line monotonicity: cover at z=0.05 has 70 deg ray length 0.05 / cos(70 deg) = 0.1462 m.
    # Positive clearance_m=0.02 must NOT shrink effective ray distance to pass max_distance_m=0.10.
    patch = _flat_grid(1, 1, z=0.0, size=0.04)
    cover = Geometry.polygons(
        [[-0.5, -0.5, 0.05], [0.5, -0.5, 0.05], [0.5, 0.5, 0.05], [-0.5, 0.5, 0.05]], [[0, 1, 2, 3]], 4
    )
    _, rep_too_short = mesh.cull_faces(patch, cover, mode="visibility", clearance_m=0.02, max_distance_m=0.10)
    _, rep_long_enough = mesh.cull_faces(patch, cover, mode="visibility", clearance_m=0.02, max_distance_m=0.16)
    _, rep_unbounded = mesh.cull_faces(patch, cover, mode="visibility", clearance_m=0.02, max_distance_m=None)
    assert rep_too_short["removed_faces"] == 0
    assert rep_long_enough["removed_faces"] == 1
    assert rep_unbounded["removed_faces"] == 1

    # Monotonicity in clearance_m >= 0: raising clearance_m past the 0.05 m gap keeps the face.
    _, rep_clear_hi = mesh.cull_faces(patch, cover, mode="visibility", clearance_m=0.06, max_distance_m=0.20)
    assert rep_clear_hi["removed_faces"] == 0

    # (b) Closer self-occluding wall at z=0.01 blocks the cover at z=0.05 even when clearance_m=0.02 > 0.01.
    inner_face = Geometry.polygons(
        [[-0.02, -0.02, 0.0], [0.02, -0.02, 0.0], [0.02, 0.02, 0.0], [-0.02, 0.02, 0.0]],
        [[0, 1, 2, 3]],
        4,
        face_ids=[10],
    )
    self_wall = Geometry.polygons(
        [[-0.5, -0.5, 0.01], [0.5, -0.5, 0.01], [0.5, 0.5, 0.01], [-0.5, 0.5, 0.01]],
        [[0, 1, 2, 3]],
        4,
        face_ids=[20],
    )
    layered_self, _ = mesh.combine(inner=inner_face, wall=self_wall)
    _, rep_self_guard = mesh.cull_faces(layered_self, cover, mode="visibility", clearance_m=0.02)
    inner_combined_id = int(layered_self.face["id"][layered_self.face["region/inner"]][0])
    assert inner_combined_id not in set(rep_self_guard["removed_face_ids"])


@pytest.mark.gpu
def test_cull_faces_renders_identically_behind_garment() -> None:
    torso = _open_cylinder(0.10, (0.0, 1.0), sides=24, rings=16)
    arm = _open_cylinder(0.04, (0.15, 0.90), sides=12, rings=12, offset=(0.20, 0.0))
    body, _ = mesh.combine(torso=torso, arm=arm)
    tunic = _open_cylinder(0.115, (0.25, 0.75), sides=24, rings=10)

    culled, rep = mesh.cull_faces(body, tunic, margin_rings=1)
    assert rep["removed_faces"] > 0
    assert int(culled.face["region/arm"].sum()) == int(body.face["region/arm"].sum())

    cam = kata.orbit_camera([0.05, 0.50, 0.0], distance_m=1.8, azimuth_deg=25.0, elevation_deg=15.0, fov_deg=35.0)
    look = {"shader": "polygroup", "group_by": "part"}
    before_img = kata.render({"body": body, "tunic": tunic}, cam, look=look, size=(256, 320)).images["color"].pixels
    after_img = kata.render({"body": culled, "tunic": tunic}, cam, look=look, size=(256, 320)).images["color"].pixels
    assert float(np.abs(before_img.astype(np.int16) - after_img.astype(np.int16)).mean()) < 0.25


def test_cull_faces_protect_selector_algebra_and_errors() -> None:
    body = _open_cylinder(0.10, (0.0, 1.0), sides=8, rings=4)
    sleeve = _open_cylinder(0.12, (-0.1, 1.1), sides=8, rings=2)
    n_faces = len(body.face["id"])
    ring_idx = np.arange(n_faces) // 8
    fids = body.face["id"].tolist()
    tagged = body.replace(
        face={
            "region/low": ring_idx < 2,
            "region/mid": (ring_idx >= 1) & (ring_idx <= 2),
        }
    )
    ring2_pts = body.point["id"][16:24].tolist()
    tagged, _ = mesh.tag_region(tagged, "waist", line=ring2_pts, closed=True)

    # union + exclude on face regions and face IDs.
    _, rep_union = mesh.cull_faces(
        tagged,
        sleeve,
        mode="rays",
        protect={"union": ["low", "mid"], "exclude": ["region/mid"]},
    )
    assert rep_union["protected_faces"] == 8
    assert rep_union["removed_faces"] == 24

    # intersect face region with named line (touches rings 1 & 2; intersected with low -> ring 1 only = 8 faces).
    _, rep_inter = mesh.cull_faces(
        tagged,
        sleeve,
        mode="rays",
        protect={"intersect": ["low", "waist"]},
    )
    assert rep_inter["protected_faces"] == 8

    # exclude alone complements against all faces.
    _, rep_excl = mesh.cull_faces(tagged, sleeve, mode="rays", protect={"exclude": ["low", fids[16]]})
    assert rep_excl["protected_faces"] == n_faces - 17

    # Invalid selectors and unknown IDs raise actionable errors.
    with pytest.raises(ValueError, match="protect"):
        mesh.cull_faces(tagged, sleeve, mode="rays", protect={})
    with pytest.raises(ValueError, match="unknown face ID"):
        mesh.cull_faces(tagged, sleeve, mode="rays", protect={"union": [999_999]})
    with pytest.raises(TypeError, match="protect"):
        mesh.cull_faces(tagged, sleeve, mode="rays", protect={"union": [True]})
