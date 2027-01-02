"""Connect algorithm tests over Kata values."""

import re
from typing import Any

import numpy as np
import pytest

from kata.algorithms import connect, mesh, surface, topology
from kata.core import packing
from kata.core.value import Geometry


@pytest.mark.parametrize("kind", ["stick", "slide"])
def test_binding_and_ray_hits_distinguish_polygon_ids_from_triangle_rows(kind: str) -> None:
    high = 2**63 + 101
    support = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]],
        [1, 4, 2, 0, 1, 2, 3],
        [3, 4],
        point_ids=[11, 12, 13, 14, 15],
        face_ids=[2**64 - 1, high],
    ).replace(
        face={"region/quad": [False, True]}, corner={"uv": [[0, 0], [1, 0], [1, 1], [0, 0], [1, 0], [1, 1], [0, 1]]}
    )
    driven = Geometry.polygons([[0.2, 0.8, 0.1], [0.8, 0.2, 0.1], [1.2, 0.2, 0.1]], [0, 1, 2], point_ids=[21, 22, 23])
    points = driven.point["position"]
    directions = [[0, 0, -1]] * len(points)
    hits = mesh.ray_hits(support, points, directions)
    assert "triangle" not in hits
    assert "face" not in hits
    assert hits["face_id"].dtype == np.uint64
    assert hits["triangle_row"].dtype == np.uint32
    assert hits["face_id"].tolist() == [high, high, 2**64 - 1]
    assert hits["triangle_row"].tolist() == [2, 1, 0]
    subset = mesh.ray_hits(support, points, directions, region="quad", all_hits=True)
    assert subset["triangle_row"].tolist() == [2, 1]
    assert mesh.locate(support, subset["face_id"])[0]["faces"] == [high]

    links = [{"id": "on", "support": "base", "point_ids": [21, 22, 23], "kind": kind}]
    binding = connect.bind(driven, base=support, connections=links)
    for i, (_, sample) in enumerate(binding.value["connections"][0]["points"]):
        anchor = sample["anchor"]
        assert "face" not in anchor
        assert anchor["face_id"] == int(hits["face_id"][i])
        assert anchor["triangle_row"] == int(hits["triangle_row"][i])
        np.testing.assert_allclose(anchor["barycentric"], hits["barycentric"][i], atol=1e-6)
        if kind == "slide":
            assert "face" not in sample["landed"]
            assert sample["landed"]["triangle_row"] == anchor["triangle_row"]

    reordered = support.replace(
        face={name: values[::-1] for name, values in support.face.items()},
        corner={name: np.roll(values, -3, axis=0) for name, values in support.corner.items()},
    )
    moved, report = connect.follow(driven, binding, base=reordered)
    np.testing.assert_allclose(moved.point["position"], points, atol=1e-6)
    if kind == "slide":
        landing = report["attachment"]["slide_landings"]["21"]
        assert "face" not in landing
        assert landing["support"] == "base"
        assert landing["triangle_row"] == 1
        assert landing["face_id"] == high
        assert mesh.locate(reordered, [landing["face_id"]])[0]["faces"] == [high]


@pytest.mark.parametrize("kind", ["stick", "pivot", "slide"])
def test_follow_resolves_all_stable_keys_before_indexing_empty_support(kind: str) -> None:
    support = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[2**64 - 1, 101, 102])
    links = [{"id": "on", "support": "base", "kind": kind, "point_ids": [2**64 - 1, 101, 102]}]
    binding = connect.bind(support, base=support, connections=links)
    empty = Geometry.polygons(np.empty((0, 3)), [])
    with pytest.raises(ValueError, match=r"3 points.*no longer in base"):
        connect.follow(support, binding, base=empty)


def test_slide_finds_incident_triangle_on_either_split_row() -> None:
    top = 2**64 - 1
    xyz = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [2, 0, 0], [0, 2, 0]]
    ids = [top, 101, 102, top, 104, 105]
    base = Geometry.polygons(xyz[:3], [0, 1, 2], point_ids=ids[:3], face_ids=[2**53 + 3])
    driven = Geometry.polygons([[0.1, 0.1, 0.1], [0.2, 0.1, 0.1], [0.1, 0.2, 0.1]], [0, 1, 2])
    links = [{"id": "test", "support": "base", "kind": "slide", "point_ids": [0, 1, 2]}]
    binding = connect.bind(driven, base=base, connections=links)
    for row in (0, 3):
        cut = Geometry.polygons(xyz, [row, 4, 5], point_ids=ids, face_ids=[top - 3])
        moved, report = connect.follow(driven, binding, base=cut)
        np.testing.assert_allclose(moved.point["position"], driven.point["position"], atol=1e-6)
        landings = report["attachment"]["slide_landings"]
        assert len(landings) == 3
        for landing in landings.values():
            assert landing["triangle_row"] == 0
            assert landing["face_id"] == top - 3


def test_slide_cannot_reuse_a_triangle_row_after_the_support_patch_is_removed() -> None:
    support = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 0, 0], [6, 0, 0], [5, 1, 0]],
        [0, 1, 2, 3, 4, 5],
        face_ids=[19, 20],
    )
    driven = Geometry.polygons([[0.1, 0.2, 0.1], [0.3, 0.2, 0.1], [0.2, 0.3, 0.1]], [0, 1, 2])
    links = [{"id": "on", "support": "base", "point_ids": [0, 1, 2], "kind": "slide"}]
    binding = connect.bind(driven, base=support, connections=links)
    cut = support.replace(corner={"point": [3, 4, 5]}, face={"id": [20], "size": [3]})
    with pytest.raises(ValueError, match=r"no triangle on base touches.*sliding point"):
        connect.follow(driven, binding, base=cut)


def test_follow_inherits_support_morphs_across_uv_seam() -> None:
    support = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0], [0.0, 0.1, 0.0]],
        [0, 1, 2, 3],
        4,
    ).replace(point={"morph/lift": np.array([[0.0, 0.0, 0.02]] * 4, dtype=np.float32)})
    driven = Geometry.polygons(
        [[0.0, 0.0, 0.01], [0.05, 0.0, 0.01], [0.1, 0.0, 0.01], [0.0, 0.1, 0.01], [0.05, 0.1, 0.01], [0.1, 0.1, 0.01]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        point_ids=[10, 11, 12, 13, 14, 15],
    ).replace(
        corner={"uv": [[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0], [0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]]},
        whole={"deliver": True, "smooth_grazing": True},
    )
    binding = connect.bind(
        driven,
        connections=[{"id": "attach", "support": "base", "point_ids": [10, 11, 12, 13, 14, 15], "morphs": True}],
        base=support,
    )
    moved, _ = connect.follow(driven, binding, base=support)
    assert "morph/lift" in moved.point
    assert moved.point["morph/lift"].shape == (6, 3)
    assert moved.point["morph/lift"] == pytest.approx(np.tile([0.0, 0.0, 0.02], (6, 1)), abs=1e-4)
    assert np.array_equal(moved.corner["uv"], driven.corner["uv"])
    assert dict(moved.whole) == {"smooth_grazing": True}


BASE = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
SKIN = Geometry.polygons([[0.1, 0.1, 0.02], [0.6, 0.1, 0.02], [0.1, 0.6, 0.02]], [0, 1, 2], point_ids=[10, 11, 12])


def test_fixed_point_stays_while_attached_points_follow() -> None:
    binding = connect.bind(
        SKIN, base=BASE, policy={"fixed": [12]}, connections=[{"id": "patch", "support": "base", "point_ids": [10, 11]}]
    )
    moved, _ = connect.follow(SKIN, binding, base=BASE.replace(point={"position": BASE.point["position"] + [0, 0, 1]}))
    np.testing.assert_allclose(moved.point["position"][:, 2], [1.02, 1.02, 0.02])


def test_cover_uses_captured_thickness_and_reports_conflicts() -> None:
    binding = connect.bind(SKIN, base=BASE, cover={"supports": ["base"], "reach_m": 0.1, "fat_m": 0.01})
    assert not binding.value["connections"]
    moved, report = connect.follow(SKIN, binding, base=BASE, cover={"fat_m": 0.04, "fixed": [12], "details": True})
    np.testing.assert_allclose(moved.point["position"][:, 2], [0.05, 0.05, 0.02])
    assert report["cover"]["conflicts"] == [12]
    assert "conflicts" in report["warnings"][0]
    unchanged, _ = connect.follow(SKIN, binding, base=BASE)
    np.testing.assert_allclose(unchanged.point["position"], SKIN.point["position"])


def test_cover_out_of_reach_warns() -> None:
    binding = connect.bind(SKIN, base=BASE, cover={"supports": ["base"], "reach_m": 0.001})
    _, report = connect.follow(SKIN, binding, base=BASE)
    assert report["cover"]["bound"] == 0
    assert "No eligible" in report["warnings"][0]


def test_cover_patch_can_be_smoothed_without_rebinding() -> None:
    binding = connect.bind(SKIN, base=BASE, cover={"supports": ["base"], "reach_m": 0.1})
    patch = {"point_id": 10, "delta_m": 0.03, "fade_m": [0, 0.1]}
    moved, report = connect.follow(
        SKIN, binding, base=BASE, cover={"patches": {"pad": patch}, "smooth": 1, "details": True}
    )
    np.testing.assert_allclose(moved.point["position"][:, 2], [0.03] * 3)
    assert len(report["cover"]["samples"]) == 3
    with pytest.raises(ValueError, match="reach_m"):
        connect.follow(SKIN, binding, base=BASE, cover={"reach_m": 2})


def test_fixed_morph_excludes_static_support_translation() -> None:
    base = BASE.replace(point={"morph/lift": [[0, 0, 0.1]] * 3})
    binding = connect.bind(
        SKIN,
        base=base,
        policy={"fixed": [12]},
        connections=[{"id": "patch", "support": "base", "point_ids": [10, 11], "morphs": True}],
    )
    translated = base.replace(point={"position": base.point["position"] + [0, 0, 1]})
    moved, _ = connect.follow(SKIN, binding, base=translated)
    np.testing.assert_allclose(moved.point["morph/lift"], [[0, 0, 0.1], [0, 0, 0.1], [0, 0, 0.0]], atol=1e-6)


@pytest.mark.parametrize(
    ("mode", "fixed", "message"),
    [
        ("translate", [12], "soft mode"),
        ("rigid", [12], "soft mode"),
        ("soft", [13], "no point ID 13"),
        ("soft", [12, 12], "repeated fixed point ID 12"),
        ("soft", [11], "active connection"),
    ],
)
def test_bind_rejects_invalid_fixed_points(mode: str, fixed: list[int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        connect.bind(
            SKIN,
            base=BASE,
            policy={"mode": mode, "fixed": fixed},
            connections=[{"id": "patch", "support": "base", "point_ids": [10, 11]}],
        )


def test_policy_pins_take_precedence_over_cover() -> None:
    binding = connect.bind(SKIN, base=BASE, policy={"fixed": [12]}, cover={"supports": ["base"], "reach_m": 0.1})
    moved, _ = connect.follow(SKIN, binding, base=BASE, cover={"fat_m": 0.03})
    np.testing.assert_allclose(moved.point["position"][:, 2], [0.05, 0.05, 0.02])


def test_follow_rigid_per_shell_preserves_rigidity_and_so3_vectors_on_bent_sheared_host() -> None:
    host = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.0, 1.0, 0.0],
        ],
        [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6]],
        4,
    )
    pos = host.point["position"].copy()
    deformed_pos = np.column_stack(
        [
            (pos[:, 0] + 0.35 * pos[:, 1]) * 1.15,
            pos[:, 1] * 0.85,
            0.25 * np.sin(0.45 * pos[:, 0]) + 0.12 * (pos[:, 0] ** 2),
        ]
    ).astype(np.float32)
    deformed_host = host.replace(point={"position": deformed_pos})

    # Three disconnected rigid tetrahedron shells in one Geometry with shading/outline/tangent vectors.
    centers = [[0.5, 0.5, 0.02], [1.5, 0.5, 0.02], [2.5, 0.5, 0.02]]
    offsets = np.array([[-0.08, -0.06, 0.0], [0.08, -0.06, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.12]], dtype=np.float32)
    pts: list[np.ndarray] = []
    tris: list[list[int]] = []
    pids: list[int] = []
    for s, c in enumerate(centers):
        base = len(pts)
        for k in range(4):
            pts.append(np.asarray(c, dtype=np.float32) + offsets[k])
            pids.append((s + 1) * 100 + k)
        tris.extend(
            [
                [base, base + 1, base + 2],
                [base, base + 1, base + 3],
                [base + 1, base + 2, base + 3],
                [base + 2, base, base + 3],
            ]
        )

    n_pts = len(pts)
    n_corners = len(tris) * 3
    driven = Geometry.polygons(pts, tris, 3, point_ids=pids).replace(
        point={"outline_normal": np.tile([1.0, 0.0, 0.0], (n_pts, 1)).astype(np.float32)},
        corner={
            "shading_normal": np.tile([0.0, 1.0, 0.0], (n_corners, 1)).astype(np.float32),
            "tangent": np.tile([0.0, 0.0, 1.0, -1.0], (n_corners, 1)).astype(np.float32),
        },
    )

    binding = connect.bind(driven, host=host, policy={"mode": "rigid_per_shell"})
    moved, report = connect.follow(driven, binding, host=deformed_host)
    assert report["shells"] == 3
    assert report["fitted_shells"] == 3
    assert report["unbound_component_ids"] == []

    p0 = driven.point["position"].astype(np.float64)
    p1 = moved.point["position"].astype(np.float64)
    rotations = []
    for s in range(3):
        sl = slice(s * 4, (s + 1) * 4)
        e0 = (p0[sl][1:] - p0[sl][0]).T
        e1 = (p1[sl][1:] - p1[sl][0]).T
        rot = e1 @ np.linalg.inv(e0)
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-4)
        assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-4)
        rotations.append(rot)

        # Verify outline_normal, shading_normal, and 4D tangent rotated by this shell's exact SO(3) matrix.
        np.testing.assert_allclose(moved.point["outline_normal"][sl], np.tile(rot @ [1.0, 0.0, 0.0], (4, 1)), atol=1e-4)
        c_sl = slice(s * 12, (s + 1) * 12)
        np.testing.assert_allclose(
            moved.corner["shading_normal"][c_sl], np.tile(rot @ [0.0, 1.0, 0.0], (12, 1)), atol=1e-4
        )
        np.testing.assert_allclose(
            moved.corner["tangent"][c_sl, :3], np.tile(rot @ [0.0, 0.0, 1.0], (12, 1)), atol=1e-4
        )
        np.testing.assert_allclose(moved.corner["tangent"][c_sl, 3], -1.0, atol=1e-6)

    assert not np.allclose(rotations[0], rotations[2], atol=1e-2)


def test_follow_rigid_group_attr_and_uniform_scale() -> None:
    host = Geometry.polygons([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]], [0, 1, 2, 3], 4)
    scaled_host = host.replace(point={"position": host.point["position"] * 1.5})

    # Two disconnected triangles grouped into ONE rigid frame via point["region"].
    driven = Geometry.polygons(
        [[0.2, 0.2, 0.0], [0.4, 0.2, 0.0], [0.2, 0.4, 0.0], [1.2, 0.2, 0.0], [1.4, 0.2, 0.0], [1.2, 0.4, 0.0]],
        [[0, 1, 2], [3, 4, 5]],
        3,
        point_ids=[10, 11, 12, 20, 21, 22],
    ).replace(point={"region": np.array([7, 7, 7, 7, 7, 7], dtype=np.int32)})

    binding = connect.bind(
        driven,
        host=host,
        policy={"mode": "rigid_per_shell", "group_attr": "region", "scale_mode": "uniform"},
    )
    moved, report = connect.follow(driven, binding, host=scaled_host)
    assert report["shells"] == 1
    assert report["fitted_shells"] == 1
    np.testing.assert_allclose(moved.point["position"], driven.point["position"] * 1.5, atol=1e-5)

    # Validation errors on mismatched policy options.
    with pytest.raises(ValueError, match="group_attr"):
        connect.bind(driven, host=host, policy={"mode": "rigid", "group_attr": "region"})
    with pytest.raises(ValueError, match="scale_mode"):
        connect.bind(driven, host=host, policy={"mode": "soft", "scale_mode": "uniform"})


@pytest.mark.parametrize("mode", ["rigid", "rigid_per_shell"])
def test_a_part_that_grows_with_its_support_also_stands_off_it_farther(mode: str) -> None:
    square = Geometry.polygons([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], [0, 1, 2, 3], 4)
    tassel = Geometry.polygons([[1, 1, 0.1], [1.2, 1, 3], [1, 1.2, 5]], [0, 1, 2])
    binding = connect.bind(tassel, host=square, policy={"mode": mode, "scale_mode": "uniform"})
    larger = square.replace(point={"position": square.point["position"] * 1.5 + [0, 1, 2]})
    moved, _ = connect.follow(tassel, binding, host=larger)
    np.testing.assert_allclose(moved.point["position"], tassel.point["position"] * 1.5 + [0, 1, 2], atol=1e-5)


def test_follow_rigid_per_shell_slide_preserves_distinct_shell_gaps() -> None:
    host = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        [0, 1, 2, 3],
        4,
    )
    lifted = host.replace(point={"position": host.point["position"] + [0.0, 0.0, 0.10]})
    gaps = [0.01, 0.07, 0.14]
    xs = [0.3, 1.3, 2.3]
    pts = [p for x, g in zip(xs, gaps, strict=True) for p in ([x, 0.3, g], [x + 0.2, 0.3, g], [x, 0.5, g])]
    tris = [[s * 3, s * 3 + 1, s * 3 + 2] for s in range(3)]
    pids = [100 + s * 10 + k for s in range(3) for k in range(3)]
    driven = Geometry.polygons(pts, tris, 3, point_ids=pids)

    binding = connect.bind(
        driven,
        host=host,
        policy={"mode": "rigid_per_shell"},
        connections=[{"id": "slides", "support": "host", "point_ids": pids, "kind": "slide"}],
    )
    moved, report = connect.follow(driven, binding, host=lifted)
    assert report["shells"] == 3
    assert report["fitted_shells"] == 3
    for s, gap in enumerate(gaps):
        np.testing.assert_allclose(moved.point["position"][s * 3 : (s + 1) * 3, 2], gap + 0.10, atol=1e-4)


GRID = Geometry.polygons(
    [[x, y, 0.2 * x * y] for y in range(4) for x in range(4)],
    [[y * 4 + x, y * 4 + x + 1, y * 4 + x + 5, y * 4 + x + 4] for y in range(3) for x in range(3)],
    4,
    point_ids=range(100, 116),
    face_ids=range(9),
)
TOOTH = Geometry.polygons(
    [[2.3, 2.2, 1.3], [2.6, 2.2, 1.3], [2.3, 2.7, 1.3], [2.4, 2.4, 1.9]],
    [0, 1, 2, 0, 1, 3, 1, 2, 3, 2, 0, 3],
    point_ids=[1, 2, 3, 4],
)
TURN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _moved(geometry: Geometry, kind: str) -> Geometry:
    # A sliding point keeps its distance and is free along the surface, so only a lift says where it has to be.
    turn, size, shift = (np.eye(3), 1, [0, 0, 2]) if kind == "slide" else (TURN, 1.5, [0.3, 0.1, 2.0])
    return geometry.replace(point={"position": geometry.point["position"] @ turn.T * size + shift})


BINDINGS: dict[str, dict[str, Any]] = {
    "stick": {},
    "rigid": {"policy": {"mode": "rigid", "scale_mode": "uniform"}},
    "per shell": {"policy": {"mode": "rigid_per_shell", "scale_mode": "uniform"}},
    "slide": {"connections": [{"id": "s", "support": "gum", "point_ids": [1, 2, 3, 4], "kind": "slide"}]},
    "cover": {"cover": {"supports": ["gum"], "reach_m": 2.0}},
}


@pytest.mark.parametrize("kind", BINDINGS)
def test_a_part_follows_a_support_whose_faces_changed_elsewhere(kind: str) -> None:
    gum = GRID
    # The first faces go under new ones, so every later face has another row, and each begins at another corner.
    cut, _ = topology.inset(gum, faces=[0], thickness_m=0.2)
    order = np.roll(np.arange(len(cut.corner["point"])).reshape(-1, 4), 2, axis=1)[::-1].ravel()
    cut = cut.replace(
        corner={name: column[order] for name, column in cut.corner.items()},
        face={name: column[::-1] for name, column in cut.face.items()},
    )
    binding = connect.bind(TOOTH, gum=gum, **BINDINGS[kind])
    plain, _ = connect.follow(TOOTH, binding, gum=_moved(gum, kind))
    moved, report = connect.follow(TOOTH, binding, gum=_moved(cut, kind))
    assert np.abs(plain.point["position"] - TOOTH.point["position"]).max() > 1
    np.testing.assert_allclose(moved.point["position"], plain.point["position"], atol=1e-5)
    assert not report.get("warnings")


@pytest.mark.parametrize("kind", BINDINGS)
def test_a_part_follows_the_points_of_a_face_that_was_cut(kind: str) -> None:
    binding = connect.bind(TOOTH, gum=GRID, **BINDINGS[kind])
    cut, _ = topology.inset(GRID, faces=[8], thickness_m=0.1)
    if kind == "slide":
        # The new faces lean otherwise, and a lift would send the points another way along them.
        plain, (moved, report) = TOOTH, connect.follow(TOOTH, binding, gum=cut)
        rows = packing.triangle_faces(cut)
        landings = report["attachment"]["slide_landings"]
        assert len(landings) == 4
        for landing in landings.values():
            assert landing["support"] == "gum"
            assert landing["face_id"] == int(cut.face["id"][rows[landing["triangle_row"]]])
    else:
        plain, _ = connect.follow(TOOTH, binding, gum=_moved(GRID, kind))
        moved, report = connect.follow(TOOTH, binding, gum=_moved(cut, kind))
    np.testing.assert_allclose(moved.point["position"], plain.point["position"], atol=0.03)
    if kind != "cover":
        assert "4 of its 4 points stand on faces of gum that were cut" in report["warnings"][0]


def test_a_part_names_the_points_of_its_support_that_are_gone() -> None:
    binding = connect.bind(TOOTH, gum=GRID)
    less, _ = mesh.extract_faces(GRID, faces=[0, 1, 2])
    with pytest.raises(ValueError, match=r"connection gum: \d points that it stands on are no longer in gum.*11\d"):
        connect.follow(TOOTH, binding, gum=less)


def _joined(first: Geometry, second: Geometry) -> Geometry:
    """Both in one geometry, with the point IDs they have."""
    return Geometry.polygons(
        np.concatenate([first.point["position"], second.point["position"]]),
        np.concatenate([first.corner["point"], second.corner["point"] + len(first.point["id"])]),
        4,
        point_ids=np.concatenate([first.point["id"], second.point["id"]]),
    )


def _cut(edit: str) -> Geometry:
    made: dict[str, Geometry] = {
        "whole": GRID,
        "inset": topology.inset(GRID, faces=[8], thickness_m=0.1)[0],
        "subdivided": surface.subd_evaluate(GRID)[0],
    }
    return made[edit]


@pytest.mark.parametrize("edit", ["whole", "inset", "subdivided"])
@pytest.mark.parametrize("kind", BINDINGS)
def test_a_mirrored_support_is_not_followed_into_a_reflection(kind: str, edit: str) -> None:
    binding = connect.bind(TOOTH, gum=GRID, **BINDINGS[kind])
    with pytest.raises(ValueError, match="gum was mirrored, mirror the driven part too"):
        connect.follow(TOOTH, binding, gum=mesh.mirror(_cut(edit))[0])
    # Twice is a turn, which can be followed.
    turned = mesh.mirror(mesh.mirror(_cut(edit))[0], axis="y")[0]
    moved, _ = connect.follow(TOOTH, binding, gum=turned)
    if kind not in ("slide", "cover"):
        wanted = TOOTH.point["position"] * [-1, -1, 1]
        np.testing.assert_allclose(moved.point["position"], wanted, atol=0.2 if edit == "subdivided" else 0.03)


def test_a_cover_tells_of_faces_that_were_cut() -> None:
    binding = connect.bind(TOOTH, gum=GRID, **BINDINGS["cover"])
    _, report = connect.follow(TOOTH, binding, gum=_cut("inset"))
    assert re.search(r"cover: \d of its \d points stand on faces of gum that were cut", report["warnings"][0])
    _, report = connect.follow(TOOTH, binding, gum=GRID)
    assert report["warnings"] == []


def test_a_sliding_point_begins_beside_its_old_points_and_not_on_a_sheet_that_came_close() -> None:
    links = [{"id": "s", "support": "gum", "point_ids": [1, 2, 3, 4], "kind": "slide"}]
    flat = GRID.replace(point={"position": GRID.point["position"] * [1, 1, 0]})
    tooth = TOOTH.replace(point={"position": TOOTH.point["position"] - [0, 0, 1]})
    binding = connect.bind(tooth, gum=flat, connections=links)
    cut, _ = topology.inset(flat, faces=[8], thickness_m=0.1, depth_m=-0.05)
    sheet = Geometry.polygons(
        [[2, 2, 0], [3, 2, 0], [3, 3, 0], [2, 3, 0]], [[0, 1, 2, 3]], 4, point_ids=range(900, 904)
    )
    alone, _ = connect.follow(tooth, binding, gum=cut)
    beside, _ = connect.follow(tooth, binding, gum=_joined(cut, sheet))
    np.testing.assert_allclose(beside.point["position"], alone.point["position"], atol=1e-6)


def test_a_support_is_missed_by_name_and_the_given_ones_are_told() -> None:
    binding = connect.bind(TOOTH, gum=GRID)
    with pytest.raises(ValueError, match=r"no support gum, which the bind names.*given are: jaw"):
        connect.follow(TOOTH, binding, jaw=GRID)


def test_what_a_sliding_point_meets_is_a_warning_of_the_step() -> None:
    links = [
        {"id": "s", "support": "gum", "point_ids": [1], "kind": "slide"},
        {"id": "t", "support": "jaw", "point_ids": [2, 3, 4]},
    ]
    binding = connect.bind(TOOTH, gum=GRID, jaw=GRID, connections=links)
    away = GRID.replace(point={"position": GRID.point["position"] + [5, 0, 0]})
    _, report = connect.follow(TOOTH, binding, gum=GRID, jaw=away)
    assert "1 sliding points are past the edge of their support" in report["warnings"][0]


def test_one_point_on_a_fold_does_not_make_a_mirrored_support() -> None:
    binding = connect.bind(
        TOOTH.replace(point={"position": [[0.1, 0.05, 0.1], [2.6, 2.2, 1.3], [2.3, 2.7, 1.3], [2.4, 2.4, 1.9]]}),
        gum=GRID,
    )
    cut, _ = topology.inset(GRID, faces=[0, 8], thickness_m=0.1)
    folded = cut.point["position"].copy()
    # The corner of the sheet goes over to the other side of its triangle, which turns that around.
    folded[cut.point["id"] == 100] = [1.5, 0.9, 0.1]
    _, report = connect.follow(TOOTH, binding, gum=cut.replace(point={"position": folded}))
    assert "4 of its 4 points stand on faces of gum that were cut" in report["warnings"][0]


def test_bind_and_follow_named_selection_parity_and_guards() -> None:
    base = BASE.replace(point={"morph/lift": np.tile([0.0, 0.0, 0.1], (3, 1)).astype(np.float32)})
    raised = base.replace(point={"position": base.point["position"] + [0.0, 0.0, 0.5]})
    driven = Geometry.polygons(
        [[0.1, 0.1, 0.02], [0.5, 0.1, 0.02], [0.5, 0.5, 0.02], [0.1, 0.5, 0.02]],
        [[0, 1, 2], [0, 2, 3]],
        3,
        point_ids=[10, 11, 12, 13],
        face_ids=[1, 2],
    ).replace(
        face={"region/tri_a": np.array([True, False])},
        edge={
            "point": np.array([[0, 1], [3, 2]], dtype=np.uint32),
            "region/edge_bot": np.array([True, False]),
            "region/edge_top": np.array([False, True]),
        },
        whole={"landmarks": {"corner_d": {"face": 2, "triangle": 0, "barycentric": [0.0, 0.0, 1.0]}}},
    )

    # 1. Connections point_ids (line + face region), scalar/uniform weight, policy.fixed (landmark) and non-mutation.
    conn_named: list[dict[str, Any]] = [
        {"id": "patch", "support": "base", "point_ids": "edge_bot", "weight": 0.5, "morphs": {"lift": [0.5]}}
    ]
    policy_named: dict[str, Any] = {"fixed": "corner_d"}
    binding_named = connect.bind(driven, base=base, connections=conn_named, policy=policy_named)
    binding_ids = connect.bind(
        driven,
        base=base,
        connections=[
            {"id": "patch", "support": "base", "point_ids": [10, 11], "weight": 0.5, "morphs": {"lift": [0.5, 0.5]}}
        ],
        policy={"fixed": [13]},
    )
    assert conn_named[0]["point_ids"] == "edge_bot"
    assert policy_named["fixed"] == "corner_d"
    moved_named, _ = connect.follow(driven, binding_named, base=raised)
    moved_ids, _ = connect.follow(driven, binding_ids, base=raised)
    np.testing.assert_array_equal(moved_named.point["position"], moved_ids.point["position"])
    np.testing.assert_array_equal(moved_named.point["morph/lift"], moved_ids.point["morph/lift"])

    # Face region as connection point_ids.
    face_bind_named = connect.bind(
        driven,
        base=base,
        connections=[{"id": "face_patch", "support": "base", "point_ids": "region/tri_a"}],
        policy={"fixed": "corner_d"},
    )
    face_bind_ids = connect.bind(
        driven,
        base=base,
        connections=[{"id": "face_patch", "support": "base", "point_ids": [10, 11, 12]}],
        policy={"fixed": [13]},
    )
    np.testing.assert_array_equal(
        connect.follow(driven, face_bind_named, base=raised)[0].point["position"],
        connect.follow(driven, face_bind_ids, base=raised)[0].point["position"],
    )

    # 2. policy.meets aligns open named lines in the same direction (edge_bot [10,11] with edge_top [13,12]).
    meet_named = connect.bind(
        driven,
        base=base,
        connections=[{"id": "bot", "support": "base", "point_ids": "edge_bot"}],
        policy={"meets": [{"id": "seam", "a": "edge_bot", "b": "edge_top", "at": 0.5, "gap_m": 0.0, "fade_m": 0.2}]},
    )
    meet_ids = connect.bind(
        driven,
        base=base,
        connections=[{"id": "bot", "support": "base", "point_ids": [10, 11]}],
        policy={"meets": [{"id": "seam", "a": [10, 11], "b": [13, 12], "at": 0.5, "gap_m": 0.0, "fade_m": 0.2}]},
    )
    meet_crossed = connect.bind(
        driven,
        base=base,
        connections=[{"id": "bot", "support": "base", "point_ids": [10, 11]}],
        policy={"meets": [{"id": "seam", "a": [10, 11], "b": [12, 13], "at": 0.5, "gap_m": 0.0, "fade_m": 0.2}]},
    )
    pos_meet_named = connect.follow(driven, meet_named, base=raised)[0].point["position"]
    pos_meet_ids = connect.follow(driven, meet_ids, base=raised)[0].point["position"]
    pos_meet_crossed = connect.follow(driven, meet_crossed, base=raised)[0].point["position"]
    np.testing.assert_array_equal(pos_meet_named, pos_meet_ids)
    assert not np.allclose(pos_meet_named, pos_meet_crossed)

    # One-named + one-explicit aligns the named line to the explicit line's direction.
    meet_one_named = connect.bind(
        driven,
        base=base,
        connections=[{"id": "bot", "support": "base", "point_ids": [10, 11]}],
        policy={"meets": [{"id": "seam", "a": "edge_bot", "b": [12, 13], "at": 0.5, "gap_m": 0.0, "fade_m": 0.2}]},
    )
    meet_both_rev = connect.bind(
        driven,
        base=base,
        connections=[{"id": "bot", "support": "base", "point_ids": [10, 11]}],
        policy={"meets": [{"id": "seam", "a": [11, 10], "b": [12, 13], "at": 0.5, "gap_m": 0.0, "fade_m": 0.2}]},
    )
    np.testing.assert_array_equal(
        connect.follow(driven, meet_one_named, base=raised)[0].point["position"],
        connect.follow(driven, meet_both_rev, base=raised)[0].point["position"],
    )

    # Closed loop meet lines and strictly tied perpendicular meet orientations are refused.
    looped = driven.replace(
        edge={
            "point": np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.uint32),
            "region/perim": np.array([True, True, True, True]),
            "region/edge_bot": np.array([True, False, False, False]),
        }
    )
    with pytest.raises(ValueError, match="closed loop"):
        connect.bind(looped, base=base, policy={"meets": [{"a": "perim", "b": "edge_bot"}]})

    cross = Geometry.polygons(
        [[-0.2, 0.0, 0.02], [0.2, 0.0, 0.02], [0.0, -0.2, 0.02], [0.0, 0.2, 0.02]],
        [[0, 2, 1], [0, 1, 3]],
        3,
        point_ids=[10, 11, 12, 13],
    ).replace(
        edge={
            "point": np.array([[0, 1], [2, 3]], dtype=np.uint32),
            "region/horiz": np.array([True, False]),
            "region/vert": np.array([False, True]),
        }
    )
    with pytest.raises(ValueError, match="tied"):
        connect.bind(cross, base=base, policy={"meets": [{"a": "horiz", "b": "vert"}]})

    # 3. cover.point_ids and cover.fixed in bind and follow (without mutating caller cover dict).
    cover_named: dict[str, Any] = {"supports": ["base"], "reach_m": 0.1, "point_ids": "tri_a", "fixed": "corner_d"}
    cov_bind_named = connect.bind(driven, base=base, cover=cover_named)
    cov_bind_ids = connect.bind(
        driven,
        base=base,
        cover={"supports": ["base"], "reach_m": 0.1, "point_ids": [10, 11, 12], "fixed": [13]},
    )
    assert cover_named["point_ids"] == "tri_a"
    assert cover_named["fixed"] == "corner_d"
    follow_cover: dict[str, Any] = {"fat_m": 0.03, "fixed": "corner_d"}
    np.testing.assert_array_equal(
        connect.follow(driven, cov_bind_named, base=base, cover=follow_cover)[0].point["position"],
        connect.follow(driven, cov_bind_ids, base=base, cover={"fat_m": 0.03, "fixed": [13]})[0].point["position"],
    )
    assert follow_cover["fixed"] == "corner_d"

    # 4. Per-point ordered fields & non-uniform/wrong-length weights with named point_ids are refused cleanly.
    with pytest.raises(ValueError, match="does not say in which order"):
        connect.bind(
            driven,
            base=base,
            connections=[{"id": "patch", "support": "base", "point_ids": "edge_bot", "weight": [0.2, 0.8]}],
        )
    with pytest.raises(ValueError, match=r"expected 1 value or 2 values"):
        connect.bind(
            driven,
            base=base,
            connections=[{"id": "patch", "support": "base", "point_ids": "edge_bot", "weight": [0.5, 0.5, 0.5, 0.5]}],
        )
    with pytest.raises(ValueError, match="does not say in which order"):
        connect.bind(
            driven,
            base=base,
            connections=[{"id": "patch", "support": "base", "point_ids": "edge_bot", "morphs": {"lift": [0.2, 0.8]}}],
        )
    for field, payload in (
        ("support_ids", [[0, 1, 2], [0, 1, 2]]),
        ("bary", [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]]),
        ("positions_m", [[0.1, 0.1, 0.02], [0.5, 0.1, 0.02]]),
    ):
        with pytest.raises(ValueError, match="does not say in which order"):
            connect.bind(
                driven,
                base=base,
                connections=[{"id": "patch", "support": "base", "point_ids": "edge_bot", field: payload}],
            )


@pytest.mark.parametrize(
    ("field", "bad", "path"),
    [
        ("unknown", True, "unknown"),
        ("point_ids", [1.1], "point_ids[0]"),
        ("kind", "other", "kind"),
        ("support_ids", [[1, "bad", 3]], "support_ids[0][1]"),
        ("bary", [[0.0, 0.0, "bad"]], "bary[0][2]"),
        ("weight", [0.1, "bad"], "weight[1]"),
        ("morphs", {"rise": [0.1, "bad"]}, "morphs.rise[1]"),
        ("morphs", ["rise", 1], "morphs[1]"),
    ],
)
def test_bind_errors_name_the_nested_connection(field: str, bad: Any, path: str) -> None:  # noqa: ANN401
    first = {"id": "a", "support": "base", "point_ids": [10]}
    second = {"id": "b", "support": "base", "point_ids": [11, 12], field: bad}
    error = TypeError if field == "weight" else ValueError
    with pytest.raises(error, match=re.escape("connections[1]." + path)):
        connect.bind(SKIN, base=BASE, connections=[first, second])


def test_follow_errors_name_the_nested_override() -> None:
    binding = connect.bind(SKIN, base=BASE, cover={"supports": ["base"], "reach_m": 0.1})
    patch = {"point_id": 10, "delta_m": 0.03, "fade_m": [0, "bad"]}
    with pytest.raises(ValueError, match=r"cover\.patches\.pad\.fade_m\[1\]"):
        connect.follow(SKIN, binding, base=BASE, cover={"patches": {"pad": patch}})

    with pytest.raises(ValueError, match=r"cover\.smooth"):
        connect.follow(SKIN, binding, base=BASE, cover={"smooth": "oops"})
