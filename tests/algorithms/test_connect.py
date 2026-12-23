"""Connect algorithm tests over Kata values."""

import numpy as np
import pytest

from kata.algorithms import connect
from kata.core.value import Geometry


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
        whole={"deliver": True},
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
    assert dict(moved.whole) == {"deliver": True}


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
