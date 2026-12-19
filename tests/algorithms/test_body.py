"""Body layouts operate on named values."""

import numpy as np
import pytest

from kata.algorithms import body
from kata.value import Geometry, Skeleton

POINTS = {"root": [0, 0, 0], "tip": [0, 1, 0]}
LAYOUT = {
    "landmarks": POINTS,
    "segments": [{"name": "bar", "axis": ["root", "tip"], "kind": "long", "side": [1, 0, 0], "parts": ["bone"]}],
    "ends": 0.2,
}
BONE = Geometry.polygons([[0, 0, 0], [0, 1, 0], [1, 0, 0]], [0, 1, 2])


def test_proportion_moves_named_joint_and_mesh() -> None:
    rig = Skeleton(
        ("tip",),
        {
            "parent": [-1],
            "translation": [[0, 1, 0]],
            "rotation": [[0, 0, 0, 1]],
            "scale": [[1, 1, 1]],
            "inverse_bind": np.eye(4)[None],
        },
    )
    result, _ = body.body_proportion(layout=LAYOUT, controls={"length_scale": {"bar": 2}}, bone=BONE, skeleton=rig)
    bone = result["bone"]
    moved = result["skeleton"]
    assert isinstance(bone, Geometry)
    assert isinstance(moved, Skeleton)
    np.testing.assert_allclose(moved.joint["translation"][0], [0, 2, 0])
    np.testing.assert_allclose(bone.point["position"][1], [0, 2, 0])


def test_alignment_fits_bone_inside_closed_skin() -> None:
    layout = LAYOUT | {
        "rules": {k: {"joint": k} for k in POINTS},
        "body": {"from": ["bar"], "passes": 2},
        "muscles": {},
        "falloff_m": 0.04,
        "touch_m": 0.001,
        "limit_m": 0.03,
        "joint_m": 0.25,
        "fit": {
            "rigid": [],
            "chains": [],
            "clearance_m": {},
            "target_m": 0.02,
            "turn_deg": 10,
            "hinge_m": 0.001,
            "stride": 1,
            "rounds": 2,
            "iterations": 40,
        },
    }
    with pytest.raises(ValueError, match="closed"):
        body.structure_align(BONE, layout=layout, joints=POINTS, bone=BONE)
    skin = Geometry.polygons(
        [[-1, -1, -1], [8, -1, -1], [-1, 8, -1], [-1, -1, 8]], [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
    )
    moved, report = body.structure_align(skin, layout=layout, joints=POINTS | {"tip": [0, 2, 0]}, bone=BONE)
    np.testing.assert_allclose(moved["bone"].point["position"][1], [0, 2, 0])
    assert report["bones"]["bone"]["outside"] == 0


def test_proportion_requires_all_segment_parts() -> None:
    with pytest.raises(ValueError, match="missing part bone"):
        body.body_proportion(layout=LAYOUT, controls={})
