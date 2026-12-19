"""Fit anatomy and edit body proportions."""

from typing import Any

from kata import packing
from kata.algorithm import register
from kata.kernels import native
from kata.value import Geometry, Skeleton


@register(id="structure_align")
def structure_align(
    skin: Geometry, *, layout: Any, joints: Any, **parts: Geometry
) -> tuple[dict[str, Geometry], dict[str, Any]]:
    """Fit segment bones under closed skin and carry their muscles to target joints in metres.

    >>> from kata.value import Geometry
    >>> skin = Geometry.polygons([[0,0,0],[4,0,0],[0,4,0],[0,0,4]], [0,2,1,0,1,3,0,3,2,1,2,3])
    >>> points = {"a":[1,1,1],"b":[1,2,1]}
    >>> segment = dict(name="bar",axis=["a","b"],side=[1,0,0],kind="rigid",parts=["bone"])
    >>> fit = dict(rigid=[], chains=[], clearance_m={}, target_m=.02, turn_deg=10, hinge_m=.001,
    ...            stride=1, rounds=2, iterations=40)
    >>> layout = dict(landmarks=points, rules={k:dict(joint=k) for k in points}, segments=[segment],
    ...               body={"from":["bar"],"passes":2}, ends=.2, muscles={}, falloff_m=.04,
    ...               touch_m=.001, limit_m=.03, fit=fit, joint_m=.25)
    >>> moved, report = structure_align(skin, layout=layout, joints=points, bone=skin)
    >>> report["body_size"]
    1.0
    """
    moved, report = native.structure_align(
        packing.from_geometry(skin), layout, joints, {k: packing.from_geometry(v) for k, v in parts.items()}
    )
    return {k: packing.to_geometry(v, parts[k].whole) for k, v in moved.items()}, report


@register(id="body_proportion")
def body_proportion(
    *, layout: Any, controls: Any, skeleton: Skeleton | None = None, **parts: Geometry
) -> tuple[dict[str, Geometry | Skeleton], dict[str, Any]]:
    """Edit segment lengths, profiles and joint targets. A supplied rig returns under skeleton.

    >>> from kata.value import Geometry
    >>> bone = Geometry.polygons([[0,0,0],[0,1,0],[1,0,0]], [0,1,2])
    >>> segment = dict(name="bar",axis=["a","b"],side=[1,0,0],kind="long",parts=["bone"])
    >>> layout = dict(landmarks={"a":[0,0,0],"b":[0,1,0]}, segments=[segment], ends=.2)
    >>> moved, report = body_proportion(layout=layout, controls={"length_scale":{"bar":2}}, bone=bone)
    >>> report["lengths_m"]["bar"]
    2.0
    """
    moved, rig, report = native.body_proportion(
        layout,
        controls,
        {k: packing.from_geometry(v) for k, v in parts.items()},
        None if skeleton is None else packing.from_skeleton(skeleton),
    )
    result: dict[str, Geometry | Skeleton] = {k: packing.to_geometry(v, parts[k].whole) for k, v in moved.items()}
    if rig is not None and skeleton is not None:
        result["skeleton"] = Skeleton(
            skeleton.names, {**skeleton.joint, "translation": rig["translations"], "inverse_bind": rig["inverse_binds"]}
        )
    return result, report
