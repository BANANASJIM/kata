"""Fit anatomy and edit body proportions."""

from collections.abc import Mapping
from typing import Any

from kata.core import packing, selection
from kata.core.algorithm import points_by_output, register
from kata.core.value import Geometry, Skeleton
from kata.kernels import native


@register(id="structure_align", point_sources=points_by_output())
def structure_align(
    skin: Geometry, *, layout: Any, joints: Any, **parts: Geometry
) -> tuple[dict[str, Geometry], dict[str, Any]]:
    """Fit segment bones under closed skin and carry their muscles to target joints in metres.

    >>> from kata.core.value import Geometry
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


@register(id="body_proportion", point_sources=points_by_output())
def body_proportion(
    *, layout: Any, controls: Any, skeleton: Skeleton | None = None, respect_stiffness: bool = True, **parts: Geometry
) -> tuple[dict[str, Geometry | Skeleton], dict[str, Any]]:
    """Edit segment lengths, profiles and joint targets. Passing a rig reserves the output key `skeleton`.

    By default, `point["stiffness"]` blends stretch and profile edits toward the rigid segment frame.
    A value of 1 follows only segment translation and rotation. Set `respect_stiffness=False` for full deformation.

    >>> from kata.core.value import Geometry
    >>> bone = Geometry.polygons([[0,0,0],[0,1,0],[1,0,0]], [0,1,2])
    >>> segment = dict(name="bar",axis=["a","b"],side=[1,0,0],kind="long",parts=["bone"])
    >>> layout = dict(landmarks={"a":[0,0,0],"b":[0,1,0]}, segments=[segment], ends=.2)
    >>> moved, report = body_proportion(layout=layout, controls={"length_scale":{"bar":2}}, bone=bone)
    >>> report["lengths_m"]["bar"]
    2.0
    """
    moved, joint, report = native.body_proportion(
        layout,
        controls,
        {k: packing.from_geometry(v) for k, v in parts.items()},
        None if skeleton is None else packing.from_skeleton(skeleton),
        respect_stiffness=respect_stiffness,
    )
    result: dict[str, Geometry | Skeleton] = {k: packing.to_geometry(v, parts[k].whole) for k, v in moved.items()}
    if skeleton is not None:
        result["skeleton"] = Skeleton(skeleton.names, {**skeleton.joint, **joint})
    return result, report


@register(id="muscle_profile")
def muscle_profile(geometry: Geometry, *, profile: Any) -> tuple[Geometry, dict[str, Any]]:
    """Shape each shell along long_axis with transverse width_axis and fixed point IDs.

    Set width_scale, depth_scale, guide_m or sections to edit the belly. Ends stay in place.
    A posed edit turns displacement back into the stored rest frame.

    >>> from kata.core.value import Geometry
    >>> strip = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,2,0],[1,2,0]],
    ...                           [[0,1,3,2],[2,3,5,4]], 4)
    >>> controls = dict(long_axis=[0,1,0], width_axis=[1,0,0], fixed=[], width_scale=2)
    >>> shaped, report = muscle_profile(strip, profile=controls)
    >>> report["moved"]
    2
    """
    resolved = profile
    if isinstance(profile, Mapping) and "fixed" in profile and profile["fixed"] is not None:
        fixed_ids = selection.point_ids(geometry, profile["fixed"], label="profile['fixed']", allow_face_regions=True)
        rows, _ = selection.lookup_ids(geometry.point["id"], fixed_ids, name="profile['fixed']", label="fixed point")
        resolved = {**profile, "fixed": [int(pid) for pid in geometry.point["id"][rows].tolist()]}
    moved, report = native.muscle_profile(packing.from_geometry(geometry), resolved)
    return packing.to_geometry(moved, geometry.whole), report


@register(id="muscle_shape")
def muscle_shape(
    geometry: Geometry, *, origin_ids: Any, insertion_ids: Any, shape: Any
) -> tuple[Geometry, dict[str, Any]]:
    """Taper a muscle between two patches of stable point IDs by relative surface distance.

    Supply width_axis and optional width_scale, depth_scale, guide_m and sections in shape.
    Both ends stay still. Use bind and follow separately to attach them to supports.

    >>> from kata.core.value import Geometry
    >>> strip = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,2,0],[1,2,0]],
    ...                           [[0,1,3,2],[2,3,5,4]], 4, point_ids=[1,2,3,4,5,6])
    >>> shaped, report = muscle_shape(strip, origin_ids=[1,2], insertion_ids=[5,6],
    ...                               shape=dict(width_axis=[1,0,0], guide_m=[0,0,1]))
    >>> float(shaped.point["position"][2,2])
    1.0
    """
    if "origin" in shape or "insertion" in shape:
        message = "Supply endpoints through origin_ids and insertion_ids outside shape"
        raise ValueError(message)
    origin_resolved = selection.point_ids(geometry, origin_ids, label="origin_ids", allow_face_regions=True)
    origin_rows, _ = selection.lookup_ids(
        geometry.point["id"], origin_resolved, name="origin_ids", label="origin point"
    )
    insertion_resolved = selection.point_ids(geometry, insertion_ids, label="insertion_ids", allow_face_regions=True)
    insertion_rows, _ = selection.lookup_ids(
        geometry.point["id"], insertion_resolved, name="insertion_ids", label="insertion point"
    )
    controls = {
        **shape,
        "origin": [int(pid) for pid in geometry.point["id"][origin_rows].tolist()],
        "insertion": [int(pid) for pid in geometry.point["id"][insertion_rows].tolist()],
    }
    moved, report = native.muscle_shape(packing.from_geometry(geometry), controls)
    return packing.to_geometry(moved, geometry.whole), report
