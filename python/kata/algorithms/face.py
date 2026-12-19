"""Head construction, eye fitting and facial measurements."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kata import packing
from kata.algorithm import query, register
from kata.kernels import native
from kata.value import Data, Geometry, Skeleton


@query(id="head_spec")
def head_spec() -> dict[str, Any]:
    """Read the structural head, skull and ear tables and available controls.

    >>> head_spec()["version"]
    'kata.head@2'
    """
    return native.head_spec()


@register(id="head_surface")
def head_surface(*, design: Mapping[str, Any], derivatives: bool = False) -> tuple[Geometry, dict[str, Any]]:
    """Build a quad head from a versioned design. Request derivatives for the control basis.

    >>> g, report = head_surface(design={"version":"kata.head@2"})
    >>> set(g.face["size"].tolist()) == {4}
    True
    """
    mesh, report = native.head_surface(design, derivatives=derivatives)
    return packing.marked_geometry(mesh), report


def _parts(parts: Mapping[str, Geometry]) -> dict[str, Any]:
    return {name.removeprefix("part/"): packing.marked_mesh(g) for name, g in parts.items()}


@register(id="eye_rig")
def eye_rig(
    face: Geometry,
    skeleton: Skeleton | None = None,
    *,
    design: Mapping[str, Any],
    keep_rims: Sequence[str] = (),
    joints: Mapping[str, str] | None = None,
    **supports: Geometry,
) -> tuple[dict[str, Geometry | Skeleton], dict[str, Any]]:
    """Fit lids and pivots. Preserve the named L or R rims and report expression binds separately.

    >>> from kata.algorithms.face import head_surface
    >>> g, _ = head_surface(design={"version":"kata.head@2"})
    >>> values, report = eye_rig(g, design={"anatomy": None})
    >>> sorted(values)
    ['face', 'skeleton']
    """
    mesh, rig, report = native.eye_rig(
        packing.marked_mesh(face),
        packing.from_skeleton(skeleton) if skeleton else None,
        design,
        keep_rims,
        joints or {},
        _parts(supports),
    )
    result = packing.to_skeleton(rig)
    if skeleton:
        columns = dict(result.joint)
        for name in ("inherit_scale", "follow"):
            columns[name] = np.concatenate((skeleton.joint[name], columns[name][len(skeleton.names) :]))
        result = Skeleton(result.names, columns)
    report["expression_binds"] = packing.expression_poses(report["expression_binds"], "")
    return {
        "face": packing.marked_geometry(mesh, dict(face.whole) | {"joints": result.names}),
        "skeleton": result,
    }, report


@register(id="eye_layers")
def eye_layers(  # noqa: PLR0913
    face: Geometry,
    skeleton: Skeleton,
    *,
    design: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
    groups: Sequence[str] | None = None,
    roles: Sequence[str] | None = None,
    joints: Mapping[str, str] | None = None,
    **supports: Geometry,
) -> tuple[dict[str, Geometry], dict[str, Any]]:
    """Build groups or individual roles. Disabled roles keep their output keys and appear in empty.

    >>> from kata.algorithms.face import head_surface, eye_rig
    >>> g, _ = head_surface(design={"version":"kata.head@2"})
    >>> d = {"anatomy": None}
    >>> rig, _ = eye_rig(g, design=d)
    >>> layers, _ = eye_layers(**rig, design=d, roles=["iris"])
    >>> list(layers)
    ['iris']
    """
    selection = {"groups": groups, "roles": roles, "overrides": overrides}
    meshes, report = native.eye_layers(
        packing.marked_mesh(face), packing.from_skeleton(skeleton), design, selection, joints or {}, _parts(supports)
    )
    layers = {name: packing.marked_geometry(mesh, {"joints": skeleton.names}) for name, mesh in meshes.items()}
    layers.update({role: Geometry() for role in report["empty"]})
    return layers, report


@query(id="face_measure")
def face_measure(  # noqa: PLR0913
    parts: Mapping[str, Geometry],
    *,
    rig: Mapping[str, Any],
    expressions: Data | None = None,
    skeleton: Skeleton | None = None,
    samples: Mapping[str, Mapping[str, float]] | None = None,
    strict: bool = False,
    measure_travel: bool = False,
    joints: Mapping[str, str] | None = None,
    pitch_deg: float = 15.0,
) -> dict[str, Any]:
    """Measure an explicit rig, optionally sampling expression closures and iris travel.

    >>> from kata.algorithms.face import head_surface
    >>> g, _ = head_surface(design={"version":"kata.head@2"})
    >>> rig = {"part":"head.face","features":{"mouth":{"marks":["mouth.upper","mouth.lower"]}},
    ...        "measured":["mouth"], "iterations":1, "closure":0.1}
    >>> face_measure({"head.face":g},rig=rig)["missing_features"]
    []
    """
    mapping = {"bones": joints or {}, "expressions": packing.morph_bindings(expressions.value) if expressions else {}}
    options = {"rig": rig, "samples": samples, "strict": strict, "pitch": pitch_deg if measure_travel else None}
    meshes = _parts({path: g for path, g in parts.items() if g.point})
    if skeleton is None:
        if measure_travel:
            message = "iris travel requires a skeleton"
            raise ValueError(message)
        for mesh in meshes.values():
            mesh.pop("joints", None)
            mesh.pop("weights", None)
    return native.face_measure(meshes, packing.from_skeleton(skeleton) if skeleton else None, mapping, options)


def _unit(vector: NDArray[Any]) -> NDArray[Any]:
    length = np.linalg.norm(vector)
    if not length:
        message = "gaze needs a nonzero forward axis and a target distinct from the eye pivot"
        raise ValueError(message)
    return np.asarray(vector / length)


def _angles(vector: NDArray[Any]) -> tuple[float, float]:
    x, y, z = vector
    return float(np.arctan2(x, z)), float(np.arctan2(y, np.hypot(x, z)))


@register(id="eye_gaze")
def eye_gaze(  # noqa: PLR0913
    skeleton: Skeleton,
    expressions: Data | None = None,
    *,
    yaw: float = 0.0,
    pitch: float = 0.0,
    blink: float = 0.0,
    forward_axis: Sequence[float] = (0.0, 0.0, 1.0),
    target: Sequence[float] | None = None,
    joints: Mapping[str, str] | None = None,
    pitch_scale_deg: float = 15.0,
) -> Data:
    """Turn the eyes by degrees or aim at a world point. Include available lid and yaw controls.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("eye.L",[1,0,0])],[("eye.R",[-1,0,0])]])
    >>> sorted(eye_gaze(s,yaw=10).value["joints"])
    ['eye.L', 'eye.R']
    """
    if target is not None and (yaw or pitch):
        message = "choose either target or yaw and pitch"
        raise ValueError(message)
    if not 0 <= blink <= 1 or pitch_scale_deg <= 0:
        message = "blink must be in [0, 1] and pitch_scale_deg must be positive"
        raise ValueError(message)
    world = native.world_matrices(packing.from_skeleton(skeleton))
    turns = {}
    vertical = []
    weights = {"eye.blink": blink, "eye.blink_arc": 4 * blink * (1 - blink)}
    for side in ("L", "R"):
        key = f"eye.{side}"
        joint = (joints or {}).get(key, key)
        rest = world[skeleton.names.index(joint)]
        forward = _unit(rest[:3, :3] @ np.asarray(forward_axis, float))
        azimuth, elevation = _angles(forward)
        if target is None:
            horizontal, tilt = np.radians([yaw, pitch])
            a, b = azimuth + horizontal, elevation + tilt
            aim = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
            vertical.append(pitch)
        else:
            aim = _unit(np.asarray(target, float) - rest[:3, 3])
            a, b = _angles(aim)
            horizontal = a - azimuth
            vertical.append(float(np.degrees(b - elevation)))
        weights[f"eye.yaw_sin.{side}"] = float(-np.sin(horizontal))
        weights[f"eye.yaw_arc.{side}"] = float(1 - np.cos(horizontal))
        axis = np.cross(forward, aim)
        degrees = float(np.degrees(np.arctan2(np.linalg.norm(axis), np.dot(forward, aim))))
        if degrees:
            if not np.any(axis):
                axis = np.cross(forward, np.eye(3)[np.argmin(abs(forward))])
            turns[joint] = {"axis": _unit(axis).tolist(), "degrees": degrees}
    angle = float(np.mean(vertical))
    follow = (1 - blink) * abs(angle) / pitch_scale_deg
    if angle > 0:
        weights["eye.look_up"] = weights["eye.lower_lift"] = follow
    else:
        weights["eye.look_down"] = follow
    available = expressions.value if expressions else {}
    return Data(
        {"name": "gaze", "joints": turns, "expressions": {k: v for k, v in weights.items() if v and k in available}}
    )


def _depths(profile: Mapping[str, Any], contour: dict[str, Any]) -> dict[str, float]:
    depths = {}
    rim = profile.get("rim_px")
    if rim is not None:
        if "corner_px" in profile or "spacing_px" in profile:
            message = "rim_px replaces corner_px and spacing_px"
            raise ValueError(message)
        width = profile.get("width_px", 0)
        if width <= 0 or any(len(rim[side]) != len(contour[side]) for side in contour):
            message = "rim_px needs width_px and one depth per contour point"
            raise ValueError(message)
        if any(rim["upper"][i] != rim["lower"][i] for i in (0, -1)):
            message = "rim depths must agree at both corners"
            raise ValueError(message)
        contour["recess"] = {side: ((np.asarray(rim[side]) - rim["upper"][0]) / width).tolist() for side in contour}
    for key, scale, name in (("socket_px", "width_px", "socket_depth"), ("corner_px", "spacing_px", "corner_recess")):
        if key in profile:
            if profile.get(scale, 0) <= 0:
                message = f"{key} needs positive {scale} calibration"
                raise ValueError(message)
            depths[name] = profile[key] / profile[scale]
    return depths


def _box(rect: Sequence[float], center: NDArray[Any], scale: NDArray[Any]) -> dict[str, Any]:
    lo, hi = np.asarray(rect, float).reshape(2, 2)
    if not np.all(hi > lo):
        message = "expected a nonempty pixel box"
        raise ValueError(message)
    return {"center": (((lo + hi) / 2 - center) * scale).tolist(), "size": ((hi - lo) * abs(scale)).tolist()}


def _optics(
    trace: dict[str, Any], patch: dict[str, Any], frame: dict[str, Any], prior: Mapping[str, Any], scale: NDArray[Any]
) -> None:
    source = "prior"
    for part in ("iris", "pupil"):
        if part in trace:
            source = part
            patch[f"{part}_width"], patch[f"{part}_height"] = trace[part]["size"]
            patch["iris_out"], patch["iris_up"] = trace[part]["center"]
    design = {**prior, **patch}
    if not {"iris_out", "iris_up"} <= design.keys():
        if trace.get("glints"):
            message = "fitting glints needs an iris center in the trace or prior"
            raise ValueError(message)
        if "glints" in trace:
            patch["glints"] = []
        return
    origin = np.array([design["iris_out"], design["iris_up"]])
    frame.update(center_source=source, iris_center_px=(frame["center_px"] + origin / scale).tolist())
    if "glints" in trace:
        if trace["glints"] and not {"iris_width", "iris_height"} <= design.keys():
            message = "fitting glints needs an iris size in the trace or prior"
            raise ValueError(message)
        lights = []
        for glint in trace["glints"]:
            diameter = np.array([design["iris_width"], design["iris_height"]])
            x, y = 2 * (glint["center"] - origin) / diameter * np.array([np.sign(scale[0]), 1])
            rx, ry = glint["size"] / diameter
            lights.append({"x": float(x), "y": float(y), "rx": float(rx), "ry": float(ry)})
        patch["glints"] = lights


MIN_LID_POINTS = 3


def _contour(
    upper: Sequence[Sequence[float]], lower: Sequence[Sequence[float]]
) -> tuple[dict[str, Any], dict[str, Any], NDArray[Any], NDArray[Any]]:
    lids = {"upper": np.asarray(upper, float), "lower": np.asarray(lower, float)}
    points = np.concatenate(list(lids.values()))
    if any(len(lid) < MIN_LID_POINTS for lid in lids.values()) or not np.isfinite(points).all():
        message = "trace each lid with both corners and an interior point"
        raise ValueError(message)
    for i, corner in ((0, "inner"), (-1, "outer")):
        if not np.array_equal(lids["upper"][i], lids["lower"][i]):
            message = f"{corner} corner differs at {upper[i]} and {lower[i]}. Both lids must share their corners"
            raise ValueError(message)
    width = float(np.ptp(points[:, 0]))
    sign = np.sign(upper[-1][0] - upper[0][0])
    if not sign:
        message = "eye corners need distinct horizontal coordinates"
        raise ValueError(message)
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    scale = np.array([sign, -1]) / width
    contour = {}
    parameters = {}
    area = {}
    for name, lid in lids.items():
        local = (lid - center) * scale
        distances = np.linalg.norm(np.diff(local, axis=0), axis=1)
        if not distances.all():
            message = "adjacent points on a lid must be distinct"
            raise ValueError(message)
        contour[name] = local.tolist()
        parameters[name] = (np.r_[0, distances.cumsum()] / distances.sum()).tolist()
        area[name] = np.trapezoid(local[:, 1], local[:, 0])
    if area["upper"] <= area["lower"]:
        message = "trace an open eye with the upper lid above the lower"
        raise ValueError(message)
    return contour, parameters, center, scale


@query(id="eye_fit")
def eye_fit(  # noqa: PLR0913
    upper: Sequence[Sequence[float]],
    lower: Sequence[Sequence[float]],
    *,
    iris: Sequence[float] | None = None,
    pupil: Sequence[float] | None = None,
    glints: Sequence[Sequence[float]] | None = None,
    profile: Mapping[str, Any] | None = None,
    prior: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize inner-to-outer pixel traces and boxes by opening width. A prior produces a fitted design.

    >>> eye_fit([[0,0],[5,-2],[10,0]], [[0,0],[5,2],[10,0]])["frame"]["side"]
    'L'
    """
    contour, parameters, center, scale = _contour(upper, lower)
    sign = np.sign(scale[0])
    width = 1 / abs(scale[0])
    patch: dict[str, Any] = {"contour": contour, **_depths(profile or {}, contour)}
    trace: dict[str, Any] = {
        "contour": contour,
        "depth": {"socket": patch.get("socket_depth"), "corner": patch.get("corner_recess")},
    }
    for part, box in (("iris", iris), ("pupil", pupil)):
        if box is not None:
            trace[part] = _box(box, center, scale)
    if glints is not None:
        trace["glints"] = [_box(box, center, scale) for box in glints]
    frame = {"side": "L" if sign > 0 else "R", "center_px": center.tolist(), "width_px": width}
    out: dict[str, Any] = {"trace": trace, "t": parameters, "frame": frame}
    if prior is not None:
        _optics(trace, patch, frame, prior, scale)
        out.update(design={**prior, **patch}, observed=sorted(patch), inherited=sorted(prior.keys() - patch.keys()))
    return out
