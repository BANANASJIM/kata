"""Eye fitting and facial measurements."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kata.core import packing
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import native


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

    It gives the eyelids their motion: blink, wink, smile, squint and the lid that follows the gaze.
    `face` needs the landmarks `eye.L.inner`, `eye.L.outer`, `eye.R.inner` and `eye.R.outer` on its open eye rims
    (`mesh.set_landmarks`). Give a `skeleton` with `head` where the skull sits on the neck; without one, `head` is at
    the origin. Write the result to `head/face`, the slot the reported binds name. Its
    expressions made of several morphs, such as `eye.half`, reach `kata.export_vrm` through the slot `expression`.

    >>> from kata import Geometry
    >>> rim = [(-1, 0), (0, .5), (1, 0), (0, -.5)]
    >>> points = [[x + r*a, r*b, 0] for x in (.03, -.03) for r in (.01, .02) for a, b in rim]
    >>> quads = [[o+i, o+(i+1)%4, o+4+(i+1)%4, o+4+i] for o in (0, 8) for i in range(4)]
    >>> corners = {"eye.L.inner": 0, "eye.L.outer": 2, "eye.R.inner": 6, "eye.R.outer": 4}
    >>> marks = {name: dict(face=f, triangle=0, barycentric=[1, 0, 0]) for name, f in corners.items()}
    >>> g = Geometry.polygons(points, quads, 4).replace(whole={"landmarks": marks})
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
    result = packing.appended_skeleton(skeleton, rig)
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
    tessellation: str | Mapping[str, Any] | None = None,
    joints: Mapping[str, str] | None = None,
    **supports: Geometry,
) -> tuple[dict[str, Geometry], dict[str, Any]]:
    """Build groups or individual roles with configurable tessellation presets (`coarse`, `standard`, `fine`) or counts.

    The layers of an eye: white, iris, pupil, highlight, upper and lower eyelashes, eyeliner, and the eyebrows.

    >>> from kata.algorithms.face import eye_rig
    >>> from kata import Geometry
    >>> rim = [(-1, 0), (0, .5), (1, 0), (0, -.5)]
    >>> points = [[x + r*a, r*b, 0] for x in (.03, -.03) for r in (.01, .02) for a, b in rim]
    >>> quads = [[o+i, o+(i+1)%4, o+4+(i+1)%4, o+4+i] for o in (0, 8) for i in range(4)]
    >>> corners = {"eye.L.inner": 0, "eye.L.outer": 2, "eye.R.inner": 6, "eye.R.outer": 4}
    >>> marks = {name: dict(face=f, triangle=0, barycentric=[1, 0, 0]) for name, f in corners.items()}
    >>> g = Geometry.polygons(points, quads, 4).replace(whole={"landmarks": marks})
    >>> d = {"anatomy": None}
    >>> rig, _ = eye_rig(g, design=d)
    >>> layers, _ = eye_layers(**rig, design=d, roles=["iris"])
    >>> list(layers)
    ['iris']
    """
    selection = {"groups": groups, "roles": roles, "overrides": overrides, "tessellation": tessellation}
    meshes, report = native.eye_layers(
        packing.marked_mesh(face), packing.from_skeleton(skeleton), design, selection, joints or {}, _parts(supports)
    )
    layers = {name: packing.marked_geometry(mesh, {"joints": skeleton.names}) for name, mesh in meshes.items()}
    layers.update({role: Geometry(whole={"deliver": False}) for role in report["empty"]})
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

    >>> from kata import Geometry
    >>> marks = {"mouth.upper": dict(face=0, triangle=1, barycentric=[0, 0, 1]),
    ...          "mouth.lower": dict(face=0, triangle=0, barycentric=[0, 1, 0])}
    >>> g = Geometry.polygons([[-1,0,0],[0,-1,0],[1,0,0],[0,1,0]], [0,1,2,3], 4).replace(whole={"landmarks": marks})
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
    arr = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(arr))
    if not np.isfinite(arr).all() or not math.isfinite(length) or length <= 0.0:
        message = "gaze needs a finite nonzero forward axis and a finite target distinct from the eye pivot"
        raise ValueError(message)
    return np.asarray(arr / length)


def _angles(vector: NDArray[Any]) -> tuple[float, float]:
    x, y, z = vector
    return float(np.arctan2(x, z)), float(np.arctan2(y, np.hypot(x, z)))


_EYE_PAIR = 2
_SYMMETRY_TOL_DEG = 1e-6
_UNILATERAL_FOLLOW_KEYS = frozenset(
    {
        "eye.look_up.L",
        "eye.look_up.R",
        "eye.look_down.L",
        "eye.look_down.R",
        "eye.lower_lift.L",
        "eye.lower_lift.R",
    }
)


def _is_real_scalar(value: Any) -> bool:
    return isinstance(value, int | float | np.integer | np.floating) and not isinstance(value, bool | np.bool_)


def _parse_blink(blink: Any) -> tuple[float, float, bool]:
    if _is_real_scalar(blink):
        value = float(blink)
        if not (math.isfinite(value) and 0.0 <= value <= 1.0):
            message = "blink must be in [0, 1]"
            raise ValueError(message)
        return value, value, True
    if (isinstance(blink, Sequence) and not isinstance(blink, (str, bytes)) and len(blink) == _EYE_PAIR) or (
        isinstance(blink, np.ndarray) and blink.ndim == 1 and len(blink) == _EYE_PAIR
    ):
        left, right = blink[0], blink[1]
        if not (_is_real_scalar(left) and _is_real_scalar(right)):
            message = "blink values must be numbers in [0, 1]"
            raise ValueError(message)
        left_f, right_f = float(left), float(right)
        if not (math.isfinite(left_f) and math.isfinite(right_f) and 0.0 <= left_f <= 1.0 and 0.0 <= right_f <= 1.0):
            message = "blink values must be in [0, 1]"
            raise ValueError(message)
        return left_f, right_f, False
    message = "blink must be a float in [0, 1] or a (left, right) pair"
    raise ValueError(message)


def _validate_gaze_params(
    yaw: float,
    pitch: float,
    blink: float | Sequence[float] | NDArray[Any],
    target: Sequence[float] | None,
    pitch_scale_deg: float,
) -> tuple[float, float, bool]:
    if not (_is_real_scalar(yaw) and _is_real_scalar(pitch) and math.isfinite(yaw) and math.isfinite(pitch)):
        message = "yaw and pitch must be finite"
        raise ValueError(message)
    if target is not None and (yaw or pitch):
        message = "choose either target or yaw and pitch"
        raise ValueError(message)
    if not (_is_real_scalar(pitch_scale_deg) and math.isfinite(pitch_scale_deg) and pitch_scale_deg > 0):
        message = "pitch_scale_deg must be finite and positive"
        raise ValueError(message)
    return _parse_blink(blink)


def _set_paired_follow(weights: dict[str, float], available: Mapping[str, Any], key: str, value: float) -> None:
    if key in available:
        weights[key] = value
    else:
        weights[f"{key}.L"] = weights[f"{key}.R"] = value


def _lid_follow_weights(  # noqa: PLR0913
    weights: dict[str, float],
    available: Mapping[str, Any],
    vertical: Mapping[str, float],
    blinks: Mapping[str, float],
    *,
    symmetric_blink: bool,
    pitch_scale_deg: float,
) -> None:
    if symmetric_blink and abs(vertical["L"] - vertical["R"]) <= _SYMMETRY_TOL_DEG:
        angle = 0.5 * (vertical["L"] + vertical["R"])
        follow = (1.0 - blinks["L"]) * abs(angle) / pitch_scale_deg
        if angle > 0:
            _set_paired_follow(weights, available, "eye.look_up", follow)
            _set_paired_follow(weights, available, "eye.lower_lift", follow)
        else:
            _set_paired_follow(weights, available, "eye.look_down", follow)
        return
    if _UNILATERAL_FOLLOW_KEYS & available.keys():
        for side in ("L", "R"):
            angle = vertical[side]
            follow = (1.0 - blinks[side]) * abs(angle) / pitch_scale_deg
            if angle > 0:
                weights[f"eye.look_up.{side}"] = weights[f"eye.lower_lift.{side}"] = follow
            else:
                weights[f"eye.look_down.{side}"] = follow
        return
    # Fallback for bilateral-only expression tables that lack per-side lid-follow keys.
    angle = 0.5 * (vertical["L"] + vertical["R"])
    follow = (
        0.5 * ((1.0 - blinks["L"]) * abs(vertical["L"]) + (1.0 - blinks["R"]) * abs(vertical["R"])) / pitch_scale_deg
    )
    if angle > 0:
        weights["eye.look_up"] = weights["eye.lower_lift"] = follow
    else:
        weights["eye.look_down"] = follow


def _expand_gaze_morphs(
    active_expressions: Mapping[str, float],
    available: Mapping[str, Any],
) -> list[dict[str, Any]]:
    combined: dict[tuple[str, str], float] = {}
    for name, weight in active_expressions.items():
        entry = available.get(name)
        if not isinstance(entry, Mapping):
            continue
        for bind in entry.get("morphs", ()):
            key = (str(bind["slot"]), str(bind["morph"]))
            combined[key] = combined.get(key, 0.0) + float(weight) * float(bind["weight"])
    return [{"slot": slot, "morph": morph, "weight": weight} for (slot, morph), weight in combined.items() if weight]


@register(id="eye_gaze")
def eye_gaze(  # noqa: PLR0913
    skeleton: Skeleton,
    expressions: Data | None = None,
    *,
    yaw: float = 0.0,
    pitch: float = 0.0,
    blink: float | Sequence[float] = 0.0,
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
    blink_l, blink_r, symmetric_blink = _validate_gaze_params(yaw, pitch, blink, target, pitch_scale_deg)
    world = native.world_matrices(packing.from_skeleton(skeleton))
    available = expressions.value if expressions else {}
    turns = {}
    vertical: dict[str, float] = {}
    blinks = {"L": blink_l, "R": blink_r}
    weights: dict[str, float] = {
        "eye.blink_arc.L": 4.0 * blink_l * (1.0 - blink_l),
        "eye.blink_arc.R": 4.0 * blink_r * (1.0 - blink_r),
    }
    if symmetric_blink and "eye.blink" in available:
        weights["eye.blink"] = blink_l
    else:
        weights["eye.blink.L"] = blink_l
        weights["eye.blink.R"] = blink_r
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
            vertical[side] = pitch
        else:
            aim = _unit(np.asarray(target, float) - rest[:3, 3])
            a, b = _angles(aim)
            horizontal = a - azimuth
            vertical[side] = float(np.degrees(b - elevation))
        weights[f"eye.yaw_sin.{side}"] = float(-np.sin(horizontal))
        weights[f"eye.yaw_arc.{side}"] = float(1 - np.cos(horizontal))
        axis = np.cross(forward, aim)
        degrees = float(np.degrees(np.arctan2(np.linalg.norm(axis), np.dot(forward, aim))))
        if degrees:
            if not np.any(axis):
                axis = np.cross(forward, np.eye(3)[np.argmin(abs(forward))])
            turns[joint] = {"axis": _unit(axis).tolist(), "degrees": degrees}
    _lid_follow_weights(
        weights,
        available,
        vertical,
        blinks,
        symmetric_blink=symmetric_blink,
        pitch_scale_deg=pitch_scale_deg,
    )
    active_expressions = {k: v for k, v in weights.items() if v and k in available}
    morphs = _expand_gaze_morphs(active_expressions, available)
    return Data({"name": "gaze", "joints": turns, "expressions": active_expressions, "morphs": morphs})


def _rim_recess(profile: Mapping[str, Any], rim: Mapping[str, Any], contour: dict[str, Any]) -> dict[str, list[float]]:
    if "corner_px" in profile or "spacing_px" in profile:
        message = "rim_px replaces corner_px and spacing_px"
        raise ValueError(message)
    width = float(profile.get("width_px", 0))
    if not (math.isfinite(width) and width > 0) or any(len(rim[side]) != len(contour[side]) for side in contour):
        message = "rim_px needs positive finite width_px and one depth per contour point"
        raise ValueError(message)
    rim_arrays = {side: np.asarray(rim[side], dtype=float) for side in contour}
    if any(not np.isfinite(arr).all() for arr in rim_arrays.values()):
        message = "rim_px depths must be finite"
        raise ValueError(message)
    if any(rim_arrays["upper"][i] != rim_arrays["lower"][i] for i in (0, -1)):
        message = "rim depths must agree at both corners"
        raise ValueError(message)
    origin = rim_arrays["upper"][0]
    return {side: ((arr - origin) / width).tolist() for side, arr in rim_arrays.items()}


def _depths(profile: Mapping[str, Any], contour: dict[str, Any]) -> dict[str, float]:
    depths = {}
    rim = profile.get("rim_px")
    if rim is not None:
        contour["recess"] = _rim_recess(profile, rim, contour)
    for key, scale, name in (("socket_px", "width_px", "socket_depth"), ("corner_px", "spacing_px", "corner_recess")):
        if key in profile:
            scale_val = float(profile.get(scale, 0))
            val = float(profile[key])
            if not (math.isfinite(scale_val) and scale_val > 0 and math.isfinite(val)):
                message = f"{key} needs finite value and positive finite {scale} calibration"
                raise ValueError(message)
            depths[name] = val / scale_val
    return depths


def _box(rect: Sequence[float], center: NDArray[Any], scale: NDArray[Any]) -> dict[str, Any]:
    lo, hi = np.asarray(rect, float).reshape(2, 2)
    if not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(hi > lo)):
        message = "expected a finite nonempty pixel box"
        raise ValueError(message)
    return {"center": (((lo + hi) / 2 - center) * scale).tolist(), "size": ((hi - lo) * abs(scale)).tolist()}


def _fit_glints(
    glints: Sequence[Mapping[str, Any]],
    design: Mapping[str, Any],
    origin: NDArray[Any],
    scale: NDArray[Any],
) -> list[dict[str, float]]:
    if not glints:
        return []
    if not {"iris_width", "iris_height"} <= design.keys():
        message = "fitting glints needs an iris size in the trace or prior"
        raise ValueError(message)
    diameter = np.array([design["iris_width"], design["iris_height"]], dtype=float)
    if not (np.isfinite(diameter).all() and np.all(diameter > 0)):
        message = "fitting glints needs positive finite iris_width and iris_height"
        raise ValueError(message)
    lights = []
    for glint in glints:
        x, y = 2 * (glint["center"] - origin) / diameter * np.array([np.sign(scale[0]), 1])
        rx, ry = glint["size"] / diameter
        lights.append({"x": float(x), "y": float(y), "rx": float(rx), "ry": float(ry)})
    return lights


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
    origin = np.array([design["iris_out"], design["iris_up"]], dtype=float)
    if not np.isfinite(origin).all():
        message = "iris center must be finite"
        raise ValueError(message)
    frame.update(center_source=source, iris_center_px=(frame["center_px"] + origin / scale).tolist())
    if "glints" in trace:
        patch["glints"] = _fit_glints(trace["glints"], design, origin, scale)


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
    if not sign or not (math.isfinite(width) and width > 0):
        message = "eye corners need distinct finite horizontal coordinates"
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
