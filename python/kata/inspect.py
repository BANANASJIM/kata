"""Visual inspection helpers: orbit cameras, image comparison, and orbit sweeps."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.core.value import Data, Geometry, Image
from kata.view import Picture, render
from kata.view import overlay as view_overlay
from kata.view.colorize import is_faceless_curves

if TYPE_CHECKING:
    from typing import Protocol

    from numpy.typing import NDArray

    class _HasValues(Protocol):
        @property
        def values(self) -> Mapping[str, Any]: ...


type CompareMode = Literal["triptych", "side_by_side", "red_cyan", "diff", "contour", "blend"]
type OverlayMode = Literal["red_cyan", "diff", "contour", "blend"]

_DEFAULT_DISTANCE_M = 2.5
_FULL_FRAME_HEIGHT_MM = 24.0
_FRAME_MARGIN = 0.05
_MIN_FALLBACK_RADIUS = 1e-3
_DIFF_GAIN = 4.0
_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_COMPARE_MODES = frozenset({"triptych", "side_by_side", "red_cyan", "diff", "contour", "blend"})
_OVERLAY_MODES = frozenset({"red_cyan", "diff", "contour", "blend"})
_MAX_U8 = 255
_MAX_FOV_DEG = 180.0
_HALF_TURN_DEG = 180.0
_FULL_TURN_DEG = 360.0
_VEC2_LEN = 2
_VEC3_LEN = 3
_SIZE_LEN = 2
_MIN_ANCHORS = 2
_MAX_ANCHOR_RESIDUAL_PX = 2.0
_ANCHOR_SPREAD_EPS = 1e-12
_MIN_ALIGN_COS = 0.5
_FLIP_SSE_RATIO = 0.5
_NDIM_2D = 2
_NDIM_3D = 3


def _plain(value: float) -> float:
    return float(value) + 0.0


def _finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        message = f"{name} must be a finite number, got {type(value).__name__}"
        raise TypeError(message)
    out = float(value)
    if not math.isfinite(out):
        message = f"{name} must be finite, got {value!r}"
        raise ValueError(message)
    return out


def _positive_float(name: str, value: float) -> float:
    out = _finite_float(name, value)
    if out <= 0.0:
        message = f"{name} must be positive, got {value!r}"
        raise ValueError(message)
    return out


def _int_at_least(name: str, value: int, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        message = f"{name} must be an integer, got {type(value).__name__}"
        raise TypeError(message)
    out = int(value)
    if out < minimum:
        message = f"{name} must be >= {minimum}, got {out}"
        raise ValueError(message)
    return out


def _vec3(name: str, value: Sequence[float] | NDArray[Any]) -> tuple[float, float, float]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (_VEC3_LEN,):
        message = f"{name} must be a 3-element vector, got shape {arr.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(arr).all()):
        message = f"{name} must contain only finite coordinates"
        raise ValueError(message)
    return (_plain(float(arr[0])), _plain(float(arr[1])), _plain(float(arr[2])))


def _vec2(name: str, value: Sequence[float] | NDArray[Any]) -> tuple[float, float]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (_VEC2_LEN,):
        message = f"{name} must be a 2-element vector, got shape {arr.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(arr).all()):
        message = f"{name} must contain only finite coordinates"
        raise ValueError(message)
    return (_plain(float(arr[0])), _plain(float(arr[1])))


def _unit_float(name: str, value: float) -> float:
    out = _finite_float(name, value)
    if not (0.0 <= out <= 1.0):
        message = f"{name} must be in [0, 1], got {value!r}"
        raise ValueError(message)
    return out


def _image_dimensions(image: Image | tuple[int, int]) -> tuple[int, int]:
    if isinstance(image, Image):
        arr = np.asarray(image.pixels)
        if arr.ndim not in (_NDIM_2D, _NDIM_3D) or arr.shape[0] < 1 or arr.shape[1] < 1:
            message = f"image dimensions must be positive, got shape {arr.shape}"
            raise ValueError(message)
        return (int(arr.shape[1]), int(arr.shape[0]))
    if isinstance(image, tuple):
        return _validate_size(image)
    message = f"image must be an Image or (width, height) tuple, got {type(image).__name__}"
    raise TypeError(message)


def _parse_anchors(
    anchors: Sequence[tuple[Sequence[float], Sequence[float]]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if isinstance(anchors, str | bytes) or not isinstance(anchors, Sequence):
        message = "anchors must be a sequence of (pixel_xy, world_xyz) pairs"
        raise TypeError(message)
    if len(anchors) < _MIN_ANCHORS:
        message = f"image_camera requires at least {_MIN_ANCHORS} (pixel_xy, world_xyz) anchors, got {len(anchors)}"
        raise ValueError(message)
    px_rows: list[tuple[float, float]] = []
    world_rows: list[tuple[float, float, float]] = []
    for idx, pair in enumerate(anchors):
        if isinstance(pair, str | bytes) or not isinstance(pair, Sequence) or len(pair) != _VEC2_LEN:
            message = f"anchors[{idx}] must be a (pixel_xy, world_xyz) pair"
            raise ValueError(message)
        px_rows.append(_vec2(f"anchors[{idx}][0]", pair[0]))
        world_rows.append(_vec3(f"anchors[{idx}][1]", pair[1]))
    return np.asarray(px_rows, dtype=np.float64), np.asarray(world_rows, dtype=np.float64)


def _resolve_fov(fov_deg: float, lens_mm: float | None) -> float:
    fov = _finite_float("fov_deg", fov_deg)
    if not (0.0 < fov < _MAX_FOV_DEG):
        message = f"fov_deg must be in (0, 180), got {fov_deg!r}"
        raise ValueError(message)
    if lens_mm is None:
        return fov
    focal = _positive_float("lens_mm", lens_mm)
    computed = 2.0 * math.degrees(math.atan(_FULL_FRAME_HEIGHT_MM / (2.0 * focal)))
    if not (0.0 < computed < _MAX_FOV_DEG):
        message = f"lens_mm {lens_mm!r} produces invalid vertical fov {computed!r}"
        raise ValueError(message)
    return computed


def _orbit_frame(
    azimuth_deg: float, elevation_deg: float, roll_deg: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Compose R_y(azimuth) * R_x(-elevation) analytically so the basis stays orthonormal at +-90 deg poles.
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    roll = math.radians(roll_deg)
    sin_az, cos_az = math.sin(az), math.cos(az)
    sin_el, cos_el = math.sin(el), math.cos(el)
    toward = np.array([cos_el * sin_az, sin_el, cos_el * cos_az], dtype=np.float64)
    up_level = np.array([-sin_el * sin_az, cos_el, -sin_el * cos_az], dtype=np.float64)
    right_level = np.array([cos_az, 0.0, -sin_az], dtype=np.float64)
    up = math.cos(roll) * up_level + math.sin(roll) * right_level
    return toward, up


def orbit_camera(  # noqa: PLR0913
    target: Sequence[float] | NDArray[Any],
    *,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    distance_m: float | None = None,
    fov_deg: float = 35.0,
    lens_mm: float | None = None,
    height_m: float | None = None,
    roll_deg: float = 0.0,
    aspect: float | None = None,
) -> dict[str, Any]:
    """Build a gimbal-lock-free orbit camera dict consumable directly by `kata.render`.

    `azimuth_deg` turns around +Y from +Z toward +X; `elevation_deg` tilts above the horizon and stays
    orthonormal at +-90 degree poles; `roll_deg` rolls around the view axis. When `lens_mm` is given, it
    overrides `fov_deg` using a 24 mm vertical full-frame sensor height. `height_m` makes the rays parallel instead,
    and the picture that many metres high: the camera for measuring, for `look={"grid": True}` and for comparing two
    models at true size. Then `distance_m`, `fov_deg` and `lens_mm` change nothing. The height and the angle are those
    of the picture up and down, whatever `size` it is drawn at. Only a camera with an `aspect` of its own, width to
    height, keeps what that shape shows and adds to it on two sides where the picture has another.
    """
    tx, ty, tz = _vec3("target", target)
    az = _finite_float("azimuth_deg", azimuth_deg)
    el = _finite_float("elevation_deg", elevation_deg)
    roll = _finite_float("roll_deg", roll_deg)
    dist = _DEFAULT_DISTANCE_M if distance_m is None else _positive_float("distance_m", distance_m)
    fov = _resolve_fov(fov_deg, lens_mm)

    toward, up = _orbit_frame(az, el, roll)
    pos = np.array([tx, ty, tz], dtype=np.float64) + toward * dist
    return {
        "position": [_plain(float(pos[0])), _plain(float(pos[1])), _plain(float(pos[2]))],
        "look_at": [tx, ty, tz],
        "up": [_plain(float(up[0])), _plain(float(up[1])), _plain(float(up[2]))],
        **({"fov": _plain(fov)} if height_m is None else {"height": _positive_float("height_m", height_m)}),
        **({} if aspect is None else {"aspect": _plain(_positive_float("aspect", aspect))}),
    }


def _flip_hint(
    d_px: NDArray[np.float64], d_proj: NDArray[np.float64], az: float, roll: float, *, axis: int | None = None
) -> str:
    opposite_az = _plain((az + _HALF_TURN_DEG) % _FULL_TURN_DEG)
    flipped_roll = _plain((roll + _HALF_TURN_DEG) % _FULL_TURN_DEG)
    if axis == 1 or (
        axis is None and float(np.dot(d_px[:, 1], d_proj[:, 1])) < 0.0 <= float(np.dot(d_px[:, 0], d_proj[:, 0]))
    ):
        return f"try roll_deg={flipped_roll:g} (pixel Y increases downward) or azimuth_deg={opposite_az:g}"
    return f"try azimuth_deg={opposite_az:g}"


def _flipped_axis(
    d_px: NDArray[np.float64], d_proj: NDArray[np.float64], scale: float, denom: float, numerator: float
) -> int | None:
    residuals = d_px - scale * d_proj
    max_err = float(np.linalg.norm(residuals, axis=1).max())
    if max_err <= _MAX_ANCHOR_RESIDUAL_PX:
        return None
    sse = float(np.sum(residuals * residuals))
    for axis in (0, 1):
        axis_dot = float(np.dot(d_px[:, axis], d_proj[:, axis]))
        if axis_dot >= 0.0:
            continue
        flipped_proj = d_proj.copy()
        flipped_proj[:, axis] *= -1.0
        flipped_scale = (numerator - 2.0 * axis_dot) / denom
        flipped_res = d_px - flipped_scale * flipped_proj
        if float(np.sum(flipped_res * flipped_res)) < _FLIP_SSE_RATIO * sse:
            return axis
    return None


def _warn_anchor_drift(
    px_pts: NDArray[np.float64],
    world_pts: NDArray[np.float64],
    basis: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    scale: float,
    size: tuple[int, int],
) -> None:
    target, right, up = basis
    width, height = size
    pred_x = width * 0.5 + scale * ((world_pts - target) @ right)
    pred_y = height * 0.5 - scale * ((world_pts - target) @ up)
    residuals = np.hypot(pred_x - px_pts[:, 0], pred_y - px_pts[:, 1])
    max_err = float(residuals.max())
    if max_err > _MAX_ANCHOR_RESIDUAL_PX:
        worst = int(np.argmax(residuals))
        warnings.warn(
            f"image_camera isotropic fit has max residual {max_err:.2f} px at anchor {worst} "
            f"(threshold {_MAX_ANCHOR_RESIDUAL_PX:g} px); check anchor placement or perspective distortion",
            stacklevel=3,
        )


def _fit_isotropic_scale(
    d_px: NDArray[np.float64], d_proj: NDArray[np.float64], az: float, el: float, roll: float
) -> float:
    denom = float(np.sum(d_proj * d_proj))
    if denom <= _ANCHOR_SPREAD_EPS:
        message = "anchors project to the same point in this view; choose anchors separated across the image plane"
        raise ValueError(message)
    px_spread = float(np.sum(d_px * d_px))
    if px_spread <= _ANCHOR_SPREAD_EPS:
        message = "anchors have identical pixel coordinates; provide at least two distinct pixel positions"
        raise ValueError(message)
    numerator = float(np.sum(d_px * d_proj))
    cos_align = numerator / math.sqrt(px_spread * denom)
    if numerator <= 0.0 or cos_align < _MIN_ALIGN_COS:
        hint = _flip_hint(d_px, d_proj, az, roll)
        reason = "non-positive scale" if numerator <= 0.0 else f"poor view alignment (cos={cos_align:.2f})"
        message = (
            f"anchors imply {reason} (dot={numerator:.4g}) for azimuth_deg={az:g}, elevation_deg={el:g}; "
            f"the view may face the wrong side; {hint}"
        )
        raise ValueError(message)
    scale = numerator / denom
    bad_axis = _flipped_axis(d_px, d_proj, scale, denom, numerator)
    if bad_axis is not None:
        hint = _flip_hint(d_px, d_proj, az, roll, axis=bad_axis)
        axis_name = "horizontal" if bad_axis == 0 else "vertical"
        message = (
            f"anchors are flipped along the {axis_name} image axis for azimuth_deg={az:g}, elevation_deg={el:g}; {hint}"
        )
        raise ValueError(message)
    return scale


def image_camera(
    image: Image | tuple[int, int],
    *,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    roll_deg: float = 0.0,
    anchors: Sequence[tuple[Sequence[float], Sequence[float]]],
) -> dict[str, Any]:
    """Fit an orthographic `orbit_camera` to a 2D reference image from `>= 2` `(pixel_xy, world_xyz)` anchors.

    Solves a strict isotropic similarity (uniform positive scale and 2D translation) for the fixed view orientation
    `(azimuth_deg, elevation_deg, roll_deg)`. Refuses degenerate, flipped, or poorly aligned anchors with a flip
    suggestion, and warns when anchor isotropic residual exceeds 2 px.
    """
    width, height = _image_dimensions(image)
    az = _finite_float("azimuth_deg", azimuth_deg)
    el = _finite_float("elevation_deg", elevation_deg)
    roll = _finite_float("roll_deg", roll_deg)
    px_pts, world_pts = _parse_anchors(anchors)

    toward, up = _orbit_frame(az, el, roll)
    right = np.cross(-toward, up)
    proj = np.column_stack((world_pts @ right, -(world_pts @ up)))
    px_mean, proj_mean = px_pts.mean(axis=0), proj.mean(axis=0)
    scale = _fit_isotropic_scale(px_pts - px_mean, proj - proj_mean, az, el, roll)
    du = (width * 0.5 - float(px_mean[0])) / scale
    dv = (float(px_mean[1]) - height * 0.5) / scale
    target = world_pts.mean(axis=0) + du * right + dv * up
    _warn_anchor_drift(px_pts, world_pts, (target, right, up), scale, (width, height))
    return orbit_camera(target, azimuth_deg=az, elevation_deg=el, roll_deg=roll, height_m=height / scale)


def _extract_image(item: Image | Picture, name: str) -> Image:
    if isinstance(item, Picture):
        return item.images["present"] if "present" in item.images else item.images["color"]
    if isinstance(item, Image):
        return item
    message = f"{name} must be an Image or Picture, got {type(item).__name__}"
    raise TypeError(message)


def _to_rgb_u8(item: Image | Picture, name: str = "image") -> NDArray[np.uint8]:
    img = _extract_image(item, name)
    rgba = view_overlay.pixels_to_rgba_u8(img.pixels, img.colorspace, encode_linear=False, name=name)
    return np.ascontiguousarray(rgba[:, :, :_VEC3_LEN])


def _red_cyan_overlay(a: NDArray[np.uint8], b: NDArray[np.uint8]) -> NDArray[np.uint8]:
    lum_a = np.tensordot(a.astype(np.float32), _LUMA_WEIGHTS, axes=([-1], [0]))
    lum_b = np.tensordot(b.astype(np.float32), _LUMA_WEIGHTS, axes=([-1], [0]))
    red = np.rint(np.clip(lum_a, 0.0, _MAX_U8)).astype(np.uint8)
    cyan = np.rint(np.clip(lum_b, 0.0, _MAX_U8)).astype(np.uint8)
    return np.ascontiguousarray(np.stack((red, cyan, cyan), axis=-1))


def _diff_overlay(a: NDArray[np.uint8], b: NDArray[np.uint8]) -> NDArray[np.uint8]:
    delta = np.abs(a.astype(np.float32) - b.astype(np.float32))
    return np.ascontiguousarray(np.rint(np.clip(delta * _DIFF_GAIN, 0.0, _MAX_U8)).astype(np.uint8))


def _pick_foreground_picture(a: Image | Picture, b: Image | Picture) -> tuple[Picture | None, bool]:
    if isinstance(a, Picture) and not isinstance(b, Picture):
        return a, True
    if isinstance(b, Picture):
        return b, False
    return None, False


def _contour_panel(
    pair: tuple[Image | Picture, Image | Picture],
    rgbs: tuple[NDArray[np.uint8], NDArray[np.uint8]],
) -> NDArray[np.uint8]:
    fg_pic, a_is_fg = _pick_foreground_picture(*pair)
    if fg_pic is None:
        message = "overlay='contour' requires at least one Picture input to extract silhouettes from images['id']"
        raise ValueError(message)
    fg_rgb, base_rgb = (rgbs[0], rgbs[1]) if a_is_fg else (rgbs[1], rgbs[0])
    part_id = fg_pic.images["id"].pixels[..., 0]
    curve_parts = [is_faceless_curves(geom) for geom in fg_pic.shown.values()]
    return view_overlay.contour_overlay(base_rgb, fg_rgb, part_id, curve_parts)


def _blend_panel(
    pair: tuple[Image | Picture, Image | Picture],
    rgbs: tuple[NDArray[np.uint8], NDArray[np.uint8]],
    alpha: float,
) -> NDArray[np.uint8]:
    fg_pic, a_is_fg = _pick_foreground_picture(*pair)
    if fg_pic is not None:
        fg = fg_pic.images["id"].pixels[..., 0] >= 0
        fg_rgb, base_rgb = (rgbs[0], rgbs[1]) if a_is_fg else (rgbs[1], rgbs[0])
        return view_overlay.blend_overlay(base_rgb, fg_rgb, fg, alpha)
    return view_overlay.blend_overlay(rgbs[0], rgbs[1], np.ones(rgbs[0].shape[:2], dtype=bool), alpha)


def _overlay_panel(
    kind: OverlayMode,
    pair: tuple[Image | Picture, Image | Picture],
    rgbs: tuple[NDArray[np.uint8], NDArray[np.uint8]],
    alpha: float,
) -> NDArray[np.uint8]:
    if kind == "red_cyan":
        return _red_cyan_overlay(*rgbs)
    if kind == "diff":
        return _diff_overlay(*rgbs)
    if kind == "contour":
        return _contour_panel(pair, rgbs)
    return _blend_panel(pair, rgbs, alpha)


def compare_images(
    a: Image | Picture,
    b: Image | Picture,
    *,
    mode: CompareMode = "triptych",
    overlay: OverlayMode = "red_cyan",
    alpha: float = 0.5,
) -> Image:
    """Compare two `Image` or `Picture` values visually.

    `mode` selects `"triptych"` (`[A | B | Overlay]`), `"side_by_side"` (`[A | B]`), or a single overlay panel
    (`"red_cyan"`, `"diff"`, `"contour"`, `"blend"`). `overlay` chooses the third panel for `"triptych"` mode:
    `"red_cyan"` (identical pixels gray, A excess red, B excess cyan), `"diff"` (4x RGB delta), `"contour"`
    (outer silhouettes and inter-part boundaries from a `Picture`'s `images["id"]` drawn over the other image; when
    both inputs are `Picture`s, `b` is overlaid onto `a`), or `"blend"` (blends the foreground `Picture` at weight
    `alpha` over the other image, leaving background untouched; when both inputs are `Picture`s, `b` is overlaid onto
    `a`; for two `Image`s, computes `(1 - alpha) * a + alpha * b` across the full frame).
    """
    if mode not in _COMPARE_MODES:
        message = f"unknown compare mode {mode!r}; expected one of {sorted(_COMPARE_MODES)}"
        raise ValueError(message)
    if overlay not in _OVERLAY_MODES:
        message = f"unknown overlay mode {overlay!r}; expected one of {sorted(_OVERLAY_MODES)}"
        raise ValueError(message)
    blend_alpha = _unit_float("alpha", alpha)
    rgb_a = _to_rgb_u8(a, "a")
    rgb_b = _to_rgb_u8(b, "b")
    if rgb_a.shape != rgb_b.shape:
        message = f"compare_images requires matching image dimensions; got {rgb_a.shape[:2]} and {rgb_b.shape[:2]}"
        raise ValueError(message)
    if mode == "side_by_side":
        return Image(np.ascontiguousarray(np.concatenate((rgb_a, rgb_b), axis=1)), "srgb")
    if mode == "triptych":
        panel = _overlay_panel(overlay, (a, b), (rgb_a, rgb_b), blend_alpha)
        return Image(np.ascontiguousarray(np.concatenate((rgb_a, rgb_b, panel), axis=1)), "srgb")
    return Image(_overlay_panel(mode, (a, b), (rgb_a, rgb_b), blend_alpha), "srgb")


def _resolve_values(values: Mapping[str, Any] | _HasValues) -> Mapping[str, Any]:
    if isinstance(values, Mapping):
        return values
    resolved = getattr(values, "values", None)
    if isinstance(resolved, Mapping):
        return resolved
    message = f"render_orbit expects a value mapping or Character, got {type(values).__name__}"
    raise TypeError(message)


def _geometry_positions(values: Mapping[str, Any]) -> NDArray[np.float64]:
    chunks = [
        np.asarray(value.point["position"], dtype=np.float64)
        for value in values.values()
        if isinstance(value, Geometry)
        and (len(value.face.get("size", ())) > 0 or len(value.edge.get("point", ())) > 0)
        and "position" in value.point
        and len(value.point["position"]) > 0
    ]
    if not chunks:
        return np.empty((0, _VEC3_LEN), dtype=np.float64)
    return np.concatenate(chunks, axis=0)


def _validate_size(size: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(size, tuple) or len(size) != _SIZE_LEN:
        message = f"size must be a (width, height) tuple of positive ints, got {size!r}"
        raise ValueError(message)
    width = _int_at_least("size[0]", size[0], minimum=1)
    height = _int_at_least("size[1]", size[1], minimum=1)
    return (width, height)


def _infer_framing(
    values: Mapping[str, Any],
    target: Sequence[float] | NDArray[Any] | None,
    distance_m: float | None,
    fov_deg: float,
    aspect: float,
) -> tuple[tuple[float, float, float], float]:
    resolved_target = None if target is None else _vec3("target", target)
    resolved_distance = None if distance_m is None else _positive_float("distance_m", distance_m)
    if resolved_target is not None and resolved_distance is not None:
        return resolved_target, resolved_distance
    positions = _geometry_positions(values)
    if len(positions) == 0:
        message = "render_orbit requires at least one non-empty Geometry to infer target or distance_m"
        raise ValueError(message)
    if resolved_target is None:
        center = 0.5 * (positions.min(axis=0) + positions.max(axis=0))
        resolved_target = (_plain(float(center[0])), _plain(float(center[1])), _plain(float(center[2])))
    if resolved_distance is None:
        center_arr = np.array(resolved_target, dtype=np.float64)
        radius = float(np.linalg.norm(positions - center_arr, axis=1).max())
        padded = max(radius, _MIN_FALLBACK_RADIUS) * (1.0 + _FRAME_MARGIN)
        half_angle = math.atan(math.tan(math.radians(fov_deg) * 0.5) * min(aspect, 1.0))
        resolved_distance = padded / math.sin(half_angle)
    return resolved_target, resolved_distance


def render_orbit(  # noqa: PLR0913
    values: Mapping[str, Any] | _HasValues,
    *,
    target: Sequence[float] | NDArray[Any] | None = None,
    azimuths: Iterable[float] = range(0, 360, 30),
    elevation_deg: float = 0.0,
    distance_m: float | None = None,
    fov_deg: float = 35.0,
    looks: Sequence[Data | Mapping[str, Any] | None] = (None, {"shader": "zebra"}),
    size: tuple[int, int] = (512, 512),
) -> list[Picture]:
    """Render an orbit sweep across `azimuths` for each entry in `looks`: a turntable, one picture per angle.

    Infers `target` (geometry bounding-box center) and `distance_m` (bounding-sphere framing distance with
    margin) when omitted so every angle and look shares one consistent camera ring. Returns a `list[Picture]`
    ordered by look, then azimuth (`len(looks) * len(azimuths)` pictures).
    """
    resolved_values = _resolve_values(values)
    width, height = _validate_size(size)
    az_list = [_finite_float("azimuth", az) for az in azimuths]
    if not az_list:
        message = "render_orbit requires at least one azimuth angle"
        raise ValueError(message)
    look_list = list(looks)
    if not look_list:
        message = "render_orbit requires at least one look entry"
        raise ValueError(message)
    fov = _resolve_fov(fov_deg, None)
    aspect = width / height
    resolved_target, resolved_distance = _infer_framing(resolved_values, target, distance_m, fov, aspect)
    cameras = [
        orbit_camera(
            resolved_target,
            azimuth_deg=az,
            elevation_deg=elevation_deg,
            distance_m=resolved_distance,
            fov_deg=fov,
            aspect=aspect,
        )
        for az in az_list
    ]
    return [render(resolved_values, cam, look=look, size=(width, height)) for look in look_list for cam in cameras]


__all__ = [
    "compare_images",
    "image_camera",
    "orbit_camera",
    "render_orbit",
]
