"""Visual inspection helpers: orbit cameras, image comparison, and orbit sweeps."""

from __future__ import annotations

import hashlib
import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from kata.core.value import Data, Geometry, Image
from kata.view import (
    Picture,
    camera_plane,
    focus_points,
    render,
    render_text_banner,
    resolve_values,
    solve_perspective_camera,
    visible_geometry,
)
from kata.view import overlay as view_overlay
from kata.view.colorize import is_faceless_curves
from kata.view.intersections import layer_intersections

if TYPE_CHECKING:
    from typing import Protocol

    from numpy.typing import NDArray

    class _HasValues(Protocol):
        @property
        def values(self) -> Mapping[str, Any]: ...


type OverlayMode = Literal["red_cyan", "diff", "contour", "blend", "silhouette", "normal"]
type CompareMode = Literal["triptych", "side_by_side"] | OverlayMode
type ImageCameraMode = Literal["orthographic", "perspective"]

_DEFAULT_DISTANCE_M = 2.5
_FULL_FRAME_HEIGHT_MM = 24.0
_FRAME_MARGIN = 0.05
_DEFAULT_FRAME_FILL = 0.88
_MIN_FALLBACK_RADIUS = 1e-3
_DIFF_GAIN = 4.0
_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_OVERLAY_MODES = frozenset(get_args(OverlayMode.__value__))
_COMPARE_MODES = _OVERLAY_MODES | {"triptych", "side_by_side"}
_IMAGE_CAMERA_MODES = frozenset(get_args(ImageCameraMode.__value__))
_CHANNEL_MODES = {"silhouette", "normal"}
_MAX_U8 = 255
_MAX_U8_F = 255.0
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
_DEFAULT_CONTACT_COLS = 4
_LABEL_BAR_PX = 20
_TITLE_BAR_PX = 26
_CONTOUR_CHUNK = 512
_ORTHO_SCALE_REL_TOL = 1e-4


def _plain(value: float) -> float:
    return float(value) + 0.0


def _finite_float(name: str, value: float) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, (int, float, np.integer, np.floating)):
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
    if isinstance(value, bool | np.bool_) or not isinstance(value, (int, np.integer)):
        message = f"{name} must be an integer, got {type(value).__name__}"
        raise TypeError(message)
    out = int(value)
    if out < minimum:
        message = f"{name} must be >= {minimum}, got {out}"
        raise ValueError(message)
    return out


def _vec(name: str, value: Sequence[float] | NDArray[Any], length: int) -> tuple[float, ...]:
    if isinstance(value, np.ndarray):
        if value.shape != (length,):
            message = f"{name} must be a {length}-element vector, got shape {value.shape}"
            raise ValueError(message)
        if value.dtype == np.bool_:
            message = f"{name} must contain finite numbers, got bool"
            raise TypeError(message)
        if value.dtype == object:
            return tuple(_plain(_finite_float(f"{name}[{idx}]", item)) for idx, item in enumerate(value.tolist()))
        arr = np.asarray(value, dtype=np.float64)
        if not bool(np.isfinite(arr).all()):
            message = f"{name} must contain only finite coordinates"
            raise ValueError(message)
        return tuple(_plain(float(v)) for v in arr)
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        message = f"{name} must be a {length}-element vector, got {type(value).__name__}"
        raise TypeError(message)
    if len(value) != length or any(
        isinstance(item, Sequence | np.ndarray) and not isinstance(item, str | bytes) for item in value
    ):
        message = f"{name} must be a {length}-element vector, got shape {np.asarray(value, dtype=object).shape}"
        raise ValueError(message)
    return tuple(_plain(_finite_float(f"{name}[{idx}]", item)) for idx, item in enumerate(value))


def _vec3(name: str, value: Sequence[float] | NDArray[Any]) -> tuple[float, float, float]:
    x, y, z = _vec(name, value, _VEC3_LEN)
    return (x, y, z)


def _vec2(name: str, value: Sequence[float] | NDArray[Any]) -> tuple[float, float]:
    x, y = _vec(name, value, _VEC2_LEN)
    return (x, y)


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
    *,
    minimum: int = _MIN_ANCHORS,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if isinstance(anchors, str | bytes) or not isinstance(anchors, Sequence):
        message = "anchors must be a sequence of (pixel_xy, world_xyz) pairs"
        raise TypeError(message)
    if len(anchors) < minimum:
        message = f"image_camera requires at least {minimum} (pixel_xy, world_xyz) anchors, got {len(anchors)}"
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
    """Look at a model from an angle, as from above, the side or the back: a perspective or orthographic camera.

    Build a gimbal-lock-free orbit camera dict consumable directly by `kata.render`.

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


def image_camera(  # noqa: PLR0913
    image: Image | tuple[int, int],
    *,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    roll_deg: float = 0.0,
    anchors: Sequence[tuple[Sequence[float], Sequence[float]]],
    mode: ImageCameraMode = "orthographic",
    fov_deg: float | None = None,
    lens_mm: float | None = None,
    principal_point: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Line the camera up with a reference image, so that a render can be laid over the drawing or photo.

    Fit an orthographic or perspective camera to a 2D reference image from `(pixel_xy, world_xyz)` anchors.

    In `"orthographic"` mode (default, `>= 2` anchors), solves a strict isotropic similarity (uniform positive scale
    and 2D translation) for the fixed view orientation `(azimuth_deg, elevation_deg, roll_deg)`. Refuses degenerate,
    flipped, or poorly aligned anchors with a flip suggestion, and warns when residual exceeds 2 px.

    In `"perspective"` mode, solves rigid 6-DOF pose via DLT/homography initialization and Levenberg-Marquardt
    reprojection refinement (`>= 4` anchors with `fov_deg` or `lens_mm`, or `>= 6` non-coplanar anchors to jointly
    estimate vertical FOV). Optional `principal_point=(cx, cy)` shifts the optical center via `camera["offset"]`.
    """
    if mode not in _IMAGE_CAMERA_MODES:
        message = f"unknown image_camera mode {mode!r}; expected 'orthographic' or 'perspective'"
        raise ValueError(message)
    width, height = _image_dimensions(image)
    if mode == "perspective":
        az = _finite_float("azimuth_deg", azimuth_deg)
        el = _finite_float("elevation_deg", elevation_deg)
        roll = _finite_float("roll_deg", roll_deg)
        if az != 0.0 or el != 0.0 or roll != 0.0:
            message = (
                "azimuth_deg, elevation_deg, and roll_deg are only supported when mode='orthographic'; "
                "mode='perspective' solves orientation directly from anchors"
            )
            raise ValueError(message)
        resolved_fov = (
            None
            if (fov_deg is None and lens_mm is None)
            else _resolve_fov(35.0 if fov_deg is None else fov_deg, lens_mm)
        )
        pp = None if principal_point is None else _vec2("principal_point", principal_point)
        min_anchors = 6 if resolved_fov is None else 4
        px_pts, world_pts = _parse_anchors(anchors, minimum=min_anchors)
        eye, look_at, up, solved_fov, offset, residuals = solve_perspective_camera(
            px_pts, world_pts, (width, height), fov_deg=resolved_fov, principal_point=pp
        )
        max_err = float(residuals.max())
        if max_err > _MAX_ANCHOR_RESIDUAL_PX:
            worst = int(np.argmax(residuals))
            warnings.warn(
                f"image_camera perspective fit has max residual {max_err:.2f} px at anchor {worst} "
                f"(threshold {_MAX_ANCHOR_RESIDUAL_PX:g} px); check anchor placement or focal length",
                stacklevel=2,
            )
        camera: dict[str, Any] = {
            "position": [_plain(float(eye[0])), _plain(float(eye[1])), _plain(float(eye[2]))],
            "look_at": [_plain(float(look_at[0])), _plain(float(look_at[1])), _plain(float(look_at[2]))],
            "up": [_plain(float(up[0])), _plain(float(up[1])), _plain(float(up[2]))],
            "fov": _plain(solved_fov),
        }
        if offset is not None:
            camera["offset"] = [_plain(offset[0]), _plain(offset[1])]
        return camera

    if fov_deg is not None or lens_mm is not None or principal_point is not None:
        message = "fov_deg, lens_mm, and principal_point are only supported when mode='perspective'"
        raise ValueError(message)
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


def _display(pic: Picture) -> Image | None:
    return pic.images.get("present") or pic.images.get("color")


def _extract_image(item: Image | Picture, name: str) -> Image:
    if isinstance(item, Picture):
        if display := _display(item):
            return display
        message = f"{name} needs a 'present' or 'color' channel for display"
        raise ValueError(message)
    if isinstance(item, Image):
        return item
    message = f"{name} must be an Image or Picture, got {type(item).__name__}"
    raise TypeError(message)


def _to_rgb_u8(item: Image | Picture, name: str = "image") -> NDArray[np.uint8]:
    img = _extract_image(item, name)
    rgba = view_overlay.pixels_to_rgba_u8(img.pixels, img.colorspace, encode_linear=False, name=name)
    return np.ascontiguousarray(rgba[:, :, :_VEC3_LEN])


def _require_matching_dimensions(a: NDArray[Any], b: NDArray[Any]) -> None:
    if a.shape[:2] != b.shape[:2]:
        message = f"compare_images requires matching image dimensions, got {a.shape[:2]} and {b.shape[:2]}"
        raise ValueError(message)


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
        fg = _foreground(fg_pic, "a" if a_is_fg else "b")
        fg_rgb, base_rgb = (rgbs[0], rgbs[1]) if a_is_fg else (rgbs[1], rgbs[0])
        return view_overlay.blend_overlay(base_rgb, fg_rgb, fg, alpha)
    return view_overlay.blend_overlay(rgbs[0], rgbs[1], np.ones(rgbs[0].shape[:2], dtype=bool), alpha)


def _foreground(pic: Picture, name: str) -> NDArray[np.bool_]:
    if "id" in pic.images:
        ids = pic.images["id"].pixels
        if ids.ndim != _NDIM_3D or not ids.shape[2]:
            message = f"{name}.images['id'] must have shape (H, W, channels), got {ids.shape}"
            raise ValueError(message)
        mask = ids[..., 0] >= 0
    elif "depth" in pic.images:
        depth = pic.images["depth"].pixels
        if depth.ndim != _NDIM_2D:
            message = f"{name}.images['depth'] must have shape (H, W), got {depth.shape}"
            raise ValueError(message)
        mask = np.isfinite(depth)
    else:
        message = f"{name} needs an 'id' or 'depth' channel to identify foreground"
        raise ValueError(message)
    display = _display(pic)
    if display is not None and mask.shape != display.pixels.shape[:2]:
        message = f"{name} id/depth dimensions {mask.shape} must match the displayed image {display.pixels.shape[:2]}"
        raise ValueError(message)
    return mask


def _normals(pic: Picture, name: str, shape: tuple[int, ...]) -> NDArray[Any]:
    normal = pic.images.get("normal")
    if normal is None or normal.pixels.shape != (*shape, _VEC3_LEN):
        message = f"{name} needs a 'normal' channel with shape {(*shape, _VEC3_LEN)}"
        raise ValueError(message)
    return normal.pixels


def _channel_panel(a: Picture, b: Picture, kind: CompareMode, max_angle_deg: float) -> NDArray[np.uint8]:
    first, second = _foreground(a, "a"), _foreground(b, "b")
    _require_matching_dimensions(first, second)
    if kind == "silhouette":
        return view_overlay.silhouette_overlay(first, second)
    return view_overlay.normal_overlay(
        _normals(a, "a", first.shape), _normals(b, "b", second.shape), first & second, max_angle_deg
    )


def _rgb_panel(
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


def _comparison_mode(mode: CompareMode, overlay: OverlayMode) -> Literal["side_by_side"] | OverlayMode:
    if mode not in _COMPARE_MODES:
        message = f"unknown compare mode {mode!r}; expected one of {sorted(_COMPARE_MODES)}"
        raise ValueError(message)
    if overlay not in _OVERLAY_MODES:
        message = f"unknown overlay mode {overlay!r}; expected one of {sorted(_OVERLAY_MODES)}"
        raise ValueError(message)
    return overlay if mode == "triptych" else mode


def compare_images(  # noqa: PLR0913
    a: Image | Picture,
    b: Image | Picture,
    *,
    mode: CompareMode = "triptych",
    overlay: OverlayMode = "red_cyan",
    alpha: float = 0.5,
    max_angle_deg: float = 15.0,
) -> Image:
    """Overlay two images to see where they differ, such as a render on its reference: silhouettes, normals, blink.

    For two images that are there already, as a render on a drawing or photo. To compare models, use `kata.sheet`: it
    draws them from the same views, and `overlay` there also measures how far apart they are.

    `mode` selects `"triptych"` (`[A | B | Overlay]`), `"side_by_side"` (`[A | B]`), or a single overlay panel
    from the options below. `overlay` chooses the third panel for `"triptych"` mode.

    With two pictures from the same camera, `"silhouette"` shows overlap in white, A alone in red and B alone
    in cyan. `"normal"` maps the angle between world-space normals from white at zero through amber halfway to
    crimson at `max_angle_deg` and above. Pixels outside the overlap or with undefined normals stay charcoal.
    Both use part IDs (finite depth if IDs are absent), independent of the background color.

    `"red_cyan"` shows matching pixels in gray, excess A in red and excess B in cyan. `"diff"` shows 4x RGB
    differences. `"contour"` draws a picture's outer and inter-part boundaries over the other image. `"blend"`
    blends a picture's foreground at weight `alpha` over the other image. Both put B over A for two pictures.
    For two raw images, `"blend"` computes `(1 - alpha) * a + alpha * b` across the full frame.
    """
    kind = _comparison_mode(mode, overlay)
    blend_alpha = _unit_float("alpha", alpha)
    max_angle = _positive_float("max_angle_deg", max_angle_deg)
    panel = None
    if kind in _CHANNEL_MODES:
        if not isinstance(a, Picture) or not isinstance(b, Picture):
            message = "silhouette and normal comparisons require two Picture inputs. Pass both results of kata.render."
            raise TypeError(message)
        panel = _channel_panel(a, b, kind, max_angle)
        if mode != "triptych":
            return Image(panel, "srgb")
    rgb_a = _to_rgb_u8(a, "a")
    rgb_b = _to_rgb_u8(b, "b")
    _require_matching_dimensions(rgb_a, rgb_b)
    if kind == "side_by_side":
        return Image(np.ascontiguousarray(np.concatenate((rgb_a, rgb_b), axis=1)), "srgb")
    if panel is None:
        panel = _rgb_panel(kind, (a, b), (rgb_a, rgb_b), blend_alpha)
    if mode == "triptych":
        panel = np.concatenate((rgb_a, rgb_b, panel), axis=1)
    return Image(panel, "srgb")


def _validate_background(background: Sequence[int]) -> tuple[int, int, int]:
    if isinstance(background, str | bytes) or not isinstance(background, Sequence) or len(background) != _VEC3_LEN:
        message = f"background must be a 3-element RGB tuple of ints in [0, 255], got {background!r}"
        raise ValueError(message)
    out = []
    for idx, ch in enumerate(background):
        val = _int_at_least(f"background[{idx}]", ch, minimum=0)
        if val > _MAX_U8:
            message = f"background[{idx}] must be in [0, 255], got {val}"
            raise ValueError(message)
        out.append(val)
    return (out[0], out[1], out[2])


def contact_sheet(  # noqa: PLR0913
    items: Iterable[Image | Picture],
    *,
    cols: int | None = None,
    labels: Sequence[str] | None = None,
    title: str | None = None,
    pad_px: int = 4,
    background: tuple[int, int, int] = (24, 24, 28),
) -> Image:
    """Put several images in one picture with labels, as a grid.

    Compose a labeled multi-angle or comparison grid of `Image` / `Picture` tiles into a single sRGB `Image`.

    When `cols` is omitted, uses `min(4, len(items))` columns. Smaller tiles are centered inside uniform grid cells,
    and optional `labels` (one per item) and `title` are rasterized in dedicated header/footer strips so no pixels
    of the rendered subject are obscured.
    """
    tiles = [_to_rgb_u8(item, f"items[{idx}]") for idx, item in enumerate(items)]
    if not tiles:
        message = "contact_sheet requires at least one Image or Picture"
        raise ValueError(message)
    resolved_cols = (
        min(_DEFAULT_CONTACT_COLS, len(tiles))
        if cols is None
        else min(_int_at_least("cols", cols, minimum=1), len(tiles))
    )
    gutter = _int_at_least("pad_px", pad_px, minimum=0)
    bg = _validate_background(background)

    label_list: list[str] | None = None
    if labels is not None:
        if isinstance(labels, str | bytes) or not isinstance(labels, Sequence):
            message = f"labels must be a sequence of str, got {type(labels).__name__}"
            raise TypeError(message)
        if len(labels) != len(tiles):
            message = f"labels length ({len(labels)}) must match items length ({len(tiles)})"
            raise ValueError(message)
        if not all(isinstance(text, str) for text in labels):
            message = "all labels must be str"
            raise TypeError(message)
        label_list = list(labels)

    if title is not None and not isinstance(title, str):
        message = f"title must be a str or None, got {type(title).__name__}"
        raise TypeError(message)

    rows = math.ceil(len(tiles) / resolved_cols)
    img_h = max(tile.shape[0] for tile in tiles)
    img_w = max(tile.shape[1] for tile in tiles)
    label_h = _LABEL_BAR_PX if label_list is not None else 0
    cell_h = img_h + label_h
    title_h = _TITLE_BAR_PX if title else 0

    out_w = resolved_cols * img_w + (resolved_cols + 1) * gutter
    out_h = title_h + rows * cell_h + (rows + 1) * gutter
    canvas = np.empty((out_h, out_w, _VEC3_LEN), dtype=np.uint8)
    canvas[:, :] = bg

    if title:
        banner = render_text_banner((out_w, title_h), title, background=bg, font_px=14)
        canvas[:title_h, :] = banner

    for idx, tile in enumerate(tiles):
        row, col = divmod(idx, resolved_cols)
        cell_y = title_h + gutter + row * (cell_h + gutter)
        cell_x = gutter + col * (img_w + gutter)
        y0 = cell_y + (img_h - tile.shape[0]) // 2
        x0 = cell_x + (img_w - tile.shape[1]) // 2
        canvas[y0 : y0 + tile.shape[0], x0 : x0 + tile.shape[1]] = tile
        if label_list is not None:
            strip = render_text_banner((img_w, label_h), label_list[idx], background=bg, font_px=12)
            canvas[cell_y + img_h : cell_y + cell_h, cell_x : cell_x + img_w] = strip

    return Image(canvas, "srgb")


def _silhouette_contour_coords(mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    rows, cols = np.nonzero(view_overlay.contour(mask))
    return np.column_stack((cols.astype(np.float64), rows.astype(np.float64)))


def _directed_chamfer(src: NDArray[np.float64], dst: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.empty(len(src), dtype=np.float64)
    dst_norm2 = np.sum(dst * dst, axis=1)
    for start in range(0, len(src), _CONTOUR_CHUNK):
        block = src[start : start + _CONTOUR_CHUNK]
        block_norm2 = np.sum(block * block, axis=1, keepdims=True)
        d2 = np.maximum(block_norm2 + dst_norm2[None, :] - 2.0 * (block @ dst.T), 0.0)
        out[start : start + _CONTOUR_CHUNK] = np.sqrt(d2.min(axis=1))
    return out


def _shared_ortho_pixel_mm(a: Picture, b: Picture, size: tuple[int, int]) -> float | None:
    try:
        plane_a = camera_plane(a.camera.value, size)
        plane_b = camera_plane(b.camera.value, size)
    except (TypeError, ValueError, KeyError):
        return None
    if not (plane_a.parallel and plane_b.parallel):
        return None
    if not math.isclose(plane_a.pixel_mm, plane_b.pixel_mm, rel_tol=_ORTHO_SCALE_REL_TOL):
        return None
    return float(plane_a.pixel_mm)


def _contour_metrics(
    a: Picture, b: Picture, fg_a: NDArray[np.bool_], fg_b: NDArray[np.bool_], size: tuple[int, int]
) -> dict[str, Any]:
    pts_a = _silhouette_contour_coords(fg_a)
    pts_b = _silhouette_contour_coords(fg_b)
    if len(pts_a) == 0 or len(pts_b) == 0:
        return {}
    d_a_to_b = _directed_chamfer(pts_a, pts_b)
    d_b_to_a = _directed_chamfer(pts_b, pts_a)
    mean_px = 0.5 * (float(d_a_to_b.mean()) + float(d_b_to_a.mean()))
    p95_px = float(np.percentile(np.concatenate((d_a_to_b, d_b_to_a)), 95.0))
    hausdorff_px = float(max(d_a_to_b.max(), d_b_to_a.max()))
    out: dict[str, Any] = {
        "contour_chamfer_mean_px": mean_px,
        "contour_chamfer_p95_px": p95_px,
        "contour_hausdorff_px": hausdorff_px,
    }
    pixel_mm = _shared_ortho_pixel_mm(a, b, size)
    if pixel_mm is not None:
        out["contour_chamfer_mean_mm"] = mean_px * pixel_mm
        out["contour_chamfer_p95_mm"] = p95_px * pixel_mm
    return out


def _normal_metrics(a: Picture, b: Picture, overlap: NDArray[np.bool_]) -> dict[str, Any]:
    if "normal" not in a.images or "normal" not in b.images or not overlap.any():
        return {}
    norm_a = _normals(a, "a", overlap.shape)
    norm_b = _normals(b, "b", overlap.shape)
    rows, cols = np.nonzero(overlap)
    first = norm_a[rows, cols].astype(np.float64)
    second = norm_b[rows, cols].astype(np.float64)
    sq_a = np.vecdot(first, first)
    sq_b = np.vecdot(second, second)
    valid = np.isfinite(sq_a) & np.isfinite(sq_b) & (sq_a > 0.0) & (sq_b > 0.0)
    if not valid.any():
        return {}
    dot = np.vecdot(first[valid], second[valid]) / np.sqrt(sq_a[valid] * sq_b[valid])
    angles = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
    return {
        "normal_mean_deg": float(angles.mean()),
        "normal_rmse_deg": float(np.sqrt(np.mean(angles * angles))),
        "normal_p95_deg": float(np.percentile(angles, 95.0)),
        "normal_max_deg": float(angles.max()),
        "normal_valid_px": int(angles.size),
    }


def compare_metrics(a: Image | Picture, b: Image | Picture) -> dict[str, Any]:
    """Score how much two images differ, in numbers: color error, silhouette overlap.

    Return quantitative comparison metrics between two `Image` or `Picture` values (pure measurements only).

    Computes full-frame `rgb_l1` and `rgb_rmse` (on `[0, 1]` sRGB channels). When foreground masks are available
    from `Picture` inputs (`id` or `depth`), also computes foreground-union `masked_rgb_l1` and `masked_rgb_rmse`,
    `silhouette_iou`, `a_only_ratio`, `b_only_ratio`, symmetric bidirectional contour Chamfer mean/p95 and Hausdorff
    distances in pixels (plus millimetres when both cameras are matching orthographic views), and overlap world-normal
    angular mean/RMSE/p95/max in degrees whenever both pictures carry `normal` channels.
    """
    rgb_a = _to_rgb_u8(a, "a")
    rgb_b = _to_rgb_u8(b, "b")
    _require_matching_dimensions(rgb_a, rgb_b)
    size = (int(rgb_a.shape[1]), int(rgb_a.shape[0]))
    diff = (rgb_a.astype(np.float64) - rgb_b.astype(np.float64)) / _MAX_U8_F

    metrics: dict[str, Any] = {
        "size": size,
        "rgb_l1": float(np.mean(np.abs(diff))),
        "rgb_rmse": float(np.sqrt(np.mean(diff * diff))),
        "masked_rgb_l1": None,
        "masked_rgb_rmse": None,
        "silhouette_iou": None,
        "a_only_ratio": None,
        "b_only_ratio": None,
        "foreground_a_px": None,
        "foreground_b_px": None,
        "overlap_px": None,
        "union_px": None,
        "contour_chamfer_mean_px": None,
        "contour_chamfer_p95_px": None,
        "contour_hausdorff_px": None,
        "contour_chamfer_mean_mm": None,
        "contour_chamfer_p95_mm": None,
        "normal_mean_deg": None,
        "normal_rmse_deg": None,
        "normal_p95_deg": None,
        "normal_max_deg": None,
        "normal_valid_px": 0,
    }

    fg_a = _foreground(a, "a") if isinstance(a, Picture) else None
    fg_b = _foreground(b, "b") if isinstance(b, Picture) else None
    if fg_a is None or fg_b is None:
        mask = fg_a if fg_a is not None else fg_b
        if mask is not None and mask.any():
            masked_diff = diff[mask]
            metrics["masked_rgb_l1"] = float(np.mean(np.abs(masked_diff)))
            metrics["masked_rgb_rmse"] = float(np.sqrt(np.mean(masked_diff * masked_diff)))
        return metrics

    _require_matching_dimensions(fg_a, fg_b)
    overlap = fg_a & fg_b
    union = fg_a | fg_b
    overlap_px = int(np.count_nonzero(overlap))
    union_px = int(np.count_nonzero(union))
    metrics.update(
        {
            "foreground_a_px": int(np.count_nonzero(fg_a)),
            "foreground_b_px": int(np.count_nonzero(fg_b)),
            "overlap_px": overlap_px,
            "union_px": union_px,
        }
    )
    if union_px > 0:
        masked_diff = diff[union]
        metrics.update(
            {
                "masked_rgb_l1": float(np.mean(np.abs(masked_diff))),
                "masked_rgb_rmse": float(np.sqrt(np.mean(masked_diff * masked_diff))),
                "silhouette_iou": float(overlap_px / union_px),
                "a_only_ratio": float(np.count_nonzero(fg_a & ~fg_b) / union_px),
                "b_only_ratio": float(np.count_nonzero(fg_b & ~fg_a) / union_px),
            }
        )
    if isinstance(a, Picture) and isinstance(b, Picture):
        metrics.update(_contour_metrics(a, b, fg_a, fg_b, size))
        metrics.update(_normal_metrics(a, b, overlap))
    return metrics


def _validate_size(size: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(size, tuple) or len(size) != _SIZE_LEN:
        message = f"size must be a (width, height) tuple of positive ints, got {size!r}"
        raise ValueError(message)
    width = _int_at_least("size[0]", size[0], minimum=1)
    height = _int_at_least("size[1]", size[1], minimum=1)
    return (width, height)


def _projected_distance(  # noqa: PLR0913
    positions: NDArray[np.float64],
    center: NDArray[np.float64],
    *,
    azimuth_deg: float,
    elevation_deg: float,
    roll_deg: float,
    fov_deg: float,
    aspect: float,
    fill: float,
) -> float:
    toward, up = _orbit_frame(azimuth_deg, elevation_deg, roll_deg)
    right = np.cross(-toward, up)
    rel = positions - center
    rx = rel @ right
    ry = rel @ up
    rz = rel @ toward
    tan_v = math.tan(math.radians(fov_deg) * 0.5)
    tan_h = tan_v * aspect
    d_x = float(np.max(rz + np.abs(rx) / (fill * tan_h)))
    d_y = float(np.max(rz + np.abs(ry) / (fill * tan_v)))
    min_d = float(rz.max()) + _MIN_FALLBACK_RADIUS / (fill * min(tan_h, tan_v))
    return max(d_x, d_y, min_d)


def frame_camera(  # noqa: PLR0913
    values: Mapping[str, Any] | _HasValues,
    *,
    focus: str | Sequence[str] | None = None,
    landmarks: str | Sequence[str] | None = None,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    roll_deg: float = 0.0,
    fov_deg: float = 35.0,
    lens_mm: float | None = None,
    orthographic: bool = False,
    fill: float = _DEFAULT_FRAME_FILL,
    aspect: float = 1.0,
    look: Data | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Zoom in so that a part, a region or landmarks fill the picture: a camera for `kata.render`.

    Resolves visible 3D points from `focus` (slot or `slot:region` globs) and/or `landmarks` (`whole["landmarks"]`
    names, prefixes, or globs), projects them into the camera's `(right, up, depth)` basis, and fits both horizontal
    and vertical extents to `fill` of the limiting axis for `aspect` (width / height).
    """
    if not isinstance(orthographic, bool):
        message = f"orthographic must be a bool, got {type(orthographic).__name__}"
        raise TypeError(message)
    az = _finite_float("azimuth_deg", azimuth_deg)
    el = _finite_float("elevation_deg", elevation_deg)
    roll = _finite_float("roll_deg", roll_deg)
    fov = _resolve_fov(fov_deg, lens_mm)
    fill_ratio = _positive_float("fill", fill)
    if fill_ratio > 1.0:
        message = f"fill must be in (0, 1], got {fill!r}"
        raise ValueError(message)
    resolved_aspect = _positive_float("aspect", aspect)

    positions = focus_points(resolve_values(values), focus=focus, landmarks=landmarks, look=look)
    toward, up = _orbit_frame(az, el, roll)
    right = np.cross(-toward, up)
    xs = positions @ right
    ys = positions @ up
    zs = positions @ toward
    cx = 0.5 * (float(xs.min()) + float(xs.max()))
    cy = 0.5 * (float(ys.min()) + float(ys.max()))
    cz = 0.5 * (float(zs.min()) + float(zs.max()))
    target = cx * right + cy * up + cz * toward
    if orthographic:
        half_x = max(0.5 * (float(xs.max()) - float(xs.min())), _MIN_FALLBACK_RADIUS)
        half_y = max(0.5 * (float(ys.max()) - float(ys.min())), _MIN_FALLBACK_RADIUS)
        height_m = max(2.0 * half_y, 2.0 * half_x / resolved_aspect) / fill_ratio
        distance_m = max(float(zs.max()) - cz + height_m, _DEFAULT_DISTANCE_M)
        return orbit_camera(
            target,
            azimuth_deg=az,
            elevation_deg=el,
            roll_deg=roll,
            distance_m=distance_m,
            height_m=height_m,
        )
    distance_m = _projected_distance(
        positions,
        target,
        azimuth_deg=az,
        elevation_deg=el,
        roll_deg=roll,
        fov_deg=fov,
        aspect=resolved_aspect,
        fill=fill_ratio,
    )
    return orbit_camera(
        target,
        azimuth_deg=az,
        elevation_deg=el,
        roll_deg=roll,
        distance_m=distance_m,
        fov_deg=fov_deg,
        lens_mm=lens_mm,
    )


_STUDY_SLOT_COLUMN = "study_slot"


def _layer_selection(values: Mapping[str, Any], slots: Sequence[str]) -> dict[str, Geometry]:
    if isinstance(slots, str | bytes) or not slots or len(set(slots)) != len(slots):
        message = "slots must contain distinct polygon geometry slot names"
        raise ValueError(message)
    selected = {}
    for slot in slots:
        value = values.get(slot)
        if not isinstance(value, Geometry) or not len(value.face.get("size", ())):
            message = f"slot {slot!r} must hold nonempty polygon geometry"
            raise ValueError(message)
        selected[slot] = value
    return selected


def _layer_colors(selected: Mapping[str, Geometry]) -> dict[str, Geometry]:
    colored = {}
    for slot, geom in selected.items():
        code = int.from_bytes(hashlib.blake2b(slot.encode("utf-8"), digest_size=8).digest(), "big")
        colored[slot] = geom.replace(point={_STUDY_SLOT_COLUMN: np.full(len(geom.point["id"]), code, dtype=np.uint64)})
    return colored


def _study_camera(selected: Mapping[str, Geometry], az: float, el: float, size: tuple[int, int]) -> dict[str, Any]:
    camera = frame_camera(selected, azimuth_deg=az, elevation_deg=el, aspect=size[0] / size[1])
    plane = camera_plane(camera, size)
    depth = float(((focus_points(selected) - plane.eye) @ plane.forward).min())
    default_near = float(plane.projection[2, 3] / plane.projection[2, 2])
    return camera | {"near": min(default_near, depth / 2)}


def study_layers(
    values: Mapping[str, Any] | _HasValues,
    slots: Sequence[str],
    *,
    views: Mapping[str, tuple[float, float]],
    framing: Mapping[str, Any] | None = None,
    size: tuple[int, int] = (512, 512),
) -> dict[str, Any]:
    """See where layers cross and how they lie on each other, such as a collar and the neck: each alone and together.

    Study selected polygon layers in matched views with an X-ray intersection overlay.

    Each named view in the result's `views` holds `solo` pictures by slot, a slot-colored `group`,
    neutral `clay`, shaded whole-scene `context`, and the neutral context with X-ray `lines`.
    Angles are (azimuth, elevation) in degrees. Pass back the returned JSON-serializable `framing`
    with the same view names to reuse its camera matrices and image size after edits.
    `sheet` holds labeled panels and `report` records stable face IDs and crossing lengths in metres.
    Supply geometry with any pose or morph already evaluated.
    """
    scene = resolve_values(values)
    selected = _layer_selection(scene, slots)
    if not views:
        message = "views must name at least one angle"
        raise ValueError(message)
    if framing is not None and framing["cameras"].keys() != views.keys():
        message = "framing camera names must match views"
        raise ValueError(message)
    size = _validate_size(size if framing is None else tuple(framing["size"]))
    report = layer_intersections(scene, slots)
    colored = _layer_colors(selected)
    cameras = {}
    panels = {}
    items: list[Image | Picture] = []
    labels: list[str] = []
    for name, (az, el) in views.items():
        camera = _study_camera(selected, az, el, size) if framing is None else framing["cameras"][name]
        context = render(scene, camera, size=size)
        cameras[name] = camera = context.camera.to_plain() if framing is None else camera
        solo = {
            slot: render({slot: geom}, camera, look={"shader": "clay"}, size=size) for slot, geom in selected.items()
        }
        group = render(colored, camera, look={"shader": "polygroup", "attribute": _STUDY_SLOT_COLUMN}, size=size)
        clay = render(selected, camera, look={"shader": "clay"}, size=size)
        neutral = render(scene, camera, look={"shader": "clay"}, size=size)
        lines = view_overlay.intersection_overlay(_extract_image(neutral, "context"), camera, report["segments"])
        panels[name] = {"solo": solo, "group": group, "clay": clay, "lines": lines, "context": context}
        labels.extend(f"{name} / Solo {slot}" for slot in solo)
        labels.extend(f"{name} / {label}" for label in ("Group", "Clay", "X-ray", "Context"))
        items.extend((*solo.values(), group, clay, lines, context))
    return {
        "views": panels,
        "framing": {"size": list(size), "cameras": cameras},
        "sheet": contact_sheet(items, cols=len(slots) + 4, labels=labels),
        "report": report,
    }


def _infer_framing(  # noqa: PLR0913
    geometries: Iterable[Geometry],
    *,
    target: Sequence[float] | NDArray[Any] | None,
    distance_m: float | None,
    fov_deg: float | None,
    aspect: float,
    azimuths: Sequence[float],
    elevation_deg: float,
    roll_deg: float,
) -> tuple[tuple[float, float, float], float | None]:
    resolved_target = None if target is None else _vec3("target", target)
    resolved_distance = None if distance_m is None else _positive_float("distance_m", distance_m)
    if resolved_target is not None and (resolved_distance is not None or fov_deg is None):
        return resolved_target, resolved_distance
    chunks = []
    for geometry in dict.fromkeys(geometries):
        table = geometry.edge if is_faceless_curves(geometry) else geometry.corner
        chunks.append(geometry.point["position"][np.unique(table["point"])])
    if not chunks:
        message = "render_orbit requires at least one visible non-empty Geometry to infer target or distance_m"
        raise ValueError(message)
    positions = np.concatenate(chunks, dtype=np.float64)
    if resolved_target is None:
        center = 0.5 * (positions.min(axis=0) + positions.max(axis=0))
        resolved_target = (_plain(float(center[0])), _plain(float(center[1])), _plain(float(center[2])))
    if resolved_distance is None and fov_deg is not None:
        center_arr = np.array(resolved_target, dtype=np.float64)
        fill = 1.0 / (1.0 + _FRAME_MARGIN)
        resolved_distance = max(
            _projected_distance(
                positions,
                center_arr,
                azimuth_deg=az,
                elevation_deg=elevation_deg,
                roll_deg=roll_deg,
                fov_deg=fov_deg,
                aspect=aspect,
                fill=fill,
            )
            for az in azimuths
        )
    return resolved_target, resolved_distance


def render_orbit(  # noqa: PLR0913
    values: Mapping[str, Any] | _HasValues,
    *,
    target: Sequence[float] | NDArray[Any] | None = None,
    azimuths: Iterable[float] = range(0, 360, 30),
    elevation_deg: float = 0.0,
    distance_m: float | None = None,
    fov_deg: float = 35.0,
    lens_mm: float | None = None,
    height_m: float | None = None,
    roll_deg: float = 0.0,
    looks: Sequence[Data | Mapping[str, Any] | None] = (None, {"shader": "zebra"}),
    size: tuple[int, int] = (512, 512),
) -> list[Picture]:
    """Draw a model from all round, as a turntable: one picture per angle for each look.

    Render a perspective or orthographic turntable, one picture per azimuth for each look.

    All looks share a camera ring. Automatic framing uses the points referenced by faces or curve edges
    visible in any look after `only` and `hide`. The default `target` is their bounding-box center.
    In perspective, the default `distance_m` fits projected `(right, up, depth)` extents against both horizontal
    and vertical FOV across all azimuths with a margin, using `lens_mm` in preference to `fov_deg`.
    As in `orbit_camera`, `height_m` fixes the vertical span in metres for an orthographic view and
    `roll_deg` rotates the camera about its view axis. Pictures are ordered by look, then azimuth.
    """
    width, height = _validate_size(size)
    az_list = [_finite_float("azimuth", az) for az in azimuths]
    if not az_list:
        message = "render_orbit requires at least one azimuth angle"
        raise ValueError(message)
    look_list = list(looks)
    if not look_list:
        message = "render_orbit requires at least one look entry"
        raise ValueError(message)
    el = _finite_float("elevation_deg", elevation_deg)
    roll = _finite_float("roll_deg", roll_deg)
    fov = _resolve_fov(fov_deg, lens_mm)
    aspect = width / height
    visible = (part for look in look_list for _, part in visible_geometry(resolve_values(values), look))
    resolved_target, resolved_distance = _infer_framing(
        visible,
        target=target,
        distance_m=distance_m,
        fov_deg=fov if height_m is None else None,
        aspect=aspect,
        azimuths=az_list,
        elevation_deg=el,
        roll_deg=roll,
    )
    cameras = [
        orbit_camera(
            resolved_target,
            azimuth_deg=az,
            elevation_deg=el,
            distance_m=resolved_distance,
            fov_deg=fov_deg,
            lens_mm=lens_mm,
            height_m=height_m,
            roll_deg=roll,
            aspect=aspect,
        )
        for az in az_list
    ]
    return [render(values, cam, look=look, size=(width, height)) for look in look_list for cam in cameras]


__all__ = [
    "CompareMode",
    "ImageCameraMode",
    "OverlayMode",
    "compare_images",
    "compare_metrics",
    "contact_sheet",
    "frame_camera",
    "image_camera",
    "orbit_camera",
    "render_orbit",
    "study_layers",
]
