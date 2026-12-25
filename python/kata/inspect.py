"""Visual inspection helpers: orbit cameras, image comparison, and orbit sweeps."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.core.value import Data, Geometry, Image
from kata.view import Picture, render

if TYPE_CHECKING:
    from typing import Protocol

    from numpy.typing import NDArray

    class _HasValues(Protocol):
        @property
        def values(self) -> Mapping[str, Any]: ...


type CompareMode = Literal["triptych", "side_by_side", "red_cyan", "diff"]
type OverlayMode = Literal["red_cyan", "diff"]

_DEFAULT_DISTANCE_M = 2.5
_FULL_FRAME_HEIGHT_MM = 24.0
_FRAME_MARGIN = 0.05
_MIN_FALLBACK_RADIUS = 1e-3
_DIFF_GAIN = 4.0
_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_COMPARE_MODES = frozenset({"triptych", "side_by_side", "red_cyan", "diff"})
_OVERLAY_MODES = frozenset({"red_cyan", "diff"})
_MAX_U8 = 255
_MAX_U16 = 65535.0
_MAX_FOV_DEG = 180.0
_VEC3_LEN = 3
_SIZE_LEN = 2
_NDIM_2D = 2
_NDIM_3D = 3
_VALID_CHANNELS = frozenset({1, 3, 4})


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


def _extract_image(item: Image | Picture, name: str) -> Image:
    if isinstance(item, Picture):
        return item.images["present"] if "present" in item.images else item.images["color"]
    if isinstance(item, Image):
        return item
    message = f"{name} must be an Image or Picture, got {type(item).__name__}"
    raise TypeError(message)


def _to_u8(arr: NDArray[Any], name: str) -> NDArray[np.uint8]:
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return np.rint(arr.astype(np.float32) * (_MAX_U8 / _MAX_U16)).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        if not bool(np.isfinite(arr).all()):
            message = f"{name} contains non-finite pixel values"
            raise ValueError(message)
        return np.rint(np.clip(arr.astype(np.float64), 0.0, 1.0) * _MAX_U8).astype(np.uint8)
    message = f"{name} has unsupported pixel dtype {arr.dtype}; expected uint8, uint16, or float"
    raise ValueError(message)


def _to_rgb_u8(item: Image | Picture, name: str = "image") -> NDArray[np.uint8]:
    arr = np.asarray(_extract_image(item, name).pixels)
    if arr.ndim == _NDIM_2D:
        height, width = arr.shape
        if height == 0 or width == 0:
            message = f"{name} dimensions must be positive, got {arr.shape}"
            raise ValueError(message)
        gray = _to_u8(arr, name)
        return np.ascontiguousarray(np.repeat(gray[:, :, None], _VEC3_LEN, axis=2))
    if arr.ndim == _NDIM_3D and arr.shape[2] in _VALID_CHANNELS:
        height, width, channels = arr.shape
        if height == 0 or width == 0:
            message = f"{name} dimensions must be positive, got {arr.shape}"
            raise ValueError(message)
        u8 = _to_u8(arr, name)
        if channels == 1:
            return np.ascontiguousarray(np.repeat(u8, _VEC3_LEN, axis=2))
        return np.ascontiguousarray(u8[:, :, :_VEC3_LEN])
    message = f"{name} pixels must have shape (H, W) or (H, W, 1|3|4), got {arr.shape}"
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


def compare_images(
    a: Image | Picture,
    b: Image | Picture,
    *,
    mode: CompareMode = "triptych",
    overlay: OverlayMode = "red_cyan",
) -> Image:
    """Compare two `Image` or `Picture` values visually.

    `mode` selects `"triptych"` (`[A | B | Overlay]`), `"side_by_side"` (`[A | B]`), `"red_cyan"`
    (identical pixels render grayscale, A excess renders red, B excess renders cyan), or `"diff"`
    (4x amplified RGB absolute delta). `overlay` chooses `"red_cyan"` or `"diff"` for triptych mode.
    """
    if mode not in _COMPARE_MODES:
        message = f"unknown compare mode {mode!r}; expected one of {sorted(_COMPARE_MODES)}"
        raise ValueError(message)
    if overlay not in _OVERLAY_MODES:
        message = f"unknown overlay mode {overlay!r}; expected one of {sorted(_OVERLAY_MODES)}"
        raise ValueError(message)
    rgb_a = _to_rgb_u8(a, "a")
    rgb_b = _to_rgb_u8(b, "b")
    if rgb_a.shape != rgb_b.shape:
        message = f"compare_images requires matching image dimensions; got {rgb_a.shape[:2]} and {rgb_b.shape[:2]}"
        raise ValueError(message)
    if mode == "side_by_side":
        return Image(np.ascontiguousarray(np.concatenate((rgb_a, rgb_b), axis=1)), "srgb")
    if mode == "red_cyan":
        return Image(_red_cyan_overlay(rgb_a, rgb_b), "srgb")
    if mode == "diff":
        return Image(_diff_overlay(rgb_a, rgb_b), "srgb")
    panel = _red_cyan_overlay(rgb_a, rgb_b) if overlay == "red_cyan" else _diff_overlay(rgb_a, rgb_b)
    return Image(np.ascontiguousarray(np.concatenate((rgb_a, rgb_b, panel), axis=1)), "srgb")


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
    "orbit_camera",
    "render_orbit",
]
