"""Pure-NumPy camera projection, unprojection, rays, and same-bundle image warping."""

from __future__ import annotations

import math
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike, NDArray

MM_PER_M = 1000.0
ORTHO_ANGLE_TOL_DEG = 0.5
PERSPECTIVE_EYE_TOL_M = 1e-4

# The cells of the grid have at least this many pixels, and one of these sizes times a power of ten.
_GRID_PX = 40
_GRID_STEPS = (1, 2, 5, 10)
_AXES = "xyz"
_AXIS_EPS = 5e-4
_DEFAULT_FOV_DEG = 30.0
_DEFAULT_NEAR_M = 0.01
_ORTHO_REACH_M = 100.0
_SINGULAR = 1e-12
_ASPECT_EPS = 1e-9
_W_EPS = 1e-9
_MAX_FOV_DEG = 180.0
_MAX_PITCH_DEG = 90.0
_VEC2 = 2
_VEC3 = 3
_CROP_LEN = 4
_MAT4 = (4, 4)
_MATRIX_CAMERA_KEYS = frozenset({"view", "projection", "aspect", "look_at", "offset", "crop", "derived"})
_POSE_CAMERA_KEYS = frozenset(
    {"position", "look_at", "direction", "up", "fov", "height", "aspect", "offset", "crop", "near", "far", "derived"}
)


def _as_vec(name: str, value: Any, length: int) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (length,) or not bool(np.isfinite(arr).all()):
        message = f"{name} must be a finite {length}-element vector, got shape {arr.shape}"
        raise ValueError(message)
    return arr


def _as_mat4(name: str, value: Any) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != _MAT4 or not bool(np.isfinite(arr).all()):
        message = f"{name} must be a finite 4x4 matrix, got shape {arr.shape}"
        raise ValueError(message)
    return arr


def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        message = f"{name} must be a finite number, got {type(value).__name__}"
        raise TypeError(message)
    out = float(value)
    if not math.isfinite(out):
        message = f"{name} must be finite, got {value!r}"
        raise ValueError(message)
    return out


def _positive(name: str, value: Any) -> float:
    out = _finite(name, value)
    if out <= 0.0:
        message = f"{name} must be positive and finite, got {value!r}"
        raise ValueError(message)
    return out


def _check_camera_keys(camera: Mapping[str, Any], allowed: frozenset[str], kind: str) -> None:
    present = {str(key) for key, val in camera.items() if val is not None}
    unsupported = sorted(present - allowed)
    if unsupported:
        message = (
            f"unsupported camera field(s) for {kind} camera: {', '.join(unsupported)}; "
            f"supported fields: {', '.join(sorted(allowed - {'derived'}))}"
        )
        raise ValueError(message)


def _inferred_aspect(proj: NDArray[np.float64]) -> float:
    plane = proj[:2, :2]
    det = abs(float(np.linalg.det(plane)))
    if det <= _SINGULAR:
        message = "camera['projection'] is singular in its image plane"
        raise ValueError(message)
    return float(np.dot(plane[1], plane[1])) / det


def _level_up(forward: NDArray[np.float64]) -> NDArray[np.float64]:
    y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if float(np.dot(np.cross(forward, y_axis), np.cross(forward, y_axis))) >= _SINGULAR:
        return y_axis
    return np.array([0.0, 0.0, 1.0 if forward[1] >= 0.0 else -1.0], dtype=np.float64)


def _direction_frame(given: Any) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    arr = np.asarray(given, dtype=np.float64)
    if arr.ndim != 1 or not bool(np.isfinite(arr).all()):
        message = "camera['direction'] must be [yaw, pitch] in degrees or a nonzero [x, y, z] vector"
        raise ValueError(message)
    if len(arr) == _VEC2:
        yaw_deg, pitch_deg = float(arr[0]), float(arr[1])
        if not (-_MAX_PITCH_DEG <= pitch_deg <= _MAX_PITCH_DEG):
            message = f"camera['direction'] pitch must be within -90..90 degrees, got {pitch_deg!r}"
            raise ValueError(message)
        az, el = math.radians(yaw_deg), math.radians(pitch_deg)
        sin_az, cos_az = math.sin(az), math.cos(az)
        sin_el, cos_el = math.sin(el), math.cos(el)
        toward = np.array([cos_el * sin_az, sin_el, cos_el * cos_az], dtype=np.float64)
        up = np.array([-sin_el * sin_az, cos_el, -sin_el * cos_az], dtype=np.float64)
        return toward, up
    if len(arr) == _VEC3:
        length = float(np.linalg.norm(arr))
        if length > _SINGULAR:
            return arr / length, None
    message = "camera['direction'] must be [yaw, pitch] in degrees or a nonzero [x, y, z] vector"
    raise ValueError(message)


def _look_to(eye: NDArray[np.float64], forward: NDArray[np.float64], up: NDArray[np.float64]) -> NDArray[np.float64]:
    fwd_len = float(np.linalg.norm(forward))
    if fwd_len <= _SINGULAR:
        message = "camera position and look_at coincide"
        raise ValueError(message)
    f = forward / fwd_len
    side = np.cross(f, up)
    side_len = float(np.linalg.norm(side))
    if side_len <= _SINGULAR:
        message = "camera up is zero or parallel to the viewing direction"
        raise ValueError(message)
    r = side / side_len
    u = np.cross(r, f)
    view = np.eye(4, dtype=np.float64)
    view[0, :3] = r
    view[1, :3] = u
    view[2, :3] = -f
    view[:3, 3] = -(view[:3, :3] @ eye)
    return view


def _perspective_proj(fov_deg: float, aspect: float, near: float, far: float | None) -> NDArray[np.float64]:
    if not (0.0 < fov_deg < _MAX_FOV_DEG):
        message = f"camera['fov'] must be in (0, 180), got {fov_deg!r}"
        raise ValueError(message)
    if far is not None and far <= near:
        message = f"camera['far'] ({far}) must exceed camera['near'] ({near})"
        raise ValueError(message)
    focal = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    proj = np.zeros(_MAT4, dtype=np.float64)
    proj[0, 0] = focal / aspect
    proj[1, 1] = focal
    proj[2, 2] = -1.0 if far is None else far / (near - far)
    proj[2, 3] = -near if far is None else (near * far) / (near - far)
    proj[3, 2] = -1.0
    return proj


def _ortho_proj(height: float, aspect: float, near: float, far: float) -> NDArray[np.float64]:
    if far <= near:
        message = f"camera['far'] ({far}) must exceed camera['near'] ({near})"
        raise ValueError(message)
    proj = np.zeros(_MAT4, dtype=np.float64)
    proj[0, 0] = 2.0 / (height * aspect)
    proj[1, 1] = 2.0 / height
    proj[2, 2] = 1.0 / (near - far)
    proj[2, 3] = near / (near - far)
    proj[3, 3] = 1.0
    return proj


def _apply_offset(proj: NDArray[np.float64], offset: Any, *, parallel: bool) -> NDArray[np.float64]:
    ox, oy = _as_vec("camera['offset']", offset, _VEC2)
    out = proj.copy()
    if parallel:
        out[0, 3] = ox
        out[1, 3] = oy
    else:
        out[0, 2] = -ox
        out[1, 2] = -oy
    return out


def _apply_crop(proj: NDArray[np.float64], crop: Any, aspect: float) -> tuple[NDArray[np.float64], float]:
    cx, cy, cw, ch = _as_vec("camera['crop']", crop, _CROP_LEN)
    if cw <= 0.0 or ch <= 0.0:
        message = "camera['crop'] requires positive width and height fractions"
        raise ValueError(message)
    center_x = cx * 2.0 + cw - 1.0
    center_y = cy * -2.0 + 1.0 - ch
    sx, sy = 1.0 / cw, 1.0 / ch
    window = np.array(
        [
            [sx, 0.0, 0.0, -center_x * sx],
            [0.0, sy, 0.0, -center_y * sy],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return window @ proj, aspect * cw / ch


def _fill_aspect(proj: NDArray[np.float64], cam_aspect: float, size: tuple[int, int]) -> NDArray[np.float64]:
    target_aspect = size[0] / size[1]
    wider = target_aspect / cam_aspect
    if abs(wider - 1.0) < _ASPECT_EPS:
        return proj
    scale = np.diag([min(1.0 / wider, 1.0), min(wider, 1.0), 1.0, 1.0])
    return scale @ proj


def _projection_from_fields(camera: Mapping[str, Any], aspect: float) -> NDArray[np.float64]:
    fov_raw = camera.get("fov")
    height_raw = camera.get("height")
    if fov_raw is not None and height_raw is not None:
        message = "camera cannot specify both 'fov' and 'height'"
        raise ValueError(message)
    near_raw, far_raw = camera.get("near"), camera.get("far")
    if height_raw is not None:
        height_m = _positive("camera['height']", height_raw)
        near = -_ORTHO_REACH_M if near_raw is None else _finite("camera['near']", near_raw)
        far = _ORTHO_REACH_M if far_raw is None else _finite("camera['far']", far_raw)
        return _ortho_proj(height_m, aspect, near, far)
    fov = _DEFAULT_FOV_DEG if fov_raw is None else _positive("camera['fov']", fov_raw)
    near = _DEFAULT_NEAR_M if near_raw is None else _positive("camera['near']", near_raw)
    far_persp: float | None = None if far_raw is None else _positive("camera['far']", far_raw)
    return _perspective_proj(fov, aspect, near, far_persp)


def _matrices_from_pose(
    camera: Mapping[str, Any], size: tuple[int, int]
) -> tuple[NDArray[np.float64], NDArray[np.float64], Any]:
    eye = _as_vec("camera['position']", camera["position"], _VEC3)
    look_at = camera.get("look_at")
    direction = camera.get("direction")
    if look_at is not None and direction is not None:
        message = "camera cannot specify both 'look_at' and 'direction' alongside 'position'"
        raise ValueError(message)
    dir_up: NDArray[np.float64] | None = None
    if look_at is not None:
        forward = _as_vec("camera['look_at']", look_at, _VEC3) - eye
    elif direction is not None:
        toward, dir_up = _direction_frame(direction)
        forward = -toward
    else:
        message = "camera with 'position' requires 'look_at' or 'direction'"
        raise ValueError(message)
    up_raw = camera.get("up")
    if up_raw is not None:
        up = _as_vec("camera['up']", up_raw, _VEC3)
    elif dir_up is not None:
        up = dir_up
    else:
        up = _level_up(forward / max(float(np.linalg.norm(forward)), _SINGULAR))
    view = _look_to(eye, forward, up)
    raw_aspect = camera.get("aspect")
    cam_aspect = size[0] / size[1] if raw_aspect is None else _positive("camera['aspect']", raw_aspect)
    proj = _projection_from_fields(camera, cam_aspect)
    parallel = bool(proj[3, 2] == 0.0)
    if camera.get("offset") is not None:
        proj = _apply_offset(proj, camera["offset"], parallel=parallel)
    if camera.get("crop") is not None:
        proj, cam_aspect = _apply_crop(proj, camera["crop"], cam_aspect)
    return view, _fill_aspect(proj, cam_aspect, size), look_at


def _resolve_camera(
    camera: Mapping[str, Any], size: tuple[int, int]
) -> tuple[NDArray[np.float64], NDArray[np.float64], Any]:
    width, height = int(size[0]), int(size[1])
    if width < 1 or height < 1:
        message = f"size must have positive dimensions, got {size!r}"
        raise ValueError(message)
    if camera.get("view") is not None and camera.get("projection") is not None:
        _check_camera_keys(camera, _MATRIX_CAMERA_KEYS, "view/projection")
        view = _as_mat4("camera['view']", camera["view"])
        proj = _as_mat4("camera['projection']", camera["projection"])
        parallel = bool(proj[3, 2] == 0.0)
        raw_aspect = camera.get("aspect")
        cam_aspect = _inferred_aspect(proj) if raw_aspect is None else _positive("camera['aspect']", raw_aspect)
        if camera.get("offset") is not None:
            proj = _apply_offset(proj, camera["offset"], parallel=parallel)
        if camera.get("crop") is not None:
            proj, cam_aspect = _apply_crop(proj, camera["crop"], cam_aspect)
        return view, _fill_aspect(proj, cam_aspect, (width, height)), camera.get("look_at")
    if camera.get("position") is not None:
        _check_camera_keys(camera, _POSE_CAMERA_KEYS, "position")
        return _matrices_from_pose(camera, (width, height))
    message = "camera must contain 'view' and 'projection', or 'position' with 'look_at'/'direction'"
    raise ValueError(message)


class CameraPlane:
    """Camera projection, unprojection, rays, and the millimetre plane through `look_at`."""

    def __init__(self, camera: Mapping[str, Any], size: tuple[int, int]) -> None:
        self.size = (int(size[0]), int(size[1]))
        self.view, self.projection, self.look_at = _resolve_camera(camera, self.size)
        self.matrix = self.projection @ self.view
        self.parallel = bool(self.projection[3, 2] == 0.0)
        self.right, self.up, backward = self.view[:3, :3]
        self.forward = -backward
        self.eye = -(self.view[:3, :3].T @ self.view[:3, 3])

    def pixels(self, points: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Pixel positions of world points from the top left, and their depth along the view as `Picture` has it."""
        pts = np.asarray(points, dtype=np.float64)
        clip = pts @ self.matrix[:, :3].T + self.matrix[:, 3]
        seen = clip[..., :2] / clip[..., 3:]
        depth = -(pts @ self.view[2, :3] + self.view[2, 3])
        return (seen * [0.5, -0.5] + 0.5) * self.size, depth

    def unproject(self, pixels: ArrayLike, depth: ArrayLike) -> NDArray[np.float64]:
        """World points shown at `(x, y)` pixel positions and depths along the forward axis."""
        px = np.asarray(pixels, dtype=np.float64)
        d = np.asarray(depth, dtype=np.float64)
        px_b, d_b = np.broadcast_arrays(px, d[..., None])
        shape = px_b.shape[:-1]
        flat_px = px_b.reshape(-1, 2)
        flat_d = d_b[..., 0].reshape(-1)
        width, height = float(self.size[0]), float(self.size[1])
        seen = np.column_stack((2.0 * flat_px[:, 0] / width - 1.0, 1.0 - 2.0 * flat_px[:, 1] / height))
        # Solve the 2x2 view-space (vx, vy) system at each pixel's depth, matching `kata_view::Camera::unproject`.
        p = self.projection
        col0 = p[:2, 0][None, :] - seen * p[3, 0]
        col1 = p[:2, 1][None, :] - seen * p[3, 1]
        along = p[:2, 2][None, :] - seen * p[3, 2]
        at = p[:2, 3][None, :] - seen * p[3, 3]
        rhs = along * flat_d[:, None] - at
        det = col0[:, 0] * col1[:, 1] - col0[:, 1] * col1[:, 0]
        vx = (col1[:, 1] * rhs[:, 0] - col1[:, 0] * rhs[:, 1]) / det
        vy = (-col0[:, 1] * rhs[:, 0] + col0[:, 0] * rhs[:, 1]) / det
        world = self.eye + vx[:, None] * self.right + vy[:, None] * self.up + flat_d[:, None] * self.forward
        out: NDArray[np.float64] = world.reshape(*shape, 3)
        return out

    def pixel_rays(self, pixels: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Origin and unit forward-pointing direction for rays through `(x, y)` pixel positions."""
        px = np.asarray(pixels, dtype=np.float64)
        start = self.unproject(px, 0.0)
        delta = self.unproject(px, 1.0) - start
        direction = delta / np.linalg.norm(delta, axis=-1, keepdims=True)
        return start, direction

    @cached_property
    def origin(self) -> NDArray[np.float64]:
        """The point of the plane that is 0 right and 0 up."""
        if self.look_at is None:
            message = "millimetres are read in the plane through look_at, and this camera has none; add look_at to it"
            raise ValueError(message)
        nearest: NDArray[np.float64] = self.forward * (np.asarray(self.look_at, dtype=np.float64) @ self.forward)
        return nearest

    def places(self, mm: NDArray[np.float64]) -> NDArray[np.float64]:
        """World points of the plane at `(right, up)` millimetres."""
        places: NDArray[np.float64] = self.origin + mm / MM_PER_M @ np.stack((self.right, self.up))
        return places

    def nearest(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """The points of the near plane that cover these in the picture."""
        clip = np.c_[points, np.ones(len(points))] @ self.matrix.T
        near = np.c_[clip[:, :2] / clip[:, 3:], np.zeros(len(points)), np.ones(len(points))]
        near = near @ np.linalg.inv(self.matrix).T
        places: NDArray[np.float64] = near[:, :3] / near[:, 3:]
        return places

    def rays(self, mm: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """A point and the unit direction away from the viewer of the ray through each place of the plane."""
        places = self.places(mm)
        start = self.nearest(places)
        ray = places - start
        ray *= np.where((ray @ self.forward)[:, None] < 0, -1, 1) / np.linalg.norm(ray, axis=1, keepdims=True)
        return start, ray

    def pixel_m(self, depth: NDArray[np.float64]) -> NDArray[np.float64]:
        """The side of a pixel at these depths, in metres."""
        spread = abs(np.linalg.det(self.projection[:2, :2])) * self.size[0] * self.size[1]
        return (1 if self.parallel else depth) * np.full(len(depth), 2 / np.sqrt(spread))

    @cached_property
    def to_pixels(self) -> NDArray[np.float64]:
        """The rows `right`, `up` and `1` that turn millimetres into pixel positions."""
        corners = self.pixels(self.places(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])))[0]
        return np.stack((corners[1] - corners[0], corners[2] - corners[0], corners[0]))

    @cached_property
    def pixel_mm(self) -> float:
        """The side of a pixel in the plane, in millimetres; the longer one where they differ."""
        return 1 / float(np.linalg.norm(self.to_pixels[:2], axis=1).min())

    @cached_property
    def grid_mm(self) -> float:
        """The side of a cell of the grid."""
        least = _GRID_PX * self.pixel_mm
        tens = 10.0 ** np.floor(np.log10(least))
        return float(next(tens * step for step in _GRID_STEPS if tens * step >= least))

    def axis(self, direction: NDArray[np.float64]) -> str:
        """A direction in terms of the world axes, such as `x`, `-z` or `0.71x-0.71z`."""
        named = [(value, axis) for value, axis in zip(direction, _AXES, strict=True) if abs(value) > _AXIS_EPS]
        if len(named) == 1:
            return ("-" if named[0][0] < 0 else "") + named[0][1]
        return "".join(f"{value:+.2f}{axis}" for value, axis in named).removeprefix("+")


def _ortho_homography(ref_plane: CameraPlane, dst_plane: CameraPlane) -> NDArray[np.float64]:
    d_ref = ref_plane.pixel_rays([[0.5 * ref_plane.size[0], 0.5 * ref_plane.size[1]]])[1][0]
    d_dst = dst_plane.pixel_rays([[0.5 * dst_plane.size[0], 0.5 * dst_plane.size[1]]])[1][0]
    angle_deg = math.degrees(math.acos(float(np.clip(np.dot(d_ref, d_dst), -1.0, 1.0))))
    if angle_deg > ORTHO_ANGLE_TOL_DEG:
        message = (
            f"backdrop camera viewing direction differs from the render camera by {angle_deg:.2f} deg "
            f"(limit {ORTHO_ANGLE_TOL_DEG:g} deg); match azimuth and elevation to warp the backdrop"
        )
        raise ValueError(message)
    anchor = dst_plane.look_at if dst_plane.look_at is not None else ref_plane.look_at
    depth_0 = (
        float(np.dot(np.asarray(anchor, dtype=np.float64) - dst_plane.eye, dst_plane.forward))
        if anchor is not None
        else 0.0
    )
    w_dst, h_dst = float(dst_plane.size[0]), float(dst_plane.size[1])
    samples = np.array([[0.0, 0.0], [w_dst, 0.0], [0.0, h_dst]], dtype=np.float64)
    ref_px, _ = ref_plane.pixels(dst_plane.unproject(samples, depth_0))
    origin = ref_px[0]
    dx = (ref_px[1] - origin) / w_dst
    dy = (ref_px[2] - origin) / h_dst
    return np.array(
        [[dx[0], dy[0], origin[0]], [dx[1], dy[1], origin[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _perspective_homography(ref_plane: CameraPlane, dst_plane: CameraPlane) -> NDArray[np.float64]:
    eye_dist = float(np.linalg.norm(ref_plane.eye - dst_plane.eye))
    if eye_dist > PERSPECTIVE_EYE_TOL_M:
        message = (
            f"backdrop perspective camera eye differs from the render camera eye by {eye_dist * MM_PER_M:.2f} mm "
            f"(limit {PERSPECTIVE_EYE_TOL_M * MM_PER_M:g} mm); keep the same camera position to warp the backdrop"
        )
        raise ValueError(message)
    k_ref = ref_plane.projection[[0, 1, 3], :3] @ ref_plane.view[:3, :3]
    k_dst = dst_plane.projection[[0, 1, 3], :3] @ dst_plane.view[:3, :3]
    if float(k_ref[2] @ ref_plane.forward) < 0.0:
        k_ref = -k_ref
    if float(k_dst[2] @ dst_plane.forward) < 0.0:
        k_dst = -k_dst
    m_ndc = k_ref @ np.linalg.inv(k_dst)
    w_dst, h_dst = float(dst_plane.size[0]), float(dst_plane.size[1])
    w_ref, h_ref = float(ref_plane.size[0]), float(ref_plane.size[1])
    dst_px_to_ndc = np.array([[2.0 / w_dst, 0.0, -1.0], [0.0, -2.0 / h_dst, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ref_ndc_to_px = np.array(
        [[0.5 * w_ref, 0.0, 0.5 * w_ref], [0.0, -0.5 * h_ref, 0.5 * h_ref], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    out: NDArray[np.float64] = ref_ndc_to_px @ m_ndc @ dst_px_to_ndc
    return out


def same_bundle_homography(ref_plane: CameraPlane, dst_plane: CameraPlane) -> NDArray[np.float64]:
    """Exact 3x3 homography mapping destination pixel `(x, y, 1)` to reference pixel `(x, y, 1)`."""
    if ref_plane.parallel != dst_plane.parallel:
        ref_kind = "orthographic" if ref_plane.parallel else "perspective"
        dst_kind = "orthographic" if dst_plane.parallel else "perspective"
        message = (
            f"backdrop camera is {ref_kind} while the render camera is {dst_kind}; "
            "use matching projection types to warp the backdrop"
        )
        raise ValueError(message)
    if ref_plane.parallel:
        return _ortho_homography(ref_plane, dst_plane)
    return _perspective_homography(ref_plane, dst_plane)


def warp_image(
    image: NDArray[np.uint8],
    homography: NDArray[np.float64],
    size: tuple[int, int],
    *,
    fill: ArrayLike = (0, 0, 0),
) -> NDArray[np.uint8]:
    """Bilinearly resample an RGB `uint8` image into `(width, height)` via `homography` (`dst_px -> ref_px`)."""
    width, height = int(size[0]), int(size[1])
    ref_h, ref_w = image.shape[:2]
    xs = np.arange(width, dtype=np.float64) + 0.5
    ys = np.arange(height, dtype=np.float64) + 0.5
    u = homography[0, 0] * xs[None, :] + homography[0, 1] * ys[:, None] + homography[0, 2]
    v = homography[1, 0] * xs[None, :] + homography[1, 1] * ys[:, None] + homography[1, 2]
    w = homography[2, 0] * xs[None, :] + homography[2, 1] * ys[:, None] + homography[2, 2]
    ahead = w > _W_EPS
    inv_w = np.where(ahead, 1.0 / np.where(ahead, w, 1.0), 0.0)
    rx = u * inv_w
    ry = v * inv_w
    inside = ahead & (rx >= 0.0) & (rx <= float(ref_w)) & (ry >= 0.0) & (ry <= float(ref_h))

    sx = np.clip(rx - 0.5, 0.0, float(ref_w - 1))
    sy = np.clip(ry - 0.5, 0.0, float(ref_h - 1))
    x0 = np.floor(sx).astype(np.intp)
    y0 = np.floor(sy).astype(np.intp)
    x1 = np.minimum(x0 + 1, ref_w - 1)
    y1 = np.minimum(y0 + 1, ref_h - 1)
    fx = (sx - x0).astype(np.float32)[..., None]
    fy = (sy - y0).astype(np.float32)[..., None]

    src = image.astype(np.float32)
    top = src[y0, x0] * (1.0 - fx) + src[y0, x1] * fx
    bot = src[y1, x0] * (1.0 - fx) + src[y1, x1] * fx
    sampled = np.rint(top * (1.0 - fy) + bot * fy).astype(np.uint8)
    fill_rgb = np.asarray(fill, dtype=np.uint8).reshape(1, 1, 3)
    return np.ascontiguousarray(np.where(inside[..., None], sampled, fill_rgb))


def resize_image(image: NDArray[np.uint8], size: tuple[int, int]) -> NDArray[np.uint8]:
    """Resize an RGB `uint8` image to `(width, height)` with centered bilinear sampling."""
    width, height = int(size[0]), int(size[1])
    ref_h, ref_w = image.shape[:2]
    if (width, height) == (ref_w, ref_h):
        return np.ascontiguousarray(image)
    scale = np.diag([ref_w / float(width), ref_h / float(height), 1.0])
    return warp_image(image, scale, (width, height))


__all__ = [
    "MM_PER_M",
    "ORTHO_ANGLE_TOL_DEG",
    "PERSPECTIVE_EYE_TOL_M",
    "CameraPlane",
    "resize_image",
    "same_bundle_homography",
    "warp_image",
]
