"""Pure-NumPy camera projection, unprojection, rays, and same-bundle image warping."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

MM_PER_M = 1000.0
# A transverse error grows at most two and a half times in depth above this angle.
MIN_TRIANGULATION_DEG = 25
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
_RIGID = 1e-5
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


def _reject_booleans(name: str, value: Any) -> None:
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            message = f"{name} must contain finite numbers, got bool"
            raise TypeError(message)
        if value.dtype == object:
            for item in value.flat:
                _reject_booleans(name, item)
        return
    if isinstance(value, bool | np.bool_):
        message = f"{name} must contain finite numbers, got bool"
        raise TypeError(message)
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        for item in value:
            _reject_booleans(name, item)


def finite_vector(name: str, value: Any, length: int) -> NDArray[np.float64]:
    _reject_booleans(name, value)
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (length,) or not bool(np.isfinite(arr).all()):
        message = f"{name} must be a finite {length}-element vector, got shape {arr.shape}"
        raise ValueError(message)
    return arr


def _unit_rows(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, lengths, out=np.zeros_like(rows), where=lengths > 0)


def _as_mat4(name: str, value: Any) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != _MAT4 or not bool(np.isfinite(arr).all()):
        message = f"{name} must be a finite 4x4 matrix, got shape {arr.shape}"
        raise ValueError(message)
    if abs(np.linalg.det(_unit_rows(arr))) <= _SINGULAR:
        message = f"{name} is singular, supply four independent rows"
        raise ValueError(message)
    return arr


def finite_number(name: str, value: Any) -> float:
    if isinstance(value, bool | np.bool_ | np.timedelta64) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        message = f"{name} must be a finite number, got {type(value).__name__}"
        raise TypeError(message)
    out = float(value)
    if not math.isfinite(out):
        message = f"{name} must be finite, got {value!r}"
        raise ValueError(message)
    return out


def positive_number(name: str, value: Any) -> float:
    out = finite_number(name, value)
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


def _direction_frame(
    given: Any, label: str = "camera['direction']"
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    arr = np.asarray(given, dtype=np.float64)
    if arr.ndim != 1 or not bool(np.isfinite(arr).all()):
        message = f"{label} must be [yaw, pitch] in degrees or a nonzero [x, y, z] vector"
        raise ValueError(message)
    if len(arr) == _VEC2:
        yaw_deg, pitch_deg = float(arr[0]), float(arr[1])
        if not (-_MAX_PITCH_DEG <= pitch_deg <= _MAX_PITCH_DEG):
            message = f"{label} pitch must be within -90..90 degrees, got {pitch_deg!r}"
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
    message = f"{label} must be [yaw, pitch] in degrees or a nonzero [x, y, z] vector"
    raise ValueError(message)


@dataclass(frozen=True)
class ViewFrame:
    """Right-handed orthonormal view frame `(right, up, out)` and optional perspective projection."""

    right: NDArray[np.float64]
    up: NDArray[np.float64]
    out: NDArray[np.float64]
    eye: NDArray[np.float64] | None = None
    plane_depth: float | None = None

    @property
    def parallel(self) -> bool:
        return self.eye is None

    @property
    def basis(self) -> NDArray[np.float64]:
        """3x3 SO(3) matrix whose rows are `[right, up, out]`."""
        return np.stack((self.right, self.up, self.out))

    def to_local(self, points: ArrayLike) -> NDArray[np.float64]:
        """Rotate world points `(..., 3)` into view coordinates `(right, up, out)`."""
        return np.asarray(np.asarray(points, dtype=np.float64) @ self.basis.T, dtype=np.float64)

    def to_world(self, points: ArrayLike) -> NDArray[np.float64]:
        """Rotate view coordinates `(..., 3)` back to world space."""
        return np.asarray(np.asarray(points, dtype=np.float64) @ self.basis, dtype=np.float64)


def view_frame(camera: Mapping[str, Any] | Sequence[float] | NDArray[Any] | None) -> ViewFrame:
    """Resolve a render camera (`None`, `[yaw, pitch]`, `[x, y, z]`, or camera dict) into a `ViewFrame`."""
    if camera is None:
        return ViewFrame(
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        )
    if isinstance(camera, Mapping):
        plane = CameraPlane(camera, (1, 1))
        eye = None if plane.parallel else plane.eye
        depth = None
        if not plane.parallel and plane.look_at is not None:
            look = finite_vector("camera['look_at']", plane.look_at, _VEC3)
            depth = float(np.dot(look - plane.eye, plane.forward))
            if depth <= _SINGULAR:
                message = "camera look_at must lie in front of camera position"
                raise ValueError(message)
        return ViewFrame(plane.right, plane.up, -plane.forward, eye=eye, plane_depth=depth)
    if isinstance(camera, str | bytes | bytearray):
        message = "camera must be [yaw, pitch] in degrees, a nonzero [x, y, z] vector, or a camera dict"
        raise TypeError(message)
    _reject_booleans("camera", camera)
    toward, dir_up = _direction_frame(camera, label="camera")
    forward = -toward
    up_hint = _level_up(forward) if dir_up is None else dir_up
    view = _look_to(np.zeros(_VEC3, dtype=np.float64), forward, up_hint)
    return ViewFrame(view[0, :3], view[1, :3], view[2, :3])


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
    ox, oy = finite_vector("camera['offset']", offset, _VEC2)
    out = proj.copy()
    if parallel:
        out[0, 3] = ox
        out[1, 3] = oy
    else:
        out[0, 2] = -ox
        out[1, 2] = -oy
    return out


def _apply_crop(proj: NDArray[np.float64], crop: Any, aspect: float) -> tuple[NDArray[np.float64], float]:
    cx, cy, cw, ch = finite_vector("camera['crop']", crop, _CROP_LEN)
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
        height_m = positive_number("camera['height']", height_raw)
        near = -_ORTHO_REACH_M if near_raw is None else finite_number("camera['near']", near_raw)
        far = _ORTHO_REACH_M if far_raw is None else finite_number("camera['far']", far_raw)
        return _ortho_proj(height_m, aspect, near, far)
    fov = _DEFAULT_FOV_DEG if fov_raw is None else positive_number("camera['fov']", fov_raw)
    near = _DEFAULT_NEAR_M if near_raw is None else positive_number("camera['near']", near_raw)
    far_persp: float | None = None if far_raw is None else positive_number("camera['far']", far_raw)
    return _perspective_proj(fov, aspect, near, far_persp)


def _matrices_from_pose(
    camera: Mapping[str, Any], size: tuple[int, int]
) -> tuple[NDArray[np.float64], NDArray[np.float64], Any]:
    eye = finite_vector("camera['position']", camera["position"], _VEC3)
    look_at = camera.get("look_at")
    direction = camera.get("direction")
    if look_at is not None and direction is not None:
        message = "camera cannot specify both 'look_at' and 'direction' alongside 'position'"
        raise ValueError(message)
    dir_up: NDArray[np.float64] | None = None
    if look_at is not None:
        forward = finite_vector("camera['look_at']", look_at, _VEC3) - eye
    elif direction is not None:
        toward, dir_up = _direction_frame(direction)
        forward = -toward
    else:
        message = "camera with 'position' requires 'look_at' or 'direction'"
        raise ValueError(message)
    up_raw = camera.get("up")
    if up_raw is not None:
        up = finite_vector("camera['up']", up_raw, _VEC3)
    elif dir_up is not None:
        up = dir_up
    else:
        up = _level_up(forward / max(float(np.linalg.norm(forward)), _SINGULAR))
    view = _look_to(eye, forward, up)
    raw_aspect = camera.get("aspect")
    cam_aspect = size[0] / size[1] if raw_aspect is None else positive_number("camera['aspect']", raw_aspect)
    proj = _projection_from_fields(camera, cam_aspect)
    parallel = bool(proj[3, 2] == 0.0)
    if camera.get("offset") is not None:
        proj = _apply_offset(proj, camera["offset"], parallel=parallel)
    if camera.get("crop") is not None:
        proj, cam_aspect = _apply_crop(proj, camera["crop"], cam_aspect)
    return view, _fill_aspect(proj, cam_aspect, size), look_at


def _split_projection(matrix: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Resolve the combined camera in the same frame as kata_view::Camera::split."""
    axes = _unit_rows(matrix[:, :3])
    middle = np.cross(axes[0], axes[1])
    if np.linalg.norm(middle) < _SINGULAR:
        message = "camera image centre is at infinity"
        raise ValueError(message)
    spread = float(np.linalg.norm(matrix[3, :3]))
    row_scale = float(np.linalg.norm(matrix[3]))
    spreads = spread > _SINGULAR * row_scale
    perspective = spreads and abs(middle @ axes[3]) > _RIGID
    rows = matrix[[0, 1, 3 if perspective else 2]]
    try:
        eye = np.linalg.solve(rows[:, :3], -rows[:, 3])
    except np.linalg.LinAlgError as exc:
        message = "camera matrix is singular, use a projection with a finite image centre"
        raise ValueError(message) from exc
    scale = spread if perspective else float(matrix[3, :3] @ eye + matrix[3, 3])
    if abs(scale) <= _SINGULAR * row_scale:
        message = "camera image centre is at infinity"
        raise ValueError(message)
    forward = axes[3] if perspective else middle * np.sign((axes[2] @ middle) * scale)
    view = _look_to(eye, forward, axes[1] * np.sign(scale))
    proj = matrix @ np.linalg.inv(view) / scale
    proj[1, 0] = 0.0
    if perspective:
        proj[:2, 3] = 0.0
        proj[3] = [0.0, 0.0, -1.0, 0.0]
    else:
        proj[:2, 2] = 0.0
        if not spreads:
            proj[3, :2] = 0.0
        proj[3, 2:] = [0.0, 1.0]
    return view, proj


def _rigid_view(view: NDArray[np.float64]) -> bool:
    if not np.array_equal(view[3], [0.0, 0.0, 0.0, 1.0]):
        message = "the last row of camera['view'] must be [0, 0, 0, 1], check the matrix orientation"
        raise ValueError(message)
    turn = view[:3, :3]
    return np.allclose(turn @ turn.T, np.eye(_VEC3), rtol=0, atol=_RIGID) and float(np.linalg.det(turn)) > 0


def _matrix_camera(
    view: NDArray[np.float64], proj: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Normalize homogeneous scale before offsets and crops touch the lens coefficients."""
    # Unprojection uses the transpose as the inverse of the view rotation.
    if not _rigid_view(view):
        return _split_projection(proj @ view)
    x, y, z, w = proj[3]
    if z < 0 and w == x == y == 0 and not proj[:2, 3].any():
        return view, proj / -z
    if z == 0 and w > 0 and (x == y == 0 or not proj[:2, 2].any()):
        # The parallel sight line must gain clip depth as it travels along view-space -Z.
        axes = _unit_rows(proj[:3, :3])
        ray = np.cross(axes[0], axes[1])
        if (axes[2] @ ray) * ray[2] < 0:
            return view, proj / w
    return _split_projection(proj @ view)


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
        view, proj = _matrix_camera(view, _as_mat4("camera['projection']", camera["projection"]))
        parallel = bool(proj[3, 2] == 0.0)
        raw_aspect = camera.get("aspect")
        cam_aspect = _inferred_aspect(proj) if raw_aspect is None else positive_number("camera['aspect']", raw_aspect)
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


def closest_sight_lines(
    one: tuple[NDArray[np.float64], NDArray[np.float64]], other: tuple[NDArray[np.float64], NDArray[np.float64]]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Midpoints, separations in metres and acute angles in degrees for corresponding unit sight lines."""
    (a, u), (b, v) = one, other
    if not (a.shape == u.shape == b.shape == v.shape) or a.shape[-1:] != (_VEC3,):
        message = "sight lines need matching origin and direction arrays with three coordinates per ray"
        raise ValueError(message)
    across = np.cross(u, v)
    sine = np.linalg.norm(across, axis=-1)
    parallel = sine <= _SINGULAR
    square = np.where(parallel, 1.0, sine**2)
    delta = b - a
    t = (np.cross(delta, v) * across).sum(axis=-1) / square
    s = (np.cross(delta, u) * across).sum(axis=-1) / square
    # Parallel lines have no unique midpoint. Project one origin onto the other line to measure the gap.
    first = a + u * np.where(parallel, (delta * u).sum(axis=-1), t)[..., None]
    second = b + v * np.where(parallel, 0.0, s)[..., None]
    return (first + second) / 2, np.linalg.norm(first - second, axis=-1), np.degrees(np.arcsin(np.minimum(sine, 1.0)))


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
        if (det == 0.0).any():
            message = "camera projection is singular at a requested pixel, which has no finite ray"
            raise ValueError(message)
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
    def center_ray(self) -> NDArray[np.float64]:
        """Unit direction through the image centre, shared by all pixels of a parallel camera."""
        return self.pixel_rays(np.asarray(self.size) / 2)[1]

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

    def rays(
        self, mm: NDArray[np.float64], *, from_near: bool = True
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Grid rays starting on the near plane for picking or at depth zero for triangulation."""
        places = self.places(mm)
        with np.errstate(divide="raise", invalid="raise"):
            try:
                pixels, _ = self.pixels(places)
            except FloatingPointError as exc:
                message = "a grid location projects to infinity, check the camera and look_at plane"
                raise ValueError(message) from exc
        origins, direction = self.pixel_rays(pixels)
        return (self.nearest(places) if from_near else origins), direction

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


def _parallel_maps(ref_plane: CameraPlane, dst_plane: CameraPlane) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    d_ref, d_dst = ref_plane.center_ray, dst_plane.center_ray
    angle_deg = math.degrees(math.acos(float(np.clip(np.dot(d_ref, d_dst), -1.0, 1.0))))
    if angle_deg > ORTHO_ANGLE_TOL_DEG:
        message = (
            f"backdrop camera viewing direction differs from the render camera by {angle_deg:.2f} deg "
            f"(limit {ORTHO_ANGLE_TOL_DEG:g} deg); match azimuth and elevation to warp the backdrop"
        )
        raise ValueError(message)
    anchor = dst_plane.look_at if dst_plane.look_at is not None else ref_plane.look_at
    origin = dst_plane.eye if anchor is None else anchor
    # Parallel rays share a transverse plane, but clip w can still vary across it.
    basis = np.column_stack((dst_plane.right, dst_plane.up, origin))
    plane = np.vstack((basis, [0.0, 0.0, 1.0]))
    return ref_plane.matrix[[0, 1, 3]] @ plane, dst_plane.matrix[[0, 1, 3]] @ plane


def _perspective_maps(
    ref_plane: CameraPlane, dst_plane: CameraPlane
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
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
    return k_ref, k_dst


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
    maps = _parallel_maps if ref_plane.parallel else _perspective_maps
    k_ref, k_dst = maps(ref_plane, dst_plane)
    m_ndc = k_ref @ np.linalg.inv(k_dst)
    w_dst, h_dst = dst_plane.size
    w_ref, h_ref = ref_plane.size
    dst_px_to_ndc = np.array([[2.0 / w_dst, 0.0, -1.0], [0.0, -2.0 / h_dst, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ref_ndc_to_px = np.array(
        [[0.5 * w_ref, 0.0, 0.5 * w_ref], [0.0, -0.5 * h_ref, 0.5 * h_ref], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    out: NDArray[np.float64] = ref_ndc_to_px @ m_ndc @ dst_px_to_ndc
    return out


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


_MIN_PNP_ANCHORS_KNOWN_FOV = 4
_MIN_PNP_ANCHORS_FREE_FOV = 6
_PNP_MAX_ITERS = 60
_PNP_COPLANAR_RATIO = 1e-5
_PNP_MIN_FOV_DEG = 1.0
_PNP_MAX_FOV_DEG = 175.0
_PNP_DEPTH_EPS = 1e-6
_PNP_STEP_EPS = 1e-12
_PNP_REL_ERR_EPS = 1e-14


def _rodrigues(rotvec: NDArray[np.float64]) -> NDArray[np.float64]:
    theta = float(np.linalg.norm(rotvec))
    if theta < _SINGULAR:
        wx, wy, wz = rotvec
        return np.array(
            [[1.0, -wz, wy], [wz, 1.0, -wx], [-wy, wx, 1.0]],
            dtype=np.float64,
        )
    k = rotvec / theta
    kx, ky, kz = k
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * skew + (1.0 - math.cos(theta)) * (skew @ skew)


def _nearest_rotation(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    u, _, vt = np.linalg.svd(mat)
    rot = u @ vt
    if float(np.linalg.det(rot)) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot


def _project_cv(
    rot: NDArray[np.float64],
    trans: NDArray[np.float64],
    focal: float,
    principal: tuple[float, float],
    world: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    cam = world @ rot.T + trans[None, :]
    z = cam[:, 2]
    inv_z = 1.0 / np.where(np.abs(z) > _PNP_DEPTH_EPS, z, _PNP_DEPTH_EPS)
    cx, cy = principal
    pred = np.column_stack((focal * cam[:, 0] * inv_z + cx, focal * cam[:, 1] * inv_z + cy))
    return pred, z


def _dlt_projection_matrix(
    pixels: NDArray[np.float64],
    world: NDArray[np.float64],
    principal: tuple[float, float],
    size: tuple[int, int],
) -> NDArray[np.float64] | None:
    w_mean = world.mean(axis=0)
    w_shift = world - w_mean
    w_scale = float(np.mean(np.linalg.norm(w_shift, axis=1)))
    if w_scale <= _SINGULAR:
        return None
    s_w = math.sqrt(3.0) / w_scale
    t_w = np.eye(4, dtype=np.float64)
    t_w[:3, :3] *= s_w
    t_w[:3, 3] = -s_w * w_mean

    cx, cy = principal
    s_p = 2.0 / float(max(size))
    t_p = np.array([[s_p, 0.0, -s_p * cx], [0.0, s_p, -s_p * cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    n = len(world)
    w_homogeneous = np.column_stack((w_shift * s_w, np.ones(n, dtype=np.float64)))
    px_norm = np.column_stack(((pixels[:, 0] - cx) * s_p, (pixels[:, 1] - cy) * s_p))
    a = np.zeros((2 * n, 12), dtype=np.float64)
    a[0::2, 0:4] = w_homogeneous
    a[0::2, 8:12] = -px_norm[:, 0:1] * w_homogeneous
    a[1::2, 4:8] = w_homogeneous
    a[1::2, 8:12] = -px_norm[:, 1:2] * w_homogeneous

    _, _, vt = np.linalg.svd(a)
    p_mat = np.linalg.inv(t_p) @ vt[-1].reshape(3, 4) @ t_w
    shift = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    out: NDArray[np.float64] = shift @ p_mat
    return out


def _init_dlt(
    pixels: NDArray[np.float64],
    world: NDArray[np.float64],
    focal_hint: float | None,
    principal: tuple[float, float],
    size: tuple[int, int],
) -> list[tuple[NDArray[np.float64], NDArray[np.float64], float]]:
    p_centered = _dlt_projection_matrix(pixels, world, principal, size)
    if p_centered is None:
        return []
    row2_norm = float(np.linalg.norm(p_centered[2, :3]))
    if row2_norm <= _SINGULAR:
        return []
    if focal_hint is None:
        r0 = float(np.linalg.norm(p_centered[0, :3]))
        r1 = float(np.linalg.norm(p_centered[1, :3]))
        f_min = size[1] / (2.0 * math.tan(math.radians(_PNP_MAX_FOV_DEG) * 0.5))
        f_max = size[1] / (2.0 * math.tan(math.radians(_PNP_MIN_FOV_DEG) * 0.5))
        focal = float(np.clip(0.5 * (r0 + r1) / row2_norm, f_min, f_max))
    else:
        focal = focal_hint
    rt = np.diag([1.0 / focal, 1.0 / focal, 1.0]) @ p_centered
    if float(np.linalg.det(rt[:, :3])) < 0.0:
        rt = -rt
    u, s, vt_r = np.linalg.svd(rt[:, :3])
    rot = u @ vt_r
    if float(np.linalg.det(rot)) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt_r
    scale = float(np.mean(s))
    if scale <= _SINGULAR:
        return []
    trans = rt[:, 3] / scale
    if float(np.median((world @ rot.T + trans[None, :])[:, 2])) < 0.0:
        rot = _nearest_rotation(-rt[:, :3])
        trans = -trans
    return [(rot, trans, focal)]


def _init_homography(
    pixels: NDArray[np.float64],
    world: NDArray[np.float64],
    focal: float,
    principal: tuple[float, float],
) -> list[tuple[NDArray[np.float64], NDArray[np.float64], float]]:
    w_mean = world.mean(axis=0)
    w_shift = world - w_mean
    _, _, vt = np.linalg.svd(w_shift, full_matrices=False)
    e1, e2 = vt[0], vt[1]
    e3 = np.cross(e1, e2)
    e3_norm = float(np.linalg.norm(e3))
    if e3_norm <= _SINGULAR:
        return []
    basis = np.vstack((e1, e2, e3 / e3_norm))
    plane_xy = w_shift @ basis[:2].T
    p_scale = float(np.mean(np.linalg.norm(plane_xy, axis=1)))
    if p_scale <= _SINGULAR:
        return []
    s_p = math.sqrt(2.0) / p_scale
    t_plane = np.array([[s_p, 0.0, 0.0], [0.0, s_p, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    uv = np.column_stack(((pixels[:, 0] - principal[0]) / focal, (pixels[:, 1] - principal[1]) / focal))
    uv_mean = uv.mean(axis=0)
    uv_scale = float(np.mean(np.linalg.norm(uv - uv_mean, axis=1)))
    if uv_scale <= _SINGULAR:
        return []
    s_u = math.sqrt(2.0) / uv_scale
    t_uv = np.array(
        [[s_u, 0.0, -s_u * uv_mean[0]], [0.0, s_u, -s_u * uv_mean[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    plane_norm = plane_xy * s_p
    un = (uv - uv_mean) * s_u
    n = len(world)
    a = np.zeros((2 * n, 9), dtype=np.float64)
    p_homogeneous = np.column_stack((plane_norm, np.ones(n, dtype=np.float64)))
    a[0::2, 0:3] = p_homogeneous
    a[0::2, 6:9] = -un[:, 0:1] * p_homogeneous
    a[1::2, 3:6] = p_homogeneous
    a[1::2, 6:9] = -un[:, 1:2] * p_homogeneous
    _, _, vt_h = np.linalg.svd(a)
    h_mat = np.linalg.inv(t_uv) @ vt_h[-1].reshape(3, 3) @ t_plane
    h0, h1, h2 = h_mat[:, 0], h_mat[:, 1], h_mat[:, 2]
    scale = 0.5 * (float(np.linalg.norm(h0)) + float(np.linalg.norm(h1)))
    if scale <= _SINGULAR:
        return []
    out: list[tuple[NDArray[np.float64], NDArray[np.float64], float]] = []
    for sign in (1.0, -1.0):
        r1 = sign * h0 / scale
        r2 = sign * h1 / scale
        r3 = np.cross(r1, r2)
        rot_plane = _nearest_rotation(np.column_stack((r1, r2, r3)))
        rot = rot_plane @ basis
        trans = (sign * h2 / scale) - rot @ w_mean
        if float(np.median((world @ rot.T + trans[None, :])[:, 2])) > 0.0:
            out.append((rot, trans, focal))
    return out


def _init_weak_perspective(
    pixels: NDArray[np.float64],
    world: NDArray[np.float64],
    focal: float,
    principal: tuple[float, float],
) -> list[tuple[NDArray[np.float64], NDArray[np.float64], float]]:
    w_mean = world.mean(axis=0)
    dw = world - w_mean
    uv = np.column_stack(((pixels[:, 0] - principal[0]) / focal, (pixels[:, 1] - principal[1]) / focal))
    uv_mean = uv.mean(axis=0)
    duv = uv - uv_mean
    sol, _, _, _ = np.linalg.lstsq(dw, duv, rcond=None)
    a_vec, b_vec = sol[:, 0], sol[:, 1]
    denom = float(np.linalg.norm(a_vec)) + float(np.linalg.norm(b_vec))
    if denom <= _SINGULAR:
        return []
    z0 = 2.0 / denom
    r1 = a_vec * z0
    r2 = b_vec * z0
    r3 = np.cross(r1, r2)
    out: list[tuple[NDArray[np.float64], NDArray[np.float64], float]] = []
    for r3_sign in (1.0, -1.0):
        rot = _nearest_rotation(np.vstack((r1, r2, r3 * r3_sign)))
        trans = np.array([uv_mean[0] * z0, uv_mean[1] * z0, z0], dtype=np.float64) - rot @ w_mean
        if float(np.min((world @ rot.T + trans[None, :])[:, 2])) > _PNP_DEPTH_EPS:
            out.append((rot, trans, focal))
    return out


def _pnp_jacobian(cam: NDArray[np.float64], focal: float, *, optimize_focal: bool) -> NDArray[np.float64]:
    n = len(cam)
    dof = 7 if optimize_focal else 6
    px, py, pz = cam[:, 0], cam[:, 1], cam[:, 2]
    inv_z = 1.0 / pz
    inv_z2 = inv_z * inv_z
    f_inv_z = focal * inv_z
    f_inv_z2 = focal * inv_z2

    jac = np.zeros((2 * n, dof), dtype=np.float64)
    # Left SE(3) perturbation dp = w x p + dt => d(px, py, pz)/dw = -[p]_x.
    jac[0::2, 0] = -f_inv_z2 * px * py
    jac[0::2, 1] = f_inv_z * pz + f_inv_z2 * px * px
    jac[0::2, 2] = -f_inv_z * py
    jac[0::2, 3] = f_inv_z
    jac[0::2, 5] = -f_inv_z2 * px

    jac[1::2, 0] = -f_inv_z * pz - f_inv_z2 * py * py
    jac[1::2, 1] = f_inv_z2 * px * py
    jac[1::2, 2] = f_inv_z * px
    jac[1::2, 4] = f_inv_z
    jac[1::2, 5] = -f_inv_z2 * py

    if optimize_focal:
        jac[0::2, 6] = focal * px * inv_z
        jac[1::2, 6] = focal * py * inv_z
    return jac


def _refine_pnp_lm(  # noqa: PLR0913
    rot: NDArray[np.float64],
    trans: NDArray[np.float64],
    focal: float,
    *,
    optimize_focal: bool,
    principal: tuple[float, float],
    world: NDArray[np.float64],
    pixels: NDArray[np.float64],
    focal_bounds: tuple[float, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    pred, z = _project_cv(rot, trans, focal, principal, world)
    if bool(np.any(z <= _PNP_DEPTH_EPS)):
        return rot, trans, focal, float("inf")
    res = (pred - pixels).reshape(-1)
    sse = float(res @ res)
    damping = 1e-3
    f_min, f_max = focal_bounds

    for _ in range(_PNP_MAX_ITERS):
        jac = _pnp_jacobian(world @ rot.T + trans[None, :], focal, optimize_focal=optimize_focal)
        jtj = jac.T @ jac
        diag = np.maximum(np.diag(jtj), 1e-6)
        try:
            step = -np.linalg.solve(jtj + np.diag(damping * diag), jac.T @ res)
        except np.linalg.LinAlgError:
            damping *= 10.0
            continue
        if float(np.linalg.norm(step)) < _PNP_STEP_EPS:
            break

        d_rot = _rodrigues(step[:3])
        cand_rot = d_rot @ rot
        cand_trans = d_rot @ trans + step[3:6]
        cand_focal = float(np.clip(focal * math.exp(float(step[6])), f_min, f_max)) if optimize_focal else focal
        cand_pred, cand_z = _project_cv(cand_rot, cand_trans, cand_focal, principal, world)
        if bool(np.any(cand_z <= _PNP_DEPTH_EPS)):
            damping *= 10.0
            continue
        cand_res = (cand_pred - pixels).reshape(-1)
        cand_sse = float(cand_res @ cand_res)
        if cand_sse < sse:
            rel_drop = (sse - cand_sse) / max(sse, 1.0)
            rot, trans, focal, res, sse = cand_rot, cand_trans, cand_focal, cand_res, cand_sse
            damping = max(damping * 0.3, 1e-9)
            if rel_drop < _PNP_REL_ERR_EPS:
                break
        else:
            damping = min(damping * 10.0, 1e9)
    return rot, trans, focal, sse


def _validate_pnp_size(size: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(size, Sequence) or isinstance(size, str | bytes) or len(size) != _VEC2:
        message = f"size must be a (width, height) pair of positive ints, got {size!r}"
        raise ValueError(message)
    for idx, dim in enumerate(size):
        if isinstance(dim, bool | np.bool_) or not isinstance(dim, int | np.integer):
            message = f"size[{idx}] must be an integer, got {type(dim).__name__}"
            raise TypeError(message)
    width, height = int(size[0]), int(size[1])
    if width < 1 or height < 1:
        message = f"size must have positive dimensions, got {size!r}"
        raise ValueError(message)
    return width, height


def _validate_pnp_fov(fov_deg: float | None) -> float | None:
    if fov_deg is None:
        return None
    fov = finite_number("fov_deg", fov_deg)
    if not (0.0 < fov < _MAX_FOV_DEG):
        message = f"fov_deg must be in (0, 180), got {fov_deg!r}"
        raise ValueError(message)
    return fov


def _validate_pnp_inputs(
    pixels: ArrayLike,
    world: ArrayLike,
    size: tuple[int, int],
    fov_deg: float | None,
    principal_point: tuple[float, float] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, int], float | None, tuple[float, float], bool]:
    width, height = _validate_pnp_size(size)
    resolved_fov = _validate_pnp_fov(fov_deg)
    if principal_point is None:
        pp = (width * 0.5, height * 0.5)
    else:
        pp_arr = finite_vector("principal_point", principal_point, _VEC2)
        pp = (float(pp_arr[0]), float(pp_arr[1]))
    _reject_booleans("pixels", pixels)
    _reject_booleans("world", world)
    px_arr = np.asarray(pixels, dtype=np.float64)
    w_arr = np.asarray(world, dtype=np.float64)
    min_count = _MIN_PNP_ANCHORS_FREE_FOV if resolved_fov is None else _MIN_PNP_ANCHORS_KNOWN_FOV
    if px_arr.ndim != _VEC2 or px_arr.shape[1] != _VEC2 or w_arr.ndim != _VEC2 or w_arr.shape[1] != _VEC3:
        message = "solve_perspective_pnp requires (N, 2) pixels and (N, 3) world coordinates"
        raise ValueError(message)
    if len(px_arr) != len(w_arr) or len(px_arr) < min_count:
        kind = "without fov_deg/lens_mm" if resolved_fov is None else "with known fov_deg/lens_mm"
        message = f"perspective image_camera requires at least {min_count} anchors {kind}, got {len(px_arr)}"
        raise ValueError(message)
    if not (bool(np.isfinite(px_arr).all()) and bool(np.isfinite(w_arr).all())):
        message = "anchors must contain only finite coordinates"
        raise ValueError(message)
    if float(np.sum((px_arr - px_arr.mean(axis=0)) ** 2)) <= _SINGULAR:
        message = "anchors have identical pixel coordinates; provide distinct pixel positions"
        raise ValueError(message)
    _, px_sv, _ = np.linalg.svd(px_arr - px_arr.mean(axis=0), full_matrices=False)
    if len(px_sv) < _VEC2 or px_sv[1] <= _PNP_COPLANAR_RATIO * max(px_sv[0], _SINGULAR):
        message = "perspective anchors are collinear in 2D pixels; provide pixel points spanning 2D image area"
        raise ValueError(message)
    if float(np.sum((w_arr - w_arr.mean(axis=0)) ** 2)) <= _SINGULAR:
        message = "anchors have identical 3D world coordinates; provide separated 3D points"
        raise ValueError(message)
    _, w_sv, _ = np.linalg.svd(w_arr - w_arr.mean(axis=0), full_matrices=False)
    if len(w_sv) < _VEC2 or w_sv[1] <= _PNP_COPLANAR_RATIO * max(w_sv[0], _SINGULAR):
        message = "perspective anchors are collinear in 3D; provide points spanning at least a 2D plane"
        raise ValueError(message)
    coplanar = len(w_sv) < _VEC3 or w_sv[2] <= _PNP_COPLANAR_RATIO * w_sv[0]
    if resolved_fov is None and coplanar:
        message = (
            "solving perspective fov_deg requires at least 6 non-coplanar anchors; "
            "pass fov_deg or lens_mm for coplanar anchors"
        )
        raise ValueError(message)
    return px_arr, w_arr, (width, height), resolved_fov, pp, coplanar


def _pnp_candidates(
    correspondences: tuple[NDArray[np.float64], NDArray[np.float64]],
    size: tuple[int, int],
    *,
    focal_fixed: float | None,
    principal: tuple[float, float],
    coplanar: bool,
) -> list[tuple[NDArray[np.float64], NDArray[np.float64], float]]:
    px_arr, w_arr = correspondences
    candidates: list[tuple[NDArray[np.float64], NDArray[np.float64], float]] = []
    if not coplanar and len(w_arr) >= _MIN_PNP_ANCHORS_FREE_FOV:
        candidates.extend(_init_dlt(px_arr, w_arr, focal_fixed, principal, size))
    if focal_fixed is not None:
        candidates.extend(_init_homography(px_arr, w_arr, focal_fixed, principal))
        if not coplanar:
            candidates.extend(_init_weak_perspective(px_arr, w_arr, focal_fixed, principal))
    else:
        for seed_fov in (25.0, 40.0, 65.0):
            seed_f = size[1] / (2.0 * math.tan(math.radians(seed_fov) * 0.5))
            candidates.extend(_init_weak_perspective(px_arr, w_arr, seed_f, principal))
    return candidates


def solve_perspective_pnp(
    pixels: ArrayLike,
    world: ArrayLike,
    size: tuple[int, int],
    *,
    fov_deg: float | None = None,
    principal_point: tuple[float, float] | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    tuple[float, float] | None,
    NDArray[np.float64],
]:
    """Solve perspective camera pose (and optional vertical FOV) from 2D-3D correspondences via DLT/homography + LM.

    Returns `(eye, look_at, up, fov_deg, offset, residuals_px)` matching Kata's right-handed camera convention.
    """
    px_arr, w_arr, (width, height), resolved_fov, pp, coplanar = _validate_pnp_inputs(
        pixels, world, size, fov_deg, principal_point
    )
    f_min = height / (2.0 * math.tan(math.radians(_PNP_MAX_FOV_DEG) * 0.5))
    f_max = height / (2.0 * math.tan(math.radians(_PNP_MIN_FOV_DEG) * 0.5))
    focal_fixed = None if resolved_fov is None else height / (2.0 * math.tan(math.radians(resolved_fov) * 0.5))

    candidates = _pnp_candidates(
        (px_arr, w_arr), (width, height), focal_fixed=focal_fixed, principal=pp, coplanar=coplanar
    )
    best: tuple[NDArray[np.float64], NDArray[np.float64], float, float] | None = None
    for rot0, trans0, focal0 in candidates:
        refined = _refine_pnp_lm(
            rot0,
            trans0,
            focal0,
            optimize_focal=focal_fixed is None,
            principal=pp,
            world=w_arr,
            pixels=px_arr,
            focal_bounds=(f_min, f_max),
        )
        if math.isfinite(refined[3]) and (best is None or refined[3] < best[3]):
            best = refined

    if best is None:
        message = "perspective anchors have no valid camera pose with all points in front of the camera"
        raise ValueError(message)

    rot_cv, trans_cv, solved_f, _ = best
    pred, _ = _project_cv(rot_cv, trans_cv, solved_f, pp, w_arr)
    residuals = np.linalg.norm(pred - px_arr, axis=1)

    flip = np.diag([1.0, -1.0, -1.0])
    rot_gl = flip @ rot_cv
    trans_gl = flip @ trans_cv
    eye = -(rot_gl.T @ trans_gl)
    up = rot_gl[1]
    forward = -rot_gl[2]
    depth_mean = max(float(np.dot(w_arr.mean(axis=0) - eye, forward)), 1e-3)
    look_at = eye + forward * depth_mean
    solved_fov = 2.0 * math.degrees(math.atan(height / (2.0 * solved_f)))
    offset = None if principal_point is None else (2.0 * pp[0] / width - 1.0, 1.0 - 2.0 * pp[1] / height)
    return eye, look_at, up, solved_fov, offset, residuals


__all__ = [
    "MIN_TRIANGULATION_DEG",
    "MM_PER_M",
    "ORTHO_ANGLE_TOL_DEG",
    "PERSPECTIVE_EYE_TOL_M",
    "CameraPlane",
    "ViewFrame",
    "closest_sight_lines",
    "finite_number",
    "finite_vector",
    "positive_number",
    "resize_image",
    "same_bundle_homography",
    "solve_perspective_pnp",
    "view_frame",
    "warp_image",
]
