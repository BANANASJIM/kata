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


def finite_vector(name: str, value: Any, length: int) -> NDArray[np.float64]:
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


__all__ = [
    "MIN_TRIANGULATION_DEG",
    "MM_PER_M",
    "ORTHO_ANGLE_TOL_DEG",
    "PERSPECTIVE_EYE_TOL_M",
    "CameraPlane",
    "closest_sight_lines",
    "finite_number",
    "finite_vector",
    "positive_number",
    "resize_image",
    "same_bundle_homography",
    "warp_image",
]
