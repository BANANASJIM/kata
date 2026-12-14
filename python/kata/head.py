"""Author and fit a symmetric head basis for Kata's parametric runtime.

Use a welded, X-symmetric reference mesh. The basis and its handle locations
are built once, before seeing any targets. A fit returns absolute coefficients
for param_generate. It never changes the topology or adds a detail layer.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

import kata

_F = NDArray[np.float64]
_I = NDArray[np.intp]


def _dot(a: _F, b: _F) -> _F:
    return np.sum(a * b, axis=1)


def _area(points: _F, faces: _I) -> _F:
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def _unit(x: _F) -> _F:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)


def _reflection(points: _F, tolerance: float) -> _I:
    # Chunk to avoid allocating a full pairwise distance matrix.
    mirrored = points * [-1, 1, 1]
    mirror = np.empty(len(points), dtype=np.intp)
    for start in range(0, len(points), 128):
        rows = slice(start, start + 128)
        d = mirrored[rows, None] - points
        mirror[rows] = np.argmin(np.einsum("ijk,ijk->ij", d, d), axis=1)
    if np.any(mirror[mirror] != np.arange(len(points))) or np.any(
        np.linalg.norm(points[mirror] - mirrored, axis=1) > tolerance
    ):
        msg = "need a welded, bilaterally matched template about x = 0"
        raise ValueError(msg)
    return mirror


def _energy(v: _F, f: _I) -> _F:
    # Penalize the Laplacian of the displacement, not of the final mesh.
    # Preserve the original sculpt in unsupported regions.
    a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
    lengths = np.linalg.norm(v[a] - v[b], axis=1)
    weights = np.median(lengths) / np.maximum(lengths, np.median(lengths) * 0.25)
    graph = np.zeros((len(v), len(v)))
    graph[a, b] = graph[b, a] = weights
    degree = graph.sum(axis=1)
    if np.any(degree == 0):
        msg = "remove unused vertices before building a cage"
        raise ValueError(msg)
    lap = np.diag(degree) - graph
    return (lap.T / degree**2) @ lap + 0.014 * lap + 0.0001 * np.eye(len(v))


def _handles(cov: _F, pins: _I, count: int) -> _I:
    # Pivoted Cholesky. After the prescribed landmarks, pick the point
    # with the largest remaining variance conditional on earlier handles.
    if not max(1, len(pins)) <= count <= len(cov):
        msg = f"choose between {max(1, len(pins))} and {len(cov)} handles"
        raise ValueError(msg)
    selected = np.empty(count, dtype=np.intp)
    remaining = cov.diagonal().copy()
    factors = np.empty((count, len(cov)))
    for j in range(count):
        i = pins[j] if j < len(pins) else remaining.argmax()
        selected[j] = i
        factors[j] = (cov[i] - factors[:j, i] @ factors[:j]) / np.sqrt(remaining[i])
        remaining -= factors[j] ** 2
        remaining[i] = -np.inf
    return selected


def _extend(cov: _F, ids: _I) -> _F:
    return np.linalg.solve(cov[np.ix_(ids, ids)], cov[ids]).T


def _indices(values: ArrayLike, size: int) -> _I:
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= size)):
        msg = f"give a list of template vertex indices in [0, {size})"
        raise ValueError(msg)
    return ids.astype(np.intp)


@dataclass(frozen=True)
class Registration:
    """Surface inlier radius in meters, displacement stiffness and ICP iterations."""

    radius: float = 0.003
    smoothness: float = 0.02
    steps: int = 12


@dataclass
class Repair:
    """Remaining face pairs and low signed-area faces refer to the template."""

    params: dict[str, float]
    crossings: _I
    low_area: _I
    iterations: int


@dataclass
class Cage:
    """Smooth bilateral XYZ handles. Each coefficient is a displacement in meters."""

    rest: _F
    faces: _I
    basis: _F
    names: list[str]
    regularizer: _F

    @classmethod
    def build(cls, part: kata.Part, pins: ArrayLike, count: int, *, tolerance: float = 1e-5) -> Self:
        v, f = part.positions.astype(float), part.indices.astype(np.intp)
        if not len(f) or np.any(np.linalg.norm(_area(v, f), axis=1) == 0) or not np.isfinite(v).all():
            msg = "use a finite template with non-degenerate triangles"
            raise ValueError(msg)
        if not (np.isfinite(tolerance) and tolerance >= 0):
            msg = "use a finite nonnegative reflection tolerance"
            raise ValueError(msg)
        mirror = _reflection(v, tolerance)
        half = np.flatnonzero(v[:, 0] >= v[mirror, 0])
        lookup = np.empty(len(v), dtype=np.intp)
        lookup[half] = lookup[mirror[half]] = np.arange(len(half))
        even = np.eye(len(half))[lookup]
        side = np.sign(v[:, 0] - v[mirror, 0])
        off = side[half] != 0
        odd = even[:, off] * side[:, None]
        energy = _energy(v, f)
        cov = np.linalg.inv(even.T @ energy @ even)
        ids = _handles(cov, np.unique(lookup[_indices(pins, len(v))]), count)
        lateral = np.flatnonzero(off[ids])
        odd_ids = np.cumsum(off)[ids[lateral]] - 1
        yz = even @ _extend(cov, ids)
        x = odd @ _extend(np.linalg.inv(odd.T @ energy @ odd), odd_ids)
        blocks = [(x, ids[lateral]), (yz, ids), (yz, ids)]
        n = 2 * count + len(lateral)
        basis = np.zeros((len(v), 3, n))
        regularizer = np.zeros((n, n))
        names: list[str] = []
        for axis, (field, sites) in enumerate(blocks):
            rows = slice(len(names), len(names) + len(sites))
            basis[:, axis, rows] = field
            regularizer[rows, rows] = field.T @ energy @ field
            names.extend(f"cage.{i}.{'xyz'[axis]}" for i in half[sites])
        return cls(v, f, basis, names, regularizer)

    def template(self, driver: str = "head.face") -> kata.Character:
        """Export an ordinary param_template. The target is never part of this file."""
        span = float(np.ptp(self.rest, axis=0).max())
        control = {
            "region": driver,
            "kind": "bilateral_handle",
            "unit": "m",
            "default": 0,
            "range": [-span / 10, span / 10],
            "penalty_m": 1e-4,
        }
        params = {"kind": "head", "controls": dict.fromkeys(self.names, control), "steps": 8, "radius_m": span / 20}
        part = kata.Part(
            self.rest,
            self.faces,
            normals=kata.vertex_normals(self.rest, self.faces),
            morphs={f"param.{name}": kata.Morph(self.basis[:, :, j]) for j, name in enumerate(self.names)},
            source={"op": "param_template", "params": params},
        )
        return kata.Character().with_part(driver, part)

    def fit(
        self,
        target: kata.Part,
        handles: ArrayLike,
        goals: ArrayLike,
        *,
        weights: ArrayLike = 10.0,
        settings: Registration = Registration(),
    ) -> dict[str, float]:
        """Register to an aligned surface and corresponding landmark/contour samples."""
        if not (0 < settings.radius < np.inf and 0 <= settings.smoothness < np.inf and settings.steps >= 0):
            msg = "give a positive radius and nonnegative smoothness and steps"
            raise ValueError(msg)
        ids = _indices(handles, len(self.rest))
        w = np.broadcast_to(np.asarray(weights, float), ids.shape)
        goal = np.asarray(goals, float)
        if not len(ids) and goal.shape == (0,):
            goal = goal.reshape(0, 3)
        if goal.shape != (len(ids), 3) or not np.isfinite(goal).all() or not np.isfinite(w).all() or np.any(w < 0):
            msg = "give one finite XYZ goal and nonnegative weight per template vertex index"
            raise ValueError(msg)
        basis, v = self.basis, self.rest
        rows = basis[ids].reshape(-1, len(self.names))
        weighted = rows.T * np.repeat(w, 3)
        prior = weighted @ rows + settings.smoothness * self.regularizer
        rhs = weighted @ (goal - v[ids]).ravel()
        return self._register(target, prior, rhs, settings)

    def _register(self, target: kata.Part, prior: _F, rhs: _F, settings: Registration) -> dict[str, float]:
        v, f, basis = self.rest, self.faces, self.basis
        target_v, target_f = target.positions.astype(float), target.indices.astype(np.intp)
        if not len(target_f) or not np.isfinite(target_v).all():
            msg = "provide a finite target surface with triangles"
            raise ValueError(msg)
        area = _area(v, f)
        ref = area / _dot(area, area)[:, None]
        flat = basis.reshape(-1, len(self.names))
        inertia = flat.T @ flat
        prior += 0.002 * inertia
        x = _constrained(self, prior + 0.01 * inertia, rhs, ref)
        centers = target_v[target_f].mean(axis=1)
        normals = _unit(_area(target_v, target_f))
        center_basis = (basis[f[:, 0]] + basis[f[:, 1]] + basis[f[:, 2]]) / 3
        for step in range(settings.steps):
            p = v + basis @ x
            n = _unit(_area(p, f))
            source = p[f].mean(axis=1)
            scale = settings.radius * (1 + 2 * np.exp(-step / 3))
            forward = kata.closest_points(target_v, target_f, source)
            back = kata.closest_points(p, f, centers)
            a, b = forward["face"], back["face"]
            # Both directions, with barycentric derivatives for observations
            # on triangle interiors. Freeze correspondences for this step.
            forward_rows = np.einsum("ij,ijk->ik", normals[a], center_basis)
            back_rows = sum(
                np.einsum("ij,ijk->ik", n[b] * coeff[:, None], basis[indices])
                for coeff, indices in zip(back["barycentric"].T, f[b].T, strict=True)
            )
            matrix = np.vstack((forward_rows, back_rows))
            offset = np.r_[_dot(forward["point"] - source, normals[a]), _dot(centers - back["point"], n[b])]
            cos = np.r_[_dot(n, normals[a]), _dot(n[b], normals)]
            dist = np.r_[forward["distance"], back["distance"]]
            confidence = (0.05 + 0.95 * cos**2) / (1 + (dist / scale) ** 2)
            confidence[len(f) :] *= len(f) / len(target_f)
            confidence /= 1 + (dist / (scale * 2.5)) ** 4
            weighted = matrix.T * confidence
            trust = (0.025 + 0.2 * np.exp(-step / 3)) * inertia
            h = prior + weighted @ matrix + trust
            b_goal = rhs + weighted @ (offset + matrix @ x) + trust @ x
            # Vertex samples constrain the corners of the linear patches.
            hit = kata.closest_points(target_v, target_f, p)
            delta = hit["point"] - p
            vertex_n = normals[hit["face"]]
            rows = np.einsum("ij,ijk->ik", vertex_n, basis)
            wv = 0.4 / (1 + (hit["distance"] / scale) ** 4)
            h += (rows.T * wv) @ rows
            b_goal += (rows.T * wv) @ (_dot(delta, vertex_n) + rows @ x)
            y = _constrained(self, h, b_goal, ref)
            x = 0.2 * x + 0.8 * y
        return dict(zip(self.names, x.tolist(), strict=True))

    def repair(self, params: Mapping[str, float], *, iterations: int = 80) -> Repair:
        """Try to separate crossing triangles without introducing extra degrees of freedom.

        Each update is a damped minimum-norm step in coefficient space.
        Inspect the returned diagnostics, especially for open lips and folds.
        """
        if params.keys() - set(self.names):
            msg = "unknown cage coefficient, use Cage.names"
            raise ValueError(msg)
        x = np.array([params.get(key, 0.0) for key in self.names], dtype=float)
        if not np.isfinite(x).all() or iterations < 0:
            msg = "use finite coefficients and nonnegative iterations"
            raise ValueError(msg)
        area = _area(self.rest, self.faces)
        ref = area / _dot(area, area)[:, None]
        for step in range(iterations + 1):
            p = self.rest + self.basis @ x
            pairs = kata.intersecting_faces(p, self.faces, touch=0)["crossing"].astype(np.intp)
            fraction = _dot(_area(p, self.faces), ref)
            bad = np.flatnonzero(fraction < _REPAIR_AREA)
            if step == iterations or not (len(pairs) or len(bad)):
                break
            rows, gaps = _contacts(self, p, pairs)
            if len(bad):
                jac = _area_rows(self, p, ref, bad)
                size = np.maximum(np.linalg.norm(jac, axis=1), 1e-20)
                rows = np.vstack((rows, jac / size[:, None]))
                gaps = np.r_[gaps, (0.047 - fraction[bad]) / size]
            # Solve on the smaller dimension. A deep fold can yield more
            # pair constraints than there are controls.
            if len(rows) <= len(x):
                x += rows.T @ np.linalg.solve(rows @ rows.T + 0.035 * np.eye(len(rows)), gaps)
            else:
                x += np.linalg.solve(rows.T @ rows + 0.035 * np.eye(len(x)), rows.T @ gaps)
        return Repair(dict(zip(self.names, x.tolist(), strict=True)), pairs, bad, step)

    def _coverage_basis(self) -> _F:
        # Use the even (Y or Z) interpolant for a scalar on the rest topology.
        ids = sorted((key, i) for i, key in enumerate(self.names) if key.endswith(".y"))
        return self.basis[:, 1, [i for _, i in ids]]

    def fit_coverage(self, skin: kata.Part, target: kata.Part, *, margin: ArrayLike = 0.003) -> list[float]:
        """Estimate a separate, optional cut for a partially observed head.

        Supply the generated skin and reference in the same frame. The margin
        (meters, scalar or per skin vertex) should exceed the local fit error.
        Distance alone cannot distinguish a missing piece from a poor fit.
        """
        self._check_skin(skin)
        v, f = skin.positions.astype(float), self.faces
        radius = np.broadcast_to(np.asarray(margin, float), (len(v),))
        if not np.isfinite(radius).all() or np.any(radius <= 0):
            msg = "use a finite positive coverage margin"
            raise ValueError(msg)
        if not len(target.indices) or not np.isfinite(target.positions).all():
            msg = "provide a finite target surface with triangles"
            raise ValueError(msg)
        samples = np.vstack((v, v[f].mean(axis=1)))
        distance = kata.closest_points(target.positions, target.indices, samples)["distance"]
        confidence = np.clip(1 - distance / np.r_[radius, radius[f].mean(axis=1)], -1.75, 1)
        basis = self._coverage_basis()
        rows = np.vstack((basis, basis[f].mean(axis=1)))
        # Weak ridge in regions with sparse support. Negative values mean cut.
        gram = rows.T @ rows + 0.08 * np.eye(rows.shape[1])
        return [float(x) for x in np.linalg.solve(gram, rows.T @ confidence)]

    def _check_skin(self, skin: kata.Part) -> None:
        if (
            skin.positions.shape != self.rest.shape
            or not np.array_equal(skin.indices, self.faces)
            or not np.isfinite(skin.positions).all()
        ):
            msg = "use a skin generated on the cage topology"
            raise ValueError(msg)

    def trim(self, skin: kata.Part, coverage: ArrayLike) -> kata.Part:
        """Clip a static skin at zero coverage. Return geometry only.

        This changes topology. Apply it after editing and before binding
        attributes. Keep the original skin and inspect holes near features.
        """
        self._check_skin(skin)
        basis = self._coverage_basis()
        weights = np.asarray(coverage, float)
        if weights.shape != (basis.shape[1],) or not np.isfinite(weights).all():
            msg = "give one finite coverage value per handle"
            raise ValueError(msg)
        return _clip(skin.positions.astype(float), self.faces, basis @ weights)


def _clip(v: _F, f: _I, field: _F) -> kata.Part:
    """Linearly interpolate edge cuts, sharing each new vertex across the two faces."""
    inside = field[f] >= 0
    triangles = f[inside.all(axis=1)].tolist()
    vertices = list(v)
    splits: dict[tuple[int, int], int] = {}
    for face in f[inside.any(axis=1) & ~inside.all(axis=1)]:
        polygon = []
        for a, b in zip(face, np.roll(face, -1), strict=True):
            if field[a] >= 0:
                polygon.append(a)
            if field[a] * field[b] < 0:
                key = (min(a, b), max(a, b))
                if key not in splits:
                    splits[key] = len(vertices)
                    t = field[a] / (field[a] - field[b])
                    vertices.append(v[a] + t * (v[b] - v[a]))
                polygon.append(splits[key])
        triangles.extend([polygon[0], polygon[i], polygon[i + 1]] for i in range(1, len(polygon) - 1))
    if not triangles:
        msg = "coverage removed the entire surface"
        raise ValueError(msg)
    used, idx = np.unique(np.asarray(triangles).ravel(), return_inverse=True)
    return kata.Part(np.asarray(vertices)[used], idx.reshape(-1, 3))


_MIN_PROJECTED_AREA = 0.09
_REPAIR_AREA = 0.025
_CLEARANCE = 0.000025


def _contacts(cage: Cage, p: _F, pairs: _I) -> tuple[_F, _F]:
    if not len(pairs):
        return np.empty((0, len(cage.names))), np.empty(0)
    i, j = cage.faces[pairs[:, 0]], cage.faces[pairs[:, 1]]
    a, b = p[i], p[j]
    e, g = np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b
    # Triangle separating axes, with a small preference for preserving
    # the rest ordering. A shared endpoint cannot be separated from itself.
    axes = np.concatenate(
        (
            np.cross(e[:, :1], e[:, 1:2]),
            np.cross(g[:, :1], g[:, 1:2]),
            np.cross(e[:, :, None, :], g[:, None, :, :]).reshape(len(i), 9, 3),
        ),
        axis=1,
    )
    axes = _unit(axes)
    axes = np.concatenate((axes, -axes), axis=1)
    order = np.einsum("ijk,ik->ij", axes, (cage.rest[i] - cage.rest[j]).mean(axis=1))
    projected = np.einsum("ink,ijk->inj", a, axes)[:, :, None, :] - np.einsum("ink,ijk->inj", b, axes)[:, None, :, :]
    active = i[:, :, None] != j[:, None, :]
    score = np.where(active[:, :, :, None], projected, np.inf).min(axis=(1, 2))
    score[np.linalg.norm(axes, axis=2) == 0] = -np.inf
    best = (score - 0.0006 * (order <= 0)).argmax(axis=1)
    normal = axes[np.arange(len(i)), best]
    gap = np.einsum("ijk,ik->ij", a, normal)[:, :, None] - np.einsum("ijk,ik->ij", b, normal)[:, None, :]
    k, x, y = np.where(active & (gap < _CLEARANCE))
    diff = cage.basis[i[k, x]] - cage.basis[j[k, y]]
    return np.einsum("ijk,ij->ik", diff, normal[k]), 1.04 * _CLEARANCE - gap[k, x, y]


def _area_rows(cage: Cage, p: _F, ref: _F, ids: _I) -> _F:
    i, j, k = cage.faces[ids].T
    rows: _F = np.einsum("ij,ijk->ik", np.cross(p[k] - p[i], ref[ids]), cage.basis[j] - cage.basis[i]) + np.einsum(
        "ij,ijk->ik", np.cross(ref[ids], p[j] - p[i]), cage.basis[k] - cage.basis[i]
    )
    return rows


def _constrained(cage: Cage, gram: _F, rhs: _F, ref: _F) -> _F:
    """Linearize signed triangle area at tentative solutions in coefficient space."""
    mat, vec = gram.copy(), rhs.copy()
    x = np.linalg.solve(mat, vec)
    for _ in range(10):
        p = cage.rest + cage.basis @ x
        fraction = _dot(_area(p, cage.faces), ref)
        bad = fraction < _MIN_PROJECTED_AREA
        if not bad.any():
            return x
        derivative = _area_rows(cage, p, ref, np.flatnonzero(bad))
        scale = 1 / np.linalg.norm(derivative, axis=1).clip(1e-20)
        bound = scale * (derivative @ x + 0.14 - fraction[bad])
        derivative *= scale[:, None]
        mat += 8 * derivative.T @ derivative
        vec += 8 * derivative.T @ bound
        x = np.linalg.solve(mat, vec)
    return x


_CUBIC_SUPPORT = 4


@dataclass
class Relief:
    """Mirrored depth sheet for an eye, lash or brow, sampled in front view.

    Uniform cubic B-splines on a fixed rectangle, with a second-difference
    penalty to continue smoothly into occluded areas. The caller owns the
    2D silhouette, triangulation, pigments and layer ordering.
    """

    low: _F
    high: _F
    coefficients: _F

    def _design(self, xy: _F) -> _F:
        uv = np.clip((np.column_stack((abs(xy[:, 0]), xy[:, 1])) - self.low) / (self.high - self.low), 0, 1)
        factors: list[_F] = []
        for coordinate, count in zip(uv.T, self.coefficients.shape, strict=True):
            s = coordinate[:, None] * (count - 3) + 1
            r = abs(s - np.arange(count))
            factors.append((np.maximum(2 - r, 0) ** 3 - 4 * np.maximum(1 - r, 0) ** 3) / 6)
        return (factors[0][:, :, None] * factors[1][:, None, :]).reshape(len(xy), self.coefficients.size)

    @classmethod
    def fit(cls, samples: ArrayLike, shape: tuple[int, int] = (9, 7), *, bending: float = 0.0001) -> Self:
        points = np.asarray(samples, dtype=float)
        if points.shape[1:] != (3,) or not len(points) or not np.isfinite(points).all():
            msg = "give nonempty finite XYZ samples"
            raise ValueError(msg)
        xy, z = points[:, :2], points[:, 2]
        domain = np.column_stack((abs(xy[:, 0]), xy[:, 1]))
        low, high = domain.min(axis=0), domain.max(axis=0)
        if np.any(high <= low) or min(shape) < _CUBIC_SUPPORT or not (np.isfinite(bending) and bending > 0):
            msg = "need a nonzero XY span, at least four coefficients per axis and positive bending"
            raise ValueError(msg)
        result = cls(low, high, np.empty(shape))
        matrix = result._design(xy)
        eye = np.eye(result.coefficients.size)
        grid = eye.reshape(*shape, -1)
        rows = np.vstack([np.diff(grid, n=2, axis=k).reshape(-1, len(eye)) for k in (0, 1)])
        h = matrix.T @ matrix + bending * len(xy) * (rows.T @ rows + 1e-6 * eye)
        result.coefficients = np.linalg.solve(h, matrix.T @ z).reshape(shape)
        return result

    def depth(self, xy: ArrayLike) -> _F:
        points = np.asarray(xy, dtype=float)
        if points.shape[1:] != (2,) or not np.isfinite(points).all():
            msg = "provide finite XY coordinates"
            raise ValueError(msg)
        return self._design(points) @ self.coefficients.ravel()


def _ramp(t: _F) -> _F:
    u = np.clip(t, 0, 1)
    return u * u * (3 - 2 * u)


def _falloff(t: _F) -> _F:
    return np.exp(-0.5 * t**2)


def _region(points: _F, center: ArrayLike, widths: ArrayLike) -> _F:
    symmetric = points.copy()
    symmetric[:, 0] = abs(points[:, 0])
    offset = (symmetric - np.asarray(center)) / np.asarray(widths)
    return _falloff(offset[:, 0]) * _falloff(offset[:, 1]) * _falloff(offset[:, 2])


@dataclass
class FaceFrame:
    """Anatomical edits on a fitted neutral head and its attached parts.

    Use meters, +Y up and +Z forward. The origin is on the midline at chin
    height and eye-center depth. Supply a positive-X lid rim and the lip rim.
    """

    eye_height: float
    lid: _F
    lips: _F
    nose_tip: _F

    def fields(self, positions: ArrayLike, *, layer: str = "skin") -> dict[str, _F]:
        """Return XYZ displacement per meter. Evaluate the same fields on each follower.

        The 'brow' and 'lash' tags activate independent finishing controls.
        Widths move each side, positive chin length lowers the chin.
        """
        points = self._normalized(positions)
        signed, y, z = points.T
        x = abs(signed)
        side = np.sign(signed)
        front = _ramp((z + 0.74) / 0.46)
        fields: dict[str, _F] = {}

        def add(name: str, axis: int, weights: _F) -> None:
            delta = np.zeros_like(points)
            delta[:, axis] = weights
            fields[name] = delta

        def region(center: ArrayLike, widths: ArrayLike) -> _F:
            return _region(points, center, widths)

        add("jaw.width", 0, side * _ramp(x / 0.53) * _falloff((y - 0.36) / 0.19) * front)
        add("jaw.angle", 1, region((0.60, 0.36, -0.24), (0.28, 0.19, 0.34)))
        add("cheek.width", 0, side * _ramp(x / 0.70) * _falloff((y - 0.68) / 0.28) * front)
        add("cheek.fullness", 2, region((0.48, 0.66, 0.04), (0.25, 0.20, 0.38)))
        add("chin.projection", 2, region((0, 0.045, 0.08), (0.27, 0.145, 0.36)))
        add("chin.length", 1, -region((0, 0, 0.04), (0.31, 0.155, 0.39)))
        add("chin.width", 0, side * _ramp(x / 0.24) * _falloff(y / 0.14) * front)
        add("muzzle.projection", 2, region((0, 0.38, 0.15), (0.25, 0.16, 0.33)))
        tip = self.nose_tip / self.eye_height
        add("nose.projection", 2, region(tip, (0.094, 0.106, 0.25)))
        add("nose.height", 1, region(tip, (0.115, 0.118, 0.30)))
        add("nose.bridge", 2, region((0, 0.94, 0.20), (0.10, 0.17, 0.24)))
        add("nose.width", 0, side * _ramp(x / 0.087) * region(tip, (0.132, 0.11, 0.22)))
        crown = _ramp((y - 1.25) / 0.95)
        add("cranium.height", 1, crown)
        add("cranium.width", 0, signed * crown)
        add("cranium.depth", 2, -_ramp((-z - 0.73) / 0.94) * _ramp((y - 0.32) / 0.8))
        ear = _ramp((x - 0.69) / 0.22) * _falloff((y - 0.97) / 0.42) * _ramp((-0.33 - z) / 0.42)
        add("ear.height", 1, ear)
        add("ear.outset", 0, ear * side)
        add("ear.point", 0, ear * side * _ramp((y - 0.75) / 0.55))

        lip_y, width, center, rx, ry = self._apertures()
        mouth = _ramp((0.39 - x) / 0.19) * _ramp((0.26 - abs(y - lip_y)) / 0.16) * front
        add("mouth.width", 0, signed / width * mouth)
        add("mouth.height", 1, mouth)
        add("mouth.smile", 1, (x / width) ** 2 * mouth)
        eye = _ramp((x - 0.05) / 0.14) * _ramp((1.05 - x) / 0.21) * _ramp((0.55 - abs(y - 1.0)) / 0.32) * front
        u = (x - center[0]) / rx
        add("eye.spacing", 0, side * eye)
        add("eye.height", 1, eye)
        add("eye.depth", 2, eye)
        add("eye.width", 0, side * u * eye)
        add("eye.opening", 1, (y - center[1]) / ry * eye)
        add("eye.tilt", 1, u * eye)
        add("brow.height", 1, np.ones(len(x)) * (layer == "brow"))
        add("brow.tilt", 1, u * (layer == "brow"))
        add("lash.relief", 2, np.ones(len(x)) * (layer == "lash"))
        return fields

    def _apertures(self) -> tuple[float, float, _F, float, float]:
        lip = self.lips / self.eye_height
        lid = self.lid / self.eye_height
        for rim in (lip, lid):
            if rim.shape[1:] != (3,) or not len(rim) or not np.isfinite(rim).all():
                msg = "provide finite XYZ samples for both rims"
                raise ValueError(msg)
        width = np.ptp(lip[:, 0]) * 0.5
        rx, ry, _ = np.ptp(lid, axis=0) * 0.5
        if min(width, rx, ry) <= 0:
            msg = "need lip width and a lid with nonzero width and height"
            raise ValueError(msg)
        lip_y = (lip[:, 1].max() + lip[:, 1].min()) * 0.5
        center = (lid.max(axis=0) + lid.min(axis=0)) * 0.5
        return lip_y, width, center, rx, ry

    def _normalized(self, positions: ArrayLike) -> _F:
        if not 0 < self.eye_height < np.inf:
            msg = "eye_height must be the positive chin-to-eye distance in meters"
            raise ValueError(msg)
        points = np.asarray(positions, dtype=float) / self.eye_height
        if points.shape[1:] != (3,) or not np.isfinite(points).all():
            msg = "provide finite XYZ positions"
            raise ValueError(msg)
        if self.nose_tip.shape != (3,) or not np.isfinite(self.nose_tip).all():
            msg = "provide one finite XYZ nose tip"
            raise ValueError(msg)
        return points
