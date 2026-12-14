"""Offline symmetric fitting example. Only this solver needs SciPy.

Supply a skin part in the Kata rest frame, feet grounded, hip midpoint on the Y
axis. Initialize Form with joint spans in mm. Pass partial=True for cut skin.
See kata.body.generate for replay without the observations or the solver.
"""

from dataclasses import asdict

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

import kata
from kata import body
from kata.body._cage import Cage, Faces, Points, Refine

HAND = ("thumb.", "index.", "middle.", "ring.", "little.")
FOOT = ("foot.", "heel.", "toe")


def _operators(cage: Cage) -> tuple[sparse.csr_matrix, sparse.csr_matrix, Faces, sparse.csr_matrix]:
    """Map construction handles to the subdivided half. Penalize rough changes on the welded cage."""
    n = len(cage.xyz)
    step = Refine(cage.quads)
    row, col, coef = step.stencil()
    stencil = sparse.csr_matrix((coef, (row, col)))
    indices, quads = np.unique(step.result[: len(cage.faces) * 4], return_inverse=True)
    faces = quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    mirror = np.r_[np.arange(n), cage.paired]
    # Scalar stencil for Y/Z. Midline X is pinned in both the data and normal equations.
    evaluation = stencil[indices] @ sparse.csr_matrix((np.ones(len(mirror)), (np.arange(len(mirror)), mirror)))
    sign = np.ones(len(mirror))
    sign[n:] = -1
    lateral = stencil[indices] @ sparse.csr_matrix((sign, (np.arange(len(mirror)), mirror)))
    a = cage.quads.ravel()
    b = np.roll(cage.quads, -1, axis=1).ravel()
    points = cage.mirror(np.array(cage.xyz))
    weights = 1 / np.maximum(np.linalg.norm(points[a] - points[b], axis=1), 3)
    weights /= np.bincount(a, weights)[a]
    laplace = sparse.eye(n) - sparse.csr_matrix((weights, (a, mirror[b])), shape=(len(points), n))[:n]
    stiffness = np.array(
        [20.0 if key.startswith("toe") else 6.0 if key.startswith(HAND) else 1.0 for key in cage.names]
    )
    return evaluation, lateral, faces, laplace.T @ sparse.diags(stiffness) @ laplace


def _solve(cage: Cage, v: Points, f: Faces, *, partial: bool, steps: int) -> Points:
    evaluation, lateral, faces, bending = _operators(cage)
    original = np.array(cage.xyz)
    x = original.copy()
    n = len(x)
    # Reflect all observations into one material half. Missing patches contribute no reverse term.
    triangles = v[f].copy()
    triangles[triangles[:, :, 0].mean(1) < 0, :, 0] *= -1
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    if not np.any(area > 0):
        msg = "Supply a skin surface with at least one non-degenerate triangle"
        raise ValueError(msg)
    targets = triangles.mean(1)
    support = 0.5 * np.clip(area / np.median(area[area > 0]), 0.3, 3) ** 0.43
    pin = sparse.diags(np.isin(np.arange(n), cage.center) * 1e7)
    for i in range(steps):
        points = evaluation @ x
        points[:, 0] = lateral @ x[:, 0]
        near = kata.closest_points(points, faces, targets)
        rows = np.repeat(np.arange(len(targets)), 3)
        cols = faces[near["face"]].ravel()
        samples = sparse.csr_matrix((near["barycentric"].ravel(), (rows, cols)), shape=(len(targets), len(points)))
        design = samples @ evaluation
        horizontal = samples @ lateral
        ramp = max(0, 1 - i / max(1, steps - 4))
        weight = support / (1 + (near["distance"] / (9 + 31 * ramp)) ** 2)
        observations = targets
        if not partial:
            reverse = kata.closest_points(v, f, points)
            design = sparse.vstack([design, evaluation], format="csr")
            horizontal = sparse.vstack([horizontal, lateral], format="csr")
            weight = np.r_[weight, (1 - 0.4 * ramp) / (1 + (reverse["distance"] / (12 + 40 * ramp)) ** 2)]
            observations = np.vstack([targets, reverse["point"]])
        regularizer = bending * (1.35 + 230 * ramp**4) + sparse.eye(n) * (0.003 + 0.009 * ramp)
        weighted = design.T @ sparse.diags(weight)
        wx = horizontal.T @ sparse.diags(weight)
        delta_x = spsolve(
            (wx @ horizontal + regularizer + pin).tocsc(), wx @ (observations[:, 0] - horizontal @ original[:, 0])
        )
        delta_yz = spsolve(
            (weighted @ design + regularizer).tocsc(), weighted @ (observations[:, 1:] - design @ original[:, 1:])
        )
        update = np.column_stack([delta_x, delta_yz])
        x += 0.91 * (original + update - x)
        x[cage.center, 0] = 0
        x[cage.paired, 0] = np.maximum(x[cage.paired, 0], 0.6)
    # Keep the toes apart by fitting one shared quadratic warp across the forefoot.
    toes = np.array([key.startswith(("toe", "foot.3.", "foot.2.")) for key in cage.names])
    q = original[toes] - original[toes].mean(0)
    warp = np.column_stack([np.ones(len(q)), q, q[:, 0] ** 2, q[:, 0] * q[:, 2], q[:, 2] ** 2])
    x[toes] = original[toes] + warp @ np.linalg.lstsq(warp, x[toes] - original[toes], rcond=None)[0]
    return x


def _crossings(cage: Cage, points: Points) -> set[str]:
    """Trace intersections of both levels back to construction rows."""
    names = np.array(cage.names)
    result: set[str] = set()
    xyz = cage.mirror(points)
    quads = cage.quads
    for level in (0, 1):
        if level:
            step = Refine(quads)
            xyz = step.apply(xyz)
            quads = step.result
        faces = quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
        pairs = kata.intersecting_faces(xyz / 1000, faces)["crossing"]
        original = (pairs // (2 * 4**level)) % len(cage.faces)
        result.update(names[np.array(cage.faces)[original]].ravel())
    return result


def fit(
    skin: kata.Part, form: body.Form, *, partial: bool = False, steps: int = 21
) -> tuple[body.Recipe, dict[str, float]]:
    """Return a local preset and the retained fraction of each collision-limited edit."""
    if steps < 1:
        msg = "Use at least one fit iteration"
        raise ValueError(msg)
    cage = body.build(form)
    x = _solve(cage, skin.positions.astype(float) * 1000, skin.indices.astype(int), partial=partial, steps=steps)
    original = np.array(cage.xyz)
    retained = {}
    issues = _crossings(cage, x)
    # Smooth the local fold first, keeping fingertips and the rest of the hand in place.
    neighbors = cage.quads.ravel()
    other = np.roll(cage.quads, -1, axis=1).ravel()
    for _ in range(6):
        rows = [i for i, name in enumerate(cage.names) if name in issues and name.startswith((*HAND, "palm."))]
        if not rows:
            break
        xyz = cage.mirror(x)
        mean = np.stack([np.bincount(neighbors, d[other]) / np.bincount(neighbors) for d in xyz.T], axis=1)
        x[rows] += 0.55 * (mean[rows] - x[rows])
        issues = _crossings(cage, x)
    for group in (FOOT, ("thumb.",), (*HAND, "palm.", "web.")):
        if not any(key.startswith(group) for key in issues):
            continue
        mask = np.array([key.startswith(group) for key in cage.names])
        shift = x[mask] - original[mask]
        for fraction in (0.90, 0.80, 0.70, 0.60, 0.45, 0.30, 0.15, 0.0):
            x[mask] = original[mask] + fraction * shift
            issues = _crossings(cage, x)
            if not any(key.startswith(group) for key in issues):
                break
        retained["+".join(group)] = fraction
    if issues:
        msg = f"Fit crosses at {sorted(issues)[:5]}. Inspect these rows and adjust the starting form."
        raise ValueError(msg)
    frames = {name.split(".")[0]: body.frame(name) for name in dict.fromkeys(k.split(".")[0] + "." for k in cage.names)}
    handles = {
        key: (offset @ frames[key.split(".")[0]].T).round(5).tolist()
        for key, offset in zip(cage.names, x - original, strict=True)
        if offset.round(5).any()
    }
    return body.compose({"form": asdict(form), "handles": handles}), retained
