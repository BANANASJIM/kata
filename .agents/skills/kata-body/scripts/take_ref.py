"""Take the skin of a reference, and the clothes over it, in the frame of a body, a wrist or an ankle.

In memory only. Metres, +Y up. Pieces are chosen as for `take` in `model_parts.py`.
"""

import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import kata
from kata.algorithms import mesh, rig
from pose_inspect import LIMIT, MEASURE, MISSING

sys.path.append(str(Path(__file__).resolve().parents[2] / "kata" / "scripts"))
from common import BASE, bare_triangles, ease, geometry, known, unit
from model_parts import Choice, load, take

Array = np.ndarray
WRIST_CUT = -0.062  # m along the forearm
SHIN_CUT = 0.208
HAND_REACH = 0.205
FOOT_BOX = (0.063, 0.045, 0.160)  # half width, middle and half length along the toes
WELD = {"hand": 5e-6, "foot": 15e-6}


@dataclass
class Reference:
    """A surface with a state for each face, and the frame it was taken in."""

    mesh: kata.Geometry
    origin: Array
    axes: Array
    joints: dict[str, Array]

    def world(self, local: Array) -> Array:
        """Places of this frame in the frame of the model."""
        return np.asarray(local @ self.axes + self.origin)

    @property
    def skin(self) -> kata.Geometry | None:
        """The measured faces alone. Look at them before a fit."""
        keep = self.mesh.face["region/measure"]
        if not keep.any():
            return None
        return self.mesh if keep.all() else mesh.extract_faces(self.mesh, region="measure")[0]


def _frame(
    joints: Mapping[str, Array], wrist: Sequence[str] | None, ankle: Sequence[str] | None, *, right: bool
) -> tuple[Array, Array]:
    if wrist is not None:
        o, index, middle, little = (joints[known(k, joints, "joint")] for k in wrist)
        y = unit(middle - o)
        z = unit(np.cross(index - little, y))
        return np.array(o), np.stack([np.cross(y, z), y, -z if right else z])
    if ankle is not None:
        o, toe = (joints[known(k, joints, "joint")] for k in ankle)
        z = unit((toe - o) * [1, 0, 1])
        y = np.array([0, 1, 0])
        x = np.cross(y, z)
        return o * [1, 0, 1], np.stack([-x if right else x, y, z])
    return np.zeros(3), np.eye(3)


def _select(values: Mapping[str, Any], measure: Choice, limit: Choice) -> kata.Geometry:
    used: dict[str, set[int]] = {}
    selected = []
    for choice, state in ((measure, MEASURE), (limit, LIMIT)):
        for name, piece in take(values, choice):
            taken = used.setdefault(name, set())
            if taken.intersection(piece.face["id"]):
                message = f"Some pieces of {name} are chosen twice"
                raise ValueError(message)
            taken.update(piece.face["id"])
            bare = kata.Geometry.polygons(piece.point["position"], piece.corner["point"], piece.face["size"])
            selected.append(bare.replace(face={"state": np.full(len(piece.face["id"]), state, np.uint8)}))
    if not selected:
        message = "Select at least one mesh piece"
        raise ValueError(message)
    if len(selected) == 1:
        return selected[0]
    parts = {f"p{i}": g for i, g in enumerate(selected)}
    out: kata.Geometry
    out, _ = mesh.combine(**parts, tag_parts=False, order=list(parts))
    return out


def _cut(g: kata.Geometry, height: float, *, above: bool) -> kata.Geometry:
    """Cut the triangles level at `height`. The new rim stays open."""
    p = g.point["position"].astype(float)
    q = g.corner["point"].reshape(-1, 3)
    distance = (p[:, 1] - float(np.float32(height))) * (1 if above else -1)
    keep = distance[q] >= 0
    whole = keep.all(axis=1)
    points = p.tolist()
    faces = q[whole].tolist()
    states = g.face["state"][whole].tolist()
    cuts: dict[tuple[int, int], int] = {}
    for row in np.flatnonzero(keep.any(axis=1) & ~whole):
        polygon = []
        for a, b in zip(np.roll(q[row], 1), q[row], strict=True):
            da, db = distance[a], distance[b]
            if da * db < 0:
                edge = (min(a, b), max(a, b))
                if edge not in cuts:
                    cuts[edge] = len(points)
                    points.append(p[a] + (p[b] - p[a]) * (da / (da - db)))
                polygon.append(cuts[edge])
            if db >= 0:
                polygon.append(b)
        for j in range(2, len(polygon)):
            faces.append([polygon[0], polygon[j - 1], polygon[j]])
            states.append(g.face["state"][row])
    if not faces:
        message = "The limb cut left no faces"
        raise ValueError(message)
    used, corners = np.unique(faces, return_inverse=True)
    out = kata.Geometry.polygons(np.asarray(points)[used], corners.ravel(), 3)
    return out.replace(face={"state": np.asarray(states, np.uint8)})


def _near_limb(g: kata.Geometry, origin: Array, axes: Array, *, hand: bool, right: bool) -> kata.Geometry:
    """The triangles round the joints, in the frame of the limb. A right limb becomes a left one."""
    if not (g.face["size"] == 3).all():
        message = "Limb crops need triangles"
        raise ValueError(message)
    p = (g.point["position"] - origin) @ axes.T
    q = g.corner["point"].reshape(-1, 3)
    if right:
        q = q[:, ::-1]
    c = p[q].mean(1)
    if hand:
        keep = (p[q, 1].max(1) >= WRIST_CUT) & (np.linalg.norm(c, axis=1) < HAND_REACH)
    else:
        wide, middle, long = FOOT_BOX
        keep = (abs(c[:, 0]) < wide) & (p[q, 1].min(1) <= SHIN_CUT) & (abs(c[:, 2] - middle) < long)
    if not keep.any():
        message = "No faces near the selected joints. Check side, part and units"
        raise ValueError(message)
    used, corners = np.unique(q[keep], return_inverse=True)
    out = kata.Geometry.polygons(p[used], corners.ravel(), 3)
    return out.replace(face={"state": g.face["state"][keep]})


def _welded(g: kata.Geometry, grid_m: float | None) -> kata.Geometry:
    out: kata.Geometry
    out, report = mesh.weld(g, grid_m=grid_m)
    bad = np.asarray(report["degenerate_face_ids"], np.uint64)
    if len(bad):
        ids = out.face["id"]
        out = mesh.extract_faces(out, faces=ids[~np.isin(ids, bad)])[0]
    return out


def _joints(values: Mapping[str, Any]) -> dict[str, Array]:
    if "skeleton" not in values:
        return {k: np.asarray(p, float) for k, p in values.get("joints", {}).items()}
    skeleton = values["skeleton"]
    places = rig.world_matrices(skeleton)[:, :3, 3].astype(float)
    return dict(zip(skeleton.names, places, strict=True))


def reference(  # noqa: PLR0913
    source: str | Path | Mapping[str, Any],
    measure: Choice | None = None,
    *,
    limit: Choice | None = None,
    wrist: Sequence[str] | None = None,
    ankle: Sequence[str] | None = None,
    right: bool = False,
    classify: Callable[[kata.Geometry], Array] | None = None,
) -> Reference:
    """Take the skin to follow (`measure`) and the clothes that only bound it (`limit`).

    `source` is a file, or what `kata.io.external.read` gives. Without a skeleton add {"joints": {name: [x, y, z]}}.
    `wrist`: names of the joints (wrist, index, middle, little finger root); `ankle`: (ankle, toe). Both give a left
    limb in its own frame, from a right one with `right=True`. `classify(g)` can lower the state of each face to
    MISSING, LIMIT or MEASURE, where one part holds skin and cloth.
    """
    if wrist is not None and ankle is not None:
        message = "Choose one limb frame"
        raise ValueError(message)
    limb = "hand" if wrist is not None else "foot" if ankle is not None else None
    values = load(source)
    joints = _joints(values)
    if limb and not joints:
        message = "A limb frame needs a skeleton or named joints"
        raise ValueError(message)
    origin, axes = _frame(joints, wrist, ankle, right=right)
    g = _select(values, measure or {}, limit or {})
    if limb:
        g = _welded(_near_limb(g, origin, axes, hand=limb == "hand", right=right), WELD[limb])
        g = _cut(g, WRIST_CUT if limb == "hand" else SHIN_CUT, above=limb == "hand")
        chosen = [*(measure or {}).values(), *(limit or {}).values()]
        if chosen == [None]:
            g = mesh.extract_faces(g, pieces=0, split_seams=True)[0]
    else:
        g = _welded(g, None)
    place = g.point["position"]
    if limb == "foot":
        origin[1] = place[:, 1].min()
        place = place - np.array([0, origin[1], 0], np.float32)
    state = g.face["state"]
    if classify is not None:
        tags = np.asarray(classify(g))
        if tags.shape != state.shape or not np.isin(tags, [MISSING, LIMIT, MEASURE]).all():
            message = "classify must give one state per face"
            raise ValueError(message)
        state = np.minimum(state, tags.astype(np.uint8))
    return Reference(
        with_states(kata.Geometry.polygons(place, g.corner["point"], g.face["size"]), state),
        origin,
        axes,
        {name: (p - origin) @ axes.T for name, p in joints.items()},
    )


def with_states(g: kata.Geometry, state: Array) -> kata.Geometry:
    """The same surface with these states, also as the regions `missing`, `limit` and `measure`."""
    regions = {"region/missing": MISSING, "region/limit": LIMIT, "region/measure": MEASURE}
    return g.replace(face={"state": state} | {name: state == k for name, k in regions.items()})


__all__ = [
    "BASE",
    "Array",
    "Reference",
    "bare_triangles",
    "ease",
    "geometry",
    "known",
    "reference",
    "unit",
    "with_states",
]
