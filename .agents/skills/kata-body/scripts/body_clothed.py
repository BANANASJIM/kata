"""Bring the start under the clothes of a reference while it stays as plain as it is. Millimetres.

Clothes show where the limbs and the trunk run and how thick they can be at most. They do not show a shape: that stays
the one of the start. So the joints come first, then whole rings that only move and grow, then one stiff warp.
"""

from dataclasses import dataclass

import numpy as np

import kata
from body_place import Cuts, Marks, center, level_neck, marks_of, ring
from body_surface import clearance, coverage, kept_plain, normals, towards
from kata.algorithms import deform, mesh, surface
from pose_branches import Array, moved, vertices, xyz
from pose_fit import prepare_corners
from pose_inspect import LIMIT, MEASURE
from take_ref import Reference, unit

MIRROR = np.array([-1.0, 1.0, 1.0])
ROUNDS = 2  # the second time the body is near, and its rays meet the right layer
LOOSE = 25  # room from which clothes no longer say how thick the body is
TIGHT = 0.35  # how much they say when they lie on it, against 1 for skin
ENDS = ("leg0", "arm6")  # the rings where foot and hand are joined
SPACING = 24  # between the places that hold the stiff warp
STIFF = (0.06, 0.03, 0.02, 0.02)


def _about(centers: Array, height: float) -> Array:
    """Seven places round each joint, so that none can turn."""
    offsets = np.vstack([np.zeros(3), np.eye(3), -np.eye(3)]) * 0.027 * height
    return np.asarray((centers[:, None] + offsets).reshape(-1, 3))


def _joints(m: Marks) -> Array:
    limbs = [m[name] for name in ("wrist", "ankle", "elbow", "knee", "armpit") if name in m]
    middle = [m["neck"], np.array([0, m["arch"][1], m["neck"][2]])]
    return _about(np.array(middle + [p * side for p in limbs for side in (1, MIRROR)]), m["neck"][1])


def _pose(g: kata.Geometry, own: Marks, marks: Marks) -> kata.Geometry:
    """`g` with its joints `own` brought to `marks`. The neck opening stays level, as its rows are close together."""
    rim = xyz(g)[ring(g, "neck")]
    source = np.vstack([_joints(own), rim]) * 0.001
    goal = np.vstack([_joints(marks), (rim - own["neck"]) * [1, 0, 1] + marks["neck"]]) * 0.001
    return level_neck(deform.rbf_warp(g, source, goal, kernel="biharmonic", smoothing=0.0022)[0], marks)


def _warp(g: kata.Geometry, source: Array, goal: Array, smoothing: float) -> kata.Geometry:
    """`g` with places of its left side brought to `goal`, and the right side to match."""
    p, q = source.copy(), goal.copy()
    middle = abs(p[:, 0]) < 1
    p[middle, 0] = q[middle, 0] = 0
    p, q = (np.vstack([a, a[~middle] * MIRROR]) for a in (p, q))
    out: kata.Geometry
    out, _ = deform.rbf_warp(g, p * 0.001, q * 0.001, kernel="biharmonic", smoothing=smoothing)
    return out


def _rays(ref: Reference, start: Array, way: Array) -> tuple[Array, Array, Array, Array]:
    """What rays meet: the ray, how far, whether the face looks the same way, and its state."""
    hit = mesh.ray_hits(ref.mesh, start * 0.001, way, all_hits=True)
    row = hit["ray"]
    return row, hit["distance"] * 1000, (hit["normal"] * way[row]).sum(1), ref.mesh.face["state"][hit["face_id"]]


def _reach(ref: Reference, middle: Array, around: Array) -> tuple[Array, Array]:
    """From the middle of a ring through each of its places, how far it is to the reference, and whether that is skin.

    The innermost layer on either side of the body counts, and skin before clothes. NaN where there is nothing near.
    """
    far = np.linalg.norm(around - middle, axis=1)
    way = (around - middle) / far[:, None]
    near = {state: np.full(len(way), np.inf) for state in (LIMIT, MEASURE)}
    for side in (1, MIRROR):
        row, distance, outward, state = _rays(ref, np.tile(middle * side, (len(way), 1)), way * side)
        for key, best in near.items():
            use = (state == key) & (outward > 0.2) & (distance < 1.7 * far[row] + 15)
            np.minimum.at(best, row[use], distance[use])
    bare = np.isfinite(near[MEASURE])
    found = np.where(bare, near[MEASURE], near[LIMIT])
    return np.where(np.isfinite(found), found, np.nan), bare


@dataclass(frozen=True)
class _Ring:
    """A ring of the body that can move and grow from front to back and from side to side, but not change its shape."""

    at: Array
    shape: Array
    axes: Array  # front, side, along
    central: bool
    hold: tuple[float, float]  # how firmly it stays where it is, to the front and to the side

    @classmethod
    def of(cls, name: str, at: Array, places: Array) -> "_Ring":
        shape = places - at
        along = np.linalg.svd(shape, full_matrices=False)[2][2]
        front = unit(np.array([0.0, 0.0, 1.0]) - along * along[2])
        central = name.startswith(("trunk", "neck"))
        firm = 1.0 if name in ENDS else 0.3
        hold = (0.05, firm) if central else (firm, firm)
        return cls(at, shape, np.stack([front, np.cross(along, front), along]), central, hold)

    def terms(self) -> Array:
        """How far each place goes outwards for a move to the front and the side, and for a growth in both."""
        front, side = self.axes[:2]
        out = self.shape / np.linalg.norm(self.shape, axis=1)[:, None]
        aside = 0 * (out @ side) if self.central else out @ side
        return np.stack(
            [out @ front, aside, (self.shape @ front) * (out @ front), (self.shape @ side) * (out @ side)], 1
        )

    def moved(self, x: Array) -> Array:
        """The places of the ring after that."""
        own = self.shape @ self.axes.T * [x[2], x[3], 1]
        return np.asarray(self.at + (own + np.array([x[0], x[1], 0])) @ self.axes)


def _girths(cuts: dict[str, tuple[Array, Array]], ref: Reference, thickness: float) -> list[Array]:
    """Rings in a row along a limb or the trunk, as far out as skin is and no further than clothes, and evenly so."""
    rings = [_Ring.of(name, *cut) for name, cut in cuts.items()]
    count = len(rings)
    found = [_reach(ref, *cut) for cut in cuts.values()]
    far, bare = (np.concatenate(a) for a in zip(*found, strict=True))
    rows = np.zeros((len(far), count, 4))
    owner = np.repeat(np.arange(count), [len(r.shape) for r in rings])
    rows[np.arange(len(far)), owner] = np.concatenate([r.terms() for r in rings])
    use = np.isfinite(far)
    a, want, bare = rows[use].reshape(-1, 4 * count), np.where(bare, far, far - thickness)[use], bare[use]

    plain = np.tile([0.0, 0.0, 1.0, 1.0], count)
    even = np.kron(np.diff(np.eye(count), n=2, axis=0), np.diag([0.6, 0.6, 36, 36]))
    round_ = np.kron(np.eye(count), [[0, 0, 6, -6]])
    hold = np.concatenate([[*r.hold, 3, 3] for r in rings])
    rules = np.vstack([even, round_, np.diag(hold)])
    target = np.concatenate([np.zeros(len(even) + count), plain * hold])
    x = plain
    for _ in range(25):
        over = a @ x - want
        inside = TIGHT * np.clip(1 + over / LOOSE, 0, 1)
        weight = np.where(bare | (over > 0), np.minimum(1, np.sqrt(8 / np.maximum(1e-9, abs(over)))), inside)
        x = np.linalg.lstsq(np.vstack([a * weight[:, None], rules]), np.concatenate([want * weight, target]))[0]
    return [r.moved(row) for r, row in zip(rings, x.reshape(-1, 4), strict=True)]


def _shoulder_tops(cuts: Cuts, ref: Reference, thickness: float) -> tuple[list[Array], list[Array]]:
    """The top of the shoulder in three places, and where the reference has it."""
    source, goal = [], []
    for name in ("shoulder0", "shoulder1", "shoulder2"):
        middle, places = cuts.rings[name]
        top = places[0]
        far, bare = _reach(ref, np.array([top[0], middle[1], top[2]]), top[None])
        if np.isfinite(far[0]):
            room = middle[1] + far[0] - top[1] - (0 if bare[0] else thickness)
            source.append(top)
            goal.append(np.array([top[0], top[1] + (room if bare[0] or room < 0 else TIGHT * room), top[2]]))
    return source, goal


def _armpit(ref: Reference, near: Array, top: float, reach: float) -> Array | None:
    """The upper end of the gap between arm and trunk, dressed or not, below the height `top`. None without a gap."""
    heights = np.arange(near[1] - reach, min(near[1] + reach, top), 3)
    gap = np.full((2, 3, len(heights)), np.nan)
    for i, side in enumerate((1.0, -1.0)):
        for j, depth in enumerate((-15, 0, 15)):
            start = np.column_stack([0 * heights, heights, 0 * heights + near[2] + depth])
            row, x, outward, _ = _rays(ref, start, np.tile([side, 0.0, 0.0], (len(start), 1)))
            ok = abs(x - near[0]) < reach / 2
            trunk, arm = np.full(len(start), 1e9), np.full(len(start), -1e9)
            np.minimum.at(trunk, row[ok & (outward > 0)], x[ok & (outward > 0)])
            np.maximum.at(arm, row[ok & (outward < 0)], x[ok & (outward < 0)])
            gap[i, j] = np.where(arm > trunk + 2, (arm + trunk) / 2, np.nan)
    through = (np.isfinite(gap).sum(1) > 1).any(0)  # a hem can hide one of the three
    if not through.any():
        return None
    last = np.flatnonzero(through)[-1]
    return np.array([np.nanmean(gap[:, :, last]), heights[last], near[2]])


def place_clothed(start: kata.Geometry, ref: Reference, marks: Marks, thickness: float) -> kata.Geometry:
    """The start in the stance and girth of a clothed reference. `marks` also hold its left "elbow" and "knee"."""
    g = _pose(start, marks_of(start) | {name: center(start, name + ".L") for name in ("elbow", "knee")}, marks)
    cuts = Cuts(surface.subd_evaluate(g, level=1)[0], marks)
    own = np.array([cuts.side, cuts.armpit, cuts.joint[2]])
    under_shoulder = cuts.rings["shoulder2"][1][0, 1] - 0.045 * cuts.height
    armpit = _armpit(ref, own, under_shoulder, 0.07 * cuts.height)
    if armpit is not None:
        g = _pose(g, marks | {"armpit": own}, marks | {"armpit": armpit})
    ends = _about(np.array([marks["wrist"], marks["ankle"]]), marks["neck"][1])
    for _ in range(ROUNDS):
        cuts = Cuts(surface.subd_evaluate(g, level=1)[0], marks)
        rim = xyz(g)[ring(g, "neck")]
        cuts.rings["neck"] = rim.mean(0), rim[rim[:, 0] > -1]
        source, goal = _shoulder_tops(cuts, ref, thickness)
        for parts in (("leg", "trunk"), ("arm",), ("neck",)):  # the thigh runs on into the hips
            rings = {k: v for part in parts for k, v in cuts.rings.items() if k.startswith(part) and k != "trunk0"}
            source += [p for _, p in rings.values()]
            goal += _girths(rings, ref, thickness)
        g = level_neck(_warp(g, np.vstack([ends, *source]), np.vstack([ends, *goal]), 0.0015), marks)
    return moved(g, prepare_corners(xyz(g), vertices(g)))


def settle(  # noqa: PLR0913, PLR0917
    g: kata.Geometry,
    ref: Reference,
    layers: tuple[kata.Geometry, kata.Geometry],
    marks: Marks,
    side: Array,
    thickness: float,
) -> Array:
    """The points of `g` near the skin and under the clothes, by one stiff warp that no hem can mark.

    `layers`: that skin and those clothes. `side`: -1 for the points whose skin shows better on the other side.
    """
    base, quads = xyz(g), vertices(g)
    seen, shell = layers
    left = np.flatnonzero(base[:, 0] >= -1e-4)
    rows = left[np.unique(np.floor(base[left] / SPACING), axis=0, return_index=True)[1]]
    turn = np.where(side[rows, None] < 0, MIRROR, 1.0)
    ends = _about(np.array([marks["wrist"], marks["ankle"]]), marks["neck"][1])
    p, pressed = base, np.zeros(len(rows), bool)
    for smoothing in STIFF:
        at, n = p[rows], normals(p, quads)[rows]
        state = coverage(ref, at * turn)
        pull = towards(seen, at * turn, n * turn, 30) * turn
        bare = (state == MEASURE) & pull.any(1)
        room = np.fmin(clearance(shell, at, n, reach=30), clearance(shell, at * MIRROR, n * MIRROR, reach=30))
        push = np.minimum(room - thickness, 0)
        pressed |= (state == LIMIT) & (push < 0)  # other clothes hold nothing: beside skin they would leave a step
        use = (bare | pressed) & ~kept_plain(at, marks["arch"][1], marks["neck"])
        goal = at + np.where(bare[:, None], pull, n * np.nan_to_num(push)[:, None])
        p = xyz(_warp(g, np.vstack([base[rows[use]], ends]), np.vstack([goal[use], ends]), smoothing))
    return p
