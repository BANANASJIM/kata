"""Draw a lock of hair as three lines: its two edges and the crest between them. Millimetres and degrees.

The three lines and the narrow roots follow three-line-hair by YILING0013,
https://github.com/YILING0013/three-line-hair (MIT, © 2026 three-line-hair contributors). No code of it is used.
"""

import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike as Places

import kata
from kata.algorithms import hair, mesh, shape, surface
from kata.core.recipe import Use

sys.path.append(str(Path(__file__).resolve().parents[2] / "kata" / "scripts"))
from common import distances, geometry, known, unit

Array = np.ndarray
Lock = tuple[Array, Array, Array]  # edge A, edge B and crest T, each (n, 3) from root to tip
Layer = Mapping[str, Lock]
Values = float | Sequence[float]  # one number, or some spread evenly from root to tip
Direction = tuple[float, float]  # azimuth and elevation, in degrees
TAPER = ([0.28, 0.48, 0.66, 0.82, 0.93, 1], [0.82, 1, 0.94, 0.68, 0.31, 0])  # share of the length, share of the width


def _tangents(p: Array) -> Array:
    v = unit(np.diff(p, axis=0))
    return np.vstack((v[0], unit(v[:-1] + v[1:]), v[-1]))


def sample(points: Places, spacing: float) -> Array:
    """A smooth line through every drawn point."""
    p = np.array(points, float)
    way = _tangents(p)
    pieces = []
    for i, h in enumerate(np.diff(distances(p))):
        t = np.linspace(0, 1, max(3, int(np.ceil(h / spacing))), endpoint=False)[:, None]
        f = t * t * (3 - 2 * t)
        bend = h * t * (1 - t) * ((1 - t) * way[i] - t * way[i + 1])
        pieces.append(p[i] * (1 - f) + p[i + 1] * f + bend)
    return np.vstack([*pieces, p[-1]])


def _frame(p: Array, out: Places) -> tuple[Array, Array]:
    """Across and out at each point, carried along without twist."""
    way = _tangents(p)
    across = np.empty_like(way)
    across[0] = unit(np.cross(np.asarray(out, float), way[0]))
    for i in range(1, len(way)):
        half = unit(way[i] + way[i - 1])
        across[i] = across[i - 1] - 2 * half * np.dot(across[i - 1], half)
    return across, np.cross(way, across)


def _spread(values: Values, u: Array) -> Array:
    v = np.atleast_1d(np.asarray(values, float))
    return np.asarray(np.interp(u, np.linspace(0, 1, len(v)), v))


def stroke(  # noqa: PLR0913
    points: Places,
    width: Values,
    height: Values,
    out: Places,
    *,
    bias: Values = 0.22,
    roll: Values = 0,
    spacing: float = 6,
) -> Lock:
    """A lock along `points`, from root to tip.

    `width` from edge to edge and `height` of the crest over them. One number narrows by itself towards root and tip;
    of several, spread evenly along the lock, take care yourself. `out`: away from the head at the root. `bias`, from -1
    to 1, moves the crest towards edge A or B. `roll` turns the lock about itself, in degrees.
    """
    p = sample(points, spacing)
    d = distances(p)
    u = d / d[-1]
    across, outward = _frame(p, out)
    angle = np.radians(_spread(roll, u))[:, None]
    across, outward = (
        across * np.cos(angle) + outward * np.sin(angle),
        outward * np.cos(angle) - across * np.sin(angle),
    )

    def along(values: Values) -> Array:
        if np.ndim(values):
            return _spread(values, u)[:, None]
        at, share = TAPER
        narrow = np.interp(u, [0, min(0.1, 24 / d[-1]), *at], [0.018, 1 / 3, *share])
        return np.asarray(values * narrow)[:, None]

    half = across * along(width) / 2
    return p - half, p + half, p + half * _spread(bias, u)[:, None] + outward * along(height)


def apply_layer(c: kata.Character, name: str, locks: Layer, section: str = "crescent") -> kata.Character:
    """Two steps for all locks of a layer: their lines in `rails/<name>`, their surface in `hair/<name>`."""
    guides = {
        f"{key}/{side}": {"points": (np.asarray(line) / 1000).tolist(), "width": 0.00045}
        for key, lines in locks.items()
        for side, line in zip("ABT", lines, strict=True)
    }
    pairs = [[f"{key}/{side}" for side in "ABT"] for key in sorted(locks)]
    c = c.apply(hair.hair_guides, f"rails/{name}", id=f"{name}_draw", guides=guides)
    rails = kata.Live(f"rails/{name}")
    return c.apply(hair.hair_sheet, f"hair/{name}", id=f"{name}_loft", rails=rails, pairs=pairs, section=section)


def _use(c: kata.Character, step: str) -> Use | None:
    """The recipe that a step belongs to, if it is not one of the character itself."""
    return next((e for e in c.recipe.entries if isinstance(e, Use) and step.startswith(f"{e.id}/")), None)


def _guides(c: kata.Character, layer: str) -> tuple[str, dict[str, Any]]:
    """The step that draws a layer, and its lines. It may be a step of a recipe that `c` uses."""
    drawn = {s.id.rpartition("/")[2].removesuffix("_draw"): s for s in c.steps if s.id.endswith("_draw")}
    step = drawn[known(layer, drawn, "layer")]
    use = _use(c, step.id)
    shared = c.library.get(use.recipe, use.version).content if use else {}
    arrays = c.library.get(shared["arrays"]["asset"]).content.arrays if "arrays" in shared else {}
    return step.id, c.store.resolve(step.parameters["guides"], extra=arrays)


def read_lock(c: kata.Character, layer: str, name: str) -> dict[str, Array]:
    """The lines A, B and T of one lock, also of an opened recipe."""
    _, guides = _guides(c, layer)
    known(name, {k.rpartition("/")[0] for k in guides}, f"lock in {layer}")
    return {side: np.asarray(guides[f"{name}/{side}"]["points"]) * 1000 for side in "ABT"}


def revise_lock(c: kata.Character, layer: str, name: str, **lines: Array) -> kata.Character:
    """Change A, B or T of one lock, or several of them, and leave all others."""
    step, guides = _guides(c, layer)
    known(name, {k.rpartition("/")[0] for k in guides}, f"lock in {layer}")
    for side, points in lines.items():
        known(side, "ABT", "line")
        guides[f"{name}/{side}"]["points"] = (np.asarray(points) / 1000).tolist()
    use, inner = _use(c, step), step.rpartition("/")[2]
    if use is None:
        return c.revise(step, guides=guides)
    others = [c.store.resolve(change) for change in use.changes if change.get("revise") != inner]
    change = {"revise": inner, "parameters": {"guides": guides}}
    return c.replace(use.id, c.library.get(use.recipe, use.version), changes=[*others, change])


# ---- change a lock


def shift(lock: Lock, moves: Places, weights: tuple[float, float, float] = (1, 1, 1)) -> Lock:
    """Move a part of a lock. `moves`: rows of (share of the length, dx, dy, dz). `weights`: how much A, B and T go."""
    a, b, t = lock
    arc = distances((a + b) / 2)
    marks, *columns = np.asarray(moves, float).T
    delta = np.column_stack([np.interp(arc / arc[-1], marks, col) for col in columns])
    return a + weights[0] * delta, b + weights[1] * delta, t + weights[2] * delta


def _lower(rows: dict[str, Any], shifts: dict[str, Any]) -> None:
    for key, offset in shifts.items():
        group, index = key.rsplit("/", 1)
        row = rows[group]
        for line in [row["start"], *row["through"], row["end"]]:
            line[int(index)] = (np.asarray(line[int(index)]) + offset).tolist()


def close_slits(  # noqa: PLR0913
    reference: kata.Geometry,
    skin: kata.Geometry,
    read: dict[str, Any],
    *,
    pitch_m: float = 0.0015,
    step_m: float = 0.007,
    reach_m: float = 0.09,
) -> dict[str, Any]:
    """Try local inner locks. Return editable rows and the openings seen on the final loft."""

    def inspect(inner: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        draft = {**read, "rows": {**read["rows"], **inner}, "inner": list(inner)}
        guides, _ = surface.surface_trace_guides(skin, rows=draft["rows"], step_m=step_m)
        locks, loft = hair.hair_sheet(guides, pairs="named")
        fit = surface.coverage_raycast(
            skin, locks, reference=reference, read=draft, loft=loft, max_distance_m=reach_m, view_pitch_m=pitch_m
        )["fit"]
        return draft, fit

    draft, fit = inspect({})
    lowered = fit["lower_hidden"]
    if lowered:
        read = {**read, "rows": deepcopy(read["rows"])}
        _lower(read["rows"], lowered)
        draft, fit = inspect({})
    candidates = fit["inner_rows"]
    if candidates:
        _, probe = inspect(candidates)
        if probe["inset_m"]:
            _lower(candidates, probe["inset_m"])
            _, probe = inspect(candidates)
        kept = {
            key: candidates[key]
            for name in probe["useful_inner"]
            if name not in probe["inset_m"] and (key := name.rsplit("/", 1)[0]) in candidates
        }
        # Removing one candidate can uncover another root.
        while kept:
            draft, fit = inspect(kept)
            exposed = {name.rsplit("/", 1)[0] for name in fit["exposed_roots"]}
            if not exposed.intersection(kept):
                break
            kept = {key: row for key, row in kept.items() if key not in exposed}
        if draft["inner"] and not kept:
            draft, fit = inspect({})
    return {
        **draft,
        "lowered": lowered,
        "openings": fit["openings"],
        "exposed_roots": fit["exposed_roots"],
        "blocked": fit["blocked"],
    }


def finish_lock(  # noqa: PLR0913
    c: kata.Character,
    slot: str,
    lock: str,
    step: str,
    *,
    moves: Places = ((0, 0, 0, 0),),
    width: Values = 1,
) -> kata.Character:
    """Add a named offset to the free part of one fitted lock before lofting. Moves use millimetres."""
    rails = geometry(c, slot)
    known(lock, (key[7:-2] for key in rails.edge if key.startswith("region/") and key.endswith("/T")), "fitted lock")
    indices = []
    shared = np.zeros(len(rails.point["id"]), dtype=np.bool_)
    for key, mask in rails.edge.items():
        if key.startswith("region/") and "/edge/" in key:
            shared[rails.edge["point"][mask]] = True
    for side in "ABT":
        label = f"region/{lock}/{side}"
        pairs = rails.edge["point"][rails.edge[label]]
        indices.append(np.r_[pairs[0, 0], pairs[:, 1]])
    points = np.asarray(indices)
    original = rails.point["position"][points].astype(float) * 1000
    a, b, t = original
    mid = (a + b) / 2
    arc = distances(mid)
    factor = _spread(width, arc / arc[-1])[:, None]
    side = b - a
    half = side * factor / 2
    # Preserve the crest height and its share of the chord. The rims meet at a pointed tip.
    squared = (side * side).sum(axis=1, keepdims=True)
    lateral = np.divide(
        ((t - mid) * side).sum(axis=1, keepdims=True), squared, out=np.zeros_like(squared), where=squared > 0
    )
    crest = t + (factor - 1) * lateral * side
    changed = shift((mid - half, mid + half, crest), moves)
    free = ~shared[points].any(axis=0)
    ids = rails.point["id"][points[:, free]].ravel()
    delta = (np.asarray(changed) - original)[:, free].reshape(-1, 3) / 1000
    return c.apply(shape.offset, slot, id=step, geometry=kata.At(slot), ids=ids, delta=delta, frame="world")


def emerge(lock: Lock, visible_at: float, spread: float = 0.24) -> Lock:
    """Keep a lock thin while it is under another, up to the share `visible_at`, then let it open over `spread`."""
    a, b, t = lock
    middle = (a + b) / 2
    arc = distances(middle)
    u = np.clip((arc / arc[-1] - visible_at) / spread, 0, 1)
    gate = (0.14 + 0.86 * u**2 * (3 - 2 * u))[:, None]
    return middle + (a - middle) * gate, middle + (b - middle) * gate, middle + (t - middle) * gate


def axis(points: Places, radii: Values, out: Places) -> Callable[[float, float, float], Array]:
    """A function `at(share, angle, fraction)` that gives places round a shaft, to lay the locks of a tail on."""
    p = sample(points, 4)
    across, outward = _frame(p, out)
    u = distances(p) / distances(p)[-1]
    r = _spread(radii, u)[:, None]

    def at(share: float, angle: float, fraction: float) -> Array:
        v = np.radians(angle)
        q = p + fraction * r * (np.cos(v) * outward + np.sin(v) * across)
        return np.array([np.interp(share, u, col) for col in q.T])

    return at


# ---- the head under it


def radial(azimuth: Places, elevation: Places) -> Array:
    """Directions: 0, 0 is the front, +90 the character's left, elevation 90 up."""
    a, e = np.radians(azimuth), np.radians(elevation)
    return np.stack((np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)), axis=-1)


class Scalp:
    """Places on a head by direction from a point inside it, found with one batch of rays."""

    def __init__(self, head: kata.Geometry, center: Places, rim: Places) -> None:
        """`center`: inside the skull, in mm. `rim`: (azimuth, elevation) along the hairline from front to back."""
        self.center = np.asarray(center, float)
        self.rim = np.array(rim, float)
        a, e = np.meshgrid(np.arange(-180, 181, 2), np.arange(-70, 91, 2))
        ways = radial(a, e).reshape(-1, 3)
        hits = mesh.ray_hits(head, np.tile(self.center / 1000, (len(ways), 1)), ways)
        radii = np.full(len(ways), np.nan)
        radii[hits["ray"]] = 1000 * hits["distance"]
        self.radii = radii.reshape(a.shape)

    def on(self, azimuth: float, elevation: float, lift: float = 0) -> Array:
        """The place on the head in this direction, `lift` above it."""
        x, y = (azimuth + 180) % 360 / 2, (elevation + 70) / 2
        j, i = int(x), min(max(int(y), 0), len(self.radii) - 2)
        x, y = x - j, y - i
        r = np.array([1 - y, y]) @ self.radii[i : i + 2, j : j + 2] @ [1 - x, x]
        if not np.isfinite(r):
            message = f"No head at azimuth {azimuth}, elevation {elevation}"
            raise ValueError(message)
        return np.asarray(self.center + (r + lift) * radial(azimuth, elevation))

    def along(self, start: Direction, end: Direction, lifts: Values, count: int = 12) -> Array:
        """A line over the head, the shortest way from one direction to another.

        `lifts`: how high above the head, one number or some spread evenly. Below 0 it runs inside.
        """
        u = np.linspace(0, 1, count)
        one, other = radial(*start), radial(*end)
        angle = np.arccos(np.clip(one @ other, -1, 1))
        ways = unit(np.sin((1 - u) * angle)[:, None] * one + np.sin(u * angle)[:, None] * other)
        azimuth, elevation = np.degrees(np.arctan2(ways[:, 0], ways[:, 2])), np.degrees(np.arcsin(ways[:, 1]))
        heights = _spread(lifts, u)
        return np.array([self.on(a, e, h) for a, e, h in zip(azimuth, elevation, heights, strict=True)])

    def fall(self, azimuth: float, y: float, lift: float = 0) -> Array:
        """Straight down from the widest place in this direction, to the height `y`."""
        q = self.on(azimuth, 0, lift)
        q[1] = y
        return q

    def hairline(self, count: int, side: int = 1) -> list[tuple[float, float]]:
        """Directions of `count` places evenly along one half of the hairline."""
        azimuth = np.linspace(0, 180, 181)
        places = [self.on(side * a, np.interp(a, *self.rim.T)) for a in azimuth]
        d = distances(np.array(places))
        even = np.interp(np.linspace(0, d[-1], count), d, azimuth)
        return [(side * a, float(np.interp(a, *self.rim.T))) for a in even]

    def clear(self, lock: Lock, gap: float = 2) -> Lock:
        """Lift what lies in the head until it is `gap` above it. Only for a lock that follows the head."""

        def push(line: Array) -> Array:
            away = line - self.center
            r = np.linalg.norm(away, axis=1)
            way = away / r[:, None]
            azimuth, elevation = np.degrees(np.arctan2(way[:, 0], way[:, 2])), np.degrees(np.arcsin(way[:, 1]))
            floor = np.array([self.on(a, max(-70, e), gap) for a, e in zip(azimuth, elevation, strict=True)])
            need = np.maximum(0, np.linalg.norm(floor - self.center, axis=1) - r)
            soft = np.convolve(np.pad(need, 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], mode="valid")
            return np.asarray(np.maximum(need, soft)[:, None] * way)

        a, b, t = lock
        da, db = push(a), push(b)
        return a + da, b + db, t + (da + db) / 2


# ---- check


def _locks_of(g: kata.Geometry, faces: Array) -> tuple[Array, Array]:
    """Which lock each face belongs to, and how far along it the face is."""
    order = np.argsort(g.face["id"])
    rows = order[np.searchsorted(g.face["id"][order], faces)]
    first = np.cumsum(g.face["size"]) - g.face["size"]
    return g.face["curve_index"][rows], g.point["curve_u"][g.corner["point"][first[rows]]]


def inspect_locks(head: kata.Geometry, layers: Mapping[str, kata.Geometry]) -> list[str]:
    """Which locks go into the head, and from where to where; and which touch nothing, so that they may float."""
    names = {
        k: [n[7:-2] for n in sorted(g.face) if n.startswith("region/") and n.endswith("/A")] for k, g in layers.items()
    }
    pairs = [("skin", k) for k in layers] + list(combinations_with_replacement(layers, 2))
    found = mesh.intersecting_pairs({"skin": head, **layers}, pairs=pairs)["pairs"]
    notes = []
    loose = {k: set(range(len(n))) for k, n in names.items()}
    for (one, other), hits in found.items():
        met = np.concatenate([hits["crossing"], hits["touching"]])
        if not len(met):
            continue
        right, _ = _locks_of(layers[other], met[:, 1])
        if one == "skin":
            loose[other].difference_update(right.tolist())
            index, u = _locks_of(layers[other], hits["crossing"][:, 1])
            for i in np.unique(index):
                part = u[index == i]
                notes.append(f"{other}/{names[other][i]} in the head, {part.min():.2f} to {part.max():.2f} along it")
            continue
        left, _ = _locks_of(layers[one], met[:, 0])
        apart = (left != right) | (one != other)
        loose[one].difference_update(left[apart].tolist())
        loose[other].difference_update(right[apart].tolist())
    return notes + [f"{k}/{names[k][i]} touches nothing" for k, rest in loose.items() for i in sorted(rest)]


def root_warnings(groups: Mapping[str, Layer]) -> Iterable[str]:
    """Locks that are wide too early, and many that start in one place: both look like a cap from above."""
    for layer, locks in groups.items():
        starts = []
        for name, (a, b, _) in locks.items():
            d = distances((a + b) / 2)
            wide = np.linalg.norm(a - b, axis=1) / np.linalg.norm(a - b, axis=1).max()
            early = np.interp(min(0.1 * d[-1], 24), d, wide)
            if wide[0] > 0.08 or early > 0.5:
                yield f"{layer}/{name} starts {wide[0]:.2f} and is soon {early:.2f} of its width"
            starts.append(((a + b) / 2)[d < 0.35 * d[-1]])
        places = np.vstack([q[::4] for q in starts])
        near = sum(np.min(np.linalg.norm(places[:, None] - q[None], axis=-1), axis=1) < 6 for q in starts)
        if np.max(near) >= 12:
            yield f"{layer}: {np.max(near)} locks start within 6 mm of {places[np.argmax(near)].round().tolist()}"
