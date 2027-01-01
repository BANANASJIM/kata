"""Pull a start head onto a reference head in one go: the lines that matter are found on the reference, all together.

    head = match(ref, library)
    head = adjust(head, move)  # then what still differs, by hand

It needs a start head with the named lines of a face. Only curves read back from Kata's own surface go into the recipe:
no place of the reference mesh does.
"""

import warnings
from collections.abc import Collection, Iterable, Sequence
from typing import Any

import numpy as np

import kata
from head_kit import CAGE, Curves, Move, distances, ease, geometry, keep_curves, move_curves, near, reshape, start
from kata.algorithms import mesh, surface, topology

Row = np.ndarray  # (n, 3) places in order

mm = 1e-3
BOTTOM = np.array([0, 0, 0.031])  # of the chin, where every start head and reference has it
# How evenly each place turns: little for small forms, 1 for all that is not named
FAIR = {"nose": 0.03, "upper_lip": 0.05, "lower_lip": 0.05, "ear.L": 0.1}
READ_BACK = {"default": 1e-4, "neck": 5e-5, "mastoid.L": 5e-5, "jaw.L": 6e-5, "upper_lip": 3e-5, "lower_lip": 3e-5}


# ---- outlines: rows of points


def _at(p: Row, where: np.ndarray) -> Row:
    along = distances(p)
    return np.stack([np.interp(where, along, p[:, k]) for k in range(3)], 1)


def _even(p: Row, n: int = 160) -> Row:
    return _at(p, np.linspace(0, distances(p)[-1], n))


def _soft(p: Row, n: int) -> Row:
    """Without its corners, smoothed n times; the ends stay."""
    p = _even(p)
    for _ in range(n):
        p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    return p


def _cut(g: kata.Geometry, origin: Sequence[float], normal: Sequence[float] | np.ndarray) -> list[Row]:
    outlines = surface.surface_section(g, {"origin": origin, "normal": normal})["outlines"]
    return [np.asarray(line["points"], float) for line in outlines]


def _goal(p: Row, tolerance: float = 0.1 * mm, start: Sequence[int] | None = None) -> dict[str, Any]:
    fit = surface.curve_fit(p, "p", tolerance_m=tolerance)
    for warning in fit["warnings"]:
        print("curve_fit:", warning)
    return {"curve": fit["curve"], **({"start": start} if start else {})}


def _between(loop: Row, a: int, b: int, *, upper: bool) -> Row:
    """The upper or lower part of a rim, from place a to place b."""
    loop = np.roll(loop, -a, 0)
    j = (b - a) % len(loop)
    one, other = loop[: j + 1], np.r_[loop[j:], loop[:1]][::-1]
    return one if (one[:, 1].mean() > other[:, 1].mean()) == upper else other


class _Rows:
    """The named lines of a cage: their points, and where these lie on the smooth head."""

    def __init__(self, cage: kata.Geometry) -> None:
        self.cage = cage
        limit = surface.subd_evaluate(cage, level=1)[0]
        self.at = dict(zip(limit.point["id"].tolist(), limit.point["position"].astype(float), strict=True))

    def ids(self, name: str) -> list[int]:
        return list(topology.trace_loop(self.cage, name)["point_ids"])

    def outline(self, ids: Iterable[int]) -> Row:
        return np.array([self.at[i] for i in ids])

    def meeting(self, a: str, b: str) -> int:
        return next(iter(set(self.ids(a)) & set(self.ids(b))))


# ---- the lines of the reference


def _borders(skin: kata.Geometry) -> list[Row]:
    at = dict(zip(skin.point["id"].tolist(), skin.point["position"].astype(float), strict=True))
    return [np.array([at[int(i)] for i in loop]) for loop in mesh.boundary_loops(skin)]


def _without_hem(skin: kata.Geometry, borders: list[Row], rim: Row, wide: float = 8 * mm) -> kata.Geometry:
    """The skin without its edge over the forehead, which many models turn in where hair hides it."""
    top = max(borders, key=lambda o: o[:, 1].max())
    top = top[top[:, 1] > rim[:, 1].max() + 2 * wide]  # leave the sides intact around the ears
    if not len(top) or np.ptp(top[:, 0]) < 60 * mm:
        return skin  # a whole skull
    x = skin.point["position"][skin.corner["point"]].reshape(-1, 3, 3).mean(1)
    far = np.concatenate([np.linalg.norm(q[:, None] - top[None], axis=2).min(1) for q in np.array_split(x, 200)])
    out: kata.Geometry
    out, _ = mesh.extract_faces(skin, faces=skin.face["id"][far > wide])
    return out


def _eye_rim(borders: list[Row]) -> Row:
    rims = [o for o in borders if o[:, 0].min() > 8 * mm and o[:, 2].min() > 5 * mm and np.ptp(o[:, 0]) > 15 * mm]
    if not rims:
        msg = (
            "the reference has no opening for the eye. Leave out the eyeball, the cup behind the lids and the lashes "
            "(list_pieces with seams=True), or draw both lids by hand and give them as `lids`"
        )
        raise ValueError(msg)
    rim = max(rims, key=len)
    return _even(np.r_[rim, rim[:1]], 401)[:-1]


def _lids(rim: Row) -> Curves:
    outer, inner = int((rim[:, 0] + 0.15 * rim[:, 1]).argmax()), int(rim[:, 0].argmin())
    return {
        name: _goal(_soft(_between(rim, outer, inner, upper=upper), 12), 0.05 * mm)
        for name, upper in (("eye_upper.L", True), ("eye_lower.L", False))
    }


def _lips(borders: list[Row]) -> tuple[Row, Row, Row]:
    """Upper rim, lower rim and the line between them, from the middle to the corner.

    Read across the mouth from side to side, for lips that touch in the middle leave two openings, or a crossed one.
    """
    rims = [o for o in borders if abs(o[:, 0]).min() < 4 * mm and o[:, 2].min() > 0 and np.ptp(o[:, 1]) < 15 * mm]
    if not rims:
        msg = "the lips of the reference have no opening: leave out the pieces that line the mouth, and the teeth"
        raise ValueError(msg)
    # an opening of one side only counts as the one of +x
    rims = [o * [np.sign(o[:, 0].mean()), 1, 1] if abs(o[:, 0].mean()) > mm else o for o in rims]
    a, b = np.concatenate(rims), np.concatenate([np.roll(o, -1, 0) for o in rims])
    corner = a[a[:, 0].argmax()]
    rows = []
    for x in np.linspace(max(0, a[:, 0].min()), corner[0], 80, endpoint=False):
        across = (a[:, 0] - x) * (b[:, 0] - x) <= 0
        t = (x - a[across, 0]) / np.where(b[across, 0] == a[across, 0], 1, b[across, 0] - a[across, 0])
        q = a[across] + t[:, None] * (b[across] - a[across])
        rows.append((q[q[:, 1].argmax()], q[q[:, 1].argmin()]))
    upper, lower = (_soft(np.r_[[r[k] for r in rows], corner[None]], 3) for k in (0, 1))
    line = _soft(0.3 * upper + 0.7 * lower, 6)
    line[0, 0] = 0
    return upper, lower, line


def _shut(skin: kata.Geometry, upper: Row, lower: Row, line: Row, reach: float = 4 * mm) -> kata.Geometry:
    """The skin with both lips brought to one line, and the surface round them with it."""
    p = skin.point["position"].astype(float).copy()
    close = np.flatnonzero(np.linalg.norm((p - line.mean(0)) * [0, 1, 1], axis=1) < 12 * mm)
    q = p[close] * [1, 1, 1]
    q[:, 0] = abs(q[:, 0])
    far = np.stack([np.linalg.norm(q[:, None] - rim[None], axis=2) for rim in (upper, lower)])
    closest, far = far.argmin(2), far.min(2)
    much = ease(1 - far.min(0) / reach)
    share = far[::-1] ** 4 / np.maximum((far**4).sum(0), 1e-30)  # round the corner with both rims
    move = share[0][:, None] * (line - upper)[closest[0]] + share[1][:, None] * (line - lower)[closest[1]]
    p[close] += move * much[:, None] * np.c_[np.sign(p[close, 0]), np.ones((len(q), 2))]
    return skin.replace(point={"position": p.astype("f")})


def _beyond(closed: kata.Geometry, line: Row, far: float = 0.8 * mm) -> Row:
    """On from the corner of the mouth over the cheek; without it the corner ends in a pit, or keeps a smile."""
    end = line[-1]
    normal = np.cross((end - line[-8]) * [1, 0.3, 1], [0, 0, 1.0])
    ways = []
    for outline in _cut(closed, end, normal / np.linalg.norm(normal)):
        p = _even(outline, max(2, int(distances(outline)[-1] / 5e-5)))
        k = int(np.linalg.norm(p - end, axis=1).argmin())
        if np.linalg.norm(p[k] - end) < 0.5 * mm:
            ways += [w[distances(w) <= far] for w in (p[k:], p[: k + 1][::-1]) if distances(w)[-1] >= far]
    ways = [w for w in ways if w[-1, 0] > end[0]]
    return _soft(np.r_[end[None], max(ways, key=lambda w: w[-1, 0])[8:]], 4) if ways else line[-1:]


def _mouth(closed: kata.Geometry, line: Row, rows: _Rows) -> Curves:
    line = line[distances(line) <= distances(line)[-1] - 0.3 * mm]
    inside = distances(line) <= distances(line)[-1] - 1 * mm  # the lips of the start part a little before the end
    seam = line[inside]
    corner = [rows.meeting(f"{n}_upper.L", f"{n}_lower.L") for n in ("mouth", "lip1", "lip2")]
    end = _soft(np.r_[seam[-1:], line[~inside], _beyond(closed, line)[1:]], 6)
    return {
        "mouth_upper.L": _goal(seam, 0.05 * mm),
        "mouth_lower.L": _goal(seam[::-1], 0.05 * mm),
        "mouth_corner.L": _goal(end, 0.05 * mm, corner),
    }


def _profile(closed: kata.Geometry, first: np.ndarray, rows: _Rows) -> Curves:
    """The midline from the closed lips up to the root of the nose, and down to the bottom of the chin."""
    halves = [_even(p * [0, 1, 1], 1500) for p in _cut(closed, [1e-5, 0, 0], [1, 0, 0]) if np.ptp(p[:, 1]) > 15 * mm]

    def lined(p: Row) -> Row:
        """From the lips on, and bent to the closed line there."""
        p = p[int(np.linalg.norm(p - first, axis=1).argmin()) :]
        return np.asarray(p + (first - p[0]) * (np.clip(1 - distances(p) / (4 * mm), 0, 1) ** 2)[:, None])

    def runs(p: Row) -> list[Row]:
        k = int(np.linalg.norm(p - first, axis=1).argmin())
        return [w for w in (p[k:], p[: k + 1][::-1]) if len(w) > 20]

    ways = [w for p in halves for w in runs(p) if np.linalg.norm(w[0] - first) < 3 * mm]
    up = lined(max(ways, key=lambda w: w[min(200, len(w) - 1), 1]))
    down = lined(min(ways, key=lambda w: w[min(200, len(w) - 1), 1]))
    up = up[np.maximum.accumulate(up[:, 1]) < 100 * mm]  # stop before a complete skull comes down the back
    tip = int(up[:, 2].argmax())
    root = tip + int(up[tip:, 2].argmin())
    ahead = down[:, 2] > up[tip, 2] - 45 * mm
    chin = int(np.where(ahead, down[:, 1], 1).argmin())
    brow = sorted(rows.ids("mid_brow"), key=lambda i: rows.at[i][1])
    brow = brow[: min(range(len(brow)), key=lambda k: rows.at[brow[k]][2]) + 1]
    out = {}
    for p, run in (
        (up[: tip + 1], ("mid_lip_top_in", "mid_lip_top", "mid_philtrum", "mid_nose_under")),
        (up[tip : root + 1], ("mid_nose", "mid_brow<")),
        (down[: chin + 1], ("mid_lip_low_in", "mid_lip_low", "mid_chin_hollow", "mid_chin")),
    ):
        ids = {n: brow if n == "mid_brow<" else rows.ids(n) for n in run}
        names = [n for n in run if len(ids[n]) > 1]
        ends = np.cumsum([0, *(distances(rows.outline(ids[n]))[-1] for n in names)])
        ends = ends / ends[-1] * distances(p)[-1]
        for name, a, b in zip(names, ends, ends[1:], strict=False):
            out[name] = _goal(_at(p, np.linspace(a, b, 60)), 0.06 * mm, brow if name == "mid_brow<" else None)
    return out


def _neck_ring(skin: kata.Geometry, base: kata.Geometry) -> Curves:
    """The level end of the neck: round the neck of the reference where it has one so far down, else as it is."""
    end = -15 * mm
    rings = [p for p in _cut(skin, [0, end, 0], [0, 1, 0]) if np.ptp(p[:, 0]) > 40 * mm and np.ptp(p[:, 2]) > 40 * mm]
    closed = [p for p in rings if np.linalg.norm(p[0] - p[-1]) < 2 * mm and np.ptp(p[:, 0]) < 90 * mm]
    if not closed:
        own = surface.subd_curves(base, ["neck_ring.L"])["curves"]
        return move_curves(own, lambda x: x * [1, 0, 1] + [0, end, 0])
    ring = min(closed, key=lambda p: np.ptp(p[:, 0]))
    ring = ring[ring[:, 0] >= 0]
    ring = ring[np.argsort(np.arctan2(ring[:, 0], ring[:, 2] - ring[:, 2].mean()))]
    ring[[0, -1], 0] = 0
    return {"neck_ring.L": _goal(ring)}


# ---- the pull


def _towards(cage: kata.Geometry, rim: Row, line: Row, ref: kata.Geometry) -> Move:
    """A first move of the start head: eyes, ears and mouth, each as a whole, to where the reference has them.

    A head of another size is scaled first, or the skull, which the reference does not show, stays too small or large.
    """
    rows, steps = _Rows(cage), []
    eye = rows.outline(rows.ids("eye_upper.L") + rows.ids("eye_lower.L"))
    middle = [(p.min(0) + p.max(0)) / 2 for p in (eye, rim)]
    size = float(np.sqrt((middle[1][:2] / middle[0][:2]).prod()))
    size = size if abs(size - 1) > 0.05 else 1.0

    def scaled(x: Row) -> Row:
        return np.asarray(BOTTOM + (x - BOTTOM) * size)

    def bring(own: Row, want: Row, fade: float) -> None:
        (a, b), (c, d) = ((p.min(0), p.max(0)) for p in (own, want))
        scale = np.clip((d - c) / np.maximum(b - a, 5 * mm), 0.6, 1.6)
        steps.append(((a + b) / 2, (b - a) / 2, (c + d) / 2, scale, fade * mm))

    # The outer rim stands clear of the scalp. Bring it within reach before fitting both sides.
    ear = rows.outline(rows.ids("ear_rim_front.L") + rows.ids("ear_rim_back.L"))
    p = ref.point["position"]
    side = p[(p[:, 1] > line[0, 1]) & (p[:, 1] < 1.35 * middle[1][1])]
    rim_of = [q[q[:, 0] > q[:, 0].max() - 8 * mm] for q in (scaled(ear), side)]
    bring(rim_of[0], rim_of[1], 22)
    bring(scaled(eye), rim, 14)
    slit = scaled(rows.outline(rows.ids("mouth_upper.L")))
    wide = line[-1, 0] / slit[:, 0].max() - 1
    down = (line.mean(0) - slit.mean(0)) * [0, 1, 1]

    def move(x: Row) -> Row:
        x = scaled(x)
        total = near(x, slit.mean(0) * [0, 1, 1], np.array([22, 11, 25]) * mm) * (x * [wide, 0, 0] + down)
        for centre, half, goal, scale, fade in steps:
            outside = np.maximum(abs(x - centre) - half, 0) / fade
            much = ease(x[:, :1] / 0.02) * np.exp(-(outside**2).sum(1))[:, None]
            total = total + much * (goal + (x - centre) * scale - x)
        return np.asarray(x + total)

    return move


def match(  # noqa: PLR0913
    ref: kata.Geometry,
    library: kata.Library,
    name: str = "head.start_nelly",
    *,
    move: Move | None = None,
    lids: Curves | None = None,
    lines: Curves | None = None,
    drop: Collection[str] = (),
    free: Collection[str] = (),
    step: str = "match",
) -> kata.Character:
    """The start head `name` pulled onto `ref` (from `reference`), as a character whose recipe holds curves alone.

    Face and ears share one target. The start supplies the skull where the reference has none.

    `move`: your own first move, in place of the one that is found. `lids`: both lids as from `curve_trace`, where the
    reference has no clean opening. `lines`: more curves, {name: {"curve": ...}}. `drop`: names of found lines to leave
    out. `free`: regions of the cage that the reference should not pull, such as "neck" under a collar.
    """
    head = start(library, name)
    borders = _borders(ref)
    upper, lower, line = _lips(borders)
    if lids:
        rim = np.array([p for goal in lids.values() for p in goal["curve"]["controls"].values()])
    else:
        rim = _eye_rim(borders)
    closed = _shut(ref, upper, lower, line)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kata.StepWarning)  # this first placement is temporary
        first = reshape(head, move or _towards(geometry(head, CAGE), rim, line, ref), name)
    base = geometry(first, CAGE)
    rows = _Rows(base)
    goals = {**_mouth(closed, line, rows), **(lids or _lids(rim)), **_profile(closed, line[0], rows)}
    goals |= _neck_ring(ref, base) | (lines or {})
    goals = {k: v for k, v in goals.items() if k not in drop}
    regions = {k: {"fair": v} for k, v in FAIR.items()} | {"eye_socket.L": {"fair": 0.19, "weight": 0.75}}
    regions |= {r: {"weight": 0.0} for r in ("mouth_inside", *free)}
    # The back of the mouth cavity shows through a bare eye from above once the eyes come down: draw it in
    rear = surface.subd_curves(base, ["mouth_in5.L", "mouth_in6.L"])["curves"]
    goals |= move_curves(rear, lambda x: x + ease((0.028 - x[:, 2:3]) / 0.021) * [0, -0.003, 0.006])
    pull = {"curves": goals, "mirror": True, "regions": regions, "settle": True}
    laid, report = surface.subd_fit(base, _without_hem(closed, borders, rim), settings=pull)
    for warning in report["warnings"]:
        print("on the reference:", warning)
    off = {k: round(v["max_m"] * 1000, 2) for k, v in report["curves"].items() if v["max_m"] > 0.4 * mm}
    print("laid on the reference;", f"lines off by mm: {off}" if off else "every line within 0.4 mm")

    head = keep_curves(head, laid, step=step, tolerance_m=READ_BACK)
    sides = ["upper.L", "lower.L"]
    even = {
        "vertices": {"union": [f"lid{k}_{s}" for s in sides for k in (1, 2, 3)]},
        "keep": [f"eye_{s}" for s in sides],
        "mirror": True,
        "fair": 3.0,
        "hinge": 0.04,
        "max_move_m": 1.4e-3,
    }
    return head.apply(surface.subd_fair, CAGE, id=f"{step}_lids", settings=even)
