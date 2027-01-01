"""Find the five fingers or toes of a hand or foot by how its faces connect, and bring a start near it. Millimetres."""

from collections.abc import Iterable

import numpy as np

import kata
from kata.algorithms import deform, mesh, surface

Array = np.ndarray
HAND = ("thumb", "index", "middle", "ring", "little")
FOOT = tuple("toe_" + k for k in ("big", "second", "third", "fourth", "little"))


def xyz(g: kata.Geometry) -> Array:
    """The places of the points, in mm."""
    return np.asarray(g.point["position"], float) * 1000


def moved(g: kata.Geometry, p: Array) -> kata.Geometry:
    """The same mesh with its points at `p`, in mm."""
    return g.replace(point={"position": (p * 0.001).astype("f")})


def vertices(g: kata.Geometry) -> Array:
    """The point rows of each face, of a mesh whose faces all have one size."""
    return np.asarray(g.corner["point"]).reshape(-1, int(g.face["size"][0]))


def line(g: kata.Geometry, name: str) -> Array:
    """The point rows of a named line of the left side."""
    return np.unique(g.edge["point"][g.edge["region/" + name + ".L"]])


class _Peaks:
    """What is left above a height that comes down, and where two parts of it meet."""

    def __init__(self, g: kata.Geometry, axis: int) -> None:
        p = xyz(g)
        f = vertices(g)
        self.links: list[list[int]] = [[] for _ in p]
        for a, b in zip(f.ravel(), np.roll(f, -1, axis=1).ravel(), strict=True):
            self.links[a].append(b)
            self.links[b].append(a)
        y = p[:, axis]
        merges = self._merges(y)
        if len(merges) < 4:
            message = f"Found only {len(merges) + 1} digits. Check the wrist or ankle frame, open webs and welded skin."
            raise ValueError(message)
        largest = sorted(merges, reverse=True)[:4]
        self.tips = [int(np.argmax(y)), *[j for _, j, _, _ in largest]]
        self.tips.sort(key=lambda i: p[i, 0], reverse=(axis == 1))
        if not {i for _, _, i, _ in largest} <= set(self.tips):
            message = "A distal branch does not connect to the palm. Remove accessories and weld the skin."
            raise ValueError(message)
        self.webs = [a for _, _, _, a in largest]

    def _merges(self, y: Array) -> list[tuple[float, int, int, int]]:
        """Each place where two parts join: how high the lower peak stood over it, that peak, the other, the place."""
        root = np.arange(len(y))
        live = np.zeros(len(y), bool)

        def parent(a: int) -> int:
            while root[a] != a:
                root[a] = root[root[a]]
                a = root[a]
            return a

        merges = []
        for a in np.argsort(-y):
            live[a] = True
            for b in self.links[a]:
                if not live[b] or (i := parent(a)) == (j := parent(b)):
                    continue
                if y[i] < y[j]:
                    i, j = j, i
                if y[j] > y[a]:
                    merges.append((y[j] - y[a], j, i, a))
                root[j] = i
        return merges


class Sections:
    """The digits of a hand (along +Y) or a foot (along +Z), each with the height of its web and its tip."""

    def __init__(self, g: kata.Geometry, hand: bool) -> None:  # noqa: FBT001
        self.g = g
        self.p = xyz(g)
        self.axis = 1 if hand else 2
        self.cross = [0, 3 - self.axis]
        self.names = HAND if hand else FOOT
        peaks = _Peaks(g, self.axis)
        self.tips, self._links = peaks.tips, peaks.links
        f = vertices(g)
        self.edges = np.unique(np.sort(np.c_[f.ravel(), np.roll(f, 1, axis=1).ravel()], axis=1), axis=0)
        self.label = np.full(len(self.p), -1)
        self.exclude: list[int] = []
        self.shortage = 0.0
        self.cuff_y_mm = 0.0
        self.heel: dict[str, float] = {}
        y = self.p[:, self.axis]
        level, webs = [], sorted(peaks.webs, key=lambda m: -y[m])
        for j, seed in enumerate(self.tips):
            others = [t for t in self.tips if t != seed]
            cut = next((y[k] for k in webs if y[k] < y[seed] and self.flood(seed, y[k])[others].any()), y[webs[-1]])
            branch = self.flood(seed, np.nextafter(cut, np.inf))
            if branch[others].any() or not branch.any():
                message = "Five separate digit branches required; check frame and surface islands"
                raise ValueError(message)
            self.label[branch] = j
            level.append(cut)
        self.level = np.array(level)
        self.end = y[self.tips]

    def flood(self, i: int, h: float) -> Array:
        """What is connected to point `i` above the height `h`."""
        allowed = self.p[:, self.axis] >= h
        seen = np.zeros(len(self.p), bool)
        seen[i] = True
        stack = [i]
        while stack:
            for j in self._links[stack.pop()]:
                if allowed[j] and not seen[j]:
                    seen[j] = True
                    stack.append(j)
        return seen

    def cut(self, h: float, j: int | None = None, axis: int | None = None) -> Array:
        """Where the edges cross the height `h`, of the whole or of digit `j`."""
        a = self.axis if axis is None else axis
        above = self.p[:, a] >= h if j is None else self.flood(self.tips[j], h)
        i, k = self.edges[above[self.edges[:, 0]] != above[self.edges[:, 1]]].T
        if not len(i):
            low, high = self.p[:, a].min(), self.p[:, a].max()
            message = (
                f"Missing {'XYZ'[a]} section at {h:.2f} mm. Reference spans {low:.2f} to {high:.2f} mm. "
                "Include the wrist or ankle and adjoining skin."
            )
            raise ValueError(message)
        u = self.p[i]
        d = self.p[k] - u
        return np.asarray(u + ((h - u[:, a]) / d[:, a])[:, None] * d)

    def at(self, j: int, t: float) -> Array:
        """The section of digit `j` at the share `t` of its free length."""
        return self.cut(self.level[j] + t * (self.end[j] - self.level[j]), j)

    def target(self) -> kata.Geometry:
        """The reference with a region for each digit. Faces across a web belong to both, never to two shafts."""
        label = self.label[vertices(self.g)]
        masks = {"region/" + n: np.logical_or(label == j, label < 0).all(1) for j, n in enumerate(self.names)}
        out = self.g.replace(face=masks)
        if self.exclude:
            out = mesh.extract_faces(out, faces=out.face["id"][~np.isin(out.face["id"], self.exclude)])[0]
        return out


# ---- bring the start near


def _marks(c: Array, axes: Iterable[int], width: float = 1.0) -> Array:
    low, high = c.min(0), c.max(0)
    mid = (low + high) / 2
    steps = np.eye(3)[list(axes)] * (high - low) * 0.5 * width
    return np.vstack((mid + steps, mid - steps))


def _landmarks(s: Sections, hand: bool, cutoff: float) -> Array:  # noqa: FBT001
    out: list[Array] = []
    for j in range(len(s.names)):
        for t in (0.15, 0.42, 0.69, 0.87):
            out.extend(_marks(s.at(j, t), s.cross, 0.82))
        top = s.at(j, 0.985)
        out.append((top.max(0) + top.min(0)) / 2)
    if hand:
        for h in (cutoff, cutoff * 0.54, 0, *(s.level[0] * t for t in (0.32, 0.63, 0.87))):
            out.extend(_marks(s.cut(h), [0, 2]))
        return np.array(out)
    back = s.p[:, 2].min()
    length = np.mean(s.level) - back
    for t in (0.08, 0.2, 0.33, 0.47, 0.62, 0.76, 0.9, 0.965):
        z = back + length * t
        c = s.cut(z)
        if t < 0.75:  # follow the sole: the shin above it is no thickness of the foot
            sole = c[:, 1].min()
            out.append(np.array([0.5 * (c[:, 0].min() + c[:, 0].max()), sole, z]))
            out.extend(_marks(c[c[:, 1] < sole + length * 0.28], [0]))
        else:
            out.extend(_marks(c, [0, 1]))
    for t in (0.75, 0.9, 0.998):
        out.extend(_marks(s.cut(t * cutoff, axis=1), [0, 2]))
    return np.array(out)


def _rims(s: Sections) -> list[Array]:
    """The heights of the points of each open rim."""
    rows = dict(zip(s.g.point["id"], s.p[:, 1], strict=True))
    return [np.array([rows[i] for i in loop]) for loop in mesh.boundary_loops(s.g)]


def _wrist_height(ref: Sections, rim: float) -> float:
    low = ref.p[:, 1].min()
    if low >= 0:
        message = f"Reference starts at Y={low:.2f} mm and does not reach the wrist. Supply the wrist and forearm."
        raise ValueError(message)
    rims = _rims(ref)
    if rims:  # a slanted cut gives a full section only above its highest edge
        low = min(rims, key=lambda a: float(np.median(a))).max()
    if low >= 0:
        message = "The wrist rim is incomplete. Include the forearm."
        raise ValueError(message)
    return float(max(rim, low * 0.997))


def _ankle_height(ref: Sections, own: Sections, rim: float) -> float:
    """Scale only what lies above the sole at the ankle: both feet can already stand on their toes."""
    scale = np.ptp(ref.p[:, 2]) / np.ptp(own.p[:, 2])
    before, after = (float(s.cut(0)[:, 1].min()) for s in (own, ref))
    height = float(after + scale * (rim - before))
    ref.heel = {"source_mm": before, "target_mm": after, "scale": float(scale), "requested_cuff_mm": height}
    cut = max(_rims(ref), key=lambda a: float(np.median(a)), default=None)
    if cut is not None and np.median(cut) > 0.6 * height:  # a short shin: use its last whole ring
        ref.shortage = max(0.0, height - float(cut.min()))
        height = min(height, float(cut.min()))
    return height


def prepose(cage: kata.Geometry, ref: Sections, hand: bool) -> kata.Geometry:  # noqa: FBT001
    """The cage of the start carried to the fingers or toes of the reference by one smooth warp."""
    own = Sections(surface.subd_evaluate(cage, level=1)[0], hand)
    cuff = line(cage, "hand_cuff" if hand else "foot_cuff")
    rim = float(xyz(cage)[cuff, 1].mean())
    height = _wrist_height(ref, rim) if hand else _ankle_height(ref, own, rim)
    ref.cuff_y_mm = height
    source, target = (_landmarks(s, hand, h * 0.997) for s, h in ((own, rim), (ref, height)))
    warped, _ = deform.rbf_warp(cage, source * 0.001, target * 0.001, kernel="biharmonic", smoothing=0.0006)
    p = xyz(warped)
    p[cuff, 1] = height
    return moved(cage, p)
