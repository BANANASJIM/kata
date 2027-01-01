"""Bring the start body to the height, stance and girth of a reference with one smooth warp. Millimetres."""

import numpy as np

import kata
from kata.algorithms import deform, skin, surface
from pose_branches import Array, xyz
from pose_inspect import MEASURE
from take_ref import unit

Marks = dict[str, Array]  # middle of the left "wrist" and "ankle" and of the "neck", and the top of the "arch", in mm


def ring(g: kata.Geometry, name: str) -> Array:
    """The point rows of a named line, sides written out."""
    return np.unique(g.edge["point"][g.edge["region/" + name]])


def center(g: kata.Geometry, name: str) -> Array:
    """The middle of a named line, in mm."""
    return np.asarray(xyz(g)[ring(g, name)].mean(0))


def marks_of(g: kata.Geometry) -> Marks:
    """Those of a start body."""
    low = xyz(g)[ring(g, "pelvic_arch"), 1].min()
    return {
        "neck": center(g, "neck"),
        "wrist": center(g, "wrist.L"),
        "ankle": center(g, "ankle.L"),
        "arch": np.array([0, low, 0]),
    }


def level_neck(g: kata.Geometry, marks: Marks) -> kata.Geometry:
    """`g` with its neck opening level at the height of the mark."""
    p = g.point["position"].copy()
    p[ring(g, "neck"), 1] = marks["neck"][1] * 0.001
    return g.replace(point={"position": p})


class Cuts:
    """Places round trunk, shoulders, arms and legs that mean the same on any body, found by cutting it across."""

    TURN = np.radians(np.arange(0, 360, 45))
    HALF = np.radians(np.arange(0, 181, 30))  # from the front over the left side to the back

    def __init__(self, g: kata.Geometry, marks: Marks, armpit: float | None = None) -> None:
        """`armpit`: where to take it, as a share of the way from arch to neck, if sleeves hide the gap."""
        self.g = g
        self.marks = marks
        self.height = float(marks["neck"][1])
        self.arch = float(marks["arch"][1])
        self.rings: dict[str, tuple[Array, Array]] = {}  # middle, and the places round it
        found = self._armpit()
        if found is None and armpit is not None:
            found = self.arch + armpit * (self.height - self.arch)
        if found is None:
            message = "The arms of the start never leave its trunk"
            raise ValueError(message)
        self.armpit = found
        self.share = (found - self.arch) / (self.height - self.arch)
        self._trunk()
        self._shoulder()
        self._arm()
        self._leg()

    def _outlines(self, at: Array, normal: Array, *, whole: bool = True) -> list[Array]:
        """The outlines of a cut. `whole`: without those that stop at the edge of a hem or of cut-off skin."""
        plane = {"origin": (at * 0.001).tolist(), "normal": normal.tolist()}
        lines = surface.surface_section(self.g, plane)["outlines"]
        least = 0.03 * self.height / 1000
        return [np.asarray(o["points"]) * 1000 for o in lines if o["length_m"] > least and (o["closed"] or not whole)]

    def _level(self, y: float) -> list[Array]:
        return self._outlines(np.array([0, y, 0]), np.array([0.0, 1.0, 0.0]))

    def _middle(self, y: float) -> Array | None:
        """The outline of the trunk at a height."""
        across = [p for p in self._level(y) if p[:, 0].min() < -5 and p[:, 0].max() > 5]
        return max(across, key=lambda p: float(np.ptp(p[:, 0]))) if across else None

    def _armpit(self) -> float | None:
        """Going up from the waist, the height at which the outline of the trunk suddenly takes in the arm."""
        before = None
        for y in np.arange(self.arch + 0.4 * (self.height - self.arch), self.height - 0.02 * self.height, 3):
            line = self._middle(float(y))
            wide = None if line is None else float(line[:, 0].max())
            if before is not None and wide is not None and wide - before > 0.018 * self.height:
                return float(y) - 3
            before = wide
        return None

    def _add(self, name: str, line: Array, normal: Array, front: Array, turn: Array) -> None:
        """Where rays from the middle of an outline leave it, turned from `front` about `normal`."""
        side = np.cross(normal, front)
        u, v = line @ front, line @ side
        a, b = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
        middle = line.mean(0) + (a - u.mean()) * front + (b - v.mean()) * side
        ways = np.cos(turn)[:, None] * [1, 0] + np.sin(turn)[:, None] * [0, 1]
        p = np.stack([u - a, v - b], 1)
        q = np.roll(p, -1, 0)
        cross_p = ways[:, :1] * p[:, 1] - ways[:, 1:] * p[:, 0]
        cross_q = ways[:, :1] * q[:, 1] - ways[:, 1:] * q[:, 0]
        hit = (cross_p <= 0) != (cross_q <= 0)
        t = np.where(hit, cross_p / np.where(hit, cross_p - cross_q, 1), 0)
        far = np.where(hit, ways @ p.T + t * (ways @ q.T - ways @ p.T), 0).max(1)
        if (far > 0).all():
            self.rings[name] = middle, middle + far[:, None] * (ways[:, :1] * front + ways[:, 1:] * side)

    def _trunk(self) -> None:
        up, front = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
        for i, t in enumerate(np.linspace(0.02, 0.98, 9)):
            line = self._middle(self.arch + t * (self.armpit - self.arch))
            if line is not None:
                self._add(f"trunk{i}", line, up, front, self.HALF)
                self.side = float(line[:, 0].max())
        neck = self._middle(self.height * 0.999)  # one ring: the rows below it are only millimetres apart
        if neck is not None:
            self._add("neck", neck, up, front, self.HALF)

    def _slice(self, name: str, hinge: Array, up: Array) -> None:
        """The part of an upright cut above `hinge`: its top, and front and back at two heights below it."""
        normal = np.array([up[1], -up[0], 0.0])
        line = np.concatenate(self._outlines(hinge, normal, whole=False))
        high = (line - hinge) @ up
        line, high = line[high > 0], high[high > 0]
        places = [line[high.argmax()]]
        for share in (0.3, 0.65):
            level = line[np.argsort(abs(high - share * high.max()))[:12]]
            places += [level[level[:, 2].argmin()], level[level[:, 2].argmax()]]
        self.rings[name] = (line.min(0) + line.max(0)) / 2, np.array(places)

    def _shoulder(self) -> None:
        """Cuts beside the neck, then a fan about the armpit from upright to square with the arm."""
        for i, share in enumerate((0.4, 0.7, 1.0)):
            self._slice(f"shoulder{i}", np.array([share * self.side, self.armpit, 0]), np.array([0.0, 1.0, 0.0]))
        self.joint = self.rings["shoulder2"][0]
        way = self.marks["wrist"] - self.joint
        lean = max(np.arctan2(-way[1], way[0]), np.radians(20))  # level arms still need cuts apart from each other
        for i, share in enumerate((0.35, 0.7, 1.0)):
            a = share * lean
            self._slice(f"fan{i}", np.array([self.side, self.armpit, 0]), np.array([np.sin(a), np.cos(a), 0.0]))

    def _arm(self) -> None:
        way = unit(self.marks["wrist"] - self.joint)
        front = unit(np.array([0.0, 0.0, 1.0]) - way * way[2])
        for i, t in enumerate((0.3, 0.42, 0.54, 0.66, 0.78, 0.9, 0.985)):
            at = self.joint + t * (self.marks["wrist"] - self.joint)
            for line in self._outlines(at, way):  # a leg can lie in the same plane
                low, high = line.min(0), line.max(0)
                aside = np.linalg.norm((low + high) / 2 - at)
                if (high - low).max() < 0.13 * self.height and aside < 0.05 * self.height:
                    self._add(f"arm{i}", line, way, front, self.TURN)
                    break

    def _leg(self) -> None:
        ankle = float(self.marks["ankle"][1]) + 3
        for i, t in enumerate((0, 0.1, 0.22, 0.34, 0.46, 0.58, 0.7, 0.82, 0.93)):
            left = [p for p in self._level(ankle + t * (self.arch - ankle)) if p[:, 0].min() > -2]
            if left:
                line = min(left, key=lambda p: float(p[:, 0].mean()))
                self._add(f"leg{i}", line, np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), self.TURN)


def _seen(target: kata.Geometry, p: Array) -> Array:
    """Whether the nearest face of the reference to each place is measured skin."""
    state = target.face["state"]
    return np.asarray(state[skin.closest_points(target, p * 0.001)["face"]] == MEASURE)


def place(start: kata.Geometry, target: kata.Geometry, marks: Marks) -> kata.Geometry:
    """The start body near `target`, a reference with states. `marks` are those of the reference.

    Where clothes hide a part, its middle is taken from them and its girth from the start.
    """
    smooth, _ = surface.subd_evaluate(start, level=1)
    own = Cuts(smooth, marks_of(start))
    other = Cuts(target, marks, own.share)
    size = other.height / own.height
    source, goal = [], []
    for name in [k for k in own.rings if k in other.rings]:
        (a, p), (b, q) = own.rings[name], other.rings[name]
        bare = _seen(target, q)
        source.append(p)
        goal.append(np.where(bare[:, None], q, b + size * (p - a)))
    ends = [own.marks["wrist"], own.marks["ankle"]], [marks["wrist"], marks["ankle"]]
    p, q = np.vstack([*source, *ends[0]]), np.vstack([*goal, *ends[1]])
    for a in (p, q):
        a[abs(p[:, 0]) < 1, 0] = 0
    sides = p[:, 0] > 0
    p, q = (np.vstack([a, a[sides] * [-1, 1, 1]]) for a in (p, q))
    g: kata.Geometry
    g, _ = deform.rbf_warp(start, p * 0.001, q * 0.001, kernel="biharmonic", smoothing=0.0008)
    return level_neck(g, marks)
