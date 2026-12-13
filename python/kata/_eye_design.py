"""Fit front-view drawings to an annotated rest opening, in units of one eye width."""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

import kata

type Array = NDArray[np.float64]
type Indices = NDArray[np.intp]
type Curve = tuple[tuple[float, float], ...]
type Box = tuple[float, float, float, float]

SIDES = ("L", "R")
_MIN_CHAIN = 3


@dataclass(frozen=True)
class Glint:
    """Offset and radii in iris radii (+X goes screen right in front view, +Y up)."""

    x: float = -0.5
    y: float = 0.2
    rx: float = 0.16
    ry: float = 0.12

    def __post_init__(self) -> None:
        if min(self.rx, self.ry) <= 0 or not all(map(math.isfinite, asdict(self).values())):
            msg = "Expected finite glint coordinates and positive radii"
            raise ValueError(msg)


def _arc(xy: Array) -> Array:
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    if lengths[-1] == 0:
        msg = "Lid endpoints must be distinct"
        raise ValueError(msg)
    return np.asarray(lengths / lengths[-1])


@dataclass(frozen=True)
class Contour:
    """Both chains go from nose to temple, +Y up, centered on the opening box."""

    upper: Curve
    lower: Curve

    def __post_init__(self) -> None:
        for chain in (self.upper, self.lower):
            if len(chain) < _MIN_CHAIN or np.shape(chain) != (len(chain), 2) or not np.isfinite(chain).all():
                msg = "Trace each lid with both corners and at least one interior point"
                raise ValueError(msg)
        if self.upper[0] != self.lower[0] or self.upper[-1] != self.lower[-1] or self.upper[0][0] >= self.upper[-1][0]:
            msg = "Give both lids the same corners, inner to outer"
            raise ValueError(msg)


@dataclass(frozen=True)
class Design:
    """Distances in opening widths, positive depth recedes. Use the same source for absolute edits."""

    contour: Contour | None = None
    socket_depth: float = 0.0
    outer_depth: float = 0.0
    sclera_depth: float = 0.24
    sclera_bulge: float = 0.06
    iris_width: float = 0.61
    iris_height: float = 0.69
    iris_out: float = -0.045
    iris_up: float = 0.025
    iris_depth: float = 0.095
    iris_wrap: float = 1.0
    concavity: float = 0.025
    pupil_width: float = 0.16
    pupil_height: float = 0.22
    pupil_taper: float = 0.0
    glints: tuple[Glint, ...] = (Glint(),)
    glint_lift: float = 0.033
    lid_depth: float = 0.022
    lid_inset: float = 0.026
    liner: float = 0.068
    lower_liner: float = 0.009
    wing: float = 0.075
    fold_gap: float = 0.047
    fold_width: float = 0.012
    lid_shadow: float = 0.20
    blink_arc: float = 0.0
    lower_lift: float = 0.0
    brow_reveal: float = 0.0
    lash_reveal: float = 0.0
    sclera_flare: float = 1.09
    lower_wing: float = 0.0

    def __post_init__(self) -> None:
        positive = {"iris_width", "iris_height", "pupil_width", "pupil_height", "lid_depth", "liner", "sclera_flare"}
        for field in fields(self):
            if field.name in {"glints", "contour"}:
                continue
            value = getattr(self, field.name)
            if not math.isfinite(value) or (field.name in positive and value <= 0):
                msg = f"Invalid eye dimension {field.name}={value}. Use finite values and positive sizes"
                raise ValueError(msg)
        if not all(isinstance(g, Glint) for g in self.glints):
            msg = "Provide Glint instances or use Design.from_dict"
            raise TypeError(msg)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        values = dict(data)
        if "glints" in values:
            values["glints"] = tuple(Glint(**item) for item in values["glints"])
        if values.get("contour") is not None:
            values["contour"] = Contour(**{k: tuple(map(tuple, v)) for k, v in values["contour"].items()})
        return cls(**values)

    def warnings(self) -> list[str]:
        """Geometric risk signals. Check the rendered side and blink before deciding."""
        hints = []
        if self.iris_depth >= self.sclera_depth - self.sclera_bulge:
            hints.append("Iris center may be behind the sclera. Reduce iris_depth or increase sclera_depth.")
        if self.iris_depth - self.concavity <= self.lid_depth:
            hints.append("Iris rim reaches the lid plane. Check grazing views and increase iris_depth if exposed.")
        if max(self.pupil_width / self.iris_width, self.pupil_height / self.iris_height) >= 1:
            hints.append("Pupil reaches the limbus. Check pupil dimensions against the iris.")
        return hints


def _box(box: Box) -> tuple[Array, Array]:
    lo, hi = np.asarray(box, dtype=float).reshape(2, 2)
    if not np.isfinite(box).all() or (lo >= hi).any():
        msg = "Expected a nonempty (left, top, right, bottom) box in image pixels"
        raise ValueError(msg)
    return (lo + hi) / 2, hi - lo


def fit_front(  # noqa: PLR0913 - optional observations in the same image frame
    upper: Sequence[Sequence[float]],
    lower: Sequence[Sequence[float]],
    *,
    iris: Box | None = None,
    pupil: Box | None = None,
    glints: Sequence[Box] | None = None,
    prior: Design = Design(),
) -> Design:
    """Trace one eye in front pixels, inner to outer, Y down, including both corners.

    Mark the skin rim before liner. Use full (left, top, right, bottom) boxes
    including any hidden iris. Omitted observations retain their prior. The
    pupil shares the iris center. Prefer its center when the limbus is occluded.
    """
    for chain in (upper, lower):
        if len(chain) < _MIN_CHAIN or np.shape(chain) != (len(chain), 2):
            msg = "Trace each lid with at least three (x, y) pixel pairs, inner corner first"
            raise ValueError(msg)
    points = np.vstack((upper, lower)).astype(float)
    lo, hi = points.min(0), points.max(0)
    center = (lo + hi) / 2
    width = float(hi[0] - lo[0])
    if not width or not np.isfinite(points).all():
        msg = "Trace a visible opening using (x, y) pixel pairs"
        raise ValueError(msg)
    sign = 1 if upper[0][0] < upper[-1][0] else -1

    def local(xy: Array) -> Array:
        return np.asarray((xy - center) * [sign, -1] / width)

    def curve(samples: Sequence[Sequence[float]]) -> Curve:
        return tuple((float(x), float(y)) for x, y in local(np.asarray(samples)))

    result = replace(prior, contour=Contour(curve(upper), curve(lower)))
    origin = center + np.array([sign * result.iris_out, -result.iris_up]) * width
    if iris is not None:
        origin, size = _box(iris)
        result = replace(result, iris_width=float(size[0] / width), iris_height=float(size[1] / width))
    if pupil is not None:
        origin, size = _box(pupil)
        result = replace(result, pupil_width=float(size[0] / width), pupil_height=float(size[1] / width))
    if glints is not None:
        radii = np.array([result.iris_width, result.iris_height]) * width / 2
        lights = []
        for box in glints:
            pos, size = _box(box)
            xy = (pos - origin) * [1, -1] / radii
            lights.append(Glint(*map(float, xy), *map(float, size / (2 * radii))))
        result = replace(result, glints=tuple(lights))
    out, up = local(origin)
    return replace(result, iris_out=float(out), iris_up=float(up))


@dataclass
class Opening:
    side: str
    upper: Indices
    lower: Indices
    width: float

    @property
    def ring(self) -> Indices:
        return np.concatenate((self.upper, self.lower[-2:0:-1]))

    @property
    def sign(self) -> int:
        return 1 if self.side == "L" else -1


def openings(face: kata.Part) -> list[Opening]:
    """Locate actual boundary vertices even with sparse or duplicated corner marks."""
    marks, tris, xyz = face.landmarks, face.indices, face.positions
    loops = kata.boundary_loops(xyz, tris)

    def vertex(key: str) -> int:
        if key not in marks:
            msg = f"Missing head.face landmark {key}. Annotate the rest head or add the corner."
            raise ValueError(msg)
        tri, weights = marks[key]
        if max(weights) != 1:
            msg = f"Expected a vertex landmark at {key}"
            raise ValueError(msg)
        return int(tris[tri, np.argmax(weights)])

    result = []
    for side in SIDES:
        stem = f"eye.{side}."
        inner, outer = vertex(stem + "inner"), vertex(stem + "outer")
        rings = [loop for loop in loops if inner in loop and outer in loop]
        if len(rings) != 1 or inner == outer:
            msg = f"Expected the two {stem} corners on a single open head.face boundary"
            raise ValueError(msg)
        ring = np.roll(rings[0].astype(np.intp), -np.argwhere(rings[0] == inner)[0, 0])
        split = int(np.argwhere(ring == outer)[0, 0])
        upper, lower = ring[: split + 1], np.r_[inner, ring[: split - 1 : -1]]
        width = float(np.ptp(xyz[ring, 0]))
        if min(len(upper), len(lower)) < _MIN_CHAIN or width <= 0:
            msg = f"Expected two nonempty lid arcs at {stem} with positive width"
            raise ValueError(msg)
        if xyz[upper, 1].mean() < xyz[lower, 1].mean():
            upper, lower = lower, upper
        for edge, ids in (("upper", upper), ("lower", lower)):
            if any(vertex(key) not in ids for key in marks if key.startswith(stem + edge + ".")):
                msg = f"Check {stem}{edge} landmarks against the open boundary"
                raise ValueError(msg)
        result.append(Opening(side, upper, lower, width))
    return result


def _targets(xyz: Array, o: Opening, design: Design) -> Array:
    ring = xyz[o.ring]
    center = (ring.min(0) + ring.max(0)) / 2
    scale = np.array([o.sign, 1]) * o.width
    xy = (ring[:, :2] - center[:2]) / scale
    offset = np.zeros_like(ring)
    if design.contour:

        def sample(ids: Indices, chain: Curve) -> Array:
            t = _arc(xyz[ids, :2])
            dest = np.asarray(chain)
            arc = _arc(dest)
            return np.column_stack([np.interp(t, arc, v) for v in dest.T])

        top = sample(o.upper, design.contour.upper)
        bottom = sample(o.lower, design.contour.lower)
        offset[:, :2] = (np.vstack((top, bottom[-2:0:-1])) - xy) * scale
        # Preserve wrap around the head when changing the projected outline.
        slope = np.linalg.lstsq(np.c_[ring[:, :2], np.ones(len(ring))], ring[:, 2], rcond=None)[0]
        offset[:, 2] = offset[:, :2] @ slope[:2]
    offset[:, 2] -= o.width * (design.socket_depth + design.outer_depth * (xy[:, 0] + 0.5) ** 2)
    return offset


def socket_field(character: kata.Character, design: Design) -> dict[str, Any]:
    """Preview or edit the fitted compact deformation field. Only head.face moves."""
    return _field(character.part("head.face"), lambda xyz, o: _targets(xyz, o, design))


def _field(face: kata.Part, target: Callable[[Array, Opening], Array]) -> dict[str, Any]:
    xyz = face.positions.astype(float)
    terms: list[dict[str, Any]] = []
    for o in openings(face):
        ring = xyz[o.ring]
        reach = 0.46 * o.width
        # Match deform's smootherstep bases. Regularize nearly coincident corners.
        t = np.minimum(1, np.linalg.norm(ring[:, None] - ring, axis=2) / reach)
        kernel = 1 - t**3 * (10 + t * (6 * t - 15))
        weights = np.linalg.lstsq(
            np.vstack((kernel, 0.025 * np.eye(len(t)))),
            np.vstack((target(xyz, o), np.zeros_like(ring))),
            rcond=None,
        )[0]
        terms.extend(
            {"at": {"point": point.tolist()}, "extent": reach, "falloff": [0, 1], "move": shift.tolist()}
            for point, shift in zip(ring, weights, strict=True)
        )
    return {"terms": terms, "parts": ["head.face"], "joints": [], "rigid": [], "changes": ["eye.L", "eye.R"]}


def standalone(upper: ArrayLike, lower: ArrayLike, side: str, design: Design) -> tuple[Array, Opening]:
    top, bottom = np.asarray(upper, dtype=float), np.asarray(lower, dtype=float)
    for arc in (top, bottom):
        if arc.shape[1:] != (3,) or len(arc) < _MIN_CHAIN or not np.isfinite(arc).all():
            msg = "Provide two finite 3D arcs with both corners and at least one interior point each"
            raise ValueError(msg)
    if side not in SIDES or not np.array_equal(top[[0, -1]], bottom[[0, -1]]):
        msg = "Choose side L or R and use matching inner and outer endpoints on both arcs"
        raise ValueError(msg)
    xyz = np.vstack((top, bottom[1:-1]))
    o = Opening(
        side, np.arange(len(top)), np.r_[0, np.arange(len(top), len(xyz)), len(top) - 1], float(np.ptp(xyz[:, 0]))
    )
    if (top[-1, 0] - top[0, 0]) * o.sign <= 0:
        msg = "Order each arc inner to outer (+X toward L, -X toward R)"
        raise ValueError(msg)
    xyz[o.ring] += _targets(xyz, o, design)
    o.width = float(np.ptp(xyz[:, 0]))
    return xyz, o


def lid_motion(character: kata.Character, design: Design) -> kata.Character:
    """Install editable corrective morphs before transfer to the socket and ink."""
    face = character.part("head.face")
    morphs = face.morphs
    mapping = character.mapping
    expressions = mapping.setdefault("expressions", {})

    def install(name: str, amount: float, *, upper: bool) -> None:
        def arc(xyz: Array, o: Opening) -> Array:
            offset = np.zeros_like(xyz[o.ring])
            chain = o.upper if upper else o.lower[::-1]
            indices = slice(1, len(o.upper) - 1) if upper else slice(len(o.upper), None)
            t = _arc(xyz[chain, :2])[1:-1]
            offset[indices, 1] = amount * o.width * np.sin(np.pi * t) ** 2
            return offset

        if not amount:
            return
        moved = kata.deform_displace(character, face.positions, field=_field(face, arc), path="head.face")
        morphs[name] = kata.Morph(moved - face.positions)
        expressions[name] = [{"part": "head.face", "morph": name, "weight": 1.0}]

    install("eye.blink_arc", design.blink_arc, upper=True)
    install("eye.lower_lift", design.lower_lift, upper=False)
    return character.with_part("head.face", face.replace(morphs=morphs)).with_mapping(mapping)
