from dataclasses import dataclass, field

import numpy as np

from kata_base.anime.body import SIDES, X, Y
from kata_base.anime.head import Head, on_shell
from kata_base.anime.mesh import F, Index, rotate
from kata_base.geometry import unit
from kata_base.manifest import Data


@dataclass
class Piece:
    positions: F
    faces: Index
    uvs: F
    bone: str
    regions: dict[str, Index] = field(default_factory=dict)
    landmarks: dict[str, int] = field(default_factory=dict)


def quads(rows: int, cols: int, *, wrap: bool) -> Index:
    r, c = (a.ravel() for a in np.meshgrid(np.arange(rows - 1), np.arange(cols if wrap else cols - 1), indexing="ij"))
    n = (c + 1) % cols
    a, b, d, e = r * cols + c, r * cols + n, (r + 1) * cols + n, (r + 1) * cols + c
    return np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, e], 1)])


def fan(ring: Index, center: int) -> Index:
    k = np.arange(len(ring))
    return np.stack([ring[k], ring[(k + 1) % len(ring)], np.full(len(ring), center)], 1)


def facing(points: F, faces: Index, outward: F) -> Index:
    normal = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    return faces if np.sum(normal * outward) >= 0 else faces[:, ::-1]


def closed(points: F, faces: Index) -> Index:
    a, b, c = (points[faces[:, k]] for k in range(3))
    return faces if np.sum(np.cross(a, b) * c) >= 0 else faces[:, ::-1]


def disc(rings: int, slots: int) -> tuple[F, F, Index]:
    radius = np.arange(1, rings + 1) / rings
    angle = 2 * np.pi * np.arange(slots) / slots
    ring = np.stack(np.broadcast_arrays(radius[:, None] * np.cos(angle), radius[:, None] * np.sin(angle)), -1)
    flat = np.vstack([ring.reshape(-1, 2), np.zeros((1, 2))])
    faces = np.vstack([fan(np.arange(slots)[::-1], rings * slots), quads(rings, slots, wrap=True)])
    return flat, flat * 0.5 + 0.5, faces


def behind_skin(head: Head, center: F, points: F, clearance: float) -> F:
    skin = np.linalg.norm(head.shape.project(points) - center, axis=-1, keepdims=True)
    reach = np.linalg.norm(points - center, axis=-1, keepdims=True)
    return center + (points - center) * np.minimum(1.0, (skin - clearance) / reach)


def eye_pieces(cfg: Data, head: Head, state: dict[str, float], tag: str, side: str) -> dict[str, Piece]:
    spec = cfg["parts"]["eye"]
    feat, _ = head.eyes[tag]
    radius = cfg["head"]["eye"].f("radius")
    width = cfg.params["eye_width"] * head.unit
    pieces = {}
    sclera = spec["sclera"]
    gu, gv = np.meshgrid(np.linspace(-1, 1, sclera.i("cols")), np.linspace(-1, 1, sclera.i("rows")))
    height = cfg.params["eye_height"] * head.unit
    low, high = -height * sclera.f("below"), height * sclera.f("above")
    meet = low + state["eye_meet"] * (high - low)
    v = meet + (gv.ravel() * sclera.f("height") * height - meet) * (
        1 - max(state[f"eye_close.{tag}"], 0.0) * sclera.f("squash")
    )
    offset = np.outer(gu.ravel() * sclera.f("width") * width, feat.lateral) + np.outer(v, feat.up)
    points = behind_skin(head, feat.center, on_shell(feat.center, feat.normal, radius, offset), spec.f("clearance"))
    faces = facing(points, quads(sclera.i("rows"), sclera.i("cols"), wrap=False), feat.normal)
    pieces["sclera"] = Piece(head.world(points), faces, np.stack([gu.ravel(), gv.ravel()], -1) * 0.5 + 0.5, "head")
    for name in ("iris", "highlight"):
        layer = spec[name]
        flat, uv, faces = disc(layer.i("rings"), layer.i("slots"))
        center = layer.v("center") * width
        offset = np.outer(flat[:, 0] * layer.f("width") * width + center[0], feat.lateral)
        offset += np.outer(flat[:, 1] * layer.f("height") * width + center[1], feat.up)
        points = on_shell(feat.center, feat.normal, radius + layer.f("lift"), offset)
        faces = facing(points, faces, feat.normal)
        radius_at = np.linalg.norm(flat[faces].mean(1), axis=-1)
        regions = {"pupil": np.flatnonzero(radius_at < layer.f("pupil"))} if "pupil" in layer else {}
        pieces[name] = Piece(head.world(points), faces, uv, f"{side}Eye", regions, {"center": len(points) - 1})
    return pieces


def ribbon(base: F, top: F, out: F, thickness: F) -> tuple[F, Index]:
    lift = out * thickness[:, None]
    ring = np.stack([base, top, top + lift, base + lift], 1)
    count = len(base)
    faces = quads(count, 4, wrap=True)
    ends = np.array([[0, 1, 2], [0, 2, 3]])
    faces = np.vstack([faces, ends[:, ::-1], ends + 4 * (count - 1)])
    points = ring.reshape(-1, 3)
    return points, closed(points - points.mean(0), faces)


def strip_uv(count: int) -> F:
    u = np.repeat(np.linspace(0, 1, count), 4)
    return np.stack([u, np.tile([0.0, 1.0, 1.0, 0.0], count)], -1)


def lashes(cfg: Data, head: Head, tag: str) -> Piece:
    spec = cfg["parts"]["lash"]
    feat, patch = head.eyes[tag]
    points = head.points[f"eye.{tag}"]
    loop = patch.loop
    width = cfg.params["eye_width"] * head.unit
    corners = np.flatnonzero(loop.upper + loop.lower == 0)
    inner, outer = corners[np.argsort(loop.t[corners])]
    upper = np.concatenate([[inner], np.flatnonzero(loop.upper)[np.argsort(loop.t[loop.upper > 0])], [outer]])
    margin, toward = points[0][upper], points[1][upper]
    out = unit(margin - feat.center)
    t = loop.t[upper]
    height = np.interp(t, spec.v("t"), spec.v("height")) * width
    base = margin + out * spec.f("lift")
    top = base + unit(toward - margin) * height[:, None]
    flick = spec["flick"]
    steps = flick.v("offsets") * width
    tip = base[-1] + np.outer(steps[:, 0], feat.lateral) + np.outer(steps[:, 1], feat.up)
    tip_top = tip + unit(top[-1] - base[-1]) * (flick.v("height") * width)[:, None]
    base, top = np.vstack([base, tip]), np.vstack([top, tip_top])
    out = np.vstack([out, np.broadcast_to(out[-1], tip.shape)])
    thickness = np.full(len(base), spec.f("thickness"))
    lower = np.flatnonzero((loop.lower > 0) & (loop.t > spec.f("lower_from")))
    lower = lower[np.argsort(loop.t[lower])]
    lmargin = points[0][lower]
    lout = unit(lmargin - feat.center)
    lbase = lmargin + lout * spec.f("lift")
    ltop = lbase + unit(points[1][lower] - lmargin) * spec.f("lower_height") * width
    upper_points, upper_faces = ribbon(base, top, out, thickness)
    lower_points, lower_faces = ribbon(lbase, ltop, lout, np.full(len(lbase), spec.f("thickness")))
    positions = np.vstack([upper_points, lower_points])
    faces = np.vstack([upper_faces, lower_faces + len(upper_points)])
    uvs = np.vstack([strip_uv(len(base)) * [1.0, 0.5], strip_uv(len(lbase)) * [1.0, 0.5] + [0.0, 0.5]])
    regions = {"upper": np.arange(len(upper_faces)), "lower": np.arange(len(upper_faces), len(faces))}
    return Piece(head.world(positions), faces, uvs, "head", regions)


def brow(cfg: Data, head: Head, state: dict[str, float], tag: str) -> Piece:
    spec = cfg["parts"]["brow"]
    feat, _ = head.eyes[tag]
    eye = cfg["head"]["eye"]
    surface = feat.center + feat.normal * (eye.f("radius") + eye.f("recess"))
    width = cfg.params["eye_width"] * head.unit
    t = np.linspace(-1, 1, spec.i("stations"))
    u = (spec.f("start") + (t + 1) / 2 * spec.f("length")) * width
    v = spec.f("height") * width + spec.f("arch") * width * (1 - t * t)
    v = (
        v
        + (state["brow_raise"] + state[f"brow_raise.{tag}"]) * spec.f("raise")
        - state["brow_tilt"] * spec.f("tilt") * t
    )
    thick = np.interp(t, spec.v("t"), spec.v("width")) * width / 2
    shape = head.shape
    middle = surface + np.outer(u, feat.lateral) + np.outer(v, feat.up)
    low = shape.project(middle - np.outer(thick, feat.up))
    high = shape.project(middle + np.outer(thick, feat.up))
    out = shape.normal(low)
    lift = spec.f("lift")
    points, faces = ribbon(low + out * lift, high + out * lift, out, np.full(len(t), spec.f("thickness")))
    return Piece(head.world(points), faces, strip_uv(len(t)), "head")


def ear(cfg: Data, head: Head, sign: float) -> Piece:
    spec = cfg["parts"]["ear"]
    rows, cols = spec.i("rows"), spec.i("cols")
    lat = np.linspace(-np.pi / 2, np.pi / 2, rows + 2)[1:-1]
    lon = 2 * np.pi * np.arange(cols) / cols
    cl, sl = np.cos(lat)[:, None], np.sin(lat)[:, None]
    radii = spec.v("radii")
    outward = np.cos(lon)[None, :] * cl
    cup = spec.f("cup") * np.clip(outward, 0, None) ** 2 * cl
    local = np.stack(
        np.broadcast_arrays(radii[2] * outward - cup, radii[0] * sl, radii[1] * np.sin(lon)[None, :] * cl), -1
    ).reshape(-1, 3)
    local = np.vstack([local, [[0.0, -radii[0], 0.0], [0.0, radii[0], 0.0]]])
    local = rotate(local, Y, np.full(len(local), -spec.f("yaw")))
    local = rotate(local, unit(spec.v("tilt_axis")), np.full(len(local), spec.f("tilt")))
    anchor = head.shape.project(np.array([1.0, spec.f("y"), spec.f("z")]) * [sign * spec.f("reach"), 1.0, 1.0])
    points = anchor + X * sign * spec.f("out") + local * [sign, 1.0, 1.0]
    count = rows * cols
    faces = np.vstack(
        [
            fan(np.arange(cols)[::-1], count),
            quads(rows, cols, wrap=True),
            fan((rows - 1) * cols + np.arange(cols), count + 1),
        ]
    )
    faces = closed(points - points.mean(0), faces)
    uv = np.vstack(
        [
            np.stack(np.meshgrid(lon / (2 * np.pi), (lat + np.pi / 2) / np.pi), -1).reshape(-1, 2),
            [[0.5, 0.0], [0.5, 1.0]],
        ]
    )
    return Piece(head.world(points), faces, uv, "head", {}, {"tip": count + 1})


def pieces(cfg: Data, head: Head, state: dict[str, float]) -> dict[str, Piece]:
    out: dict[str, Piece] = {}
    for tag, side, sign in SIDES:
        for name, piece in eye_pieces(cfg, head, state, tag, side).items():
            out[f"eye.{tag}.{name}"] = piece
        out[f"eye.{tag}.lashes"] = lashes(cfg, head, tag)
        out[f"brow.{tag}"] = brow(cfg, head, state, tag)
        out[f"ear.{tag}"] = ear(cfg, head, sign)
    return out
