from dataclasses import dataclass, field

import numpy as np

from kata_base.anime.body import SIDES, Layout, X, Y, Z, chart
from kata_base.anime.mesh import Builder, block_loop, block_mask, pchip, ring_uv, rotate, smoothstep
from kata_base.geometry import F, Index, unit
from kata_base.manifest import Data


@dataclass(frozen=True)
class Shape:
    spec: Data

    def radius(self, theta: F, phi: F) -> F:
        # Polar sections share the same angles as the eyelid and lip charts.
        def meridian(key: str) -> F:
            height, reach = self.spec.v(key).T
            dy = self.spec.v("center")[1] - height
            return pchip(np.arctan2(reach, dy), np.hypot(reach, dy), theta.ravel()).reshape(theta.shape)

        front, back = meridian("face"), meridian("nape")
        lower, upper = self.spec.v("jaw_fade")
        jaw = smoothstep(upper, lower, np.degrees(theta))
        width = meridian("side") * (1 + jaw * (self.spec.f("width") - 1))
        depth = np.where(np.cos(phi) > 0, front, back)
        knots, powers = self.spec.v("power").T
        power = np.interp(np.degrees(theta), knots, powers)
        return np.asarray(((abs(np.sin(phi)) / width) ** power + (abs(np.cos(phi)) / depth) ** power) ** (-1 / power))

    def surface(self, theta: F, phi: F) -> F:
        direction = np.stack(
            np.broadcast_arrays(np.sin(theta) * np.sin(phi), -np.cos(theta), np.sin(theta) * np.cos(phi)), -1
        )
        return self.spec.v("center") + direction * self.radius(theta, phi)[..., None]

    def project(self, p: F) -> F:
        return self.surface(*self.angles(p))

    def normal(self, p: F) -> F:
        def level(q: F) -> F:
            return np.asarray(np.linalg.norm(q - self.spec.v("center"), axis=-1) - self.radius(*self.angles(q)))

        step = self.spec.f("gradient_step")
        return unit(np.stack([level(p + step * axis) - level(p - step * axis) for axis in np.eye(3)], -1))

    def angles(self, p: F) -> tuple[F, F]:
        d = unit(p - self.spec.v("center"))
        return np.arccos(np.clip(-d[..., 1], -1, 1)), np.mod(
            np.arctan2(d[..., 0], d[..., 2]) - np.pi, 2 * np.pi
        ) + np.pi

    def seek(self, x: float, y: float) -> F:
        point = np.array([x, y, self.spec.f("front")])
        for _ in range(self.spec.i("seek")):
            point = self.project(np.array([x, y, point[2]]))
        return point


@dataclass(frozen=True)
class Feature:
    center: F
    normal: F
    lateral: F
    up: F


def feature(shape: Shape, x: float, y: float, sign: float) -> Feature:
    point = shape.seek(x, y)
    n = shape.normal(point)
    lateral = unit(sign * X - np.dot(sign * X, n) * n)
    return Feature(point, n, lateral, unit(Y - np.dot(Y, n) * n - np.dot(Y, lateral) * lateral))


@dataclass
class Loop:
    t: F
    v: F
    upper: F
    lower: F
    pair: Index


def lid_loop(count: int, upper: F, lower: F, t: F) -> Loop:
    half = (count - 2) // 2
    ts = np.concatenate([[-1.0], t, [1.0], t[::-1]])
    vs = np.concatenate([[upper[0]], lower[1:-1], [upper[-1]], upper[-2:0:-1]])
    lower_mask = np.zeros(count)
    lower_mask[1 : half + 1] = 1.0
    upper_mask = np.zeros(count)
    upper_mask[half + 2 :] = 1.0
    pair = np.arange(count)
    pair[1 : half + 1] = count - np.arange(1, half + 1)
    pair[half + 2 :] = count - np.arange(half + 2, count)
    return Loop(ts, vs, upper_mask, lower_mask, pair)


def corners_t(count: int) -> F:
    half = (count - 2) // 2
    return -np.cos(np.pi * np.arange(1, half + 1) / (half + 1))


def curve(t: F, spec: Data, height: float, sign: float) -> F:
    corner = spec.f("inner") + (spec.f("outer") - spec.f("inner")) * (t + 1) / 2
    return corner + sign * height * (1 - t * t) ** spec.f("fullness") * (1 + spec.f("skew") * t)


def align(margin: F, boundary: F) -> Index:
    def area(loop: F) -> float:
        return float(np.sum(loop[:, 0] * np.roll(loop[:, 1], -1) - np.roll(loop[:, 0], -1) * loop[:, 1]))

    order = np.arange(len(margin))
    if np.sign(area(margin)) != np.sign(area(boundary)):
        order = order[::-1]
    costs = [np.sum((margin[np.roll(order, -k)] - boundary) ** 2) for k in range(len(order))]
    return np.roll(order, -int(np.argmin(costs)))


@dataclass
class Patch:
    ids: Index
    loop: Loop
    rings: F


@dataclass
class Head:
    shape: Shape
    origin: F
    scale: float
    grid: Index
    theta: F
    unit: float
    uv: F = field(default_factory=lambda: np.zeros((0, 0, 2)))
    eyes: dict[str, tuple[Feature, Patch]] = field(default_factory=dict)
    mouth: tuple[Feature, Patch] | None = None
    points: dict[str, F] = field(default_factory=dict)

    def world(self, p: F) -> F:
        return self.origin + p * self.scale

    def local(self, p: F) -> F:
        return (p - self.origin) / self.scale


def place(lay: Layout, spec: Data) -> tuple[F, float]:
    return np.array([0.0, lay.chin, 0.0]) + lay.skull * spec.v("origin"), lay.skull


def grid_angles(spec: Data) -> tuple[F, F]:
    knots = spec.v("rows")
    theta = np.radians(np.interp(np.arange(int(knots[-1, 1]) + 1), knots[:, 1], knots[:, 0]))
    columns = spec.i("columns")
    return theta, np.pi + 2 * np.pi * np.arange(columns) / columns


def block(spec: Data, sign: float, columns: int) -> tuple[int, int, int, int]:
    first = spec.i("col") if sign > 0 else -spec.i("col") - spec.i("cols")
    c0 = columns // 2 + first
    return spec.i("row"), spec.i("row") + spec.i("rows"), c0, c0 + spec.i("cols")


def to_params(shape: Shape, p: F) -> F:
    theta, phi = shape.angles(p)
    return np.stack([phi, theta], -1)


def eye_feature(head: Head, spec: Data, sign: float) -> tuple[Feature, F]:
    p = spec.params
    x = sign * ((p["eye_gap"] + p["eye_width"]) / 2 + spec.f("outset")) * head.unit
    y = head.shape.spec.f("chin") + (p["eye_line"] + spec.f("lift")) * head.unit
    point = head.shape.seek(x, y)
    normal = unit(head.shape.normal(point) * [1.0, 0.0, 1.0])
    feat = Feature(point, normal, sign * np.cross(Y, normal), Y)
    return feat, feat.center - feat.normal * (spec.f("radius") + spec.f("recess"))


def on_shell(center: F, normal: F, radius: float, offset: F) -> F:
    return center + radius * unit(radius * normal + offset)


def head_uv(cfg: Data, params: F) -> F:
    theta0 = np.radians(cfg["head"].v("rows")[0, 0])
    uv = np.stack([(params[..., 0] - np.pi) / (2 * np.pi), (params[..., 1] - theta0) / (np.pi - theta0)], -1)
    return chart(cfg, "head", np.concatenate([uv, uv[:, :1]], axis=1))


def relief(spec: Data, p: F) -> F:
    dy = p[..., 1] - spec.f("y")
    sigma = np.where(dy > 0, spec.f("sigma_up"), spec.f("sigma_down"))
    front = smoothstep(spec.f("front_from"), spec.f("front_to"), p[..., 2])
    bump = spec.f("height") * np.exp(-((p[..., 0] / spec.f("sigma_x")) ** 2) - (dy / sigma) ** 2) * front
    return p + Z * bump[..., None]


def jaw_weight(spec: Data, p: F) -> F:
    return smoothstep(spec.f("top"), spec.f("bottom"), p[..., 1]) * smoothstep(
        spec.f("back"), spec.f("front"), p[..., 2]
    )


def open_jaw(spec: Data, p: F, amount: F) -> F:
    pivot = spec.v("pivot")
    return pivot + rotate(p - pivot, X, amount * spec.f("angle"))


def lid_loop_for(spec: Data, count: int, height: float) -> Loop:
    t = corners_t(count)
    ends = np.concatenate([[-1.0], t, [1.0]])
    upper = curve(ends, spec["upper"], spec["upper"].f("height"), 1.0) * height
    lower = curve(ends, spec["lower"], spec["lower"].f("height"), -1.0) * height
    return lid_loop(count, upper, lower, t)


def permute(loop: Loop, order: Index) -> Loop:
    return Loop(loop.t[order], loop.v[order], loop.upper[order], loop.lower[order], np.argsort(order)[loop.pair[order]])


def elevation(feat: Feature, center: F, p: F) -> F:
    rel = p - center
    return np.arctan2(rel @ feat.up, rel @ feat.normal)


def lid_turn(loop: Loop, angles: F, motion: tuple[float, float, float, float]) -> F:
    close, meet, arch, tilt = motion
    upper_angle = np.where(loop.upper > 0, angles, angles[loop.pair])
    lower_angle = np.where(loop.lower > 0, angles, angles[loop.pair])
    meet_angle = lower_angle + (meet + arch * (1 - loop.t**2) ** 2) * (upper_angle - lower_angle)
    up = close * (meet_angle - upper_angle) + tilt * loop.t * (1 - loop.t**2)
    down = max(close, 0.0) * (meet_angle - lower_angle)
    up = np.maximum(up, lower_angle + down - upper_angle)
    return np.asarray(loop.upper * up + loop.lower * down, dtype=np.float64)


@dataclass
class Opening:
    boundary: Index
    corners: tuple[Index, Index]
    loop: Loop
    params: F


def opening(head: Head, spec: Data, sign: float, rim: tuple[F, Loop]) -> Opening:
    margin, loop = rim
    columns = head.grid.shape[1]
    rr, cc = block_loop(*block(spec["block"], sign, columns))
    boundary = head.grid[rr, cc % columns]
    outer = np.stack([np.pi + 2 * np.pi * (cc % columns) / columns, head.theta[rr]], -1)
    inner = to_params(head.shape, margin)
    order = align(inner, outer)
    inner = inner[order]
    rings = spec.v("rings")[:, None, None]
    return Opening(boundary, (rr, cc), permute(loop, order), inner[None] + rings * (outer - inner)[None])


def stitch(b: Builder, cfg: Data, head: Head, hole: Opening, layers: tuple[F, F, str]) -> Index:
    rows, socket, tag = layers
    lid = len(rows)
    ids = np.vstack([hole.boundary[None], b.add(head.world(np.vstack([rows[::-1], socket[:-1]])), "head")])
    uv = head_uv(cfg, hole.params[::-1])
    rr, cc = hole.corners
    edge = head.uv[rr, cc]
    # Aim both diagonals at each corner so a narrow slit can fold shut.
    turn = abs(hole.loop.t)
    b.grid(ids[: lid + 1], np.vstack([np.concatenate([edge, edge[:1]])[None], uv]), tag, flip=np.roll(turn, -1) < turn)
    loop = hole.loop
    v = (loop.upper - loop.lower) * np.sqrt(1 - loop.t**2)
    rim = np.stack([loop.t, v], -1)
    radius = np.linspace(cfg["head"].f("socket_uv_radius"), 0.0, len(socket), endpoint=False)
    disc = np.concatenate([rim, rim[:1]]) * radius[:, None, None]
    inner_uv = chart(cfg, f"inner.{tag}", 0.5 + disc)
    b.grid(ids[lid:], inner_uv, f"inner.{tag}")
    tip = int(b.add(head.world(socket[-1, :1]), "head")[0])
    b.fan(ids[-1], tip, inner_uv[-1], chart(cfg, f"inner.{tag}", np.array([0.5, 0.5])), f"inner.{tag}")
    return ids


def build_eye(b: Builder, cfg: Data, head: Head, state: dict[str, float], side: tuple[str, float]) -> None:
    tag, sign = side
    spec, shape = cfg["head"]["eye"], head.shape
    feat, center = eye_feature(head, spec, sign)
    radius, gap = spec.f("radius"), spec.f("gap")
    count = 2 * (spec["block"].i("cols") + spec["block"].i("rows"))
    span = spec.v("span")
    width = spec.params["eye_width"] * head.unit * span[0]
    loop = lid_loop_for(spec, count, spec.params["eye_height"] * head.unit * span[1])
    margin = on_shell(
        center, feat.normal, radius + gap, np.outer(loop.t * width / 2, feat.lateral) + np.outer(loop.v, feat.up)
    )
    hole = opening(head, spec, sign, (margin, loop))
    rings = spec.v("rings")
    surface = relief(cfg["head"]["nose"], shape.surface(hole.params[..., 1], hole.params[..., 0]))
    lid = radius + gap + spec.f("lid") * smoothstep(0.0, spec.f("lid_reach"), rings)[:, None, None]
    w = smoothstep(0.0, spec.f("blend"), rings)[:, None, None]
    reach = np.minimum(lid, np.linalg.norm(surface - center, axis=-1, keepdims=True))
    points = (center + reach * unit(surface - center)) * (1 - w) + surface * w
    motion = (state[f"eye_close.{tag}"], state["eye_meet"], state["eye_arch"], state["eye_tilt"] * spec.f("tilt"))
    turn = lid_turn(hole.loop, elevation(feat, center, points[0]), motion)
    decay = 1 - smoothstep(0.0, spec.f("decay"), rings)[:, None]
    spin = unit(np.cross(feat.normal, feat.up))
    rest = points[0]
    points = center + rotate(points - center, spin, turn[None, :] * decay)
    shut = (
        float(smoothstep(spec.f("snap"), 1.0, state[f"eye_close.{tag}"])) * (hole.loop.upper + hole.loop.lower)[:, None]
    )
    points[0] = points[0] * (1 - shut) + (points[0] + points[0][hole.loop.pair]) / 2 * shut
    socket = spec["socket"]
    inward = np.array(
        [
            center
            + (np.linalg.norm(rest - center, axis=-1, keepdims=True) - depth)
            * unit(unit(rest - center) * (1 - pull) + feat.normal * pull)
            + (points[0] - rest) * follow
            for depth, pull, follow in zip(socket.v("depths"), socket.v("pulls"), socket.v("follow"), strict=True)
        ]
        + [np.broadcast_to(center + feat.normal * (radius - socket.f("end")), points[0].shape)]
    )
    ids = stitch(b, cfg, head, hole, (points, inward, f"eye.{tag}"))
    head.eyes[tag] = (
        Feature(center, feat.normal, feat.lateral, feat.up),
        Patch(ids, hole.loop, rings),
    )
    head.points[f"eye.{tag}"] = points


def mouth_motion(spec: Data, loop: Loop, width: float, state: dict[str, float]) -> tuple[F, F]:
    profile = (1 - loop.t**2) ** spec.f("profile")
    du = loop.t * width / 2 * (state["mouth_wide"] * spec.f("wide") - state["mouth_round"] * spec.f("round"))
    opening_up = state["mouth_open"] * spec.f("open_upper") + state["mouth_round"] * spec.f("round_open")
    opening_down = state["mouth_open"] * spec.f("open_lower") + state["mouth_round"] * spec.f("round_open")
    side = state["mouth_smile.L"] * (loop.t > 0) + state["mouth_smile.R"] * (loop.t < 0)
    smile = (state["mouth_smile"] + side) * spec.f("smile") * loop.t**2
    return du, (loop.upper * opening_up - loop.lower * opening_down) * profile + smile


def build_mouth(b: Builder, cfg: Data, head: Head, state: dict[str, float]) -> None:
    spec, shape = cfg["head"]["mouth"], head.shape
    feat = feature(shape, 0.0, shape.spec.f("chin") + spec.params["mouth_line"] * head.unit, 1.0)
    count = 2 * (spec["block"].i("cols") + spec["block"].i("rows"))
    width = spec.f("width")
    loop = lid_loop_for(spec, count, width)
    margin = feat.center + np.outer(loop.t * width / 2, feat.lateral) + np.outer(loop.v, feat.up)
    for _ in range(shape.spec.i("seek")):
        margin[:, 2] = shape.project(margin)[:, 2]
    hole = opening(head, spec, 1.0, (margin, loop))
    rings = spec.v("rings")
    surface = relief(cfg["head"]["nose"], shape.surface(hole.params[..., 1], hole.params[..., 0]))
    fade = smoothstep(0.0, spec.f("blend"), rings)[:, None]
    surface = surface - feat.normal * (spec.f("inset") * (1 - fade))[..., None]
    du, dv = mouth_motion(spec["motion"], hole.loop, width, state)
    decay = (1 - smoothstep(0.0, spec.f("decay"), rings))[:, None, None]
    points = surface + decay * (np.outer(du, feat.lateral) + np.outer(dv, feat.up))[None]
    moved = points[0] - surface[0]
    jaw = spec["jaw"]
    slot = hole.loop.lower + 0.5 * (1 - hole.loop.upper - hole.loop.lower)
    edge = jaw_weight(jaw, head.local(b.positions()[hole.boundary]))
    weight = slot[None] * (1 - fade) + edge[None] * fade
    points = open_jaw(jaw, points, weight * state["mouth_open"])
    socket = spec["socket"]
    axis = feat.center - feat.normal * socket.f("end")
    inward = np.array(
        [
            surface[0]
            + (feat.center - surface[0]) * pull
            - feat.normal * depth
            + moved * follow
            + np.outer(
                (hole.loop.upper - hole.loop.lower) * (1 - hole.loop.t**2) ** 0.5 * pull * socket.f("height"), feat.up
            )
            for depth, pull, follow in zip(socket.v("depths"), socket.v("pulls"), socket.v("follow"), strict=True)
        ]
        + [np.broadcast_to(axis, points[0].shape)]
    )
    inward = open_jaw(jaw, inward, slot[None] * state["mouth_open"])
    head.mouth = (
        feat,
        Patch(stitch(b, cfg, head, hole, (points, inward, "mouth")), hole.loop, rings),
    )
    head.points["mouth"] = points


def build_head(b: Builder, cfg: Data, lay: Layout, state: dict[str, float]) -> Head:
    spec = cfg["head"]
    shape = Shape(spec["shape"])
    origin, scale = place(lay, spec)
    theta, phi = grid_angles(spec)
    points = relief(spec["nose"], shape.surface(theta[:, None], phi[None, :]))
    points = open_jaw(spec["mouth"]["jaw"], points, jaw_weight(spec["mouth"]["jaw"], points) * state["mouth_open"])
    head = Head(shape, origin, scale, b.add(origin + points * scale, "head"), theta, lay.head / lay.skull)
    columns = len(phi)
    skip = np.zeros((len(theta) - 1, columns), dtype=bool)
    for _, _, sign in SIDES:
        skip |= block_mask(skip.shape, *block(spec["eye"]["block"], sign, columns))
    skip |= block_mask(skip.shape, *block(spec["mouth"]["block"], 1.0, columns))
    v = (theta - theta[0]) / (np.pi - theta[0])
    uv = chart(cfg, "head", ring_uv(np.arange(columns) / columns, v))
    head.uv = uv
    b.grid(head.grid, uv, "head", skip)
    crown = shape.surface(np.array(np.pi), np.array(0.0))
    tip = int(b.add(head.world(crown)[None], "head")[0])
    b.fan(head.grid[-1], tip, uv[-1], chart(cfg, "head", np.array([0.5, 1.0])), "head")
    for tag, _, sign in SIDES:
        build_eye(b, cfg, head, state, (tag, sign))
    build_mouth(b, cfg, head, state)
    return head


def build_neck(b: Builder, cfg: Data, top: Index, head: Head) -> None:
    rim = head.grid[0]
    positions = b.positions()
    low, high = positions[top], positions[rim[::2]]
    count = cfg["head"].i("neck_rings")
    t = np.arange(1, count + 1)[:, None, None] / (count + 1)
    ids = np.vstack([top[None], b.add(low[None] * (1 - t) + high[None] * t, "neck")])
    n = len(top)
    uv = chart(cfg, "neck", ring_uv(np.arange(n) / n, np.linspace(0.0, 1.0, count + 2)))
    b.grid(ids, uv[:-1], "neck")
    upper = chart(cfg, "neck", ring_uv(np.arange(2 * n) / (2 * n), np.ones(1)))[0]
    b.double(ids[-1], rim, uv[-2], upper, "neck")
