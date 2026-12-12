from dataclasses import dataclass

import numpy as np

from kata_base.anime.mesh import Builder, block_loop, block_mask, pchip, ring_uv, smoothstep
from kata_base.geometry import F, Index, unit
from kata_base.manifest import Data

SIDES = (("L", "left", 1.0), ("R", "right", -1.0))
X, Y, Z = np.eye(3)


@dataclass(frozen=True)
class Layout:
    stature: float
    head: float
    skull: float
    chin: float
    hip: float
    torso: float
    joints: dict[str, F]

    def level(self, t: F | float) -> F:
        return np.asarray(self.hip + np.asarray(t) * self.torso)


def layout(cfg: Data) -> Layout:
    p = cfg.params
    body = cfg["body"]
    stature = p["stature"]
    head = stature / p["heads_tall"]
    skull = head * (1 - body.f("hair_allowance"))
    chin = stature - head
    hip = p["leg_length"] * stature
    torso = hip / p["leg_over_torso"]
    lay = Layout(stature, head, skull, chin, hip, torso, {})
    levels, depth, arm, leg = body["levels"], body["depth"], body["arm"], body["leg"]
    joints = lay.joints
    for name in ("hips", "spine", "chest", "upperChest", "neck"):
        joints[name] = np.array([0.0, float(lay.level(levels.f(name))), depth.f(name) * head])
    joints["head"] = np.array([0.0, chin + levels.f("head") * skull, depth.f("head") * head])
    ankle = leg.f("ankle") * head
    shin = (hip - ankle) / (1 + p["thigh_over_shin"])
    for _, side, sign in SIDES:
        shoulder = np.array(
            [
                sign * p["shoulder_width"] * head / 2,
                joints["neck"][1] - arm.f("drop") * head,
                depth.f("upperArm") * head,
            ]
        )
        joints[f"{side}Shoulder"] = shoulder * np.array([arm.f("clavicle"), 1.0, 1.0])
        joint = shoulder
        joints[f"{side}UpperArm"] = joint
        for name, length in (("LowerArm", "upper_arm"), ("Hand", "forearm")):
            joint = joint + sign * X * p[length] * head
            joints[f"{side}{name}"] = joint
        x = sign * p["hip_joint_width"] * head / 2
        joints[f"{side}UpperLeg"] = np.array([x, hip, depth.f("upperLeg") * head])
        joints[f"{side}LowerLeg"] = np.array([x * leg.f("knee_in"), ankle + shin, depth.f("knee") * head])
        joints[f"{side}Foot"] = np.array([x * leg.f("ankle_in"), ankle, depth.f("ankle") * head])
        joints[f"{side}Toes"] = joints[f"{side}Foot"] + np.array(
            [0.0, leg.f("toes_y") * head - ankle, leg.f("toes_z") * p["foot"] * head]
        )
    return lay


def chart(cfg: Data, name: str, uv: F) -> F:
    u0, v0, u1, v1 = cfg["uv"].v(name)
    return np.stack([u0 + uv[..., 0] * (u1 - u0), v0 + uv[..., 1] * (v1 - v0)], axis=-1)


def rows(segments: list[Data]) -> F:
    parts = [np.linspace(s.f("from"), s.f("to"), s.i("count"), endpoint=False) for s in segments]
    return np.concatenate([*parts, [segments[-1].f("to")]])


def section(stations: list[Data], keys: tuple[str, ...], y: F) -> F:
    knots = np.array([s.f("y") for s in stations])
    return pchip(knots, np.array([[s.f(k) for k in keys] for s in stations]), y)


def bumps(spec: list[Data], phi: F, y: F) -> F:
    out = np.zeros((*np.broadcast_shapes(phi.shape, y.shape), 3))
    for bump in spec:
        for sign in (1.0, -1.0):
            center = bump.f("angle") * sign + (np.pi if bump.s("facing") == "back" else 0.0)
            dphi = np.angle(np.exp(1j * (phi - center)))
            sigma = np.where(y > bump.f("y"), bump.f("sigma_up"), bump.f("sigma_down"))
            fall = np.exp(-(((y - bump.f("y")) / sigma) ** 2) - (dphi / bump.f("sigma_angle")) ** 2)
            direction = unit(np.stack(np.broadcast_arrays(np.sin(phi) * bump.f("spread"), 0.0 * phi, np.cos(phi)), -1))
            out += (bump.f("size") * fall)[..., None] * direction
    return out


@dataclass(frozen=True)
class Torso:
    ids: Index
    port: tuple[int, int]
    segments: int


def torso(b: Builder, cfg: Data, lay: Layout) -> Torso:
    spec = cfg["body"]["torso"]
    n = cfg["body"].i("segments")
    fractions = rows(spec.each("rows"))
    y = lay.level(fractions)
    keys = ("half_width", "front", "back", "z", "power")
    half_width, front, back, z0, power = section(spec.each("stations"), keys, fractions).T
    half_width, front, back, z0 = (v * lay.head for v in (half_width, front, back, z0))
    phi = np.pi + 2 * np.pi * np.arange(n) / n
    s, c = np.sin(phi)[None, :], np.cos(phi)[None, :]
    e = 2.0 / power[:, None]
    x = half_width[:, None] * np.sign(s) * np.abs(s) ** e
    depth = np.where(c > 0, front[:, None], back[:, None])
    z = z0[:, None] + depth * np.sign(c) * np.abs(c) ** e
    points = np.stack([x, np.broadcast_to(y[:, None], x.shape), z], -1)
    points += bumps(spec.each("bumps"), phi[None, :], fractions[:, None]) * lay.head
    ids = b.add(points, "torso")
    start = sum(seg.i("count") for seg in spec.each("rows")[: spec.i("port_segment")])
    port = (start, start + spec.each("rows")[spec.i("port_segment")].i("count"))
    skip = np.zeros((len(y) - 1, n), dtype=bool)
    width = cfg["body"]["arm"].i("port_width") // 2
    for _, _, sign in SIDES:
        col = n // 2 + int(sign) * cfg["body"]["arm"].i("port_col")
        skip |= block_mask(skip.shape, *port, col - width, col + width)
    v = (fractions - fractions[0]) / (fractions[-1] - fractions[0])
    b.grid(ids, chart(cfg, "torso", ring_uv(np.arange(n) / n, v)), "torso", skip)
    return Torso(ids, port, n)


def frame(axis: F, up: F) -> tuple[F, F]:
    e1 = unit(up - axis * np.dot(up, axis))
    return e1, np.cross(axis, e1)


@dataclass(frozen=True)
class Sweep:
    centers: F
    radii: F
    axis: F
    up: F
    settle: tuple[float, float]


def tube(b: Builder, ring0: Index, sweep: Sweep, kind: str) -> Index:
    centers, radii, axis, settle = sweep.centers, sweep.radii, sweep.axis, sweep.settle
    e1, e2 = frame(axis, sweep.up)
    rel = b.positions()[ring0] - centers[0]
    alpha0 = np.unwrap(np.arctan2(rel @ e2, rel @ e1))
    direction = np.sign(alpha0[-1] - alpha0[0])
    target = alpha0[0] + direction * 2 * np.pi * np.arange(len(ring0)) / len(ring0)
    steps = np.arange(1, len(centers), dtype=np.float64)
    blend = smoothstep(0.0, settle[0], steps)[:, None]
    alpha = alpha0[None, :] * (1 - blend) + target[None, :] * blend
    ellipse = (
        e1 * (radii[1:, 0, None] * np.cos(alpha))[..., None] + e2 * (radii[1:, 1, None] * np.sin(alpha))[..., None]
    )
    shape = smoothstep(0.0, settle[1], steps)[:, None, None]
    along = ((centers[1:] - centers[0]) @ axis)[:, None, None] * axis
    ring = (b.positions()[ring0][None] + along) * (1 - shape) + (centers[1:, None, :] + ellipse) * shape
    return np.vstack([ring0[None, :], b.add(ring, kind)])


def cap(b: Builder, cfg: Data, ring: Index, tip: F, names: tuple[str, str]) -> None:
    chart_name, kind = names
    center = int(b.add(tip[None, :], kind)[0])
    angle = 2 * np.pi * np.arange(len(ring) + 1) / len(ring)
    uv = chart(cfg, chart_name, 0.5 + 0.5 * np.stack([np.cos(angle), np.sin(angle)], -1))
    b.fan(ring, center, uv, chart(cfg, chart_name, np.array([0.5, 0.5])), kind)


def limb_uv(cfg: Data, name: str, ids: Index, start: float, stop: float) -> F:
    return chart(cfg, name, ring_uv(np.arange(ids.shape[1]) / ids.shape[1], np.linspace(start, stop, len(ids))))


def arms(b: Builder, cfg: Data, lay: Layout, trunk: Torso) -> None:
    arm = cfg["body"]["arm"]
    width = arm.i("port_width") // 2
    stations = arm.each("stations")
    for tag, side, sign in SIDES:
        col = trunk.segments // 2 + int(sign) * arm.i("port_col")
        rr, cc = block_loop(*trunk.port, col - width, col + width)
        ring0 = trunk.ids[rr, cc % trunk.segments]
        root = lay.joints[f"{side}UpperArm"]
        axis = sign * X
        reach = (cfg.params["upper_arm"] + cfg.params["forearm"]) * lay.head
        offsets = np.array([s.f("x") * reach + s.f("palm") * cfg.params["hand"] * lay.head for s in stations])
        centers = root + np.outer(offsets, axis) + np.outer([s.f("dy") * lay.head for s in stations], Y)
        centers = np.vstack([b.positions()[ring0].mean(0), centers])
        radii = np.array([[0.0, 0.0]] + [[s.f("ry"), s.f("rz")] for s in stations]) * lay.head
        ids = tube(b, ring0, Sweep(centers, radii, axis, Y, (arm.f("settle"), arm.f("shape_settle"))), f"arm.{tag}")
        thumb = arm["thumb"]
        t0, t1 = thumb.i("row"), thumb.i("row") + thumb.i("rows")
        c0 = thumb.i(f"col_{tag}")
        skip = block_mask((len(ids) - 1, ids.shape[1]), t0, t1, c0, c0 + thumb.i("cols"))
        b.grid(ids, limb_uv(cfg, f"arm.{tag}", ids, 0.0, 1.0), f"arm.{tag}", skip)
        tr, tc = block_loop(t0, t1, c0, c0 + thumb.i("cols"))
        palm = arm["palm"]
        step = int(sign)
        rim = ids[-1, (palm.i(f"start_{tag}") + step * np.arange(ids.shape[1])) % ids.shape[1]]
        ports = knuckles(b, palm, rim, f"arm.{tag}")
        roots = [ids[tr, tc % ids.shape[1]], *(port[::step] for port in ports)]
        for digit, ring in zip(arm.each("digits"), roots, strict=True):
            finger(b, cfg, lay, (ring, digit), (tag, side, sign))


def knuckles(b: Builder, palm: Data, rim: Index, kind: str) -> list[Index]:
    # The webs divide the palm rim into four closed loops with shared edges.
    n = palm.i("across")
    half = len(rim) // 2
    top = rim[half : half + n + 1][::-1]
    webs = [np.roll(rim, half - n)[: half - n + 1][::-1]]
    t = np.linspace(0.0, 1.0, half - n + 1)[1:-1, None]
    points = b.positions()
    for i in range(2, n, 2):
        seam = (1 - t) * points[rim[i]] + t * points[top[i]]
        webs.append(np.r_[rim[i], b.add(seam, kind), top[i]])
    webs.append(rim[n : half + 1])
    return [np.r_[rim[i], webs[k + 1], top[i], webs[k][::-1]] for k, i in enumerate(range(1, n, 2))]


def finger(b: Builder, cfg: Data, lay: Layout, root: tuple[Index, Data], hand: tuple[str, str, float]) -> None:
    tag, side, sign = hand
    ring, digit = root
    arm = cfg["body"]["arm"]
    kind = f"{digit.s('name')}.{tag}"
    base = b.positions()[ring].mean(0)
    length = cfg.params["hand"] * lay.head
    tip = lay.joints[f"{side}Hand"] + digit.v("tip") * length * [sign, 1.0, 1.0]
    axis = unit((tip - base) * digit.v("frame"))

    def at(t: F) -> F:
        return base + np.outer(t, tip - base) + np.outer(t * (1 - t) * length * digit.f("curl"), Y)

    for name, pivot in zip(digit.names("bones"), at(arm.v("pivots")), strict=True):
        lay.joints[side + name] = pivot
    t, width = arm.v("profile").T
    radii = np.outer(width, digit.v("radii")) * length
    ids = tube(b, ring, Sweep(at(t), radii, axis, Y, (arm.f("round"), arm.f("web"))), kind)
    b.grid(ids, limb_uv(cfg, kind, ids, 0.0, 1.0), kind)
    cap(b, cfg, ids[-1], tip, (f"tip.{kind}", kind))


def blend_hips(b: Builder, cfg: Data, lay: Layout) -> None:
    # Relax the join between the single pelvis ring and the two thigh rings.
    spec = cfg["body"]["crotch"]
    points = b.positions()
    rim = smoothstep(spec.f("reach"), 0.0, abs(points[:, 1] - lay.level(spec.f("center"))) / lay.head)
    faces = np.concatenate(b.faces)
    i, j = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    near = rim[i] > 0
    i, j = i[near], j[near]
    step = rim / np.maximum(1, np.bincount(i, minlength=len(points)))
    for _ in range(spec.i("passes")):
        np.add.at(points, i, (points[j] - points[i]) * step[i, None])
    b.chunks = [points]


def crotch(b: Builder, cfg: Data, lay: Layout, trunk: Torso) -> Index:
    spec = cfg["body"]["crotch"]
    p = b.positions()
    front, back = p[trunk.ids[0, trunk.segments // 2]], p[trunk.ids[0, 0]]
    t = np.linspace(0.0, 1.0, trunk.segments // 2 + 1)[1:-1]
    points = front + (back - front) * t[:, None]
    points[:, 1] -= (front[1] - lay.level(spec.f("y"))) * np.sin(np.pi * t) ** spec.f("power")
    return b.add(points, "torso")


def legs(b: Builder, cfg: Data, lay: Layout, trunk: Torso, midline: Index) -> None:
    leg, foot = cfg["body"]["leg"], cfg["body"]["foot"]
    n = trunk.segments
    stations = leg.each("stations")
    for tag, side, sign in SIDES:
        if sign > 0:
            ring0 = np.concatenate([trunk.ids[0, np.r_[0, n - 1 : n // 2 - 1 : -1]], midline])
        else:
            ring0 = np.concatenate([trunk.ids[0, n // 2 :: -1], midline[::-1]])
        hip, ankle = lay.joints[f"{side}UpperLeg"], lay.joints[f"{side}Foot"]
        ys = np.array([s.f("y") for s in stations]) * lay.hip
        t = (hip[1] - ys) / (hip[1] - ankle[1])
        centers = hip + np.outer(t, ankle - hip) + np.outer([s.f("dz") * lay.head for s in stations], Z)
        centers = np.vstack([b.positions()[ring0].mean(0), centers])
        radii = np.array([[0.0, 0.0]] + [[s.f("rz"), s.f("rx")] for s in stations]) * lay.head
        axis = unit(ankle - hip)
        ids = tube(b, ring0, Sweep(centers, radii, axis, Z, (leg.f("settle"), leg.f("shape_settle"))), f"leg.{tag}")
        f0, f1 = len(ids) - 1 - foot.i("rows"), len(ids) - 1
        c0 = foot.i(f"col_{tag}")
        skip = block_mask((len(ids) - 1, n), f0, f1, c0, c0 + foot.i("cols"))
        b.grid(ids, limb_uv(cfg, f"leg.{tag}", ids, 0.0, 1.0), f"leg.{tag}", skip)
        sole = b.positions()[ids[-1]].mean(0) * np.array([1.0, 0.0, 1.0])
        cap(b, cfg, ids[-1], sole, (f"sole.{tag}", f"leg.{tag}"))
        fr, fc = block_loop(f0, f1, c0, c0 + foot.i("cols"))
        fring = ids[fr, fc % n]
        fstations = foot.each("stations")
        length = cfg.params["foot"] * lay.head
        fcenters = np.array(
            [
                [ankle[0] + sign * s.f("dx") * lay.head, s.f("y") * lay.head, ankle[2] + s.f("z") * length]
                for s in fstations
            ]
        )
        fcenters = np.vstack([b.positions()[fring].mean(0), fcenters])
        fradii = np.array([[0.0, 0.0]] + [[s.f("ry"), s.f("rx")] for s in fstations]) * lay.head
        fids = tube(b, fring, Sweep(fcenters, fradii, Z, Y, (foot.f("settle"), foot.f("shape_settle"))), f"foot.{tag}")
        b.grid(fids, limb_uv(cfg, f"foot.{tag}", fids, 0.0, 1.0), f"foot.{tag}")
        cap(b, cfg, fids[-1], fcenters[-1] + Z * foot.f("tip") * lay.head, (f"toe.{tag}", f"foot.{tag}"))
