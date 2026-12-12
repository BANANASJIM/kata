import numpy as np

import kata
from kata_base.anime.body import SIDES, Layout
from kata_base.anime.head import Head
from kata_base.anime.mesh import Surface, smoothstep
from kata_base.geometry import F
from kata_base.manifest import Data


def joint_positions(cfg: Data, lay: Layout, head: Head) -> dict[str, F]:
    joints = dict(lay.joints)
    for tag, side, _ in SIDES:
        joints[f"{side}Eye"] = head.world(head.eyes[tag][0].center)
        for twist in cfg["skeleton"].each("twists"):
            start, end = joints[f"{side}{twist.s('from')}"], joints[f"{side}{twist.s('to')}"]
            joints[f"{side}{twist.s('name')}"] = start + (end - start) * twist.f("at")
    return {name: joints[name] for name, _ in cfg["skeleton"].pairs("joints")}


def skeleton(cfg: Data, joints: dict[str, F]) -> kata.Skeleton:
    pairs = cfg["skeleton"].pairs("joints")
    names = [name for name, _ in pairs]
    parents = [names.index(parent) if parent else -1 for _, parent in pairs]
    world = np.array([joints[name] for name in names])
    local = world - np.where(np.array(parents)[:, None] >= 0, world[parents], 0.0)
    binds = np.tile(np.eye(4), (len(names), 1, 1))
    binds[:, :3, 3] = -world
    count = len(names)
    return kata.Skeleton(names, parents, local, [[0.0, 0.0, 0.0, 1.0]] * count, [[1.0, 1.0, 1.0]] * count, binds)


def chain(coordinate: F, bounds: F, widths: F) -> F:
    steps = np.stack([smoothstep(b - w, b + w, coordinate) for b, w in zip(bounds, widths, strict=True)], -1)
    ones = np.ones((*coordinate.shape, 1))
    zeros = np.zeros((*coordinate.shape, 1))
    return np.asarray(np.concatenate([ones, steps], -1) - np.concatenate([steps, zeros], -1), dtype=np.float64)


def weights(cfg: Data, lay: Layout, joints: dict[str, F], surface: Surface, head: Head) -> F:
    points, kinds = surface.positions, surface.kinds
    spec = cfg["weights"]
    names = list(joints)
    out = np.zeros((len(points), len(names)))
    kind = np.array(kinds)
    unit = lay.head
    left = smoothstep(-spec.f("midline") * unit, spec.f("midline") * unit, points[:, 0])
    vertical = spec["vertical"]
    left = np.where(points[:, 1] < joints[vertical.s("separate_below")][1], (points[:, 0] > 0).astype(float), left)
    bounds = np.array([joints[name][1] for name in vertical.names("at")]) + vertical.v("shift") * unit
    shares = chain(points[:, 1], bounds, vertical.v("widths") * unit)
    for column, bone in enumerate(vertical.names("bones")):
        if bone in vertical.names("sided"):
            for _, side, _ in SIDES:
                share = left if side == "left" else 1 - left
                out[:, names.index(f"{side}{bone}")] += shares[:, column] * share
        else:
            out[:, names.index(bone)] += shares[:, column]
    toes = spec["toes"]
    for tag, side, _ in SIDES:
        on_foot = kind == f"foot.{tag}"
        reach = toes.f("width") * unit
        step = smoothstep(joints[f"{side}Toes"][2] - reach, joints[f"{side}Toes"][2] + reach, points[:, 2])
        moved = out[:, names.index(f"{side}Foot")] * step * on_foot
        out[:, names.index(f"{side}Foot")] -= moved
        out[:, names.index(f"{side}Toes")] += moved
    lateral = spec["lateral"]
    shoulder = spec["shoulder"]
    for tag, side, sign in SIDES:
        bones = [f"{side}{bone}" for bone in lateral.names("bones")]
        bounds = np.array([joints[f"{side}{name}"][0] * sign for name in lateral.names("at")])
        bounds += lateral.v("shift") * unit
        arm = chain(points[:, 0] * sign, bounds, lateral.v("widths") * unit)
        blend = np.where(
            kind == f"arm.{tag}",
            1.0,
            (kind == "torso")
            * smoothstep(shoulder.f("x_from") * unit, shoulder.f("x_to") * unit, points[:, 0] * sign)
            * smoothstep(lay.level(shoulder.f("y_from")), lay.level(shoulder.f("y_to")), points[:, 1]),
        )
        out *= (1 - blend)[:, None]
        for column, bone in enumerate(bones):
            out[:, names.index(bone)] += arm[:, column] * blend
        for digit in cfg["body"]["arm"].each("digits"):
            mask = kind == f"{digit.s('name')}.{tag}"
            chain_names = [side + bone for bone in digit.names("bones")]
            pivots = np.array([joints[name] for name in chain_names])
            axis = pivots[-1] - pivots[0]
            axis /= np.linalg.norm(axis)
            widths = spec.v("fingers") * unit * cfg.params["hand"]
            out[mask] = 0.0
            indices = [names.index(name) for name in [side + "Hand", *chain_names]]
            out[np.ix_(mask, indices)] = chain(points[mask] @ axis, pivots @ axis, widths)
    on_head = kind == "head"
    rim = spec["head"]
    share = smoothstep(
        np.radians(rim.f("theta_from")), np.radians(rim.f("theta_to")), head.shape.angles(head.local(points))[0]
    )
    out[on_head] = 0.0
    out[on_head, names.index(rim.s("bone"))] = share[on_head]
    out[on_head, names.index(rim.s("below"))] = 1 - share[on_head]
    return out


def rest_pose(character: kata.Character, cfg: Data) -> kata.Character:
    turns = {
        turn.s("joint").format(side=side): {
            "axis": turn.v("axis").tolist(),
            "degrees": turn.f("degrees") * turn.f("sign") * sign,
        }
        for turn in cfg["skeleton"].each("rest")
        for _, side, sign in SIDES
    }
    return kata.bake_rest_pose(character, {"name": "rest", "joints": turns})
