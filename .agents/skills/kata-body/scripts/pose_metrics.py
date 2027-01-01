"""How far a hand or foot is from its reference, place by place. Millimetres and degrees. Moves nothing."""

import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

import kata
from kata.algorithms import mesh, skin
from pose_branches import FOOT, HAND, Array, Sections, line, vertices, xyz
from pose_contact import digit_faces
from take_ref import unit


def angles_between(a: Array, b: Array) -> Array:
    """In degrees."""
    length = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.asarray(np.degrees(np.arccos(np.clip((a * b).sum(-1) / np.maximum(length, 1e-10), -1, 1))))


def rings(g: kata.Geometry) -> Iterator[tuple[str, list[Array]]]:
    """For each digit the point rows of its rings at the joints, from root to tip."""
    if "region/hand_cuff.L" in g.edge:
        for j, n in enumerate(HAND):
            yield n, [line(g, f"{n}_{s}") for s in (("root", "pip", "dip", "tip") if j else ("root", "ip", "tip"))]
    else:
        for j, n in enumerate(FOOT):
            yield n, [line(g, f"{n}_{s}") for s in (("neck", "pip", "nailbase", "tip") if j else ("neck", "ip", "tip"))]


@dataclass(frozen=True)
class Probes:
    """Rays out of the middle of each finger or toe bone, at several stations along it."""

    names: list[str]
    at: Array  # (segments, stations, 3)
    ways: Array  # (segments, rays, 3)

    @classmethod
    def of(cls, g: kata.Geometry, count: int, around: int) -> "Probes":
        """Of our own surface, with `count` stations and `around` rays at each."""
        p = xyz(g)
        turn = (np.arange(around) * 2 * np.pi / around)[:, None]
        names, at, ways = [], [], []
        for n, rows in rings(g):
            centers = np.array([p[i].mean(0) for i in rows])
            last = len(rows) - 2
            for i, (a, b) in enumerate(itertools.pairwise(centers)):
                along = unit(b - a)
                v = unit(np.cross(along, [0.0, 0.0, 1.0] if n in HAND else [0.0, 1.0, 0.0]))
                low, high = (0.18, 0.82) if i == 0 else (0.10, 0.72 if i == last else 0.90)
                names.append(n)
                at.append(a + (b - a) * np.linspace(low, high, count)[:, None])
                ways.append(np.cos(turn) * v + np.sin(turn) * np.cross(along, v))
        return cls(names, np.array(at), np.array(ways))

    def rays(self) -> tuple[Array, Array]:
        """Origins and directions, both (segments, stations, rays, 3)."""
        o, d = np.broadcast_arrays(self.at[:, :, None], self.ways[:, None])
        return o, d

    def centers(self, s: kata.Geometry) -> tuple[Array, Array]:
        """The middle of the section of `s` at each station, and where that section is whole."""
        o, d = self.rays()
        hit = mesh.ray_hits(s, o.reshape(-1, 3) * 0.001, d.reshape(-1, 3))
        lengths: Array = np.full(d.size // 3, np.nan)
        lengths[hit["ray"]] = hit["distance"] * 1000
        lengths = lengths.reshape(d.shape[:-1])
        share = np.isfinite(lengths).mean(-1)
        # Near the web a ray can escape into the next digit
        whole = np.nanmax(lengths, axis=2) < 1.85 * np.nanmedian(lengths, axis=2)
        for i, j in np.argwhere(share < 1.0):
            a = lengths[i, j]
            k = np.flatnonzero(np.isfinite(a))
            if len(k):
                a[:] = np.interp(np.arange(len(a)), k, a[k], period=len(a))
        out = d * lengths[..., None]
        ahead = np.roll(out, 1, axis=-2)
        weight = np.linalg.norm(np.cross(out, ahead), axis=-1, keepdims=True)
        middle = self.at + ((out + ahead) * weight).sum(-2) / np.maximum(3 * weight.sum(-2), 1e-12)
        return middle, (share >= 0.78) & whole


def slope_weights(valid: Array) -> Array:
    """Weights that turn the centres of the valid stations into the direction of a line through them."""
    x = np.linspace(-1, 1, valid.shape[1])
    return np.asarray(valid * (x - (x * valid).sum(1, keepdims=True) / np.maximum(valid.sum(1, keepdims=True), 1)))


def axis_angles(s: kata.Geometry, target: kata.Geometry, count: int, around: int) -> dict[str, list[float]]:
    """The angle between each bone of `s` and of the reference, by digit. NaN where too little can be measured."""
    probes = Probes.of(s, count, around)
    (a, valid_a), (b, valid_b) = probes.centers(s), probes.centers(target)
    take = valid_a & valid_b
    x = slope_weights(take)[..., None]
    angles = angles_between((x * a).sum(1), (x * b).sum(1))
    angles[take.sum(1) < count * 0.66] = np.nan
    out: dict[str, list[float]] = {}
    for n, angle in zip(probes.names, angles, strict=True):
        out.setdefault(n, []).append(float(angle))
    return out


def audit(s: kata.Geometry, target: kata.Geometry) -> dict[str, Any]:
    """Distances of our surface `s` from the reference: of 95 % (`p95`), and the worst at each nail, tip and web."""
    d = skin.closest_points(target, s.point["position"])["distance"] * 1000
    q = vertices(s)
    places: dict[str, list[Any]] = {}

    def zone(name: str, rows: Array) -> None:
        i = rows[np.argmax(d[rows])]
        places[name] = [float(d[i]), xyz(s)[i].round(2).tolist()]

    for n, rows in rings(s):
        nail = np.unique(q[s.face["region/nail_" + n + ".L"]])
        zone(n + "_nail", nail)
        zone(n + "_tip", np.unique(np.r_[rows[-1], nail, line(s, n + "_nail_fold")]))
    edges = s.edge["point"]
    for k in s.edge:
        if k.startswith("region/web_") or k == "region/thumb_web_ridge.L":
            i = line(s, k[7:-2])
            for _ in range(4):
                i = np.unique(edges[np.isin(edges, i).any(1)])
            zone(k[7:-2], i)
    return {
        "p95": float(np.percentile(d, 95)),
        "max": float(d.max()),
        "max_detail": max(x[0] for x in places.values()),
        "places": places,
        "angles": axis_angles(s, target, 15, 96),
    }


def tip_coverage(s: kata.Geometry, target: kata.Geometry, goal: Sections) -> dict[str, Any]:
    """From the reference back to our surface: how far each tip is missed, and how often a neighbour was nearer."""
    f = vertices(target)
    tri = xyz(target)[f]
    label = goal.label[f]
    owner = np.where(label.max(1) == label.min(1), label[:, 0], -1)
    size = f.shape[1]
    inside = [0.914 * tri[:, i] + 0.043 * (tri[:, i - 1] + tri[:, (i + 1) % size]) for i in range(size)]
    samples = np.concatenate([*inside, xyz(target)])
    labels = np.r_[np.tile(owner, size), goal.label]
    far = (labels >= 0) & (samples[:, goal.axis] > goal.level[labels] + 0.72 * (goal.end - goal.level)[labels])
    query = skin.closest_points(s, samples[far] * 0.001)
    back = query["distance"] * 1000.0
    row = {int(k): i for i, k in enumerate(s.face["id"])}
    hit = np.array([row[int(i)] for i in query["face"]])
    missed, wrong = {}, {}
    for j, n in enumerate(goal.names):
        mine = labels[far] == j
        wrong[n] = int((mine & ~digit_faces(s, n)[hit]).sum())
        missed[n] = float(back[mine].max()) if mine.any() else None
    return {"reverse_tip_mm": missed, "wrong_tip_samples": wrong}
