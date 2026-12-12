from dataclasses import dataclass, field

import numpy as np

from kata_base.geometry import B, F, Index


def smoothstep(edge0: F | float, edge1: F | float, x: F | float) -> F:
    t = np.clip((np.asarray(x, dtype=np.float64) - edge0) / (np.asarray(edge1) - edge0), 0.0, 1.0)
    return np.asarray(t * t * (3.0 - 2.0 * t), dtype=np.float64)


def rotate(v: F, axis: F, angle: F) -> F:
    a = np.asarray(angle, dtype=np.float64)[..., None]
    along = axis * np.sum(axis * v, axis=-1, keepdims=True)
    return v * np.cos(a) + np.cross(axis, v) * np.sin(a) + along * (1.0 - np.cos(a))


def pchip(knots: F, values: F, x: F) -> F:
    h = np.diff(knots)
    shape = (-1,) + (1,) * (values.ndim - 1)
    delta = np.diff(values, axis=0) / h.reshape(shape)
    slopes = np.zeros_like(values)
    w1 = (2 * h[1:] + h[:-1]).reshape(shape)
    w2 = (h[1:] + 2 * h[:-1]).reshape(shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        harmonic = (w1 + w2) / (w1 / delta[:-1] + w2 / delta[1:])
    slopes[1:-1] = np.where(delta[:-1] * delta[1:] > 0, harmonic, 0.0)
    slopes[0], slopes[-1] = delta[0], delta[-1]
    k = np.clip(np.searchsorted(knots, x) - 1, 0, len(knots) - 2)
    t = ((x - knots[k]) / h[k]).reshape((-1,) + (1,) * (values.ndim - 1))
    span = h[k].reshape(t.shape)
    t2, t3 = t * t, t * t * t
    return (
        (2 * t3 - 3 * t2 + 1) * values[k]
        + (t3 - 2 * t2 + t) * span * slopes[k]
        + (-2 * t3 + 3 * t2) * values[k + 1]
        + (t3 - t2) * span * slopes[k + 1]
    )


def block_loop(r0: int, r1: int, c0: int, c1: int) -> tuple[Index, Index]:
    across, along = c1 - c0, r1 - r0
    rows = [r0] * across + list(range(r0, r1)) + [r1] * across + list(range(r1, r0, -1))
    cols = list(range(c0, c1)) + [c1] * along + list(range(c1, c0, -1)) + [c0] * along
    return np.array(rows), np.array(cols)


def block_mask(shape: tuple[int, int], r0: int, r1: int, c0: int, c1: int) -> B:
    mask = np.zeros(shape, dtype=bool)
    mask[np.ix_(np.arange(r0, r1), np.arange(c0, c1) % shape[1])] = True
    return mask


def ring_uv(u: F, v: F) -> F:
    closed = np.append(u, u[0] + 1.0)
    return np.stack(np.broadcast_arrays(closed[None, :], v[:, None]), axis=-1)


@dataclass
class Builder:
    chunks: list[F] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    faces: list[Index] = field(default_factory=list)
    corners: list[F] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    size: int = 0

    def add(self, points: F, kind: str) -> Index:
        flat = points.reshape(-1, 3)
        ids = np.arange(self.size, self.size + len(flat)).reshape(points.shape[:-1])
        self.chunks.append(flat)
        self.kinds.extend([kind] * len(flat))
        self.size += len(flat)
        return ids

    def positions(self) -> F:
        return np.concatenate(self.chunks)

    def triangles(self, tris: Index, uvs: F, tag: str) -> None:
        self.faces.append(tris)
        self.corners.append(uvs)
        self.tags.extend([tag] * len(tris))

    def grid(self, ids: Index, uv: F, tag: str, skip: B | None = None, *, flip: B | None = None) -> None:
        rows, cols = ids.shape
        quads = cols if uv.shape[1] == cols + 1 else cols - 1
        r, c = (a.ravel() for a in np.meshgrid(np.arange(rows - 1), np.arange(quads), indexing="ij"))
        if skip is not None:
            keep = ~skip[: rows - 1, :quads].ravel()
            r, c = r[keep], c[keep]
        n = (c + 1) % cols
        quads_at = np.stack([ids[r, c], ids[r, n], ids[r + 1, n], ids[r + 1, c]], 1)
        corners = np.stack([uv[r, c], uv[r, c + 1], uv[r + 1, c + 1], uv[r + 1, c]], 1)
        order = np.array([[0, 1, 2], [0, 2, 3]])[:, None, :]
        if flip is not None:
            order = (order + flip[c][None, :, None]) % 4
        index = np.arange(len(c))[None, :, None], order
        self.triangles(quads_at[index].reshape(-1, 3), corners[index].reshape(-1, 3, 2), tag)

    def fan(self, ring: Index, center: int, uv: F, tip: F, tag: str) -> None:
        k = np.arange(len(ring))
        tris = np.stack([ring[k], ring[(k + 1) % len(ring)], np.full(len(ring), center)], 1)
        self.triangles(tris, np.stack([uv[k], uv[k + 1], np.broadcast_to(tip, (len(ring), 2))], 1), tag)

    def double(self, lower: Index, upper: Index, uv_lower: F, uv_upper: F, tag: str) -> None:
        i = np.arange(len(lower))
        j = (i + 1) % len(lower)
        o, m, e = 2 * i, 2 * i + 1, (2 * i + 2) % len(upper)
        tris = np.concatenate(
            [
                np.stack([lower[i], upper[m], upper[o]], 1),
                np.stack([lower[i], lower[j], upper[m]], 1),
                np.stack([lower[j], upper[e], upper[m]], 1),
            ]
        )
        li, lj, uo, um, ue = uv_lower[i], uv_lower[i + 1], uv_upper[2 * i], uv_upper[2 * i + 1], uv_upper[2 * i + 2]
        uvs = np.concatenate([np.stack([li, um, uo], 1), np.stack([li, lj, um], 1), np.stack([lj, ue, um], 1)])
        self.triangles(tris, uvs, tag)


@dataclass(frozen=True)
class Surface:
    positions: F
    faces: Index
    corners: F
    tags: list[str]
    kinds: list[str]


def finish(builder: Builder) -> Surface:
    faces = np.concatenate(builder.faces)
    used, compact = np.unique(faces, return_inverse=True)
    kinds = [builder.kinds[i] for i in used]
    return Surface(
        builder.positions()[used], compact.reshape(-1, 3), np.concatenate(builder.corners), builder.tags, kinds
    )
