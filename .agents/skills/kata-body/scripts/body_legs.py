"""Legs under clothes: a calf that loose trousers do not widen, a thigh without the line of a hem. Millimetres."""

import numpy as np

from take_ref import ease

Array = np.ndarray
STATIONS = np.linspace(0.0, 1.0, 31)  # from ankle to knee


def lower_leg(p: Array, knee: Array, ankle: Array) -> Array:
    """The height of each place between the ring of the ankle (0) and that of the knee (1)."""
    top, bottom = p[knee, 1].mean(), p[ankle, 1].mean()
    if top <= bottom:
        message = "Expected the knee above the ankle"
        raise ValueError(message)
    return np.asarray((p[:, 1] - bottom) / (top - bottom))


def _calf_sections(p: Array, t: Array) -> tuple[Array, Array]:
    """Middle and width of the left calf in X and Z at each station, smoothed along it."""
    take = (p[:, 0] > 0) & (t > -0.1) & (t < 1.1)
    rows, levels = p[take], t[take]
    spans = []
    for z in STATIONS:
        d = abs(levels - z)
        band = rows[d <= max(0.042, d.min() + 1e-6)][:, [0, 2]]
        spans.append([band.min(0), band.max(0)])
    low, high = np.moveaxis(np.array(spans), 1, 0)
    kernel = np.exp(-0.5 * ((STATIONS[:, None] - STATIONS) / 0.055) ** 2)
    kernel /= kernel.sum(1)[:, None]
    return kernel @ ((low + high) / 2), kernel @ (high - low)


def calf_prior(p: Array, start: Array, knee: Array, ankle: Array, measured: Array) -> Array:
    """Take a hidden calf that came out wider than that of the start back to its shape, between this knee and ankle.

    `start` has the same point order. Measured rows stay, and so does a calf that is slim enough.
    """
    t, start_t = lower_leg(p, knee, ankle), lower_leg(start, knee, ankle)
    use = (t > 0) & (t < 1) & (p[:, 0] > 0)
    if not use.any() or measured[use].all():
        return p.copy()
    center, width = _calf_sections(p, t)
    start_center, start_width = _calf_sections(start, start_t)
    size = [
        np.ptp(p[ids], axis=0)[[0, 2]] / np.maximum(1.0, np.ptp(start[ids], axis=0)[[0, 2]]) for ids in (knee, ankle)
    ]
    ratio = np.clip(0.5 * (size[0] + size[1]), 0.65, 1.45)
    wanted = np.minimum(1.0, start_width * ratio / np.maximum(width, 1.0))
    muscle = (STATIONS >= 0.3) & (STATIONS <= 0.8)
    blend = ease((1.0 - wanted[muscle].min() - 0.02) / 0.06)
    if blend == 0:
        return p.copy()
    axis = (1 - STATIONS) * p[ankle, 0].mean() + STATIONS * p[knee, 0].mean()
    inward = np.minimum(0.0, axis + 0.03 * np.maximum(width[:, 0], 1.0) - center[:, 0])
    weight = blend * ease(t / 0.24) * ease((1 - t) / 0.28)
    if (use & measured).any():
        weight[use] *= ease(np.min(abs(t[use, None] - t[use & measured]), axis=1) / 0.17)
    out = p.copy()
    at, start_at = t[use], start_t[use]
    for k, col in enumerate((0, 2)):
        own = p[use, col] - np.interp(at, STATIONS, center[:, k])
        shape = start[use, col] - np.interp(start_at, STATIONS, start_center[:, k])
        shape /= np.maximum(1.0, np.interp(start_at, STATIONS, start_width[:, k]))
        target = 0.22 * own + 0.78 * shape * np.interp(at, STATIONS, width[:, k])
        offset = target * np.interp(at, STATIONS, wanted[:, k]) - own
        if col == 0:
            offset += np.interp(at, STATIONS, inward)
        out[use, col] += weight[use] * offset
    return out


def thigh_band(p: Array, hip: float, knee: Array, measured: Array) -> Array:
    """1 on the outer thigh where measured skin ends under a hem, fading up and down. 0 where there is no such edge."""
    start = p[knee, 1].mean()
    length = hip - start
    none = np.zeros(len(p))
    if length <= 0:
        return none
    x, y = abs(p[:, 0]), p[:, 1]
    area = (x > length * 0.14) & (x < length * 0.62) & (y > start + 0.3 * length) & (y < hip + 0.52 * length)
    if not (area & measured).any() or not (area & ~measured).any():
        return none
    levels = np.linspace(hip - 0.45 * length, hip + 0.30 * length, 64)
    kernel = np.exp(-0.5 * ((levels[:, None] - y[area]) / (0.05 * length)) ** 2)
    cover = kernel @ measured[area] / np.maximum(kernel.sum(1), 1e-8)
    drop = cover[:-12] - cover[12:]
    if drop.max() < 0.30:
        return none
    edge = levels[drop.argmax() + 6]
    near = ease((0.36 - abs(y - edge) / length) / 0.22)
    return np.asarray(near * ease((x / length - 0.06) / 0.12) * ease((0.70 - x / length) / 0.13))


def fair_boundary(p: Array, normal: Array, band: Array, span: float) -> Array:
    """Run the surface smoothly up and down through a band, without mixing in the wall on the other side."""
    out = p.copy()
    ids = np.flatnonzero((band > 0) & (p[:, 0] > 0))
    if not len(ids):
        return out
    low, high = p[ids, 1].min() - 3 * span, p[ids, 1].max() + 3 * span
    pool = np.flatnonzero((p[:, 0] > 0) & (p[:, 1] > low) & (p[:, 1] < high))
    for group in np.array_split(ids, max(1, len(ids) // 96)):
        n = normal[group]
        cross = np.column_stack([n[:, 2], np.zeros(len(n)), -n[:, 0]])
        cross /= np.maximum(1e-8, np.linalg.norm(cross, axis=1)[:, None])
        upward = np.cross(n, cross)
        relative = (p[pool][None, :, :] - p[group, None, :]) / span
        near, other = np.nonzero((relative**2).sum(2) < 7.5)
        u, v, z = ((relative[near, other] * way[near]).sum(1) for way in (cross, upward, n))
        align = (normal[pool[other]] * n[near]).sum(1)
        weight = np.exp(-0.5 * (4 * u * u + v * v + z * z)) * ease((align - 0.45) / 0.45)
        height = quadratic_fit(near, weight, u, v, z, len(group), ridge=1e-4) * span
        gain = band[group] * ease((0.84 - abs(n[:, 1])) / 0.38)
        out[group] += n * (gain * np.clip(height, -3.0, 3.0))[:, None]
    return out


def quadratic_fit(  # noqa: PLR0913, PLR0917
    row: Array, weight: Array, u: Array, v: Array, z: Array, count: int, *, ridge: float
) -> Array:
    """The height at the middle of a quadratic surface fitted to the places (u, v, z) of each row."""
    terms = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, z], 1)
    sums = [np.bincount(row, weight * a * b, minlength=count) for a in terms.T[:6] for b in terms.T]
    both = np.stack(sums, 1).reshape(-1, 6, 7)
    return np.asarray(np.linalg.solve(both[:, :, :6] + np.eye(6) * ridge, both[:, :, 6:])[:, 0, 0])


def leg_pressure(error: Array, station: Array) -> Array:
    """Clothes may press a calf in. Loose ones must not draw it out."""
    return np.where((station >= 0) & (station <= 1), np.minimum(error, 0.0), error)
