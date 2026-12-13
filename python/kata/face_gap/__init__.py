"""Static face review in chin-to-eye units. Use sample() once per head, then compare()."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._sheet import write
from ._surface import HEIGHT, PPU, TOP, WIDTH, Array, Face, Mask, Record, T, X, _box, angle, partial_profile
from ._surface import sample as sample

__all__ = ["Face", "Gap", "compare", "sample"]


# Overlapping inspection windows, expressed as t start/end, |x| start/end in E.
_WINDOWS = {
    "face": (0, 1.50, 0, 1.10),
    "forehead": (1.20, 1.50, 0, 1.10),
    "brow": (1, 1.20, 0.20, 1.10),
    "bridge": (0.76, 1.20, 0, 0.20),
    "under_eye": (0.71, 1, 0.20, 1.10),
    "nose": (0.54, 0.76, 0, 0.20),
    "cheek": (0.47, 0.71, 0.20, 1.10),
    "muzzle": (0.41, 0.54, 0, 0.20),
    "mouth": (0.26, 0.41, 0, 0.24),
    "jaw": (0.18, 0.47, 0.24, 1.10),
    "chin": (0, 0.26, 0, 1.10),
}
_ROLES = ("reference", "candidate", "before")
_PATCH_MIN = 100
_EPS = 1e-5
_RIM_CROSSINGS = 2


def _regions() -> dict[str, Mask]:
    """Fixed windows in E, so moving a feature never moves its evaluation window."""
    x = np.abs(X)
    windows = {
        name: (lo <= T) & (hi > T) & (x >= inner) & (x < outer) for name, (lo, hi, inner, outer) in _WINDOWS.items()
    }
    for name in ("brow", "under_eye", "cheek", "jaw"):
        for side, mask in [("L", X > 0), ("R", X < 0)]:
            windows[f"{name}.{side}"] = windows[name] & mask
    return windows


def _strength(values: list[Array]) -> list[Array]:
    """RMS over only those section directions available on *every* shell."""
    shared = np.logical_and.reduce([np.isfinite(v) for v in values])
    count = shared.sum(axis=-1)
    return [np.sqrt(np.where(shared, v**2, 0).sum(axis=-1) / np.where(count, count, np.nan)) for v in values]


def _fields(faces: list[Face]) -> list[dict[str, Array]]:
    valid = np.logical_and.reduce([f.valid for f in faces])
    ripple = _strength([f.ripple for f in faces])
    turn = _strength([f.turn for f in faces])
    return [
        {
            "z": np.where(valid, f.depth * 100, np.nan),
            "normal": np.where(valid, angle(f.broad, faces[0].broad), np.nan),
            "ripple": r,
            "turn": t,
        }
        for f, r, t in zip(faces, ripple, turn, strict=True)
    ]


def _stats(values: list[Array], mask: Mask) -> Record:
    # A paired error still responds to a structure that moved but kept the same strength.
    valid = mask & np.isfinite(values[0])
    if not valid.any():
        return {"samples": 0, "unknown": "No common section in this window"}
    arrays = [v[valid] for v in values]
    delta = arrays[1] - arrays[0]
    stats: Record = {
        "samples": int(valid.sum()),
        "median": float(np.median(delta)),
        "mae": float(np.mean(np.abs(delta))),
        "p90_abs": float(np.percentile(np.abs(delta), 90)),
        "p90": {name: float(np.percentile(a, 90)) for name, a in zip(_ROLES[: len(arrays)], arrays, strict=True)},
    }
    if len(arrays) == len(_ROLES):
        old = float(np.mean(np.abs(arrays[2] - arrays[0])))
        stats.update(before_mae=old, change_mae=stats["mae"] - old)
    return stats


def _landmarks(faces: list[Face]) -> Record:
    result = {}
    for key in faces[0].anatomy["landmarks"]:
        data = [face.anatomy["landmarks"][key] for face in faces]
        if any("unknown" in d for d in data):
            result[key] = {"unknown": [d.get("unknown") for d in data]}
            continue
        points = np.array([d["at"] for d in data])
        delta = (points[1:] - points[0]) * 100
        result[key] = {"reference": points[0].tolist(), "candidate": points[1].tolist(), "delta": delta[0].tolist()}
        if len(delta) > 1:
            result[key]["before_delta"] = delta[1].tolist()
    return result


def _rim(face: Face, key: str) -> Record:
    """Measure the centre of the rim independently of where the extrema occur."""
    points = face.anatomy["curves"][key].get("points")
    if not points:
        return {"unknown": "No complete rim"}
    p = np.array([v["at"] for v in points]) * 100
    x = p[:, 0]
    cut = 0 if key == "mouth" else (x.min() + x.max()) / 2
    # Half-open crossings count a vertex only once, including at the symmetry plane.
    q = np.roll(p, -1, axis=0)
    select = (x <= cut) != (q[:, 0] <= cut)
    if select.sum() != _RIM_CROSSINGS:
        return {"unknown": "Expected two crossings of the central section"}
    a, b = p[select], q[select]
    points_at_cut = a + (b - a) * ((cut - a[:, 0]) / (b[:, 0] - a[:, 0]))[:, None]
    _, y, z = points_at_cut.mean(axis=0)
    return {
        "width": float(np.ptp(x)),
        "height": float(np.ptp(p[:, 1])),
        "centre_y": float(y),
        "centre_z": float(z),
        "section": points_at_cut.tolist(),
    }


def _openings(faces: list[Face]) -> Record:
    results: Record = {}
    for key in ("eye.L", "eye.R", "mouth"):
        measurements = [_rim(f, key) for f in faces]
        item = dict(zip(_ROLES[: len(faces)], measurements, strict=True))
        ref = measurements[0]
        for name, data in list(item.items())[1:]:
            if "unknown" in data or "unknown" in ref:
                continue
            item["delta" if name == "candidate" else "before_delta"] = {
                k: data[k] - ref[k] for k in ("width", "height", "centre_y", "centre_z")
            }
        results[key] = item
    return results


def _trace(face: Face, name: str) -> Array:
    points = np.array([p["at"] for p in face.anatomy["curves"][name].get("points", [])])
    if not points.size:
        return partial_profile(face) if name == "profile" else np.empty((0, 2))
    x, t, z = points.T
    if name.startswith("contour"):
        value = np.abs(x)
    elif name.startswith("cheek45"):
        value = (np.abs(x) + z) / np.sqrt(2)
    else:
        value = z
    # Anatomy also inserts the exact tip. Compare at common heights, not point indices.
    levels = np.arange(round(t.min() * PPU), round(t.max() * PPU) + 1) / PPU
    return np.column_stack([levels, np.interp(levels, t, value)])


def _samples(values: Array) -> list[float | None]:
    return [float(n) if np.isfinite(n) else None for n in values]


def _curves(faces: list[Face]) -> Record:
    curves: Record = {}
    for key in ("profile", "contour.L", "contour.R", "cheek45.L", "cheek45.R"):
        traces = [_trace(f, key) for f in faces]
        if not all(len(a) for a in traces):
            curves[key] = {"unknown": "Missing section. See registration for the source."}
            continue
        # All traces use the same standard and its fixed t stations.
        values = 100 * np.stack([a[:, 1] for a in traces])
        # All charts and differences use the same samples, also across a cut lip.
        values[:, ~np.isfinite(values).all(axis=0)] = np.nan
        curves[key] = {
            "t": traces[0][:, 0].tolist(),
            "reference": _samples(values[0]),
            "delta": _samples(values[1] - values[0]),
        }
        # Inclination from vertical over 0.02 E exposes flat spots and abrupt changes of slope.
        slopes = np.degrees(np.arctan((values[:, 4:] - values[:, :-4]) / 2))
        complete = np.isfinite(np.lib.stride_tricks.sliding_window_view(values, 5, axis=1)).all(axis=-1)
        slopes[~complete] = np.nan
        curves[key]["slope_deg"] = {k: _samples(v) for k, v in zip(_ROLES[: len(faces)], slopes, strict=True)}
        if len(traces) == len(_ROLES):
            curves[key]["before_delta"] = _samples(values[2] - values[0])
    return curves


@dataclass
class Gap:
    """Positive Z is ahead of the reference. A negative change in absolute error is closer."""

    reference: Face
    candidate: Face
    before: Face | None
    fields: dict[str, dict[str, Array]]
    report: Record

    def at(self, x: float, t: float) -> Record:
        """Probe a location in E (+X character left, t=1 eye line) with source anchors."""
        col, row = int(np.floor(WIDTH / 2 + x * PPU)), int(np.floor((TOP - t) * PPU))
        if not (0 <= col < WIDTH and 0 <= row < HEIGHT):
            msg = f"Outside the face grid: x={x}, t={t}. See report['grid']."
            raise ValueError(msg)
        result: Record = {"pixel": [col, row], "x": float(X[row, col]), "t": float(T[row, col])}
        for name, fields in self.fields.items():
            face: Face = getattr(self, name)
            result[name] = {"anchor": face.anchor(col, row)}
            for key, value in fields.items():
                v = value[row, col]
                result[name][key] = float(v) if np.isfinite(v) else None
        result["delta"] = {
            k: result["candidate"][k] - result["reference"][k] if result["candidate"][k] is not None else None
            for k in self.fields["candidate"]
        }
        return result

    def write(self, directory: str | Path, *, title: str = "Face gap") -> None:
        """Write standalone review sheets and JSON without embedding any source paths."""
        write(self, Path(directory), title)


def _hotspots(gap: Gap) -> Record:
    # Rank coherent patches, not isolated maxima at the lip seam. Suppress neighbours.
    spots: Record = {}
    for key, value in gap.fields["candidate"].items():
        error = value - gap.fields["reference"][key]
        good = np.isfinite(error)
        count = _box(_box(good.astype(float), 6, 0), 6, 1)
        average = _box(_box(np.where(good, error, 0), 6, 0), 6, 1) / np.maximum(count, 1)
        # Find both excess and deficit. Near-symmetric faces can otherwise bury a whole sign.
        sites = []
        for sign in (1, -1):
            score = np.where(good & (count >= _PATCH_MIN), sign * average, 0)
            for _ in range(4):
                i, j = np.unravel_index(score.argmax(), score.shape)
                if score[i, j] < _EPS:
                    break
                x, t = X[i, j], T[i, j]
                sites.append({"patch_delta": float(average[i, j]), **gap.at(x, t)})
                score[(X - x) ** 2 + (T - t) ** 2 < 0.14**2] = 0
        spots[key] = sorted(sites, key=lambda spot: -abs(spot["patch_delta"]))
    return spots


def compare(candidate: Face, reference: Face, *, before: Face | None = None) -> Gap:
    """Compare on shared rays and sections. Pass before to audit a round on identical support."""
    faces = [reference, candidate] if before is None else [reference, candidate, before]
    names = _ROLES[: len(faces)]
    fields = _fields(faces)
    shared = np.isfinite(fields[0]["z"])
    if not np.any(shared):
        msg = "No shared frontal skin. Check part selection, facing, winding and anatomy hints."
        raise ValueError(msg)
    regions = {}
    for key, mask in _regions().items():
        region: Record = {k: _stats([field[k] for field in fields], mask) for k in fields[0]}
        region["valid_pixels"] = {name: int((mask & face.valid).sum()) for name, face in zip(names, faces, strict=True)}
        if before is not None:
            region["lost_rays"] = int((mask & reference.valid & before.valid & ~candidate.valid).sum())
            region["gained_rays"] = int((mask & reference.valid & ~before.valid & candidate.valid).sum())
        regions[key] = region
    report: Record = {
        "units": {
            "positions": "E in at, source units in position",
            "patch_delta": "mean signed delta over 13x13 px around pixel, minimum 100 valid samples",
            "curve": "reference and delta in %E at t in E, slope_deg at t[2:-2]. Null marks missing stations.",
            "landmark": "XYZ in E, delta in %E. Rim extrema can slide along the boundary.",
            "z": "%E, positive towards viewer",
            "openings": "%E. Centre averages the two rim crossings at eye mid-width or mouth x=0.",
            "normal": "broad normal error, deg",
            "ripple": "normal midpoint deviation at +/-0.04 E, deg",
            "turn": "normal swing over 0.12 E, deg",
            "delta": "candidate minus reference, landmark XYZ and curve displacements in %E",
            "change_mae": "candidate MAE minus before MAE on common support",
        },
        "grid": {"width": WIDTH, "height": HEIGHT, "pixels_per_e": PPU, "top_t": TOP, "left_x": -WIDTH / (2 * PPU)},
        "registration": {k: f.registration() for k, f in zip(names, faces, strict=True)},
        "windows_t_abs_x": _WINDOWS,
        "regions": regions,
        "landmarks": _landmarks(faces),
        "openings": _openings(faces),
        "curves": _curves(faces),
    }
    result = Gap(reference, candidate, before, dict(zip(names, fields, strict=True)), report)
    report["hotspots"] = _hotspots(result)
    return result
