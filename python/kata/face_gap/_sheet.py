"""Portable SVG contact sheets with embedded RGB rasters. No viewer, font or plot package required."""

from __future__ import annotations

import base64
import json
import struct
import zlib
from html import escape
from typing import TYPE_CHECKING

import numpy as np

from ._surface import PPU, TOP, WIDTH, Array, render

if TYPE_CHECKING:
    from pathlib import Path

    import kata
    from kata.face_gap import Face, Gap

BG, TILE, INK, DIM, RULE = "#0c121b", "#141e2b", "#f1f4f8", "#a9bed1", "#314357"
REF, FIT, OLD = "#56dbcd", "#ffac5a", "#a9a0d9"
HEAT = ("#18283b", "#246388", "#32c6b7", "#fae486", "#ff7946", "#ffedef")
SIGNED = ("#51abfc", "#304f86", "#e2e6e5", "#e9a34f", "#d34736")
COLUMNS = (35, 405, 775, 1145)
REGIONS = ("face", "forehead", "brow", "bridge", "under_eye", "nose", "cheek", "muzzle", "mouth", "jaw", "chin")


def _rgb(code: str) -> Array:
    return np.array(list(bytes.fromhex(code[1:])), dtype=float)


def _png(rgb: Array) -> str:
    """RGB8 scanlines with filter 0, in a data URL for standalone sheets."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    height, width, _ = rgb.shape
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\0" + row.tobytes() for row in rgb.astype(np.uint8))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 3)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _palette(a: Array, colors: tuple[str, ...]) -> Array:
    stops = np.linspace(0, 1, len(colors))
    rgb = np.array([_rgb(c) for c in colors])
    values = np.stack([np.interp(a, stops, col) for col in rgb.T], -1)
    return np.where(np.isfinite(a)[..., None], values, _rgb(TILE))


def _clay(view: kata.Render) -> Array:
    data = view.channels
    normals = data["normal"]
    # Raking light in camera space. Preserve a dim fill on the far cheek.
    camera = view.summary["camera"]
    light = -0.85 * np.array(camera["right"]) + 0.28 * np.array(camera["up"]) - 0.44 * np.array(camera["forward"])
    amount = normals @ light
    gray = 86 + 118 * np.maximum(amount, 0) + 32 * amount
    color = gray[..., None] * [1.04, 1.02, 1.0]
    return np.where((data["id"][..., 0] >= 0)[..., None], color, _rgb(TILE))


class _Page:
    def __init__(self, title: str, subtitle: str, height: int) -> None:
        self.elements = [
            (
                '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'width="1530" height="{height}" viewBox="0 0 1530 {height}">'
            ),
            f'<rect width="100%" height="100%" fill="{BG}"/>',
        ]
        self.text(35, 42, title, 28)
        self.text(35, 72, subtitle, 17, DIM)

    def text(self, x: float, y: float, value: str, size: int = 17, color: str = INK) -> None:
        self.elements.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="DejaVu Sans, sans-serif" '
            f'font-size="{size}">{escape(value)}</text>'
        )

    def line(self, points: Array, color: str = RULE, weight: float = 1) -> None:
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        self.elements.append(
            f'<polyline points="{coords}" stroke="{color}" stroke-width="{weight}" fill="none" '
            'stroke-linejoin="round"/>'
        )

    def rule(self, y: int) -> None:
        self.line(np.array([[35, y], [1495, y]]))

    def image(self, x: int, y: int, width: int, rgb: Array) -> None:
        height = width * rgb.shape[0] / rgb.shape[1]
        self.elements.append(f'<image x="{x}" y="{y}" width="{width}" height="{height}" xlink:href="{_png(rgb)}"/>')

    def panel(self, col: int, y: int, label: str, rgb: Array) -> None:
        x = COLUMNS[col]
        self.text(x, y, label, 18)
        self.image(x, y + 12, 350, rgb)

    def key(self, col: int, y: int, label: str, colors: tuple[str, ...] = HEAT) -> None:
        self.image(COLUMNS[col], y, 112, _palette(np.tile(np.linspace(0, 1, 112), (11, 1)), colors))
        self.text(COLUMNS[col] + 124, y + 11, label, 14, DIM)

    def save(self, path: Path) -> None:
        path.write_text("\n".join([*self.elements, "</svg>"]), encoding="utf-8")


def _format(info: dict[str, float], key: str) -> str:
    if key not in info:
        return "—"
    return format(info[key], "+.2f" if key in {"median", "change_mae"} else ".2f")


def _table(page: _Page, gap: Gap, y: int, *, change: bool = False) -> None:
    x = (35, 235, 440, 645, 850, 1055, 1260)
    headers = ("Window", "Z median  %E", "|Z|  P90  %E", "Normal P90  °", "Ripple P90  °", "Turn P90  °", "Shared rays")
    if change:
        headers = ("Window", "Z  %E", "Normal  °", "Ripple  °", "Turn  °", "Before rays", "Now rays")
    page.rule(y - 26)
    for left, label in zip(x, headers, strict=True):
        page.text(left, y, label, 16, DIM)
    for row, name in enumerate(REGIONS):
        info = gap.report["regions"][name]
        z = info["z"]
        values = [name.replace("_", " ").title()]
        if change:
            values.extend(_format(info[k], "change_mae") for k in ("z", "normal", "ripple", "turn"))
            values.extend(str(info["valid_pixels"][k]) for k in ("before", "candidate"))
        else:
            values.extend((_format(z, "median"), _format(z, "p90_abs"), _format(info["normal"], "p90_abs")))
            for key in ("ripple", "turn"):
                stats = info[key].get("p90", {})
                values.append(f"{_format(stats, 'reference')}   →   {_format(stats, 'candidate')}")
            values.append(f"{z['samples']} / {info['valid_pixels']['reference']}")
        top = y + 31 + row * 27
        for i, (left, txt) in enumerate(zip(x, values, strict=True)):
            color = INK
            if change and i in (1, 2, 3, 4) and txt != "—":
                color = REF if txt.startswith("-") else FIT
            page.text(left, top, txt, 16, color)
        if not row:
            page.rule(top + 7)


def _overview(gap: Gap, title: str) -> _Page:
    unit = gap.candidate.anatomy["scale"]["e"] * 10
    page = _Page(
        title,
        "Chin origin   /   eye line t = 1   /   +X to screen right (character L)"
        f"   /   1% E = {unit:.3f} candidate mm   /   blank = no shared measurement",
        1180,
    )
    ref, fit = gap.fields["reference"], gap.fields["candidate"]
    page.panel(0, 111, "Reference   /   rebuilt normals", _clay(gap.reference.front))
    page.panel(1, 111, "Candidate   /   rebuilt normals", _clay(gap.candidate.front))
    page.panel(2, 111, "Depth   /   candidate - reference", _palette(0.5 + (fit["z"] - ref["z"]) / 12, SIGNED))
    page.panel(3, 111, "Broad normal   /   mismatch", _palette(fit["normal"] / 25, HEAT))
    for col, face in enumerate((gap.reference, gap.candidate)):
        page.text(
            COLUMNS[col],
            416,
            f"E   {face.anatomy['scale']['e'] * 1000:.2f} mm     /     "
            f"{sum(len(ix) for ix in face.source_faces.values())} triangles",
            15,
            DIM,
        )
    page.key(2, 404, "-6 behind  /  +6 ahead  %E", SIGNED)
    page.key(3, 404, "0  to  25°")
    for col, (name, key, limit) in enumerate(
        [("Reference", "ripple", 4), ("Candidate", "ripple", 4), ("Reference", "turn", 32), ("Candidate", "turn", 32)]
    ):
        page.panel(col, 461, f"{name}   /   {key}", _palette(gap.fields[name.lower()][key] / limit, HEAT))
        page.key(col, 754, f"0  to  {limit}°")
    page.text(
        35,
        801,
        "Ripple measures short deviations over 0.08 E. Turn measures broad structure over 0.12 E. "
        "Read each pair from reference to candidate.",
        16,
        DIM,
    )
    _table(page, gap, 850)
    return page


def _change(gap: Gap, title: str) -> _Page:
    page = _Page(
        title + "    /    Round change",
        "Change in absolute error on shared samples. Blue is closer to the reference. Orange is farther. "
        "The table shows change in mean absolute error.",
        1175,
    )
    ref, fit, old = gap.fields["reference"], gap.fields["candidate"], gap.fields["before"]
    for i, (name, limit) in enumerate([("z", 3), ("normal", 10), ("ripple", 2), ("turn", 10)]):
        change = np.abs(fit[name] - ref[name]) - np.abs(old[name] - ref[name])
        page.panel(i, 115, "Depth" if name == "z" else name.title(), _palette(0.5 + change / (2 * limit), SIGNED))
        page.key(i, 411, f"-{limit}   to   +{limit} " + ("%E" if name == "z" else "°"), SIGNED)
    _table(page, gap, 477, change=True)
    if gap.before:
        for i, face in enumerate((gap.reference, gap.before, gap.candidate)):
            page.panel(
                i, 846, ("Reference", "Before", "Candidate")[i] + "   /   rebuilt   45°", _clay(render(face.mesh, 45))
            )
        mask = gap.reference.valid
        old_mask, new_mask = gap.before.valid & mask, gap.candidate.valid & mask
        coverage = np.where((old_mask | new_mask)[..., None], _rgb(RULE), _rgb(TILE))
        coverage[old_mask & ~new_mask] = _rgb(FIT)
        coverage[new_mask & ~old_mask] = _rgb(REF)
        page.panel(3, 846, "Depth coverage vs reference", coverage)
        page.text(COLUMNS[3], 1144, f"Lost  {np.sum(old_mask & ~new_mask)}", 15, FIT)
        page.text(COLUMNS[3] + 155, 1144, f"Gained  {np.sum(new_mask & ~old_mask)}", 15, REF)
    return page


def _clays(gap: Gap, title: str) -> _Page:
    page = _Page(
        title + "    /    Raking light",
        "Left pair uses the same geometric normal reconstruction. Right pair uses vertex "
        "normals from each input where present. No materials.",
        1520,
    )
    for row, yaw in enumerate((0, 45, -45, 90)):
        for i, face in enumerate((gap.reference, gap.candidate)):
            name = "Candidate" if i else "Reference"
            view = render(face.mesh, yaw) if yaw else face.front
            page.panel(i, 120 + row * 350, f"{name}   /   rebuilt   {yaw}°", _clay(view))
            page.panel(i + 2, 120 + row * 350, f"{name}   /   stored   {yaw}°", _clay(render(face.native, yaw)))
    return page


def _plot(page: _Page, traces: list[Array], left: int, top: int, label: str) -> None:
    """Plot in data coordinates with labelled extrema. Missing traces are explicit."""
    page.text(left, top, label, 18)
    if not traces or not np.isfinite(traces[0][:, 0]).any():
        page.text(left, top + 65, "No complete trace. See registration.", 16, DIM)
        return
    pts = np.concatenate(traces)
    lo, hi = np.nanmin(pts, axis=0), np.nanmax(pts, axis=0)
    span = np.maximum(hi - lo, 0.01)
    for f in np.linspace(0, 1, 5):
        y = top + 42 + 219 * f
        page.line(np.array([[left + 55, y], [left + 444, y]]))
        page.text(left, y + 5, f"{hi[1] - f * span[1]:.2f}", 13, DIM)
    for f in np.linspace(0, 1, 3):
        x = left + 55 + 389 * f
        page.line(np.array([[x, top + 42], [x, top + 261]]))
        page.text(x - 15, top + 283, f"{lo[0] + f * span[0]:.2f}", 13, DIM)
    for i in reversed(range(len(traces))):
        xy = (traces[i] - lo) / span * [389, -219] + [left + 55, top + 261]
        valid = np.flatnonzero(np.isfinite(xy).all(axis=1))
        for segment in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
            if len(segment) > 1:
                page.line(xy[segment], (REF, FIT, OLD)[i], 2.3 if i else 1.8)


def _opening(face: Face, key: str, axis: int) -> Array:
    points = face.anatomy["curves"][key].get("points", [])
    xy = np.array([[p["at"][0], p["at"][axis]] for p in points])
    return np.concatenate([xy, xy[:1]])


def _lines(gap: Gap, title: str, side: str) -> _Page:
    page = _Page(
        title + "    /    Sections   " + side,
        "Axes in E. Read up for increasing t. Read right for more projection or width. "
        "Inclination is measured from vertical over 0.02 E.",
        1120,
    )
    page.text(35, 107, "Reference", 17, REF)
    page.text(177, 107, "Candidate", 17, FIT)
    faces = [gap.reference, gap.candidate]
    if gap.before:
        page.text(312, 107, "Before", 17, OLD)
        faces.append(gap.before)
    page.text(565, 107, "Each plot expands its own range. Compare lines inside a panel.", 16, DIM)
    for i, (key, label) in enumerate(
        [
            ("profile", "Midline   /   Z"),
            ("contour." + side, "Front outline   /   |X|"),
            ("cheek45." + side, "45° outline   /   outward"),
        ]
    ):
        info = gap.report["curves"][key]
        positions, slopes = [], []
        if "t" in info:
            t = np.array(info["t"])
            base = np.array(info["reference"], dtype=float)
            for name in gap.fields:
                shift = info.get(name + "_delta", info["delta"] if name == "candidate" else np.zeros_like(base))
                positions.append(np.column_stack([(base + np.asarray(shift, dtype=float)) / 100, t]))
                slopes.append(np.column_stack([np.asarray(info["slope_deg"][name], dtype=float), t[2:-2]]))
        _plot(page, positions, 35 + 495 * i, 157, label + "   vs   t")
        _plot(page, slopes, 35 + 495 * i, 477, label + "   /   slope °")
    for i, (key, axis, label) in enumerate(
        [
            ("eye." + side, 1, "Eye rim   /   X, t"),
            ("eye." + side, 2, "Eye rim   /   X, Z"),
            ("mouth", 2 if side == "L" else 1, "Mouth rim   /   X, Z" if side == "L" else "Mouth rim   /   X, t"),
        ]
    ):
        curves = [_opening(face, key, axis) for face in faces]
        _plot(page, curves if all(len(a) for a in curves) else [], 35 + 495 * i, 797, label)
    return page


def _patches(page: _Page, gap: Gap) -> None:
    labels = ("Depth   /   + ahead", "Ripple   /   + more local bend", "Turn   /   + stronger structure")
    for col, (key, limit) in enumerate((("z", 8), ("ripple", 3), ("turn", 14))):
        delta = gap.fields["candidate"][key] - gap.fields["reference"][key]
        page.panel(col, 115, labels[col], _palette(0.5 + delta / (2 * limit), SIGNED))
        unit = "%E" if not col else "°"
        page.key(col, 413, f"-{limit}   to   +{limit} {unit}", SIGNED)
        x = COLUMNS[col]
        offsets = (0, 36, 109, 182, 281)
        for offset, txt in zip(offsets, ("ID", "x", "t", "patch", "triangle"), strict=True):
            page.text(x + offset, 470, txt, 15, DIM)
        spots = gap.report["hotspots"][key]
        for i in range(4):
            sites = [s for s in spots if (s["patch_delta"] > 0) == (i % 2 == 0)]
            if len(sites) <= i // 2:
                continue
            site = sites[i // 2]
            u, v = site["pixel"]
            px, py = x + (u + 0.5) * 350 / WIDTH, 127 + (v + 0.5) * 350 / WIDTH
            page.elements.append(f'<circle cx="{px}" cy="{py}" r="9" fill="{BG}" stroke="white"/>')
            page.text(px - 4, py + 5, str(i + 1), 13)
            anchor = site["candidate"]["anchor"]
            texts = [
                str(i + 1),
                f"{site['x']:+.3f}",
                f"{site['t']:.3f}",
                f"{site['patch_delta']:+.2f} {unit}",
                str(anchor["face"]),
            ]
            for offset, txt in zip(offsets, texts, strict=True):
                page.text(x + offset, 501 + i * 28, txt, 16)


def _targets(gap: Gap, title: str) -> _Page:
    page = _Page(
        title + "    /    Locate",
        "Signed differences, candidate minus reference. Patches show the strongest examples of both signs. "
        "Orange means more, blue means less.",
        1220,
    )
    _patches(page, gap)
    page.panel(3, 115, "Front   /   projected outlines", _clay(gap.candidate.front) * 0.60)
    for face, color in [(gap.candidate, FIT), (gap.reference, REF)]:
        for key in ("eye.L", "eye.R", "mouth", "contour.L", "contour.R"):
            pts = _opening(face, key, 1)
            if pts.size:
                if key.startswith("contour"):
                    pts = pts[:-1]
                page.line(
                    (pts * [1, -1] + [WIDTH / (2 * PPU), TOP]) * 350 * PPU / WIDTH + [COLUMNS[3], 127], color, 1.8
                )
    page.text(COLUMNS[3], 425, "Reference", 16, REF)
    page.text(COLUMNS[3] + 142, 425, "Candidate", 16, FIT)
    page.text(COLUMNS[3], 470, "x and t in E. Each patch covers", 16, DIM)
    page.text(COLUMNS[3], 496, "0.065 E per side. Triangle IDs", 16, DIM)
    page.text(COLUMNS[3], 522, "refer to the centre on the candidate.", 16, DIM)
    page.text(COLUMNS[3], 548, "See gap.json for part and weights.", 16, DIM)
    _displacements(page, gap)
    page.rule(1056)
    page.text(35, 1090, "Rim displacement   /   %E", 18)
    page.text(35, 1124, "Height uses the full outline.", 16, DIM)
    page.text(35, 1152, "Centre averages both edges at eye mid-width", 16, DIM)
    page.text(35, 1180, "or at the mouth midline.", 16, DIM)
    for i, header in enumerate(("Opening", "Width", "Height", "Centre Y", "Centre Z")):
        page.text(525 + i * 195, 1090, header, 16, DIM)
    for row, (key, rim) in enumerate(gap.report["openings"].items()):
        y = 1124 + row * 28
        page.text(525, y, key, 16)
        for i, field in enumerate(("width", "height", "centre_y", "centre_z")):
            value = rim.get("delta", {}).get(field)
            page.text(720 + i * 195, y, f"{value:+.2f}" if value is not None else "—", 16)
    return page


def _displacements(page: _Page, gap: Gap) -> None:
    page.rule(620)
    page.text(35, 660, "Landmark displacement   /   %E      +X screen right      +Y up      +Z forward", 20)
    names = list(gap.report["landmarks"])
    for col in range(2):
        x = 35 + col * 740
        for i, txt in enumerate(("Landmark", "X", "Y", "Z")):
            page.text(x + [0, 240, 390, 540][i], 697, txt, 16, DIM)
        for row, name in enumerate(names[11 * col : 11 * (col + 1)]):
            y = 725 + row * 27
            page.text(x, y, name, 16)
            delta = gap.report["landmarks"][name].get("delta")
            if delta is None:
                page.text(x + 240, y, "Unknown", 16, DIM)
                continue
            for i, value in enumerate(delta):
                page.text(x + 240 + 150 * i, y, f"{value:+.2f}", 16)
    page.text(
        35,
        1031,
        "Rim extrema can slide along the boundary. Check the entire loop before moving a corner. "
        "Patch differences are observations, not brush distances.",
        16,
        DIM,
    )


def write(gap: Gap, directory: Path, title: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gap.json").write_text(json.dumps(gap.report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _overview(gap, title).save(directory / "overview.svg")
    _targets(gap, title).save(directory / "locate.svg")
    for side in ("L", "R"):
        _lines(gap, title, side).save(directory / f"lines-{side}.svg")
    _clays(gap, title).save(directory / "clay.svg")
    if gap.before:
        _change(gap, title).save(directory / "change.svg")
