"""Two independent designs. Run with an optional bare Kata base or inspect the hair alone."""

import argparse
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

import kata

type Style = dict[str, Any]
type Vector = list[float]
PATH = "hair.sheets"


def palette(*, rose: bool) -> bytes:
    """Paint four narrow swatches. U spans a lock and V follows the length of its ridge."""
    v, u = np.mgrid[0:1:512j, 0:1:192j]
    deep, light, tip = (
        ([68, 26, 76], [207, 92, 122], [255, 192, 156]) if rose else ([28, 24, 63], [69, 99, 147], [69, 174, 190])
    )
    streak_width = 0.008
    panels = []
    for i, value in enumerate((0.64, 0.87, 1.0, 1.07)):
        arc = (u * (1 - u) * 4) ** 0.55
        shade = 0.42 + 0.54 * arc**0.32 + 0.055 * np.cos(u * 12 + i) - 0.15 * v
        shade -= 0.22 * (1 - v) ** 4
        shade -= 0.21 * (abs(u - 0.15 - 0.06 * v) < streak_width)
        shade -= 0.24 * np.exp(-(((u - 0.98) / 0.043) ** 2))
        rgb = deep + (np.subtract(light, deep) * shade[..., None])
        rgb += (tip - rgb) * (v**3 * (0.35 + 0.43 * arc) * (i != 1))[..., None]
        glint = v - (0.33 + 0.065 * np.sin(3 * u + i) + 0.019 * np.sin(17 * u + i))
        rgb += (np.exp(-((glint / 0.03) ** 2)) * arc)[..., None] * [15, 19, 24]
        panels.append(value * rgb)
    pixels = np.hstack(panels).clip(0, 255).astype("uint8")

    return rgb_png(pixels)


def rgb_png(pixels: np.ndarray) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", pixels.shape[1], pixels.shape[0], 8, 2, 0, 0, 0)
    raw = b"".join(b"\0" + row.tobytes() for row in pixels)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def frame(c: kata.Character) -> Style:
    """Size the drawing from the bare head, using the iris line to ignore the neck."""
    if not c.parts():
        return {"scalp": {"center": [0, 0, 0], "radii": [0.1, 0.11, 0.11]}}
    head = c.mapping["bones"]["head"]
    rig = c.skeleton
    if rig is None:
        message = "Give a bare base with a head joint"
        raise ValueError(message)
    bind = rig.inverse_binds[rig.names.index(head)]

    def points(path: str) -> np.ndarray:
        return np.asarray(c.part(path).positions @ bind[:3, :3].T + bind[:3, 3])

    skin = points("head.scalp")
    eyes = points("eye.pair.iris")
    eye = (eyes[:, 1].min() + eyes[:, 1].max()) / 2
    radius = (skin[:, 1].max() - eye) / 1.4
    back, front = skin[:, 2].min(), points("head.face")[:, 2].max()
    center = [0, float(eye + radius * 0.42), float((back + front) / 2)]
    radii = [
        max(float(radius), float(abs(skin[:, 0]).max() * 1.16)),
        float(radius * 1.13),
        float(0.56 * (front - back)),
    ]
    return {"head": head, "scalp": {"center": center, "radii": radii}}


def swatch(index: int) -> Vector:
    return [(index + 0.012) / 4, 0.004, (index + 0.988) / 4, 0.996]


def draw(scalp: Style, strokes: list[Vector], tip: Vector, tone: int = 2) -> Style:
    """Sketch a sequence of centers and oriented half-spans, all in scalp units."""
    center, radius = np.array(scalp["center"]), np.array(scalp["radii"])
    positions, spans = np.hsplit(np.array(strokes), 2)

    def edge(side: int) -> list[Vector]:
        rail = positions + side * spans
        rail[1:] = center + rail[1:] * radius
        return [list(row) for row in rail]

    return {"left": edge(-1), "right": edge(1), "tip": (center + radius * tip).tolist(), "uv": swatch(tone)}


def bangs(scalp: Style, *, rose: bool) -> Style:
    if rose:
        main = [
            [-0.33, 0.94, 0.16, 0.04, 0.01, 0],
            [-0.17, 0.86, 0.61, 0.25, 0.04, -0.04],
            [0.01, 0.53, 0.98, 0.33, 0.13, 0.01],
            [0.22, 0.21, 1.06, 0.25, 0.18, -0.07],
            [0.49, 0.005, 0.95, 0.13, 0.16, -0.08],
            [0.67, -0.15, 0.77, 0.045, 0.08, -0.04],
        ]
        tip = [0.87, -0.21, 0.62]
    else:
        main = [
            [0.12, 0.98, 0.16, 0.03, 0, 0],
            [0.04, 0.77, 0.75, 0.25, 0.03, -0.02],
            [-0.08, 0.41, 1, 0.28, 0.03, 0],
            [-0.11, 0.02, 1.02, 0.21, 0.04, 0.03],
            [-0.08, -0.24, 0.94, 0.11, 0.02, 0],
            [0.004, -0.385, 0.9, 0.053, 0.016, 0],
        ]
        tip = [0.183, -0.497, 0.8]
    locks = {"sweep": draw(scalp, main, tip)}
    sign = -1 if rose else 1
    for name, width, bias, tone in [("temple", 1, 0, 2), ("thread", 0.22, -0.09, 3)]:
        lines = [
            [0.12, 0.98, 0.16, 0.02, 0, 0],
            [0.34, 0.78, 0.68, 0.19, 0.02, -0.11],
            [0.51, 0.39, 0.86, 0.23, 0.07, -0.12],
            [0.55, 0, 0.82, 0.15, 0.06, -0.09],
            [0.62, -0.17, 0.73, 0.07, 0.04, -0.06],
        ]
        for line in lines:
            line[0] = (line[0] + bias) * sign
            line[2] -= bias * 0.9
            line[3:] = (np.array(line[3:]) * width * [1, sign, sign]).tolist()
        locks[name] = draw(scalp, lines, [(0.8 + 2 * bias) * sign, -0.31 + bias, 0.55 - bias], tone)
    if not rose:
        locks["wisp"] = draw(
            scalp,
            [
                [0.22, 0.92, 0.15, 0.02, 0, 0],
                [0.04, 0.82, 0.67, 0.07, 0, 0],
                [-0.28, 0.54, 0.94, 0.08, 0.04, 0.015],
                [-0.41, 0.21, 0.99, 0.05, 0.02, 0.02],
                [-0.44, -0.04, 0.96, 0.04, 0, 0.01],
            ],
            [-0.36, -0.235, 0.87],
            3,
        )
        locks["catch"] = draw(
            scalp,
            [
                [-0.08, 0.88, 0.36, 0.03, 0, 0],
                [0.16, 0.65, 0.83, 0.09, 0, -0.02],
                [0.206, 0.22, 0.99, 0.085, 0, -0.02],
                [0.153, -0.13, 0.94, 0.07, 0, -0.01],
                [0.035, -0.32, 0.85, 0.052, 0, 0],
            ],
            [-0.139, -0.505, 0.8],
            2,
        )
        locks["flick"] = draw(
            scalp,
            [
                [0.14, 0.96, 0.1, 0.01, 0, 0],
                [0.06, 1.053, 0.17, 0.017, 0, 0.035],
                [-0.17, 1.077, 0.28, 0, 0.019, 0.023],
                [-0.55, 0.87, 0.41, 0.012, 0.022, 0.015],
                [-0.9, 0.51, 0.47, 0.022, 0.02, 0],
                [-1.07, 0.17, 0.36, 0.015, 0, 0],
            ],
            [-1.03, -0.02, 0.26],
            3,
        )
    else:
        locks["lace"] = draw(
            scalp,
            [
                [-0.24, 0.93, 0.22, 0.015, 0, 0],
                [-0.26, 0.71, 0.74, 0.05, 0.04, 0.012],
                [-0.18, 0.35, 1.02, 0.075, 0.03, 0.01],
                [0.02, -0.005, 1.064, 0.065, 0.063, -0.01],
                [0.24, -0.15, 0.972, 0.023, 0.047, -0.02],
            ],
            [0.43, -0.18, 0.86],
            3,
        )
        locks["center"] = draw(
            scalp,
            [
                [-0.14, 0.87, 0.35, 0.01, 0, 0],
                [-0.03, 0.45, 0.88, 0.16, 0.03, 0],
                [-0.11, 0.11, 0.997, 0.15, 0.025, 0.01],
                [-0.06, -0.12, 0.941, 0.08, 0, 0],
            ],
            [0.08, -0.35, 0.9],
            2,
        )
    return locks


def sides(scalp: Style, *, rose: bool) -> Style:
    locks = {}
    for side, suffix in [(-1, "R"), (1, "L")]:
        lines = [
            [0.34, 0.87, 0.23, 0.04, 0, 0],
            [0.68, 0.64, 0.56, 0.14, 0, -0.16],
            [0.86, 0.29, 0.6, 0.18, 0.04, -0.25],
            [0.84, -0.18, 0.58, 0.12, 0.03, -0.22],
            [0.79, -0.53, 0.53, 0.09, 0.02, -0.17],
        ]
        if rose:
            lines.extend(
                [
                    [0.68, -0.94, 0.7, 0.13, 0, -0.09],
                    [0.77, -1.3, 0.74, 0.09, 0.03, -0.05],
                    [1.03, -1.52, 0.72, 0.05, 0.02, 0.03],
                ]
            )
            tip = [1.12, -1.79, 0.81]
        else:
            lines.append([0.65, -0.725, 0.53, 0.08, -0.02, -0.1])
            tip = [0.43, -0.87 + 0.06 * side, 0.57]
        mirror = [side, 1, 1, 1, side, side]
        locks["curl." + suffix] = draw(
            scalp, (np.array(lines) * mirror).tolist(), (np.array(tip) * mirror[:3]).tolist()
        )
        loose = np.array(lines) * mirror
        loose[:, 3:] *= 0.19
        loose[1:, 2] += 0.108
        loose[2:, 0] -= 0.097 * side
        locks["fine." + suffix] = draw(scalp, loose.tolist(), [side * (tip[0] + 0.14), tip[1] + 0.18, tip[2] + 0.03], 3)
        wing = [
            [0.16, 0.95, -0.11, 0.02, 0, 0],
            [0.54, 0.86, -0.07, 0.05, 0, -0.14],
            [0.92, 0.56, 0.12, 0.04, 0, -0.22],
            [1.09, 0.13, 0.25, 0.03, 0, -0.17],
            [1.135, -0.27, 0.24, 0.04, 0, -0.14],
            [1.16, -0.41, 0.05, 0.04, 0, -0.12],
            [1.32, -0.48, -0.13, 0.01, 0, -0.07],
        ]
        if not rose:
            locks["wing." + suffix] = draw(scalp, (np.array(wing) * mirror).tolist(), [1.46 * side, -0.385, -0.25], 2)
    return locks


def back(scalp: Style, *, rose: bool) -> Style:
    locks = {}
    for i, angle in enumerate([94, 113, 131, 151, 173, 198, 217, 232, 246, 265]):
        phase = 1.53 * i + 0.4
        swing = np.sin(phase)
        theta = np.radians(angle)
        root = np.array([np.sin(theta), 0, np.cos(theta)])
        across = np.array([np.cos(theta), 0, -np.sin(theta)])

        def pt(
            y: float, rad: float, dx: float, width: float, axes: tuple[np.ndarray, np.ndarray] = (root, across)
        ) -> Vector:
            radial, tangent = axes
            pos = radial * rad + tangent * dx + [0, y, 0]
            return [*pos, *(tangent * width)]

        lines = [
            pt(0.95, 0.15, 0, 0.01),
            pt(0.816, 0.6, 0, 0.14),
            pt(0.51, 0.904, 0.09 * swing, 0.21),
            pt(0.1, 1.043, 0.12 * swing, 0.25),
            pt(-0.34, 1.075, 0.02 * swing, 0.24),
        ]
        if rose:
            end = -2.78 - 0.38 * np.cos(phase)
            lines.extend(
                [
                    pt(-0.94, 1.06, -0.1 * swing, 0.26),
                    pt(-1.35, 1.24, -0.26 * swing, 0.28),
                    pt(-1.92, 1.48, 0.07 * swing, 0.24),
                    pt(end + 0.29, 1.5 + 0.2 * swing, 0.28 * swing, 0.105),
                ]
            )
            tip = pt(end, 1.4 + 0.24 * swing, 0.46 * swing, 0)
            # Turn the hanging ends behind the shoulder.
            for row in [*lines[5:], tip]:
                row[2] -= np.clip((-row[1] - 0.45) * 1.35, 0, 1) * max(0, root[2] + 0.95)
        else:
            end = -0.9 - 0.134 * np.cos(phase) + 0.077 * swing
            lines.append(pt(end + 0.17, 1.028, -0.12 * swing, 0.14))
            tip = pt(end, 0.942, -0.38 * swing, 0)
        locks[f"fall.{i}"] = draw(scalp, lines, tip[:3])
        if not rose:
            nape = [pt(-0.2, 0.88, 0, 0.17), pt(-0.68, 0.87, 0, 0.21), pt(-0.9, 0.82, 0.16 * swing, 0.155)]
            locks[f"nape.{i}"] = draw(scalp, nape, pt(-1.12 + 0.155 * swing, 0.64, 0.32 * swing, 0)[:3], 0)
        if i % 3 == 0:
            strand = np.array(lines)
            strand[:, :3] += 0.09 * root + 0.12 * across
            strand[:, 3:] *= 0.2
            strand[0, :3] -= 0.21 * root
            locks[f"silk.{i}"] = draw(scalp, strand.tolist(), (tip[:3] + 0.26 * across + 0.12 * root).tolist(), 3)
    return locks


def paint(c: kata.Character, tint: str, pixels: bytes, shadow: Vector) -> kata.Character:
    return c.with_image(tint, pixels, "image/png").with_material(
        tint,
        {
            "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorTexture": {"image": tint}, "metallicFactor": 0},
            "toon": {
                "class": "hair",
                "channels": {
                    "hair_flow": {"value": [0, 1]},
                    "shade": {"baseTint": shadow, "texture": {"image": tint}},
                },
            },
        },
    )


def design(c: kata.Character, *, rose: bool) -> kata.Edit:
    spec = frame(c)
    scalp = spec["scalp"]
    tint = "rose" if rose else "lagoon"
    c = paint(c, tint, palette(rose=rose), [0.42, 0.39, 0.62])
    hem = [-1, -1.02, -1, -0.96, -0.94, -0.46, -0.135, 0.03, 0.11, -0.12, -0.53, -0.92, -1.03, -1.06, -1.09, -1.11]
    split = [
        -0.74,
        -0.71,
        -0.7,
        -0.65,
        -0.57,
        -0.34,
        0.11,
        0.32,
        0.32,
        0.22,
        0.05,
        -0.33,
        -0.6,
        -0.65,
        -0.72,
        -0.67,
        -0.74,
    ]
    flare = [
        -0.44,
        -0.43,
        -0.37,
        -0.34,
        -0.2,
        -0.13,
        -0.16,
        -0.12,
        -0.12,
        -0.15,
        -0.1,
        -0.2,
        -0.29,
        -0.42,
        -0.48,
        -0.45,
    ]
    fan: Style = {
        "count": len(hem),
        "hem": hem,
        "split": split,
        "flare": flare,
        "crown": [-0.21 if rose else 0.12, 0.984, 0.04],
    }
    locks = bangs(scalp, rose=rose) | sides(scalp, rose=rose) | back(scalp, rose=rose)
    fan.update(uv=swatch(1), bulge=0.052)
    laid = kata.hair_layout(c, PATH, {**spec, "fan": fan, "locks": locks, "material": tint})
    edits: list[Style] = [
        {"id": "curl.R", "range": [3, 4], "delta": {"depth": 0.006}},
        {"id": "fan.10", "range": [3, 5], "delta": {"depth": -0.011}},
        {"id": "fan.5", "range": [3, 5], "delta": {"depth": -0.011}},
        {"id": "sweep", "delta": {"tilt": -14}, "freeze": True},
    ]
    if rose:
        edits.extend(
            [
                {"id": "curl.L", "delta": {"tip": [0.005, 0.044, 0.005]}},
                {"id": "temple", "range": [1, 3], "delta": {"depth": 0.008}},
                {"id": "lace", "range": [1, 4], "delta": {"depth": 0.01}},
            ]
        )
    else:
        edits.extend(
            [
                {"id": "wing.L", "range": [4, 6], "delta": {"left": [0.002, 0.021, 0.008], "right": [0.005, 0.02, 0]}},
                {"id": "wing.L", "delta": {"tip": [0.002, 0.029, -0.015]}},
                {"id": "wisp", "range": [1, 4], "delta": {"depth": 0.006}},
                {"id": "sweep", "range": [3, 4], "delta": {"width": 0.004}},
            ]
        )
    return kata.hair_edit(laid, PATH, {"edits": edits})


def longer(bob: kata.Character, waves: kata.Character) -> kata.Edit:
    """Try the other design's sweep and back on the same head. The frozen fringe stays put."""
    source = waves.part(PATH).recipe
    if source is None:
        message = "Use the editable waves before baking"
        raise ValueError(message)
    locks = source["params"]["style"]["locks"]
    proposal = {k: v for k, v in locks.items() if k == "sweep" or k.startswith(("fall.", "silk."))}
    return kata.hair_edit(bob, PATH, {"relayout": {"locks": proposal}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    c = kata.load(args.base)[0] if args.base else kata.Character()
    bob, waves = design(c, rose=False), design(c, rose=True)
    views = [{"base": v, "target": {"part": PATH}} for v in ("front", "yaw_p45", "left", "back")]
    for name, hair in [("lagoon", bob), ("rose", waves)]:
        hair.save(args.out / (name + ".glb"))
        for mode in ("color", "clay", "ids", "flow"):
            png, report = kata.hair_review(
                hair, PATH, mode=mode, views=views, features={"eyes": ["eye.*.iris"], "scalp": ["head.scalp"]}
            )
            (args.out / f"{name}-{mode}.png").write_bytes(png)
            if mode == "ids":
                (args.out / (name + ".json")).write_text(json.dumps(report, indent=2))
    changed = longer(bob, waves)
    changed.save(args.out / "lagoon-long.glb")
    png, _ = kata.hair_review(changed, PATH, bob, views=views)
    (args.out / "relayout.png").write_bytes(png)


if __name__ == "__main__":
    main()
