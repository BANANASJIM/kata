"""Build the whale maid's layered waves from the head drawing. Run as python -m examples.whale."""

import argparse
import json
from pathlib import Path

import numpy as np

import kata
from examples.hair import PATH, paint, rgb_png
from examples.hair_volume import Data, Frame, fit, hints, measure

DRAWING = Path(__file__).with_suffix(".json")


def palette(swatches: list[tuple[list[int], list[int], float, float, float | None, float]]) -> bytes:
    """One UV island per tone. Paint a root shadow, edge lines and a broken crown highlight."""
    v, u = np.mgrid[0:1:768j, 0:1:192j]
    arc = (u * (1 - u) * 4) ** 0.6
    colors = []
    for i, (base, tip, mix, start, glint, spread) in enumerate(swatches):
        fade = np.clip((v - start + 0.069 * np.sin(u * 5 + i) * arc) / 0.39, 0, 1)
        f = (fade**2 * (3 - 2 * fade) * mix * (0.67 + 0.33 * arc))[..., None]
        rgb = base * (1 - f) + f * tip
        scale = (
            0.86
            + 0.18 * arc
            + 0.046 * np.sin(16 * u + v * 3)
            + 0.03 * np.sin(26 * u - v * 7)
            + 0.018 * np.sin(55 * u + v * 6)
        )
        scale -= 0.11 * (u < 0.06 + 0.025 * np.sin(11 * v + i))
        scale -= 0.15 * (u > 0.944 - 0.05 * np.sin(v * 4) ** 4)
        scale -= 0.12 * np.exp(-(((u - 0.22 - 0.055 * np.sin(7 * v)) / 0.011) ** 2))
        scale += 0.07 * np.exp(-(((u - 0.29 - 0.05 * np.sin(7 * v)) / 0.052) ** 2))
        if glint:
            w = (0.005 + 0.038 * np.cos(8 * u + i) ** 8 + 0.019 * np.sin(29 * u + i) + 0.013 * np.sin(47 * u)) * spread
            d = abs(v - glint - 0.023 * np.cos((u - 0.5) * 4.1) - 0.006 * np.sin(9 * u + i))
            rgb += (arc * (np.clip((w - d) * 115, 0, 1) * 0.62 + 0.28 * np.exp(-((d / 0.09) ** 2))))[..., None] * [
                63,
                84,
                77,
            ]
        scale -= 0.064 * np.exp(-(((u - 0.78 - 0.09 * np.sin(5 * v)) / 0.019) ** 2))
        scale -= 0.25 * np.exp(-((np.minimum(u, 1 - u) / 0.018) ** 2))
        colors.append(rgb * scale[..., None] if mix else rgb)
    return rgb_png(np.hstack(colors).clip(0, 255).astype("uint8"))


def uv(sheet: Data, tone: int, v: float = 0.001) -> list[float]:
    count = len(sheet["swatches"])
    return [(tone + 0.008) / count, v, (tone + 0.992) / count, 0.999]


def draw(frame: Frame, sheet: Data) -> tuple[Data, Data]:
    """Convert registered drawing pixels to a head-local style and individual panel overrides."""
    center = np.array(sheet["cage"]["center"])
    radii = np.array(sheet["cage"]["radii"])
    pixel = frame.unit / (sheet["chin"] - sheet["eye"])

    def local(p: np.ndarray) -> list[float]:
        return list(frame.origin + (p - [0, sheet["eye"], 0]) * [pixel, -pixel, pixel])

    def root(p: np.ndarray) -> list[float]:
        return list((p - center) * [1, -1, 1] / radii)

    def edge(ps: np.ndarray) -> list[list[float]]:
        return [root(ps[0]), *map(local, ps[1:])]

    def expand(items: Data) -> Data:
        result = {}
        for name, item in items.items():
            island = uv(sheet, item["tone"], item.get("v", 0.001))
            for side, suffix in [(1, ".l"), (-1, ".r")] if item["pair"] else [(1, "")]:
                key = name + suffix
                mirror = np.array([side, 1, 1])
                for index, bulge in enumerate(item["section"]):
                    if "rails" in item:
                        a, b = np.hsplit(np.array(item["rails"]), 2)
                        if (side < 0) != bool(index):
                            a, b = b, a
                        spec = {"left": edge(a * mirror), "right": edge(b * mirror), "tip": local(item["tip"] * mirror)}
                    else:
                        points = np.array(item["points"])
                        coords = points[:, :3] * mirror
                        widths = points[:-1, 3] * (-2 if index else 2) / radii[0]
                        stroke = [[*root(p), w] for p, w in zip(coords[:-1], widths, strict=True)]
                        spec = {
                            "stroke": stroke,
                            "roll": (np.asarray(item["roll"]) * side).tolist(),
                            "tip": root(coords[-1]),
                        }
                    result[key + (".under" if index else "")] = dict(**spec, bulge=bulge, uv=island)
        return result

    fan = sheet["fan"].copy()
    fan["uv"] = uv(sheet, fan.pop("tone"))
    style = {
        "scalp": {"center": local(center), "radii": (radii * pixel).tolist()},
        "head": frame.head,
        "fan": fan,
        "material": "tide",
        "steps": 7,
        "columns": 13,
        "masses": expand(sheet["masses"]),
    }
    return style, expand(sheet["panels"])


def design(base: kata.Character, sheet: Data, stats: Data) -> tuple[kata.Edit, kata.Edit]:
    frame = Frame.on(base)
    style, panels = draw(frame, sheet)
    c = paint(base, "tide", palette(sheet["swatches"]), [0.59, 0.61, 0.79])
    targets = {k: v["q"][2] for k, v in stats.items()}
    targets.update(sheet["targets"])
    # Terminal section statistics describe separate curls and flyaways. Keep the broad masses as drawn.
    if "guide_aspect" in targets:
        for key, face in style["masses"].items():
            underside = style["masses"].get(key + ".under")
            if key.startswith(("accent.", "fly.")) and underside and face["bulge"] + underside["bulge"]:
                scale = targets["guide_aspect"] / (face["bulge"] + underside["bulge"])
                face["bulge"] *= scale
                underside["bulge"] *= scale
    initial = kata.hair_layout(c, PATH, style)
    draft = fit(initial, PATH, frame, targets)
    source = draft.part(PATH).recipe
    if source is None:
        msg = "Missing editable style after fit"
        raise ValueError(msg)
    resolved = source["params"]["style"]
    resolved["locks"].update(panels)
    return draft, kata.hair_layout(c, PATH, resolved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--group", default="all")
    parser.add_argument("--sheet", type=Path, default=DRAWING)
    args = parser.parse_args()
    base = kata.load(args.base)[0] if args.base else kata.Character()
    stats = json.loads(args.prior.read_text())["summary"][args.group]["stats"] if args.prior else {}
    sheet = json.loads(args.sheet.read_text())
    draft, final = design(base, sheet, stats)
    args.out.mkdir(exist_ok=True, parents=True)
    report = {}
    for name, c in [("draft", draft), ("whale", final)]:
        c.save(args.out / (name + ".glb"))
        values = measure(c, PATH, Frame.on(base))
        report[name] = {"values": values, "hints": hints(values, stats)}
    (args.out / "volume.json").write_text(json.dumps(report, indent=2))
    png, _ = kata.hair_review(
        final,
        PATH,
        draft,
        views=[{"base": v, "target": {"part": PATH}} for v in ("front", "left", "back")],
        backend="cpu",
    )
    (args.out / "review.png").write_bytes(png)


if __name__ == "__main__":
    main()
