"""Render registered mouth close-ups with per-layer visibility. Inputs share one rest frame."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import kata
from kata import mouth

VIEWS = [(0, 0), (-45, 0), (45, 0), (-80, 0), (80, 0), (0, 25), (0, -25)]


def review(files: list[Path], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    models = [kata.load(path)[0] for path in files]
    reports: list[dict[str, Any]] = []
    for path, model in zip(files, models, strict=True):
        measures = mouth.measure(model.part("head.face"))
        seal = mouth.seal(model) if "mouth.lining" in model.parts() else None
        reports.append({"file": str(path), "measures": measures, "seal": seal, "crossings": mouth.crossings(model)})
    reference = reports[0]["measures"]
    center = np.array(reference["center_mm"]) / 1000
    radius = reference["width_mm"] * 1.25 / 1000
    samples = []
    for index, (yaw, pitch) in enumerate(VIEWS):
        sy, sp = np.sin(np.radians([yaw, pitch]))
        cy, cp = np.cos(np.radians([yaw, pitch]))
        direction = np.array([sy * cp, sp, cy * cp])
        recipe = {
            "direction": direction.tolist(),
            "up": [-sy * sp, cp, -cy * sp],
            "target": {"point": {"at": (center + 0.5 * direction).tolist(), "radius": radius}},
            "projection": "orthographic",
            "near": 0.001,
            "margin": 0,
            "msaa": True,
        }
        frames = []
        for column, model in enumerate(models):
            image = kata.render(model, recipe, size=(800, 800), channels=["color", "id"])
            name = f"{index:02}-{column}.png"
            (out / name).write_bytes(image.png("color"))
            frames.append({"image": name, "visible_pixels": mouth.visible_pixels(image)})
        samples.append({"angles": [yaw, pitch], "recipe": recipe, "frames": frames})
    (out / "review.json").write_text(json.dumps({"models": reports, "views": samples}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review(args.files, args.out)
