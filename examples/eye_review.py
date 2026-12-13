"""Compare annotated heads in the same rest frame across camera, gaze and blink."""

import argparse
import json
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

import kata
from kata import eyes

VIEWS = [(0, 0), (45, 0), (-65, 0), (0, 20), (0, -20)]
LOOKS = [(0, 0), (12, 0), (-12, 0), (0, 10), (0, -10)]
BLINKS = [0, 0.5, 1]


def camera(base: kata.Character, yaw: float, pitch: float) -> dict[str, Any]:
    face = base.part("head.face")
    corners = [face.landmarks[f"eye.{side}.{end}"] for side in ("L", "R") for end in ("inner", "outer")]
    xyz = np.array([weights @ face.positions[face.indices[tri]] for tri, weights in corners])
    center = (xyz.min(0) + xyz.max(0)) / 2
    radius = float(np.ptp(xyz[:, 0])) * 0.68
    sy, sp = np.sin(np.radians([yaw, pitch]))
    cy, cp = np.cos(np.radians([yaw, pitch]))
    direction = np.array([sy * cp, sp, cy * cp])
    # Leave depth for the nose and bangs in front of this small orthographic target.
    point = {"at": (center + direction * radius * 5).tolist(), "radius": radius}
    return {
        "direction": direction.tolist(),
        "up": [-sy * sp, cp, -cy * sp],
        "projection": "orthographic",
        "near": 0.01,
        "target": {"point": point},
        "margin": 0,
        "shading": "hybrid",
    }


def review(files: list[Path], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    models = [kata.load(path)[0] for path in files]
    samples = []
    for index, (view, look, blink) in enumerate(product(VIEWS, LOOKS, BLINKS)):
        recipe = camera(models[0], *view)
        frames = []
        for column, model in enumerate(models):
            pose = eyes.gaze(model, *look, blink=blink)
            image = kata.render(model, recipe, pose=pose, size=(640, 640), channels=["color", "id"])
            name = f"{index:03}-{column}.png"
            (out / name).write_bytes(image.png("color"))
            frames.append(
                {
                    "image": name,
                    "pose": pose,
                    "eyes": eyes.projection(model, image),
                    "layers": eyes.visible_pixels(model, image),
                }
            )
        samples.append({"view": view, "camera": recipe, "gaze": look, "blink": blink, "frames": frames})
    models_info = [{"file": str(path), "measures": eyes.measure(c)} for path, c in zip(files, models, strict=True)]
    (out / "review.json").write_text(json.dumps({"models": models_info, "samples": samples}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review(args.files, args.out)
