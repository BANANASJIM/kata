"""A stock head with a shared iris image and independent upper and lower lash strips."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import kata
from examples.hair import rgb_png


def pigment(art: dict[str, Any], radius: float) -> bytes:
    samples = ((np.arange(art["size"]) + 0.5) / art["size"] - 0.5) / radius
    x, y = np.meshgrid(samples, samples)
    r = np.hypot(x, y)
    stops, *rgb = np.array(art["ramp"]).T
    color = np.stack([np.interp(y - 0.18 * x**2, stops, c) for c in rgb], axis=-1)
    rays = np.maximum(0, np.cos(art["rays"] * np.arctan2(x, y))) ** 4
    light = np.exp(-(((r - 0.62) / 0.14) ** 2)) * (0.25 + 0.32 * rays) * np.clip(y * 3, 0, 1)
    color += (art["accent"] - color) * light[..., None]
    sx, sy, size = art["spot"]
    color[(x - sx) ** 2 + (y - sy) ** 2 < size**2] = art["accent"]
    color[r > 1 - art["rim_width"]] = art["rim"]
    color[r > 1] = 255
    return rgb_png(color.astype("uint8"))


def draw_ink(head: kata.Character, style: dict[str, Any]) -> kata.Character:
    ink = {
        "doubleSided": True,
        "pbrMetallicRoughness": {"baseColorFactor": style["ink"], "metallicFactor": 0},
        "toon": {"class": "eye", "channels": {"eye.layer": {"value": "lashes"}}},
    }
    head = head.with_material("ink", ink)
    for slot in ("lashes", "line"):
        stroke = style[slot]
        for side, sign in (("L", 1), ("R", -1)):
            curve = f"eye.{side}.{stroke['curve']}"
            count = sum(k.startswith(curve + ".") for k in head.part("head.face").landmarks)
            t = np.linspace(0, 1, count)
            rows = []
            for v, edge in enumerate(("edge", "root")):
                u, *xyz = np.array(stroke[edge]).T
                offsets = np.stack([np.interp(t, u, d) for d in xyz], axis=1) * [sign, 1, 1] / 1000
                rows.append({"curve": curve, "offsets": offsets.tolist(), "v": v})
            path = f"eye.{side}.{slot}"
            head = kata.layer_bind(head, path, {"driver": "head.face", "rows": rows[::sign]})
            head = head.with_part(path, head.part(path).replace(material="ink"))
    return head


def build(style: dict[str, Any]) -> kata.Character:
    base = kata.head_surface(kata.Character(), "head.face")
    head: kata.Character = kata.eye_layers(base, groups=["socket", "optics"], design=style["design"])
    uv = np.asarray(head.part("eye.iris").uvs)
    radius = float(np.ptp(uv[:, 0])) / 2
    head = head.with_image("iris", pigment(style["iris"], radius), "image/png")
    material = head.materials["eyes.iris"]
    material["pbrMetallicRoughness"] = {"baseColorTexture": {"image": "iris"}, "metallicFactor": 0}
    head = head.with_material("eyes.iris", material)

    return draw_ink(head, style)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(json.loads(Path(__file__).with_suffix(".json").read_text())).save(args.output)
