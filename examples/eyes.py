"""A stock head with a painted iris, a lid crease and layered strokes that turn on blink."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from examples.hair import rgb_png
from kata import legacy as kata

type Style = dict[str, Any]


def chart(size: int, radius: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    samples = ((np.arange(size) + 0.5) / size - 0.5) / radius
    x, y = np.meshgrid(samples, samples)
    return x, y


def pigment(art: Style, x: np.ndarray, y: np.ndarray) -> bytes:
    r = np.hypot(x, y)
    stops, *rgb = np.array(art["ramp"]).T
    color = np.stack([np.interp(y - art["bend"] * x**2, stops, c) for c in rgb], axis=-1)
    deep, mid, light = np.array(rgb).T[[1, 2, -1]]

    def glaze(alpha: np.ndarray, tint: np.ndarray) -> None:
        color[:] += alpha[..., None] * (tint - color)

    at, width, strength = art["glow"]
    glow = np.exp(-(((r - at) / width) ** 2))
    glaze(strength * glow * np.interp(y, art["glow_band"], [0, 1]), light)
    inner, outer, strength = art["ring"]
    glaze(strength * (r < outer) * (r > inner), mid)
    extent, strength = art["core"]
    glaze((r < extent) * strength, deep)
    t = np.arctan2(x, y)
    rays = np.maximum(0, np.cos(art["rays"] * t + np.sin(t * art["ray_bend"]))) ** art["ray_power"]
    glaze(art["ray_strength"] * glow * rays * np.interp(y, art["ray_band"], [0, 1]), light)
    start, width, strength = art["fade"]
    glaze(np.clip((r - start) / width, 0, 1) * strength, deep)
    color[r > 1 - art["rim_width"]] = art["rim"]
    for u, v, rx, ry, amount in art["reflections"]:
        glaze((((x - u) / rx) ** 2 + ((y - v) / ry) ** 2 < 1) * amount, light)
    for u, v, rx, ry in art["catchlights"]:
        color[((x - u) / rx) ** 2 + ((y - v) / ry) ** 2 < 1] = 255
    color[r > 1] = 255
    return rgb_png(color.clip(0, 255).astype("uint8"))


def white(art: Style) -> bytes:
    x, y = chart(art["size"])
    rx, ry = art["axes"]
    radius = (x / rx) ** 2 + (y / ry) ** 2
    weight = np.clip(art["edge"] * radius - art["top"] * y, 0, 1)
    center = np.array(art["center"])
    color = center + weight[..., None] * (np.array(art["shade"]) - center)
    return rgb_png(color.astype("uint8"))


def paint(head: kata.Character, style: Style) -> kata.Character:
    uv = np.asarray(head.part("eye.iris").uvs)
    x, y = chart(style["iris"]["size"], float(np.ptp(uv[:, 0])) / 2)
    head = head.with_image("iris", pigment(style["iris"], x, y), "image/png")
    head = head.with_image("white", white(style["white"]), "image/png")

    # The first half of the lid UV covers the thin lip. Blend the deeper
    # return into the white so a traced corner does not show a broad pink wall.
    textures = {"eyes.sclera": "white", "eyes.iris": "iris"}
    if "waterline" in style:
        rim = np.array(style["waterline"], dtype="uint8")[:, None, :]
        head = head.with_image("waterline", rgb_png(rim), "image/png")
        textures["eyes.lid"] = "waterline"

    # Only the band of pigment between the pupil and limbus recedes under parallax.
    band = style["height"]
    r = (np.hypot(x, y) - band["center"]) / band["width"]
    height = 1 - np.maximum(0, 1 - r**2) ** 2
    head = head.with_image(
        "iris.height", rgb_png(np.repeat((255 * height).astype("uint8")[..., None], 3, axis=2)), "image/png"
    )

    shine = style["shine"]
    glow = np.zeros_like(x)
    for u, v, rx, ry, strength in shine["spots"]:
        falloff = np.maximum(0, 1 - ((x - u) / rx) ** 2 - ((y - v) / ry) ** 2)
        glow += strength * falloff ** shine["power"]
    sparkles = glow[..., None] * shine["color"]
    head = head.with_image("iris.shine", rgb_png(sparkles.clip(0, 255).astype("uint8")), "image/png")

    for slot, image in textures.items():
        material = head.materials[slot]
        material["pbrMetallicRoughness"] = {"baseColorTexture": {"image": image}, "metallicFactor": 0}
        channels = material["toon"]["channels"]
        for channel, value in style["shading"].get(slot, {}).items():
            channels[channel] = {"value": value}
        if slot == "eyes.iris":
            channels["iris_height"] = {"texture": {"image": "iris.height"}}
            channels["eye.highlight"] = {"texture": {"image": "iris.shine"}}
        head = head.with_material(slot, material)
    return head


def blink(rows: list[Style], degrees: float, side: str) -> Style:
    # Rotate the stroke about the lid, tapering the rotation to zero at the shared corners.
    offsets = np.array([row["offsets"] for row in rows])
    x, y, z = offsets.transpose(2, 0, 1)
    angle = np.radians(degrees) * np.sin(np.linspace(0, np.pi, x.shape[1]))

    def turn(a: np.ndarray) -> np.ndarray:
        c, s = np.cos(a) - 1, np.sin(a)
        return np.stack([np.zeros_like(x), y * c - z * s, y * s + z * c], axis=-1).reshape(-1, 3)

    full, half = turn(angle), turn(angle / 2)
    return {
        "eye.blink": full.tolist(),
        f"eye.blink.{side}": full.tolist(),
        f"eye.wink.{side}": full.tolist(),
        f"eye.smile.{side}": full.tolist(),
        "eye.smile": full.tolist(),
        "happy": full.tolist(),
        "relaxed": half.tolist(),
        "eye.blink_arc": (half - full / 2).tolist(),
        "eye.half": half.tolist(),
    }


def draw_ink(head: kata.Character, style: Style) -> kata.Character:
    for slot, stroke in style["strokes"].items():
        channels = {"eye.layer": {"value": "lashes"}}
        if "ink_shade" in style:
            channels["shade"] = {"baseTint": style["ink_shade"]}
        ink = {
            "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorFactor": stroke["tint"], "metallicFactor": 0},
            "toon": {"class": "eye", "channels": channels},
        }
        head = head.with_material(slot, ink)
        for side, sign in (("L", 1), ("R", -1)):
            curve = f"eye.{side}.{stroke['curve']}"
            count = sum(k.startswith(curve + ".") for k in head.part("head.face").landmarks)
            t = np.linspace(0, 1, count)
            rows = []
            for v, edge in enumerate(("edge", "root")):
                u, *xyz = np.array(stroke[edge]).T
                offsets = np.stack([np.interp(t, u, d) for d in xyz], axis=1) * [sign, 1, 1] / 1000
                rows.append({"curve": curve, "offsets": offsets.tolist(), "v": v})
            layer: Style = {"driver": "head.face", "rows": rows[::sign]}
            if slot in style["blink_strokes"]:
                targets = blink(layer["rows"], style["blink_degrees"], side)
                layer["responses"] = {
                    name: offsets for name, offsets in targets.items() if name in head.mapping["expressions"]
                }
            path = f"eye.{side}.{slot}"
            head = kata.layer_bind(head, path, layer)
            head = head.with_part(path, head.part(path).replace(material=slot))
    return head


def design(style: Style) -> dict[str, Any]:
    """The preset's design with this example's own changes."""
    design: dict[str, Any] = kata.data("eye_presets")[style["preset"]]["design"] | style["design"]
    return design


def build(style: Style) -> kata.Character:
    base = kata.head_surface(kata.Character(), "head.face", design=kata.data("head_presets")["heads/start"]["design"])
    head: kata.Character = kata.eye_layers(base, groups=["socket", "optics", "brows"], design=design(style))
    head = head.with_material("skin", {"pbrMetallicRoughness": {"baseColorFactor": style["skin"], "metallicFactor": 0}})
    head = head.with_part("head.face", head.part("head.face").replace(material="skin"))
    for name, tint in style["tints"].items():
        material = head.materials[name]
        material["pbrMetallicRoughness"]["baseColorFactor"] = tint
        head = head.with_material(name, material)

    return draw_ink(paint(head, style), style)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(json.loads(Path(__file__).with_suffix(".json").read_text())).save(args.output)
