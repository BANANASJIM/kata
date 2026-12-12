import struct
import zlib

import numpy as np

import kata
from kata_base.anime.mesh import smoothstep
from kata_base.geometry import F
from kata_base.manifest import Data


def png(rgb: F) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    height, width, _ = rgb.shape
    header = struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)
    pixels = np.pad(np.rint(rgb).astype(np.uint8).reshape(height, -1), ((0, 0), (1, 0)))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels.tobytes()))
        + chunk(b"IEND", b"")
    )


def paint(cfg: Data, spec: Data) -> bytes:
    size = spec.i("size")
    rgb = np.broadcast_to(spec.v("base"), (size, size, 3)).copy()
    axis = (np.arange(size) + 0.5) / size
    for layer in spec.each("layers"):
        x, y, w, h = layer.v("ellipse")
        u, v = axis, axis
        if "chart" in layer:
            x0, y0, x1, y1 = cfg["uv"].v(layer.s("chart"))
            u, v = (axis - x0) / (x1 - x0), (axis - y0) / (y1 - y0)
        i = np.flatnonzero((abs(v - y) < h) & (v >= 0) & (v <= 1))
        j = np.flatnonzero((abs(u - x) < w) & (u >= 0) & (u <= 1))
        radius = np.hypot((v[i, None] - y) / h, (u[None, j] - x) / w)
        blend = (layer.f("opacity") * smoothstep(1.0, layer.f("core"), radius))[..., None]
        patch = np.ix_(i, j)
        rgb[patch] += blend * (layer.v("color") - rgb[patch])
    return png(rgb)


def palette(cfg: Data) -> kata.Character:
    result = kata.Character()
    for key in cfg["materials"]:
        spec = cfg["materials"][key]
        material = spec["material"].raw()
        if "texture" in spec:
            result = result.with_image(key, paint(cfg, spec["texture"]), "image/png")
        result = result.with_material(key, material)
    return result
