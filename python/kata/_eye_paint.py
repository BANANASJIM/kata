"""Default swatches for the two curved surfaces. Pupil and glints stay separate."""

import struct
import zlib
from functools import cache

import numpy as np


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


@cache
def swatch(layer: str) -> bytes:
    y, x = np.mgrid[-1:1:256j, -1:1:256j]
    if layer == "iris":
        radius = np.hypot(x, y)
        angle = np.arctan2(y, x)
        light = np.clip((y + 0.55) * 0.8, 0, 1)
        band = np.exp(-(((radius - 0.69) / 0.19) ** 2))
        rays = np.sin(52 * angle + 2 * np.sin(7 * angle)) + np.cos(37 * angle)
        glow = light + band * (0.12 + 0.08 * rays) * np.maximum(0, y)
        rgb = [42, 34, 69] + glow[..., None] * np.array([44, 168, 172])
        edge = np.clip((radius - 0.82) * 7, 0, 1) + np.clip((0.46 - radius) * 6, 0, 1) * 0.55
        rgb += (np.array([40, 32, 64]) - rgb) * edge[..., None]
    elif layer == "lid_shadow":
        alpha = 107 * ((1 - y) / 2) ** 1.7
        rgb = np.dstack((np.broadcast_to([63, 38, 74], (*x.shape, 3)), alpha))
    else:
        shadow = np.clip((-y - 0.02) * 1.75, 0, 1) ** 2
        rgb = [255, 252, 250] - shadow[..., None] * np.array([73, 76, 49])
    pixels = np.clip(rgb, 0, 255).astype(np.uint8)
    header = struct.pack(">IIBBBBB", pixels.shape[1], pixels.shape[0], 8, 6 if layer == "lid_shadow" else 2, 0, 0, 0)
    raw = b"".join(b"\0" + row.tobytes() for row in pixels)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
