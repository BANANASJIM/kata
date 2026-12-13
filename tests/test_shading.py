import hashlib
import struct
import zlib
from collections.abc import Mapping
from typing import Any

import kata
from tests.synthetic import figure

SKIN = {
    "pbrMetallicRoughness": {"baseColorFactor": [1, 0.85, 0.8, 1], "baseColorTexture": {"image": "albedo"}},
    "toon": {
        "class": "skin",
        "channels": {"shade": {"texture": {"image": "albedo"}}},
        "ramp": {"stops": [{"at": -0.3, "color": "shade"}, {"at": 0.2, "color": "base"}]},
    },
}
VEIL = {"pbrMetallicRoughness": {"baseColorFactor": [0.3, 0.5, 0.9, 0.4]}, "alphaMode": "BLEND"}
QUAD = kata.Part(
    positions=[[-0.2, 1.3, 0.2], [0.2, 1.3, 0.2], [-0.2, 1.7, 0.2], [0.2, 1.7, 0.2]],
    indices=[[0, 1, 2], [2, 1, 3]],
)
VEIL_PART = QUAD.replace(material="veil")
PINNED = {
    "front": "9399de8d62a4b4b8eb7800c371ae3b250afecfb3f2f21959f9485386df060436",
    "three_quarter": "cea5f8b21f731a4bac359780f7e991eedb15a609c8b6533fd867449c1a2fcaa9",
    "face_closeup": "13feff8a6e6be89855cfd8a6309121b17b83d76b63b206655d08213a707005c2",
    "clay": "00f547bd4b7b53b1a5eacbed93b1bae8a2e59009968b390ba39c01305df5683e",
}
RECIPES: Mapping[str, Any] = {
    "front": "front",
    "three_quarter": "three_quarter",
    "face_closeup": "face_closeup",
    "clay": {"base": "three_quarter", "clay": True},
}


def png(rows: list[list[tuple[int, int, int, int]]]) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", len(rows[0]), len(rows), 8, 6, 0, 0, 0)
    raw = b"".join(b"\0" + bytes(channel for pixel in row for channel in pixel) for row in rows)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


ALBEDO = png([[(255, 200, 180, 255), (120, 160, 255, 255)], [(255, 255, 255, 255), (90, 200, 120, 255)]])


def scene() -> kata.Character:
    character = figure().with_image("albedo", ALBEDO, "image/png").with_material("skin", SKIN)
    body = character.part("body").replace(material="skin")
    return character.with_part("body", body).with_material("veil", VEIL).with_part("cloth.veil", VEIL_PART)


def digest(render: kata.Render) -> str:
    hashed = hashlib.sha256()
    for name in ("color", "linear", "depth", "normal", "id"):
        hashed.update(render.channels[name].tobytes())
    return hashed.hexdigest()


def test_the_bundled_recipes_render_as_before_the_light_rig_and_the_shading_abi() -> None:
    character = scene()
    found = {
        name: digest(kata.render(character, recipe, size=(48, 48), backend="cpu")) for name, recipe in RECIPES.items()
    }
    assert found == PINNED


def test_the_reference_cameras_light_the_character_from_its_head() -> None:
    character = scene()
    closeup = kata.render(character, "closeup", size=(32, 32), backend="cpu", channels=["linear"])
    key = closeup.summary["lighting"]["lights"][0]
    assert (closeup.summary["lighting"]["name"], key["asked"], key["frame"]) == ("character", "head", "head")
    assert closeup.summary["recipe"]["outline"] == {"unit": "screen_ratio", "scale": 1.0}
    turned = kata.render(
        character,
        "closeup",
        pose={"name": "turn", "bones": {"head": {"axis": [0, 1, 0], "degrees": 60}}},
        size=(32, 32),
        backend="cpu",
        channels=["linear"],
    )
    assert turned.summary["lighting"]["lights"][0]["direction"] != key["direction"]
    gameplay = kata.render(character, "gameplay", size=(32, 32), backend="cpu", channels=["id"])
    assert gameplay.summary["lighting"]["lights"][0]["frame"] == "head"


def test_lighting_is_chosen_by_name_or_value_and_a_missing_head_falls_back() -> None:
    character = scene()
    studio = kata.render(character, "front", size=(32, 32), backend="cpu", channels=["linear"])
    assert "lighting: studio (bundled)" in studio.summary["defaults"]
    named = kata.render(character, "front", lighting="character", size=(32, 32), backend="cpu", channels=["linear"])
    assert named.channels["linear"].tobytes() != studio.channels["linear"].tobytes()
    value = kata.default_recipes()["options"]["lighting"]["character"]
    value["lights"][0]["frame"] = "body"
    body = kata.render(kata.Character().with_part("body", QUAD), "front", lighting=value, size=(8, 8))
    assert body.summary["lighting"]["lights"][0]["frame"] == "camera"
    assert 'lighting.lights[0].frame: "camera", as the character has no "body" joint' in body.summary["defaults"]
