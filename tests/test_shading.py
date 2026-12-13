import copy
import hashlib
import json
import struct
import zlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

import kata
from tests.synthetic import figure

EXAMPLES = Path(__file__).parent.parent / "examples" / "shading"
RIM: dict[str, Any] = json.loads((EXAMPLES / "rim.json").read_text())
RIM_SOURCE = (EXAMPLES / "rim.wgsl").read_text()

SKIN: dict[str, Any] = {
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
    "clay": {"base": "three_quarter", "shading": "clay"},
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
    body = character.part("body.skin").replace(material="skin")
    return character.with_part("body.skin", body).with_material("veil", VEIL).with_part("cloth.veil", VEIL_PART)


def digest(render: kata.Render) -> str:
    hashed = hashlib.sha256()
    for name in ("color", "linear", "depth", "normal", "id"):
        pixels = render.channels[name]
        if name == "color":
            # The original preview overwrote even visible BLEND texels below the picking cutoff.
            # Compare that historical projection. The linear channel still checks every pixel.
            pixels = pixels.copy()
            pixels[render.channels["id"][..., 0] < 0, :3] = 102
        hashed.update(pixels.tobytes())
    return hashed.hexdigest()


def test_the_bundled_recipes_render_as_before_the_light_rig_and_the_shading_abi() -> None:
    character = scene()
    found = {
        name: digest(
            kata.render(character, recipe, shading="clay" if name == "clay" else "toon", size=(48, 48), backend="cpu")
        )
        for name, recipe in RECIPES.items()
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


def test_an_agent_program_from_a_file_runs_on_the_same_abi_as_the_built_ins() -> None:
    rim = kata.load_shading(EXAMPLES / "rim.json")
    assert rim["reads"] == {
        "surface": ["base", "normal", "toon"],
        "inputs": ["rim_mask", "rim_power", "shade", "sheen"],
        "material": ["ramp"],
    }
    character = scene()
    drawn = kata.render(character, "closeup", shading=rim, size=(32, 32), backend="cpu", channels=["linear"])
    toon = kata.render(character, "closeup", size=(32, 32), backend="cpu", channels=["linear"])
    assert drawn.summary["program"]["name"] == "studio.rim"
    assert toon.summary["program"]["name"] == "hybrid"
    assert drawn.channels["linear"].tobytes() != toon.channels["linear"].tobytes()
    shading = kata.default_shading()
    assert (shading["abi"], shading["default"], sorted(shading["programs"])) == (
        "kata.shading/1",
        "hybrid",
        ["cel", "clay", "flat", "hybrid", "mtoon", "pbr", "toon"],
    )
    for program in shading["programs"].values():
        assert kata.load_shading(program["manifest"], program["source"])["manifest"] == program["manifest"]
    flat = [
        kata.render(character, "front", shading="flat", lighting=lighting, size=(32, 32), channels=["linear"])
        for lighting in ("studio", "character")
    ]
    assert flat[0].channels["linear"].tobytes() == flat[1].channels["linear"].tobytes()


def changed(edit: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    manifest: dict[str, Any] = copy.deepcopy(RIM)
    edit(manifest)
    return manifest


@pytest.mark.parametrize(
    ("manifest", "source", "message"),
    [
        (
            changed(lambda m: m["inputs"]["shade"].update(type="f32")),
            RIM_SOURCE,
            'manifest /inputs/shade/type: shade is "vec3" in the registry, got "f32"',
        ),
        (
            changed(lambda m: m["inputs"]["sheen"].update(default=0.5)),
            RIM_SOURCE,
            'manifest /inputs/sheen/default: expected "vec3", got 0.5',
        ),
        (
            changed(lambda m: m["inputs"]["sheen"].pop("default")),
            RIM_SOURCE,
            "manifest /inputs/sheen/default: required, as studio.sheen has no registry default",
        ),
        (
            changed(lambda m: m.update(extra=1)),
            RIM_SOURCE,
            "manifest /extra: unknown field `extra`, expected one of `abi`, `name`, `source`",
        ),
        (
            changed(lambda m: m["passes"][0].update(entry="paint")),
            RIM_SOURCE,
            "manifest /passes/0/entry: rim.wgsl defines no function paint",
        ),
        (RIM, RIM_SOURCE.replace("ramp_bounds();", "ramp_bounds()"), "rim.wgsl:9:5: expected `;`"),
        (RIM, RIM_SOURCE.replace("read_rim_mask(", "read_mask("), "rim.wgsl:12:59: no definition in scope"),
    ],
)
def test_a_wrong_program_is_refused_with_the_field_or_the_line_and_column(
    manifest: dict[str, Any], source: str, message: str
) -> None:
    with pytest.raises(ValueError, match="^" + message.replace("(", "\\(").replace(")", "\\)")):
        kata.load_shading(manifest, source)


def test_coverage_lists_what_the_program_leaves_unread_and_the_defaults_it_takes() -> None:
    character = scene().with_material(
        "skin", SKIN | {"toon": SKIN["toon"] | {"channels": {"shadow_bias": {"value": 0.2}}}}
    )
    toon = kata.render(character, "front", shading="toon", size=(16, 16), backend="cpu", channels=["id"])
    skin = next(entry for entry in toon.summary["coverage"] if entry["material"] == "skin")
    assert {"semantic": "shadow_bias", "reason": "unread"} in skin["losses"]
    assert [(entry["semantic"], entry["source"]) for entry in skin["defaults"]] == [("shade", "class")]
    rim = kata.render(character, "front", shading=kata.load_shading(EXAMPLES / "rim.json"), size=(16, 16))
    skin = next(entry for entry in rim.summary["coverage"] if entry["material"] == "skin")
    assert {"semantic": "studio.sheen", "value": [0.55, 0.75, 1.0], "source": "manifest"} in skin["defaults"]
    assert {"semantic": "rim.fresnel_power", "value": 5, "source": "registry"} in skin["defaults"]
    clay = kata.render(character, "front", shading="clay", size=(16, 16))
    skin = next(entry for entry in clay.summary["coverage"] if entry["material"] == "skin")
    assert [loss["semantic"] for loss in skin["losses"]] == ["shadow_bias", "ramp"]
    with pytest.raises(ValueError, match="no shading program missing; built-in: clay, flat, toon"):
        kata.render(character, "front", shading="missing", size=(16, 16))


def test_the_cli_checks_a_program_and_renders_with_it(
    sample_glb: Path, tmp_path: Path, cli_json: Callable[..., Any]
) -> None:
    checked = cli_json("view", "shading-check", EXAMPLES / "rim.json")
    assert checked["manifest"]["name"] == "studio.rim"
    assert cli_json("view", "shading")["default"] == "hybrid"
    out = tmp_path / "rim.png"
    summary = cli_json(
        "view", "render", sample_glb, out, "--recipe=front", f"--shading={EXAMPLES / 'rim.json'}", "--size=[16,16]"
    )
    assert summary["program"]["name"] == "studio.rim"
    clay = cli_json("view", "render", sample_glb, out, "--recipe=front", "--shading=clay", "--size=[16,16]")
    assert clay["program"]["name"] == "clay"
