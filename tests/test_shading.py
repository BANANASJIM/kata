import copy
import json
import struct
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import fit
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
# Covered pixels, then mean linear, normal and depth over them. Pinned from the software adapter;
# GPU output differs at the 1e-4 level, so the means compare at 2e-3 and the count within 2 pixels.
PINNED = {
    "front": [272, 0.5317, 0.2456, 1.0398],
    "three_quarter": [164, 0.5266, 0.342, 4.1161],
    "face_closeup": [1000, 0.5016, 0.2419, 0.4872],
    "clay": [164, 0.4404, 0.342, 4.1161],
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


def signature(render: kata.Render) -> list[float]:
    covered = render.channels["id"][..., 0] >= 0
    means = [render.channels[name][covered][..., :3].mean() for name in ("linear", "normal")]
    return [int(covered.sum()), *means, render.channels["depth"][covered].mean()]


def test_pictures_are_as_before_the_light_rig_and_the_shading_abi() -> None:
    character = scene()
    quarter = fit(character, [0.6, 0.2, 1], fov=30)
    for name, camera, shading in [
        ("front", fit(character), "toon"),
        ("three_quarter", quarter, "toon"),
        ("face_closeup", kata.frame(character, bone="head", fov=30), "toon"),
        ("clay", quarter, "clay"),
    ]:
        count, *means = signature(kata.render(character, camera, shading=shading, size=(48, 48)))
        assert count == pytest.approx(PINNED[name][0], abs=2)
        assert means == pytest.approx(PINNED[name][1:], abs=2e-3)


def test_the_character_lighting_follows_its_head() -> None:
    character = scene()
    camera = kata.frame(character, bone="head", fov=30)
    recipe = {"lighting": "character", "outline": {"unit": "screen_ratio", "scale": 1}}
    closeup = kata.render(character, camera, recipe=recipe, size=(32, 32), channels=["linear"])
    key = closeup.summary["lighting"]["lights"][0]
    assert (closeup.summary["lighting"]["name"], key["asked"], key["frame"]) == ("character", "head", "head")
    assert closeup.summary["recipe"]["outline"] == {"unit": "screen_ratio", "scale": 1.0}
    turn = {"name": "turn", "bones": {"head": {"axis": [0, 1, 0], "degrees": 60}}}
    turned = kata.render(character, camera, recipe=recipe, pose=turn, size=(32, 32), channels=["linear"])
    assert turned.summary["lighting"]["lights"][0]["direction"] != key["direction"]


def test_lighting_is_chosen_by_name_or_value_and_a_missing_head_falls_back() -> None:
    character = scene()
    studio = kata.render(character, [0, 0], size=(32, 32), channels=["linear"])
    assert "lighting: studio (bundled)" in studio.summary["defaults"]
    named = kata.render(character, [0, 0], lighting="character", size=(32, 32), channels=["linear"])
    assert named.channels["linear"].tobytes() != studio.channels["linear"].tobytes()
    value = kata.default_recipe()["options"]["lighting"]["character"]
    value["lights"][0]["frame"] = "body"
    body = kata.render(kata.Character().with_part("body", QUAD), [0, 0], lighting=value, size=(8, 8))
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
    camera = kata.frame(character, bone="head", fov=30)
    drawn = kata.render(character, camera, shading=rim, size=(32, 32), channels=["linear"])
    toon = kata.render(character, camera, size=(32, 32), channels=["linear"])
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
        kata.render(character, [0, 0], shading="flat", lighting=lighting, size=(32, 32), channels=["linear"])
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
    toon = kata.render(character, [0, 0], shading="toon", size=(16, 16), channels=["id"])
    skin = next(entry for entry in toon.summary["coverage"] if entry["material"] == "skin")
    assert {"semantic": "shadow_bias", "reason": "unread"} in skin["losses"]
    assert [(entry["semantic"], entry["source"]) for entry in skin["defaults"]] == [("shade", "class")]
    rim = kata.render(character, [0, 0], shading=kata.load_shading(EXAMPLES / "rim.json"), size=(16, 16))
    skin = next(entry for entry in rim.summary["coverage"] if entry["material"] == "skin")
    assert {"semantic": "studio.sheen", "value": [0.55, 0.75, 1.0], "source": "manifest"} in skin["defaults"]
    assert {"semantic": "rim.fresnel_power", "value": 5, "source": "registry"} in skin["defaults"]
    clay = kata.render(character, [0, 0], shading="clay", size=(16, 16))
    skin = next(entry for entry in clay.summary["coverage"] if entry["material"] == "skin")
    assert [loss["semantic"] for loss in skin["losses"]] == ["shadow_bias", "ramp"]
    with pytest.raises(ValueError, match="no shading program missing; built-in: clay, flat, toon"):
        kata.render(character, [0, 0], shading="missing", size=(16, 16))


def test_the_cli_checks_a_program_and_renders_with_it(
    sample_glb: Path, tmp_path: Path, cli_json: Callable[..., Any]
) -> None:
    checked = cli_json("view", "shading-check", EXAMPLES / "rim.json")
    assert checked["manifest"]["name"] == "studio.rim"
    assert cli_json("view", "shading")["default"] == "hybrid"
    out = tmp_path / "rim.png"
    summary = cli_json("view", "render", sample_glb, out, f"--shading={EXAMPLES / 'rim.json'}", "--size=[16,16]")
    assert summary["program"]["name"] == "studio.rim"
    clay = cli_json("view", "render", sample_glb, out, "--shading=clay", "--size=[16,16]")
    assert clay["program"]["name"] == "clay"


def test_flat_render_preserves_a_gltf_texture_without_a_base_factor(tmp_path: Path) -> None:
    (tmp_path / "red.png").write_bytes(png([[(255, 0, 0, 255)]]))
    file = tmp_path / "paint.gltf"
    data = {
        "asset": {"version": "2.0"},
        "images": [{"uri": "red.png"}],
        "textures": [{"source": 0}],
        "materials": [{"name": "paint", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
    }
    file.write_text(json.dumps(data))
    quad = QUAD.replace(material="paint", uvs=[[0, 0], [1, 0], [0, 1], [1, 1]])
    character = kata.load(file)[0].with_part("face", quad)
    copy = tmp_path / "copy.glb"
    character.save(copy)

    def red(model: kata.Character) -> float:
        frame = kata.render(model, [0, 0], size=[32, 32], shading="flat", channels=["linear"])
        return float(frame.linear[16, 16, 0])

    assert red(character) == 1
    assert red(kata.load(copy)[0]) == 1
    pbr = character.materials["paint"]["pbrMetallicRoughness"]
    pbr["baseColorFactor"] = [0.25, 1, 1, 1]
    assert red(character.with_material("paint", {"pbrMetallicRoughness": pbr})) == 0.25


@pytest.mark.parametrize("authored", [False, True])
def test_a_smooth_grazing_part_keeps_its_shading_side_under_any_name(*, authored: bool) -> None:
    # The whole plane faces +X and +Z. The vertex normals stay on that
    # side while crossing the view tangent between left and right.
    part = kata.Part(
        positions=[[-1, -1, 1], [1, -1, -1], [-1, 1, 1], [1, 1, -1]],
        indices=[[0, 1, 2], [2, 1, 3]],
        normals=[[0.8, 0, 0.6], [0.8, 0, -0.6]] * 2,
    )
    if authored:
        # Rotate just the shading field around Z. Picking must keep the original normals.
        art = [[0.64, 0.48, 0.6], [0.64, 0.48, -0.6]] * 2
        part = part.replace(attributes={"_KATA_SHADING_NORMAL": art})
    ch = kata.Character().with_part("panel", part.replace(smooth_grazing=True))
    shader = kata.load_shading(
        {
            "abi": "kata.shading/1",
            "name": "probe",
            "source": "probe.wgsl",
            "passes": [{"id": "skin", "entry": "shade"}],
        },
        """fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {
            return ShadeResult(s.normal * 0.5 + vec3<f32>(0.5), 1.0);
        }""",
    )
    for sign in (1, -1):
        render = kata.render(ch, [0, 0] if sign > 0 else [180, 0], size=(32, 32), shading=shader)
        mask = render.channels["id"][..., 0] >= 0
        normals = render.channels["normal"][mask]
        assert normals[:, 2].min() < 0 < normals[:, 2].max()
        surface = render.channels["linear"][mask, :3] * 2 - 1
        np.testing.assert_allclose(normals[:, 1], 0, atol=1e-6)
        tangent = np.array([0.8, 0.6] if authored else [1, 0])
        np.testing.assert_allclose(sign * surface[:, :2], normals[:, :1] * tangent, atol=0.002)
        np.testing.assert_allclose(sign * surface[:, 2], np.abs(normals[:, 2]), atol=0.002)
    face, panel, smoothed = (
        kata.render(character, [0, 0], size=(32, 32), shading=shader).channels["linear"]
        for character in (*(kata.Character().with_part(path, part) for path in ("head.face", "panel")), ch)
    )
    np.testing.assert_array_equal(face, panel)
    assert np.any(face != smoothed)
