import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.helpers import BONES, META, PNG_MAGIC, VRM_FILES, humanoid, validate
from tests.legacy.test_shading import ALBEDO, QUAD, png

pytestmark = pytest.mark.gpu

PLANE = QUAD.replace(uvs=[[0, 0], [1, 0], [0, 1], [1, 1]], material="surface")
KEY: dict[str, Any] = {
    "lights": [{"frame": "camera", "direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 1}],
    "ambient": {"color": [1, 1, 1], "intensity": 0},
    "time": 0,
    "seed": 0,
}


def sample(**toon: object) -> kata.Character:
    return kata.Character().with_material("surface", {"toon": toon}).with_part("panel", PLANE)


def draw(c: kata.Character, shader: str = "hybrid", lighting: dict[str, Any] = KEY) -> kata.Render:
    return kata.render(c, [0, 0], shading=shader, lighting=lighting, size=(48, 48))


def test_sparse_ramp_rows_use_integer_ids_and_interpolate_cool_colors(tmp_path: Path) -> None:
    stops = [{"at": 0, "color": "shade"}, {"at": 1, "color": "base"}]
    row = {"stops": [stops[0], {"at": 0.5, "color": "mid", "cool": "studio.cool"}, stops[1]], "interpolation": "smooth"}
    toon = {
        "channels": {
            "class_id": {"texture": {"image": "id"}, "scale": 255},
            "shadow_bias": {"value": -0.5},
            "mid": {"value": [1, 0, 0]},
            "studio.cool": {"value": [0, 0, 1]},
            "shade": {"value": [0, 0, 0]},
        },
        "ramp": {"stops": stops, "rows": {"7": row}},
    }
    c = (
        sample()
        .with_image("id", png([[(0, 0, 0, 255), (7, 0, 0, 255)]]), "image/png")
        .with_material("surface", {"toon": toon})
    )
    path = tmp_path / "rows.glb"
    c.save(path)
    loaded, _ = kata.load(path)
    assert loaded.materials == c.materials
    assert set(draw(loaded, "debug.row").channels["linear"][24, 3:-3, 0]) == {0, 7}
    pixels = draw(loaded, lighting=KEY | {"cool": 0.25}).channels["linear"]
    np.testing.assert_allclose(pixels[24, 10, :3], 0.5, atol=0.002)
    np.testing.assert_allclose(pixels[24, 34, :3], [0.75, 0, 0.25], atol=0.002)


def test_bias_and_zero_width_ramp() -> None:
    stops = [{"at": 1, "color": color} for color in ("shade", "base")]
    for bias, expected in [(-0.1, 0), (0, 1), (0.1, 1)]:
        c = sample(ramp={"stops": stops}, channels={"shadow_bias": {"value": bias}, "shade": {"value": [0, 0, 0]}})
        rgb = draw(c).channels["linear"][24, 24, :3]
        np.testing.assert_allclose(rgb, expected, atol=0.002)


def test_face_threshold_survives_sixteen_bit_sampling_and_raw_readback() -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 2, 1, 16, 0, 0, 0, 0)
    samples = [32768, 32769]
    image = (
        PNG_MAGIC
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"\0" + struct.pack(">HH", *samples)))
        + chunk(b"IEND", b"")
    )
    texture = {"image": "map", "sampler": {"magFilter": "nearest", "minFilter": "nearest"}}
    c = (
        sample()
        .with_image("map", image, "image/png")
        .with_material("surface", {"toon": {"channels": {"face.threshold": {"texture": texture}}}})
    )
    data = draw(c, "debug.face.threshold").channels["linear"]
    np.testing.assert_allclose(data[24, [10, 36], 0] * 65535, samples, atol=0.01)


def test_face_chart_shades_evenly_as_the_light_turns(tmp_path: Path) -> None:
    c = sample()
    edited = kata.face_threshold(c, "panel", settings={"resolution": 64, "nose_shadow": 0, "cheek": 0})
    path = tmp_path / "face.glb"
    edited.save(path)
    loaded, _ = kata.load(path)
    assert loaded.images == edited.images
    assert "TEXCOORD_1" in loaded.part("panel").attributes
    np.testing.assert_array_equal(loaded.part("panel").uvs, c.part("panel").uvs)
    rig = kata.data("render")["options"]["lighting"]["character"]

    def shadow(yaw: float, pitch: float) -> float:
        rig["lights"][0]["direction"] = {"yaw": yaw, "pitch": pitch}
        r = draw(loaded, "debug.shadow", rig)
        return float(r.channels["linear"][r.channels["id"][..., 0] == 0, 0].mean())

    curve = np.array([[shadow(yaw, pitch) for yaw in range(-90, 91, 30)] for pitch in (0, 40)])
    np.testing.assert_allclose(curve, curve[:, ::-1], atol=0.01)
    assert np.all(np.diff(curve[:, 3:]) >= 0)
    assert curve[0, -1] == pytest.approx(0.5, abs=0.01)


def cylinder() -> kata.Character:
    n = 64
    ring = np.arange(n) * 2 * np.pi / n
    positions = [[np.sin(a), y, np.cos(a)] for y in (-1, 1) for a in ring]
    faces = [[i, (i + 1) % n, i + n] for i in range(n)] + [[(i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
    mesh = kata.Part(positions, faces, regions={"all": list(range(n * 2))}, material="surface")
    return sample(outline={"mode": "hull", "width": 2 / 192}).with_part("panel", mesh)


@pytest.mark.parametrize(("fov", "radius"), [(20, 2), (45, 2), (55, 4)])
def test_hull_is_two_pixels_and_never_changes_geometry(fov: int, radius: int) -> None:
    c = kata.outline_normals(cylinder(), "panel")
    camera = kata.frame(c, at=[0, 0, 0], radius=radius, fov=fov)

    def image(model: kata.Character, shader: str) -> kata.Render:
        return kata.render(model, camera, shading=shader, size=(256, 192))

    r = image(c, "hybrid")
    flat = image(c, "flat")
    for semantic in ("normal", "depth", "id"):
        np.testing.assert_array_equal(r.channels[semantic], flat.channels[semantic])

    def outside(render: kata.Render) -> int:
        mask = render.channels["id"][96, :, 0] == -1
        return int(np.sum(mask & (render.channels["color"][96, :, 0] != 102)))

    assert outside(r) == 4
    assert outside(image(kata.outline_normals(c, "panel", widths={"all": 0}), "hybrid")) == 0


def test_eye_layers_stencil_and_low_opacity_blend() -> None:
    eye = sample(
        channels={"eye.layer": {"value": "iris"}, "eye.see_through_hair": {"value": 1}, "eye.screen": {"value": 1}}
    )
    soft = KEY | {"ambient": {"color": [1, 1, 1], "intensity": 0.15}}
    behind = draw(eye, lighting=soft)
    assert behind.channels["linear"][15, 17, 0] > 1
    hair = {"pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1]}, "toon": {"class": "hair"}}
    cover = eye.with_material("hair", hair).with_part(
        "hair", PLANE.replace(positions=PLANE.positions + np.array([0, 0, 0.01]), material="hair")
    )
    assert draw(cover, lighting=soft).channels["linear"][24, 24, 0] > 0.85
    other = cover.with_material("hair", hair | {"toon": {"class": "hair", "channels": {"stencil_bit": {"value": 1}}}})
    assert draw(other, lighting=soft).channels["linear"][24, 24, 0] == 0
    shadow = {
        "alphaMode": "BLEND",
        "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 0.25]},
        "toon": {"class": "eye", "channels": {"eye.layer": {"value": "lid_shadow"}}},
    }
    layered = cover.with_material("hair", shadow)
    r = draw(layered, lighting=soft)
    assert r.channels["linear"][24, 24, 0] == pytest.approx(0.75 * behind.channels["linear"][24, 24, 0], abs=0.002)
    assert r.channels["id"][24, 24, 0] == 1


@pytest.mark.parametrize(("profile", "program"), [("vrm1", "mtoon"), ("gltf", "pbr")])
@pytest.mark.external
def test_exported_materials_read_back(profile: str, program: str, tmp_path: Path) -> None:
    c = kata.face_threshold(
        humanoid().with_image("albedo", ALBEDO, "image/png"), "head.face", settings={"resolution": 32}
    )
    data, receipt = kata.export(c, profile, {"bones": BONES}, META)
    path = tmp_path / ("out.vrm" if profile == "vrm1" else "out.glb")
    path.write_bytes(data)
    validate(path)
    back, _ = kata.load(path)
    assert "head.face.threshold" not in back.images
    assert ("toon" in back.materials["head.face.face"]) == (profile == "vrm1")
    np.testing.assert_array_equal(draw(back, program).channels["color"], draw(c, program).channels["color"])
    loss = next(item for item in receipt["manifest"] if item.get("semantic") == "face.threshold")
    assert (loss["profile"], loss["parts"], loss["material"]) == (profile, ["head.face"], "head.face.face")


def test_inspect_specular_matcap_rim_and_hair() -> None:
    for model in ("step", "ggx"):
        c = sample(channels={"specular": {"value": model}, "spec_strength": {"value": 0.5}})
        assert draw(c, "debug.specular").channels["linear"][24, 24, 0] > 0
    c = sample(
        channels={
            "matcap": {"value": [0.6, 0.5, 0.4]},
            "matcap_mask": {"value": 0.5},
            "rim.color": {"value": [1, 0, 0]},
            "rim.lift": {"value": 1},
        }
    )
    np.testing.assert_allclose(draw(c, "debug.matcap").channels["linear"][24, 24, :3], [0.3, 0.25, 0.2], atol=0.002)
    np.testing.assert_allclose(draw(c, "debug.rim").channels["linear"][24, 24, :3], [1, 0, 0], atol=0.002)
    hair = sample(**{"class": "hair"})
    band = draw(hair, "debug.hair_band").channels["linear"]
    assert band[:, 24, 0].max() > 0.8
    assert band[24, 24, 0] == 0


def test_oblique_iris_parallax_and_highlight_motion() -> None:
    gradient = png([[(i * 8, 0, 0, 255) for i in range(32)]])
    c = sample().with_image("iris", gradient, "image/png")
    texture = {"image": "iris"}

    def red(channels: dict[str, Any], time: float = 0) -> float:
        mat = {
            "pbrMetallicRoughness": {"baseColorTexture": texture},
            "toon": {"channels": {"eye.layer": {"value": "iris"}, "eye.depth": {"value": 0.22}, **channels}},
        }
        r = kata.render(
            c.with_material("surface", mat),
            [45, 0],
            lighting=KEY | {"time": time, "ambient": {"color": [1, 1, 1], "intensity": 0.15}},
            size=(48, 48),
        )
        return float(r.channels["linear"][24, 24, 0])

    flat = red({})
    offset = red({"eye.parallax": {"value": "offset"}})
    assert abs(offset - flat) > 0.05
    assert red({"eye.parallax": {"value": "pom"}}) == pytest.approx(offset, abs=0.002)
    shine = {
        "eye.highlight": {"texture": texture},
        "eye.amplitude": {"value": 0.6},
        "eye.animation": {"value": "flash"},
    }
    assert red(shine, 0.125) > red(shine) > flat
    assert red(shine | {"eye.highlight_follow": {"value": "light"}}) < red(shine)
    assert red(shine | {"iris_mask": {"value": 0}}) < red(shine)


def test_present_is_separate() -> None:
    c = sample(channels={"matcap": {"value": [1.5, 0, 0]}})
    display = {"exposure": -1, "tint": [1, 0.8, 0.5], "bloom": {"threshold": 0.6, "sigma": 3, "strength": 0.5}}
    recipe = {"present": display}
    r = kata.render(
        c,
        [0, 0],
        recipe=recipe,
        size=(48, 48),
        lighting=KEY,
        channels=["color", "id", "normal", "depth", "linear", "present"],
    )
    plain = draw(c)
    for name, pixels in plain.channels.items():
        np.testing.assert_array_equal(r.channels[name], pixels)
    assert r.png("present") != r.png("color")
    assert r.channels["present"][0, 24, 0] > r.channels["present"][0, 24, 1]


def test_chart_names_are_private_and_regeneration_reuses_the_uv() -> None:
    c = sample().with_material("panel.face", {"doubleSided": True}).with_image("panel.threshold", ALBEDO, "image/png")
    first = kata.face_threshold(c, "panel", settings={"resolution": 32})
    second = kata.face_threshold(first, "panel", settings={"resolution": 64})
    assert second.images["panel.threshold"] == c.images["panel.threshold"]
    assert second.materials["panel.face"] == c.materials["panel.face"]
    assert set(first.images) == set(second.images)
    assert first.part("panel").material == second.part("panel").material == "panel.face.2"
    assert first.images["panel.threshold.2"] != second.images["panel.threshold.2"]


@pytest.mark.parametrize("alpha", ["BLEND", "MASK"])
def test_motion_transports_highlight_opacity_without_changing_picking(alpha: str) -> None:
    stripe = png([[(255, 255, 255, 255 if i == 2 else 0) for i in range(8)]])
    c = sample().with_image("stripe", stripe, "image/png")
    texture = {"image": "stripe", "extensions": {"KHR_texture_transform": {"offset": [0.125, 0]}}}
    mat = {"alphaMode": alpha, "pbrMetallicRoughness": {"baseColorTexture": texture}}

    def render(follow: str) -> kata.Render:
        channels = {
            "eye.layer": {"value": "highlight"},
            "eye.highlight_follow": {"value": follow},
            "eye.travel": {"value": 0.25},
        }
        lighting = KEY | {
            "ambient": {"color": [1, 1, 1], "intensity": 0.15},
            "lights": [KEY["lights"][0] | {"direction": [1, 0, 0]}],
        }
        return draw(c.with_material("surface", mat | {"toon": {"channels": channels}}), lighting=lighting)

    fixed, moving = render("bone"), render("light")
    np.testing.assert_array_equal(fixed.channels["id"], moving.channels["id"])
    left = np.flatnonzero(fixed.channels["linear"][24, :, 0] > 0.75)
    right = np.flatnonzero(moving.channels["linear"][24, :, 0] > 0.75)
    assert left.mean() == pytest.approx(9, abs=1)
    assert right.mean() - left.mean() == pytest.approx(11, abs=1)


def test_eye_takes_ambient_only_and_an_overlay_starts_hidden() -> None:
    eye = sample(channels={"eye.layer": {"value": "sclera"}})
    assert draw(eye).channels["linear"][24, 24, 0] == 0
    dim = KEY | {"ambient": {"color": [1, 0.5, 0.25], "intensity": 0.075}}
    np.testing.assert_allclose(draw(eye, lighting=dim).channels["linear"][24, 24, :3], [0.5, 0.25, 0.125], atol=0.002)
    overlay = sample(channels={"eye.layer": {"value": "overlay"}})
    assert draw(overlay, lighting=dim).channels["color"][24, 24, 0] == 102
    on = sample(channels={"eye.layer": {"value": "overlay"}, "eye.visible": {"value": True}})
    assert draw(on, lighting=dim).channels["color"][24, 24, 0] > 102
    near = sample(channels={"hair_occluder": {"value": True}, "stencil_bit": {"value": 7}})
    with pytest.warns(UserWarning, match="stencil_bit"):
        far = sample(channels={"hair_occluder": {"value": True}, "stencil_bit": {"value": 8}})
    np.testing.assert_array_equal(draw(far).channels["linear"], draw(near).channels["linear"])


@pytest.mark.local_resource
@pytest.mark.parametrize("file", VRM_FILES, ids=[file.stem for file in VRM_FILES])
def test_real_character_materials_read_back_in_both_profiles(file: Path, tmp_path: Path) -> None:
    def rounded(materials: dict[str, Any]) -> dict[str, Any]:
        # MToon states a ramp as shift and toony, so its stops come back within float32.
        for material in materials.values():
            for stop in material.get("toon", {}).get("ramp", {}).get("stops", []):
                stop["at"] = round(stop["at"], 5)
        return materials

    c, _ = kata.load(file)
    out = tmp_path / "out.glb"
    for profile in ("vrm1", "gltf"):
        out.write_bytes(kata.export(c, profile, meta=META)[0])
        back, _ = kata.load(out)
        target = rounded(c.materials)
        if profile == "gltf":
            for material in target.values():
                material.pop("toon", None)
        assert rounded(back.materials) == target
