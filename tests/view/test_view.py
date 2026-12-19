"""Value-based rendering: materials, textures, shaders, lights, outlines, cameras and picking."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import source
from tests.core import toy

pytestmark = pytest.mark.gpu

if TYPE_CHECKING:
    from pathlib import Path


def _quad(
    offset: tuple[float, float] = (0.0, 0.0),
    *,
    material: str | None = None,
    with_uv: bool = False,
    ids: tuple[int, int] = (10, 100),
) -> kata.Geometry:
    x_offset, z_offset = offset
    point_base, face_base = ids
    positions = np.array(
        [
            [x_offset - 0.5, -0.5, z_offset],
            [x_offset + 0.5, -0.5, z_offset],
            [x_offset + 0.5, 0.5, z_offset],
            [x_offset - 0.5, 0.5, z_offset],
        ],
        dtype=np.float32,
    )
    geom = kata.Geometry.polygons(
        positions,
        [[0, 1, 2, 3]],
        4,
        point_ids=np.arange(point_base, point_base + 4, dtype=np.uint64),
        face_ids=np.array([face_base], dtype=np.uint64),
    )
    if with_uv:
        uv = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        geom = geom.replace(corner={"uv": uv})
    if material is not None:
        geom = geom.replace(face={"material": [0]}, whole={"materials": [material]})
    return geom


def _box(center: tuple[float, float, float] = (0.0, 0.0, 0.0), half: float = 0.4) -> kata.Geometry:
    cx, cy, cz = center
    positions = np.array(
        [
            [cx - half, cy - half, cz - half],
            [cx + half, cy - half, cz - half],
            [cx + half, cy + half, cz - half],
            [cx - half, cy + half, cz - half],
            [cx - half, cy - half, cz + half],
            [cx + half, cy - half, cz + half],
            [cx + half, cy + half, cz + half],
            [cx - half, cy + half, cz + half],
        ],
        dtype=np.float32,
    )
    quads = [
        [4, 5, 6, 7],
        [1, 0, 3, 2],
        [0, 4, 7, 3],
        [5, 1, 2, 6],
        [3, 7, 6, 2],
        [0, 1, 5, 4],
    ]
    return kata.Geometry.polygons(positions, quads, 4)


def test_materials_and_textures_from_values_and_look() -> None:
    quad = _quad(material="swatch", with_uv=True)
    red_mat = kata.Data({"pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.0, 0.0, 1.0]}})
    values: dict[str, kata.Geometry | kata.Data | kata.Image] = {
        "body/panel": quad,
        "material/swatch": red_mat,
    }
    pic_red = kata.render(values, [0, 0], look={"shader": "flat"}, size=(32, 32))
    center = pic_red.images["color"].pixels[16, 16]
    assert center[0] > 240
    assert center[1] < 15
    assert center[2] < 15

    # Override material via look["materials"] and attach an Image texture from values.
    green_tex = kata.Image(np.full((8, 8, 3), [0, 255, 0], dtype=np.uint8), "srgb")
    textured_mat = {
        "pbrMetallicRoughness": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "baseColorTexture": {"image": "albedo"},
        }
    }
    pic_tex = kata.render(
        {**values, "image/albedo": green_tex},
        pic_red.camera,
        look={"shader": "flat", "materials": {"swatch": textured_mat}},
        size=(32, 32),
    )
    tex_center = pic_tex.images["color"].pixels[16, 16]
    assert tex_center[1] > 240
    assert tex_center[0] < 15

    # Override image via look["images"] and round-trip Picture.look.
    blue_tex = kata.Image(np.full((8, 8, 4), [0, 0, 255, 255], dtype=np.uint8), "srgb")
    pic_blue = kata.render(
        {"body/panel": quad},
        pic_red.camera,
        look={
            "shader": "flat",
            "materials": {"swatch": textured_mat},
            "images": {"albedo": blue_tex},
        },
        size=(32, 32),
    )
    blue_center = pic_blue.images["color"].pixels[16, 16]
    assert blue_center[2] > 240
    assert blue_center[0] < 15

    pic_again = kata.render({"body/panel": quad}, pic_blue.camera, look=pic_blue.look, size=(32, 32))
    assert np.array_equal(pic_again.images["color"].pixels, pic_blue.images["color"].pixels)


def test_measurements_stay_identical_across_shaders_lighting_outline_and_present() -> None:
    box = _box()
    mat = {
        "pbrMetallicRoughness": {"baseColorFactor": [0.9, 0.3, 0.2, 1.0]},
        "toon": {"outline": {"mode": "hull", "width": 0.02, "unit": "screen_ratio"}},
    }
    values = {"prop/box": box.replace(whole={"material": "m"}), "material/m": kata.Data(mat)}
    cam = {"position": [0.0, 0.0, 2.5], "look_at": [0.0, 0.0, 0.0], "fov": 35.0}

    base = kata.render(values, cam, look={"shader": "clay"}, size=(48, 48))
    custom_shader = {
        "manifest": {
            "abi": "kata.shading/1",
            "name": "custom_tint",
            "source": "custom.wgsl",
            "passes": [{"id": "surface", "entry": "shade"}],
        },
        "source": (
            "fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {\n"
            "    return ShadeResult(vec3<f32>(0.1, 0.8, 0.9), 1.0);\n"
            "}"
        ),
    }
    custom_lighting = {
        "lights": [{"frame": "camera", "direction": [0.8, 0.4, 0.5], "color": [1.0, 0.9, 0.8], "intensity": 1.2}],
        "ambient": {"color": [0.2, 0.2, 0.2], "intensity": 0.5},
        "time": 0.0,
        "seed": 0,
    }
    outlined = kata.render(
        values,
        base.camera,
        look={
            "shader": "hybrid",
            "lighting": custom_lighting,
            "outline": {"unit": "screen_ratio", "scale": 1.5},
            "present": {"exposure": 0.5, "tint": [1.0, 0.9, 0.8]},
        },
        size=(48, 48),
    )
    tinted = kata.render(values, base.camera, look={"shader": custom_shader}, size=(48, 48))

    assert "present" in outlined.images
    assert "present" not in base.images
    assert not np.array_equal(outlined.images["present"].pixels, outlined.images["color"].pixels)
    assert not np.array_equal(base.images["color"].pixels, tinted.images["color"].pixels)
    assert isinstance(outlined.report, kata.Data)
    assert set(outlined.report.value) == {"warnings", "defaults", "losses"}

    for channel in ("id", "depth", "normal", "position"):
        assert np.array_equal(base.images[channel].pixels, outlined.images[channel].pixels, equal_nan=True), channel
        assert np.array_equal(base.images[channel].pixels, tinted.images[channel].pixels, equal_nan=True), channel


def test_only_hide_assign_and_pick_trace_back_to_steps(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    left = lib.add("left", _quad((-0.8, 0.0), ids=(10, 101)), kind="geometry", **toy.ABOUT)
    right = lib.add("right", _quad((0.8, 0.0), ids=(20, 202)), kind="geometry", **toy.ABOUT)
    c = (
        kata.Character(lib)
        .apply(source.load, "group/left", id="load_left", value=left)
        .apply(source.load, "group/right", id="load_right", value=right)
    )

    pic = kata.render(
        c.values,
        [0, 0],
        look={
            "only": ["group/right"],
            "shader": "flat",
            "assign": {"group/right": "accent"},
            "materials": {"accent": {"pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.4, 0.9, 1.0]}}},
        },
        size=(48, 48),
    )
    assert list(pic.shown) == ["group/right"]
    hit = pic.pick(24, 24)
    assert hit is not None
    assert hit["slot"] == "group/right"
    assert hit["face"] == 202
    assert set(hit["points"]).issubset({20, 21, 22, 23})
    assert c.writers(hit["slot"]) == ["load_right"]

    hidden = kata.render(c.values, [0, 0], look={"hide": ["group/right"]}, size=(48, 48))
    assert list(hidden.shown) == ["group/left"]
    hit_left = hidden.pick(24, 24)
    assert hit_left is not None
    assert hit_left["slot"] == "group/left"
    assert hit_left["face"] == 101

    out_png = tmp_path / "shot.png"
    pic.save(out_png)
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_camera_formats_and_unknown_look_key_rejected() -> None:
    box = _box()
    values = {"prop/box": box}

    front = kata.render(values, size=(32, 32))
    assert set(front.camera.value) == {"view", "projection", "aspect", "look_at"}

    orbited = kata.render(values, {**front.camera.value, "orbit": [30.0, 10.0]}, size=(32, 32))
    assert not np.array_equal(front.images["id"].pixels, orbited.images["id"].pixels)

    same = kata.render(values, orbited.camera, size=(32, 32))
    assert np.array_equal(same.images["color"].pixels, orbited.images["color"].pixels)

    with pytest.raises(ValueError, match="shading"):
        kata.render(values, look={"shading": "flat"}, size=(32, 32))


def test_texture_colorspaces_dtypes_validation_and_image_prefix() -> None:
    quad = _quad(material="swatch", with_uv=True)
    textured_mat = kata.Data(
        {
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"image": "albedo"},
            }
        }
    )
    base_values: dict[str, kata.Geometry | kata.Data | kata.Image] = {
        "body/panel": quad,
        "material/swatch": textured_mat,
    }

    # Linear float32 0.5 into sRGB baseColorTexture encodes to ~188 in sRGB display, not 128.
    linear_half = kata.Image(np.full((8, 8, 3), 0.5, dtype=np.float32), "linear")
    pic_linear = kata.render(
        {**base_values, "image/albedo": linear_half},
        [0, 0],
        look={"shader": "flat"},
        size=(32, 32),
    )
    assert abs(int(pic_linear.images["color"].pixels[16, 16, 0]) - 188) <= 2

    # Round-trip look with explicit linear float32 image preserves its colorspace.
    pic_look = kata.render(
        base_values,
        pic_linear.camera,
        look={"shader": "flat", "images": {"albedo": linear_half}},
        size=(32, 32),
    )
    pic_roundtrip = kata.render(base_values, pic_look.camera, look=pic_look.look, size=(32, 32))
    assert np.array_equal(pic_roundtrip.images["color"].pixels, pic_linear.images["color"].pixels)

    # uint16 texture works cleanly.
    u16_tex = kata.Image(np.full((8, 8, 3), 65535, dtype=np.uint16), "linear")
    pic_u16 = kata.render(
        {**base_values, "image/albedo": u16_tex},
        pic_linear.camera,
        look={"shader": "flat"},
        size=(32, 32),
    )
    assert pic_u16.images["color"].pixels[16, 16, 0] > 250

    # Non-`image/` Image slots are not collected as textures and do not overwrite `image/<name>`.
    red_tex = kata.Image(np.full((8, 8, 3), [255, 0, 0], dtype=np.uint8), "srgb")
    decoy = kata.Image(np.full((8, 8, 3), [0, 0, 255], dtype=np.uint8), "srgb")
    pic_prefix = kata.render(
        {**base_values, "image/albedo": red_tex, "albedo": decoy},
        pic_linear.camera,
        look={"shader": "flat"},
        size=(32, 32),
    )
    assert pic_prefix.images["color"].pixels[16, 16, 0] > 240
    assert pic_prefix.images["color"].pixels[16, 16, 2] < 15

    with pytest.raises(ValueError, match="no image albedo"):
        kata.render({**base_values, "albedo": decoy}, pic_linear.camera, look={"shader": "flat"}, size=(32, 32))

    # Non-finite float texture and invalid channel count are rejected.
    nan_tex = kata.Image(np.full((4, 4, 3), np.nan, dtype=np.float32), "linear")
    with pytest.raises(ValueError, match="non-finite"):
        kata.render({**base_values, "image/albedo": nan_tex}, pic_linear.camera, look={"shader": "flat"}, size=(16, 16))

    bad_channels = kata.Image(np.zeros((4, 4, 2), dtype=np.uint8), "srgb")
    with pytest.raises(ValueError, match="shape"):
        kata.render(
            {**base_values, "image/albedo": bad_channels},
            pic_linear.camera,
            look={"shader": "flat"},
            size=(16, 16),
        )


def test_present_bloom_and_assign_validation() -> None:
    box = _box()
    values = {"prop/box": box}
    pic = kata.render(
        values,
        [20, 10],
        look={
            "present": {
                "exposure": 0.25,
                "bloom": {"threshold": 0.2, "sigma": 2.0, "strength": 0.5, "redistribute": True},
            }
        },
        size=(32, 32),
    )
    assert "present" in pic.images
    assert pic.png[:8] == b"\x89PNG\r\n\x1a\n"
    assert not np.array_equal(pic.images["present"].pixels, pic.images["color"].pixels)

    with pytest.raises(ValueError, match=r"look\.assign.*missing/slot"):
        kata.render(values, look={"assign": {"missing/slot": "m"}}, size=(16, 16))
