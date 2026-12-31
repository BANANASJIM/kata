"""Value-based rendering: materials, textures, shaders, lights, outlines, cameras and picking."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata.algorithms import hair, mesh, shading, source, surface
from kata.kernels.color import linear_to_srgb, srgb_to_linear
from kata.view.plane import PicturePlane
from tests.core import toy

pytestmark = pytest.mark.gpu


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


@pytest.mark.parametrize(("level", "distance", "step"), [(0, 3.4, 30), (2, 1.6, 90)])
def test_silhouette_poles_on_a_cube_and_quad_sphere(level: int, distance: float, step: int) -> None:
    cube = _box(half=0.5)
    mesh = surface.subd_evaluate(cube, level=level)[0] if level else cube
    corners = mesh.point["position"][:8]
    size = (320, 320)
    for azimuth in range(step // 2, 360, step):
        camera = kata.orbit_camera([0, 0, 0], azimuth_deg=azimuth, elevation_deg=25, distance_m=distance)
        picture = kata.render({"mesh": mesh}, camera, look={"shader": "clay", "poles": True}, size=size)
        plane = PicturePlane(picture.camera.value, size)
        pixels, _ = plane.pixels(corners)
        # At these angles only the opposite cube corner is hidden. The rounded cube shows the four nearest corners.
        matches = np.count_nonzero(corners * plane.eye > 0, axis=1)
        expected = matches >= (2 if level else 1)
        blue = (picture.images["color"].pixels[..., :3] == [0, 163, 255]).all(axis=-1)
        row, column = np.nonzero(blue)
        offsets = np.column_stack((column, row)) + 0.5 - pixels[:, None, :]
        marked = (np.linalg.norm(offsets, axis=-1) < 4).any(axis=1)
        np.testing.assert_array_equal(marked, expected, err_msg=f"azimuth {azimuth}")


def test_materials_and_textures_from_values_and_look() -> None:
    quad = _quad(material="material/swatch", with_uv=True)
    red_mat = kata.Data({"open_pbr": {"base_color": [1.0, 0.0, 0.0]}})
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
        "open_pbr": {
            "base_color": {"image": "image/albedo"},
        }
    }
    pic_tex = kata.render(
        {**values, "image/albedo": green_tex},
        pic_red.camera,
        look={"shader": "flat", "materials": {"material/swatch": textured_mat}},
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
            "materials": {"material/swatch": textured_mat},
            "images": {"image/albedo": blue_tex},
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
        "open_pbr": {"base_color": [0.9, 0.3, 0.2]},
        "kata_toon": {"outline": {"mode": "hull", "width": 0.02, "unit": "screen_ratio"}},
    }
    values = {"prop/box": shading.assign_material(box, material="material/m")[0], "material/m": kata.Data(mat)}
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
    assert set(outlined.report.value) == {"warnings", "defaults", "losses", "missing"}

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
            "assign": {"group/right": "material/accent"},
            "materials": {"material/accent": {"open_pbr": {"base_color": [0.2, 0.4, 0.9]}}},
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


def test_srgb_in_python_is_the_same_as_in_the_renderer() -> None:
    values = {
        "panel": _quad(material="material/ramp", with_uv=True),
        "material/ramp": kata.Data({"open_pbr": {"base_color": {"image": "image/ramp"}}}),
    }
    camera = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0, "aspect": 1.0}

    def shown(ramp: np.ndarray, colorspace: str) -> np.ndarray:
        image = kata.Image(np.broadcast_to(ramp[None, :, None], (256, 256, 3)), colorspace)
        picture = kata.render({**values, "image/ramp": image}, camera, look={"shader": "flat"}, size=(256, 256))
        return picture.images["color"].pixels[128, :, 0].astype(int)

    even = np.linspace(0, 1, 256, dtype=np.float32)
    np.testing.assert_allclose(shown(even, "linear"), linear_to_srgb(even) * 255, atol=1)
    decoded = shown(srgb_to_linear(even), "linear")
    np.testing.assert_allclose(decoded, shown((even * 65535).astype(np.uint16), "srgb"), atol=1)
    np.testing.assert_allclose(decoded, np.arange(256), atol=1)


def test_texture_colorspaces_dtypes_validation_and_image_prefix() -> None:
    quad = _quad(material="material/swatch", with_uv=True)
    textured_mat = kata.Data(
        {
            "open_pbr": {
                "base_color": {"image": "image/albedo"},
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
        look={"shader": "flat", "images": {"image/albedo": linear_half}},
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

    missing = kata.render({**base_values, "albedo": decoy}, pic_linear.camera, look={"shader": "flat"}, size=(32, 32))
    assert missing.report.value["missing"] == ("image/albedo",)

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


def test_material_batches_preserve_polygon_picks_and_measurements() -> None:
    panel = kata.Geometry.polygons(
        [[-1, -1, 0], [0, -1, 0], [1, -1, 0], [-1, 1, 0], [0, 1, 0], [1, 1, 0]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        face_ids=np.array([12, 34], dtype=np.uint64),
    )
    painted = panel.replace(face={"material": [0, 1]}, whole={"materials": ["material/z", "material/a"]})
    base = kata.render({"panel": panel}, [0, 0], size=(64, 64))
    pic = kata.render(
        {
            "panel": painted,
            "material/z": kata.Data({"open_pbr": {"base_color": [1, 0, 0]}}),
            "material/a": kata.Data({"open_pbr": {"base_color": [0, 1, 0]}}),
        },
        base.camera,
        look={"shader": "flat"},
        size=(64, 64),
    )
    for channel in ("id", "position", "depth", "normal"):
        np.testing.assert_equal(pic.images[channel].pixels, base.images[channel].pixels)
    for x in (20, 44):
        hit = pic.pick(x, 32)
        assert hit
        assert hit == base.pick(x, 32)
        assert pic.images["color"].pixels[32, x, int(hit["face"] == 34)] > 240


def test_missing_slots_and_unsupported_inputs() -> None:
    panel = _quad(material="material/m", with_uv=True)
    missing = kata.render({"panel": panel}, [0, 0], look={"shader": "flat"}, size=(32, 32))
    assert missing.report.value["missing"] == ("material/m",)
    mat = kata.Data(
        {
            "open_pbr": {
                "base_color": {"image": "image/color"},
                "geometry_normal": {"image": "image/n"},
                "coat_weight": 0.7,
            },
            "draw": {"stencil": {"ref": 1}},
        }
    )
    result = kata.render({"panel": panel, "material/m": mat}, missing.camera, look={"shader": "flat"}, size=(32, 32))
    assert result.report.value["missing"] == ("image/color", "image/n")
    assert any("coat_weight" in loss for loss in result.report.value["losses"])
    for pic in (missing, result):
        np.testing.assert_array_equal(pic.images["color"].pixels[16, 16, :3], [255, 0, 255])


def test_appearance_revision_only_redraws(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("panel", _quad(material="material/m"), kind="geometry", **toy.ABOUT)
    c = (
        kata.Character(lib)
        .apply(source.load, "panel", id="load", value=asset)
        .apply(shading.material_set, "material/m", id="paint", open_pbr={"base_color": [1, 0, 0]})
    )
    updated = c.revise("paint", open_pbr={"base_color": [0, 1, 0]})
    assert updated.receipt.recomputed == ("paint",)
    assert updated["panel"] is c["panel"]
    before, after = [kata.render(item.values, [0, 0], look={"shader": "flat"}, size=(32, 32)) for item in (c, updated)]
    assert not np.array_equal(before.images["color"].pixels, after.images["color"].pixels)


def test_standard_outline_attributes_control_hull() -> None:
    box = shading.outline_normals(shading.assign_material(_box(), material="material/m")[0])
    material = kata.Data({"kata_toon": {"outline": {"mode": "hull", "width": 0.04, "unit": "screen_ratio"}}})

    def picture(mesh: kata.Geometry) -> kata.Picture:
        return kata.render({"box": mesh, "material/m": material}, [0, 0], look={"shader": "hybrid"}, size=(96, 96))

    full = picture(box)
    for field in ("outline_normal", "outline_width"):
        zeros = np.zeros((8, 3) if field == "outline_normal" else (8,), dtype=np.float32)
        off = picture(box.replace(point={field: zeros}))
        assert not np.array_equal(full.images["color"].pixels, off.images["color"].pixels)
        np.testing.assert_equal(full.images["id"].pixels, off.images["id"].pixels)


def test_draw_culls_back_faces_and_masks_alpha_in_flat_and_clay() -> None:
    panel = _quad(material="material/m")

    def picture(shader: str, *, double: bool, cutoff: float) -> kata.Picture:
        mat = kata.Data(
            {
                "open_pbr": {"base_color": [1, 0, 0], "geometry_opacity": 0.5},
                "draw": {"double_sided": double, "alpha_mode": "mask", "alpha_cutoff": cutoff},
            }
        )
        return kata.render({"panel": panel, "material/m": mat}, [180, 0], look={"shader": shader}, size=(32, 32))

    visible = picture("flat", double=True, cutoff=0.4)
    culled = picture("flat", double=False, cutoff=0.4)
    _same_measurements(visible, culled)
    masked = picture("flat", double=True, cutoff=0.6)
    clay_masked = picture("clay", double=True, cutoff=0.6)
    clay_visible = picture("clay", double=True, cutoff=0.4)
    clay_culled = picture("clay", double=False, cutoff=0.4)
    np.testing.assert_equal(masked.images["id"].pixels, clay_masked.images["id"].pixels)
    assert visible.images["color"].pixels[16, 16, 0] > 240
    assert not np.array_equal(visible.images["color"].pixels, culled.images["color"].pixels)
    np.testing.assert_equal(masked.images["color"].pixels, culled.images["color"].pixels)
    # Clay honors material alpha cutouts and double_sided identically to color passes while ignoring base albedo.
    assert not np.array_equal(clay_visible.images["color"].pixels, clay_masked.images["color"].pixels)
    np.testing.assert_equal(clay_masked.images["color"].pixels, clay_culled.images["color"].pixels)
    assert bool((clay_masked.images["color"].pixels == clay_masked.images["color"].pixels[0, 0]).all())


def test_mismatched_roughness_and_metalness_texture_sizes_render_without_loss() -> None:
    mat = kata.Data({"open_pbr": {"base_metalness": {"image": "image/m"}, "specular_roughness": {"image": "image/r"}}})
    panel = _quad(material="material/m", with_uv=True)

    def picture(width: int) -> kata.Picture:
        return kata.render(
            {
                "panel": panel,
                "material/m": mat,
                "image/m": kata.Image(np.zeros((4, width), dtype=np.uint8), "linear"),
                "image/r": kata.Image(np.ones((4, 4), dtype=np.float32), "linear"),
            },
            [0, 0],
            look={"shader": "pbr"},
            size=(32, 32),
        )

    assert not picture(2).report.value["losses"]
    assert not picture(4).report.value["losses"]


def test_unassigned_faces_stay_grey_and_old_inputs_are_rejected() -> None:
    panel = _quad().replace(face={"material": [0]}, whole={"materials": [""]})
    plain = kata.render({"panel": panel}, [0, 0], look={"shader": "flat"}, size=(32, 32))
    assert not plain.report.value["missing"]
    rgb = plain.images["color"].pixels[16, 16, :3]
    assert max(rgb) == min(rgb)
    with pytest.raises(ValueError, match="material/"):
        kata.render({"panel": _quad(material="bare")}, [0, 0])
    with pytest.raises(ValueError, match="image/"):
        kata.render(
            {
                "panel": _quad(material="material/m"),
                "material/m": kata.Data({"open_pbr": {"base_color": {"image": "bare"}}}),
            },
            [0, 0],
        )
    with pytest.raises(ValueError, match="unknown field"):
        kata.render(
            {"panel": _quad(material="material/m"), "material/m": kata.Data({"pbrMetallicRoughness": {}})}, [0, 0]
        )


def _same_measurements(first: kata.Picture, *others: kata.Picture) -> None:
    for other in others:
        for key in ("id", "depth"):
            np.testing.assert_equal(first.images[key].pixels, other.images[key].pixels)


def _center(pic: kata.Picture) -> np.ndarray:
    pixels = pic.images["color"].pixels
    return pixels[len(pixels) // 2, len(pixels) // 2, :3]


def _key(intensity: float) -> dict[str, object]:
    return {
        "lights": [{"frame": "camera", "direction": [1, 0, 1], "color": [1, 1, 1], "intensity": intensity}],
        "ambient": {"color": [1, 1, 1], "intensity": 0},
        "time": 0,
        "seed": 0,
    }


def test_emission_requires_luminance_and_opaque_opacity_is_reported() -> None:
    def picture(**fields: object) -> kata.Picture:
        mat = kata.Data({"open_pbr": {"base_color": [0.1, 0.1, 0.1], **fields}})
        return kata.render(
            {"panel": _quad(material="material/m"), "material/m": mat}, [0, 0], look={"shader": "pbr"}, size=(32, 32)
        )

    plain = picture()
    tint = picture(emission_color=[1, 0, 0])
    glowing = picture(emission_color=[1, 0, 0], emission_luminance=0.5)
    np.testing.assert_equal(plain.images["color"].pixels, tint.images["color"].pixels)
    assert _center(glowing)[0] > _center(tint)[0]
    assert not any("emission_luminance" in loss for loss in glowing.report.value["losses"])
    assert any("geometry_opacity" in loss for loss in picture(geometry_opacity=0.3).report.value["losses"])


def test_blend_queue_and_depth_write_change_only_color() -> None:
    def material(rgb: list[int], queue: int, *, write: bool) -> kata.Data:
        return kata.Data(
            {
                "open_pbr": {"base_color": rgb, "geometry_opacity": 0.6},
                "draw": {"alpha_mode": "blend", "render_queue": queue, "depth_write": write},
            }
        )

    def picture(red_queue: int, *, write: bool = False) -> kata.Picture:
        return kata.render(
            {
                "front": _quad((0, 0.1), material="material/red"),
                "back": _quad(material="material/blue"),
                "material/red": material([1, 0, 0], red_queue, write=write),
                "material/blue": material([0, 0, 1], 0, write=False),
            },
            [0, 0],
            look={"shader": "flat"},
            size=(32, 32),
        )

    red_last = picture(1)
    blue_last = picture(-1)
    blocked = picture(-1, write=True)
    _same_measurements(red_last, blue_last, blocked)
    assert _center(red_last)[0] > _center(red_last)[2] > 0
    assert _center(blue_last)[2] > _center(blue_last)[0] > 0
    assert _center(blocked)[2] < _center(blue_last)[2]


def test_hybrid_shadow_needs_both_caster_and_receiver() -> None:
    panel = _quad(material="material/panel")
    cover = _quad(material="material/cover")
    cover = cover.replace(
        point={"position": cover.point["position"] * 0.23 + np.array([0.25, 0, 0.25], dtype=np.float32)}
    )

    def picture(*, cast: bool = True, receive: bool = True) -> kata.Picture:
        return kata.render(
            {
                "panel": panel,
                "cover": cover,
                "material/panel": kata.Data(
                    {"draw": {"receive_shadow": receive}, "kata_toon": {"shade_color": [0.1, 0.1, 0.1]}}
                ),
                "material/cover": kata.Data({"draw": {"cast_shadow": cast}}),
            },
            [0, 0],
            look={"shader": "hybrid", "lighting": _key(1), "shadows": {"resolution": 256}},
            size=(96, 96),
        )

    shadow = picture()
    no_cast = picture(cast=False)
    no_receive = picture(receive=False)
    _same_measurements(shadow, no_cast, no_receive)
    assert _center(shadow)[1] < _center(no_cast)[1]
    np.testing.assert_equal(_center(no_cast), _center(no_receive))


def test_toon_controls_and_shader_switches_preserve_measurements() -> None:
    def picture(shader: str = "toon", **updates: object) -> kata.Picture:
        mat = kata.Data(
            {
                "open_pbr": {"base_color": [0.7, 0.5, 0.2]},
                "kata_toon": {"shade_color": [0.1, 0.2, 0.3], "shading_shift": 0.0, "shading_toony": 0.4, **updates},
            }
        )
        return kata.render(
            {"panel": _quad(material="material/m"), "material/m": mat},
            [0, 0],
            look={"shader": shader, "lighting": _key(0.4)},
            size=(32, 32),
        )

    toon = picture()
    flat = picture("flat")
    pbr = picture("pbr")
    shifted = picture(shading_shift=-0.4)
    sharp = picture(shading_toony=0.95)
    red = picture(shade_color=[1, 0, 0])
    _same_measurements(toon, flat, pbr, shifted, sharp, red)
    assert len({tuple(_center(pic)) for pic in (toon, flat, pbr)}) == 3
    assert _center(shifted)[0] < _center(toon)[0] < _center(sharp)[0]
    assert _center(red)[0] > _center(toon)[0]
    np.testing.assert_equal(flat.images["color"].pixels, picture("flat", shading_shift=-0.4).images["color"].pixels)


def test_empty_and_hidden_edge_geometry_do_not_affect_framing() -> None:
    empty_pts = kata.Geometry.polygons([[100, 0, 0], [100, 1, 0]], [])
    pic_empty = kata.render({"panel": _quad(), "pts": empty_pts}, size=(32, 32))
    assert set(pic_empty.shown) == {"panel"}
    assert any("pts" in w for w in pic_empty.report.value["warnings"])
    assert pic_empty.pick(16, 16) is not None

    line = empty_pts.replace(edge={"point": [[0, 1]]}, whole={"deliver": False})
    pic_both = kata.render({"panel": _quad(), "line": line}, size=(32, 32))
    assert set(pic_both.shown) == {"panel", "line"}
    pic_hidden = kata.render({"panel": _quad(), "line": line}, look={"hide": ["line"]}, size=(32, 32))
    assert set(pic_hidden.shown) == {"panel"}
    assert pic_hidden.pick(16, 16) is not None


def test_render_accepts_character_directly(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    panel = lib.add("panel", _quad(material="material/m"), kind="geometry", **toy.ABOUT)
    c = (
        kata.Character(lib)
        .apply(source.load, "panel", id="load", value=panel)
        .apply(shading.material_set, "material/m", id="paint", open_pbr={"base_color": [0.2, 0.8, 0.3]})
    )
    from_char = kata.render(c, [0, 0], look={"shader": "flat"}, size=(32, 32))
    from_values = kata.render(c.values, [0, 0], look={"shader": "flat"}, size=(32, 32))
    assert list(from_char.shown) == ["panel"]
    np.testing.assert_array_equal(from_char.images["color"].pixels, from_values.images["color"].pixels)
    np.testing.assert_array_equal(from_char.images["id"].pixels, from_values.images["id"].pixels)

    with pytest.raises(TypeError, match="value mapping or Character"):
        kata.render("not-a-character", size=(16, 16))  # type: ignore[arg-type]


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore::kata.StepWarning")
def test_a_character_is_drawn_whole(tmp_path: Path) -> None:
    """Short hair is made from the head and fills its box, and yet the head below it is there to see."""
    lib = kata.Library(tmp_path / "lib")
    ball = lib.add("cage", _uv_sphere(), kind="geometry", **toy.ABOUT)
    around = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    down = np.linspace(0.15, 0.8, 5) * np.pi
    locks = {
        f"lock{row}": {
            "points": [
                [0.52 * np.sin(a) * np.cos(turn), 0.52 * np.cos(a), 0.52 * np.sin(a) * np.sin(turn)] for a in down
            ],
            "width": 0.1,
        }
        for row, turn in enumerate(around)
    }
    c = (
        kata.Character(lib)
        .apply(source.load, "head/cage", id="load", value=ball)
        .apply(surface.subd_evaluate, "head/skin", id="skin", cage=kata.Live("head/cage"), level=1)
        .apply(hair.hair_guides, "hair/guides", id="guides", guides=locks)
        .apply(hair.hair_cards, "hair/cards", id="cards", guides=kata.Live("hair/guides"), body=kata.Live("head/skin"))
    )
    picture = kata.render(c, [0, 0], look={"shader": "clay"}, size=(120, 120))
    assert set(picture.shown) == {slot for slot, held in c.values.items() if isinstance(held, kata.Geometry)}
    head = [row for row, slot in enumerate(picture.shown) if slot.startswith("head/")]
    assert np.isin(picture.images["id"].pixels[..., 0], head).sum() > 1000
    np.testing.assert_array_equal(
        picture.images["id"].pixels, kata.render(c.values, picture.camera, size=(120, 120)).images["id"].pixels
    )
    (told,) = (text for text in picture.report.value["defaults"] if "drawn over" in text)
    assert "head/cage with head/skin" in told
    alone = kata.render(c, [0, 0], look={"only": "head/skin"}, size=(32, 32))
    assert not any("drawn over" in text for text in alone.report.value["defaults"])


def _uv_sphere(rings: int = 12, sectors: int = 24, radius: float = 0.5) -> kata.Geometry:
    verts = [[0.0, radius, 0.0]]
    for r in range(1, rings):
        phi = np.pi * r / rings
        for s in range(sectors):
            theta = 2.0 * np.pi * s / sectors
            verts.append(
                [
                    radius * np.sin(phi) * np.cos(theta),
                    radius * np.cos(phi),
                    radius * np.sin(phi) * np.sin(theta),
                ]
            )
    verts.append([0.0, -radius, 0.0])
    south = len(verts) - 1
    faces: list[list[int]] = []
    for s in range(sectors):
        nxt = (s + 1) % sectors
        faces.append([0, 1 + nxt, 1 + s])
        bottom_ring = 1 + (rings - 2) * sectors
        faces.append([south, bottom_ring + s, bottom_ring + nxt])
    for r in range(rings - 2):
        row0 = 1 + r * sectors
        row1 = row0 + sectors
        for s in range(sectors):
            nxt = (s + 1) % sectors
            faces.append([row0 + s, row0 + nxt, row1 + nxt])
            faces.append([row0 + s, row1 + nxt, row1 + s])
    out = shading.recompute_normals(kata.Geometry.polygons(verts, faces))
    assert isinstance(out, kata.Geometry)
    return out


def test_zebra_shader_renders_striped_curvature_bands() -> None:
    sphere = _uv_sphere()
    clay = kata.render({"sphere": sphere}, [0, 0], look={"shader": "clay"}, size=(96, 96))
    zebra = kata.render({"sphere": sphere}, clay.camera, look={"shader": "zebra"}, size=(96, 96))

    assert not zebra.report.value["losses"]
    assert not zebra.report.value["missing"]
    _same_measurements(clay, zebra)

    hit_mask = zebra.images["id"].pixels[:, :, 0] >= 0
    assert int(hit_mask.sum()) > 500
    luma = zebra.images["color"].pixels[hit_mask, :3].mean(axis=1)
    assert float(luma.min()) < 80.0
    assert float(luma.max()) > 200.0
    assert float(luma.std()) > 40.0


def test_vertex_color_and_hybrid_overlay_render_from_python() -> None:
    mat = kata.Data({"open_pbr": {"base_color": [1.0, 1.0, 1.0]}, "kata_toon": {"shade_color": [0.2, 0.2, 0.2]}})
    point_colored = _quad(material="material/m").replace(
        point={"color": np.tile([[1.0, 0.2, 0.0]], (4, 1)).astype(np.float32)}
    )
    corner_colored = _quad(material="material/m").replace(
        corner={"color": np.tile([[0.0, 0.9, 0.2, 1.0]], (4, 1)).astype(np.float32)}
    )
    pic_pt = kata.render({"panel": point_colored, "material/m": mat}, [0, 0], look={"shader": "hybrid"}, size=(32, 32))
    pic_cn = kata.render({"panel": corner_colored, "material/m": mat}, [0, 0], look={"shader": "hybrid"}, size=(32, 32))
    rgb_pt = _center(pic_pt)
    rgb_cn = _center(pic_cn)
    assert int(rgb_pt[0]) > 200
    assert int(rgb_pt[2]) < 15
    assert int(rgb_cn[1]) > 180
    assert int(rgb_cn[0]) < 15

    # Columns of the same name on other elements leave the corner colors as they are.
    shared = corner_colored.replace(
        point={"color": point_colored.point["color"]}, face={"color": np.zeros((1, 4), dtype=np.float32)}
    )
    pic_shared = kata.render({"panel": shared, "material/m": mat}, [0, 0], look={"shader": "hybrid"}, size=(32, 32))
    np.testing.assert_array_equal(_center(pic_shared), rgb_cn)

    # Built-in hybrid opt-in stencil overlay blends occluded geometry over occluder.
    front_q = _quad(material="material/front").replace(
        point={"position": np.array([[0, 0, 0.2], [1, 0, 0.2], [1, 1, 0.2], [0, 1, 0.2]], dtype=np.float32)}
    )
    back_q = _quad(material="material/back")
    front_mat = kata.Data(
        {
            "open_pbr": {"base_color": [0.0, 0.0, 1.0]},
            "kata_toon": {"shade_color": [0.0, 0.0, 1.0]},
            "draw": {"stencil": {"ref": 1, "write_mask": 1, "pass_op": "replace"}},
        }
    )
    back_mat = kata.Data(
        {
            "open_pbr": {"base_color": [1.0, 0.0, 0.0], "geometry_opacity": 0.5},
            "kata_toon": {"shade_color": [1.0, 0.0, 0.0]},
            "draw": {
                "alpha_mode": "opaque",
                "stencil": {
                    "passes": {
                        "overlay": {"enabled": True, "ref": 1, "read_mask": 1, "write_mask": 0, "compare": "equal"}
                    }
                },
            },
        }
    )
    pic_ov = kata.render(
        {"front": front_q, "back": back_q, "material/front": front_mat, "material/back": back_mat},
        [0, 0],
        look={"shader": "hybrid"},
        size=(32, 32),
    )
    rgb_ov = _center(pic_ov)
    assert int(rgb_ov[0]) > 120
    assert int(rgb_ov[2]) > 120


def test_stencil_pass_opacity_blends_the_overlay_over_a_masked_background() -> None:
    # A wide red panel behind a narrow blue one, whose stencil mark lets the red show through.
    front = _quad((0.0, 0.2), material="material/front")
    back = _quad(material="material/back").replace(
        point={"position": np.array([[-1.5, -0.5, 0], [1.5, -0.5, 0], [1.5, 0.5, 0], [-1.5, 0.5, 0]], dtype=np.float32)}
    )
    mark = {"stencil": {"ref": 1, "write_mask": 1, "pass_op": "replace"}}
    cam = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0, "aspect": 2.0}

    def picture(**settings: float) -> tuple[np.ndarray, np.ndarray]:
        overlay = {"ref": 1, "read_mask": 1, "write_mask": 0, "compare": "equal", **settings}
        values = {
            "front": front,
            "back": back,
            "material/front": shading.material_set(open_pbr={"base_color": [0.0, 0.0, 0.5]}, draw=mark),
            "material/back": shading.material_set(
                open_pbr={"base_color": [0.5, 0.0, 0.0]}, draw={"stencil": {"passes": {"overlay": overlay}}}
            ),
        }
        look = {"shader": "hybrid", "msaa": False}
        shown = kata.render(values, cam, look=look, size=(64, 32)).images["color"].pixels[16, :, :3] / 255.0
        linear = srgb_to_linear(shown)
        return linear[32], linear[4]

    over_full, beside_full = picture()
    over_none, beside_none = picture(opacity=0.0)
    over_half, beside_half = picture(opacity=0.5)
    assert over_full[0] > over_full[2] + 0.2
    assert over_none[2] > over_none[0] + 0.2
    np.testing.assert_allclose(over_half, (over_full + over_none) / 2, atol=5e-3)
    np.testing.assert_array_equal(beside_half, beside_full)
    np.testing.assert_array_equal(beside_none, beside_full)


def _curve_polyline(
    *,
    with_width: bool = True,
    width: float = 0.14,
    z: float = 0.0,
) -> kata.Geometry:
    point: dict[str, np.ndarray] = {
        "id": np.array([501, 502, 503], dtype=np.uint64),
        "position": np.array([[0.0, -0.5, z], [0.0, 0.0, z], [0.0, 0.5, z]], dtype=np.float32),
        "curve_u": np.array([0.0, 0.5, 1.0], dtype=np.float32),
        "curve_group": np.array([0, 0, 1], dtype=np.int32),
    }
    if with_width:
        point["curve_width"] = np.full(3, width, dtype=np.float32)
    return kata.Geometry(
        point=point,
        edge={
            "point": np.array([[0, 1], [1, 2]], dtype=np.uint32),
            "curve_structure": np.array([10, 20], dtype=np.int32),
        },
    )


def test_faceless_edge_curve_ribbon_preview_pick_and_invariance() -> None:
    # Standalone faceless curve with no face table at all (must never raise KeyError: 'size').
    curves = _curve_polyline(with_width=True, width=0.14)
    cam = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.2}
    clay = kata.render({"guides/strand": curves}, cam, look={"shader": "clay"}, size=(64, 64))
    assert list(clay.shown) == ["guides/strand"]
    assert not any("curve_width" in d for d in clay.report.value["defaults"])

    # Pick on lower edge (points 501-502) and upper edge (points 502-503): face is None, depth & position accurate.
    hit_lo = clay.pick(32, 46)
    hit_hi = clay.pick(32, 18)
    assert hit_lo is not None
    assert hit_hi is not None
    assert hit_lo["slot"] == "guides/strand"
    assert hit_lo["face"] is None
    assert hit_lo["points"] == [501, 502]
    assert hit_lo["depth"] == pytest.approx(2.0, abs=1e-3)
    assert hit_lo["position"][2] == pytest.approx(0.0, abs=1e-3)
    assert hit_hi["face"] is None
    assert hit_hi["points"] == [502, 503]

    # Measurement channels and pick results are invariant to shader, lighting, and present post-processing.
    custom_lighting = {
        "lights": [{"frame": "camera", "direction": [0.9, -0.3, 0.3], "color": [0.8, 0.9, 1.0], "intensity": 1.4}],
        "ambient": {"color": [0.1, 0.2, 0.3], "intensity": 0.4},
        "time": 0.0,
        "seed": 0,
    }
    styled = kata.render(
        {"guides/strand": curves},
        clay.camera,
        look={
            "shader": "hybrid",
            "lighting": custom_lighting,
            "present": {"exposure": 0.6, "tint": [1.0, 0.85, 0.7]},
        },
        size=(64, 64),
    )
    for channel in ("id", "depth", "normal", "position"):
        assert np.array_equal(clay.images[channel].pixels, styled.images[channel].pixels, equal_nan=True), channel
    assert styled.pick(32, 46) == hit_lo
    assert styled.pick(32, 18) == hit_hi

    # Curve-only auto-framing works even on a strictly vertical curve without curve_width, recording default width.
    default_curves = kata.Geometry(
        point={
            "id": np.array([601, 602], dtype=np.uint64),
            "position": np.array([[0.0, -0.05, 0.0], [0.0, 0.05, 0.0]], dtype=np.float32),
        },
        edge={"point": np.array([[0, 1]], dtype=np.uint32)},
    )
    auto = kata.render({"guides/auto": default_curves}, size=(48, 48))
    assert list(auto.shown) == ["guides/auto"]
    assert any("curve_width" in d for d in auto.report.value["defaults"])
    assert bool(np.any(auto.images["id"].pixels[:, :, 0] >= 0))

    # Mixed mesh + faceless curve + truly empty geometry: curves & mesh render, empty slot recorded in warnings.
    mixed = kata.render(
        {
            "part/back": _quad((0.0, -0.2), ids=(10, 100)),
            "guides/front": _curve_polyline(with_width=True, width=0.14, z=0.2),
            "part/empty": kata.Geometry(),
        },
        cam,
        look={"shader": "clay"},
        size=(64, 64),
    )
    assert set(mixed.shown) == {"part/back", "guides/front"}
    assert any("part/empty" in w for w in mixed.report.value["warnings"])
    front_hit = mixed.pick(32, 46)
    back_hit = mixed.pick(8, 32)
    assert front_hit is not None
    assert front_hit["slot"] == "guides/front"
    assert front_hit["face"] is None
    assert back_hit is not None
    assert back_hit["slot"] == "part/back"
    assert back_hit["face"] == 100

    # Scene with only truly empty geometry explains which slot was skipped.
    with pytest.raises(ValueError, match="part/empty"):
        kata.render({"part/empty": kata.Geometry()}, size=(32, 32))

    # P2-5: Empty point-cloud slots excluded by `only` or `hide` must not emit skipped-slot warnings.
    pt_cloud = kata.Geometry(
        point={"id": np.array([1, 2], dtype=np.uint64), "position": np.array([[0, 0, 0], [0, 1, 0]], dtype=np.float32)}
    )
    only_pic = kata.render(
        {"part/back": _quad((0.0, -0.2), ids=(10, 100)), "part/roots": pt_cloud},
        cam,
        look={"shader": "clay", "only": ["part/back"]},
        size=(48, 48),
    )
    assert not any("part/roots" in w for w in only_pic.report.value.get("warnings", ()))
    hide_pic = kata.render(
        {"part/back": _quad((0.0, -0.2), ids=(10, 100)), "part/roots": pt_cloud},
        cam,
        look={"shader": "clay", "hide": ["part/roots"]},
        size=(48, 48),
    )
    assert not any("part/roots" in w for w in hide_pic.report.value.get("warnings", ()))


def test_attribute_diagnostic_look_continuous_categorical_face_curve_and_errors() -> None:
    quad = _quad(ids=(10, 100)).replace(
        point={"ao": np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32)},
        face={"region/flag": np.array([True], dtype=bool)},
    )
    cam = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0}
    base = kata.render({"panel": quad}, cam, look={"shader": "clay"}, size=(48, 48))
    ao_pic = kata.render({"panel": quad}, cam, look={"shader": "attribute", "attribute": "ao"}, size=(48, 48))

    # Continuous Viridis colormap: left edge (ao=0) is dark purple, right edge (ao=1) is bright yellow.
    left_px = ao_pic.images["color"].pixels[24, 2]
    right_px = ao_pic.images["color"].pixels[24, 46]
    assert int(right_px[0]) > 220
    assert int(right_px[1]) > 200
    assert int(right_px[2]) < 60
    assert int(left_px[0]) < 100
    assert int(left_px[1]) < 60
    assert int(left_px[2]) > 60
    assert any("viridis" in d for d in ao_pic.report.value["defaults"])
    assert ao_pic.look.value["attribute"] == "ao"
    # Round-trip look produces identical color.
    ao_again = kata.render({"panel": quad}, ao_pic.camera, look=ao_pic.look, size=(48, 48))
    assert np.array_equal(ao_again.images["color"].pixels, ao_pic.images["color"].pixels)

    # Measurement channels stay bit-for-bit identical between clay and attribute look (point and face columns).
    for channel in ("id", "depth", "normal", "position"):
        assert np.array_equal(base.images[channel].pixels, ao_pic.images[channel].pixels, equal_nan=True), channel

    # Per-face categorical attribute on a two-face mesh without altering measurements.
    two_tri = kata.Geometry.polygons(
        [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]],
        [[0, 1, 2], [0, 2, 3]],
    ).replace(face={"group_id": np.array([0, 1], dtype=np.int32)})
    two_base = kata.render({"m": two_tri}, cam, look={"shader": "clay"}, size=(48, 48))
    two_attr = kata.render({"m": two_tri}, cam, look={"shader": "attribute", "attribute": "group_id"}, size=(48, 48))
    for channel in ("id", "depth", "normal", "position"):
        assert np.array_equal(two_base.images[channel].pixels, two_attr.images[channel].pixels, equal_nan=True), channel
    assert not np.array_equal(two_attr.images["color"].pixels[36, 36], two_attr.images["color"].pixels[12, 12])

    # Faceless edge-curve point and edge attributes (curve_u, curve_group, curve_structure).
    curves = _curve_polyline(with_width=True, width=0.16)
    c_cam = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.2}
    c_u = kata.render({"g": curves}, c_cam, look={"shader": "attribute", "attribute": "curve_u"}, size=(48, 48))
    assert not np.array_equal(c_u.images["color"].pixels[38, 24], c_u.images["color"].pixels[10, 24])
    c_struct = kata.render(
        {"g": curves}, c_cam, look={"shader": "attribute", "attribute": "curve_structure"}, size=(48, 48)
    )
    assert not np.array_equal(c_struct.images["color"].pixels[38, 24], c_struct.images["color"].pixels[10, 24])

    # Validation errors: missing attribute name, attribute without attribute shader, unknown column, non-scalar column.
    with pytest.raises(ValueError, match="requires look\\['attribute'\\]"):
        kata.render({"panel": quad}, cam, look={"shader": "attribute"}, size=(32, 32))
    with pytest.raises(ValueError, match="shader"):
        kata.render({"panel": quad}, cam, look={"shader": "clay", "attribute": "ao"}, size=(32, 32))
    with pytest.raises(ValueError, match="not found"):
        kata.render({"panel": quad}, cam, look={"shader": "attribute", "attribute": "no_such_col"}, size=(32, 32))
    with pytest.raises(ValueError, match="1D scalar"):
        kata.render({"panel": quad}, cam, look={"shader": "attribute", "attribute": "position"}, size=(32, 32))

    # High-bit uint64 stable IDs (>= 2**63) never wrap negative into dark gray and produce distinct colors.
    high_id_mesh = kata.Geometry.polygons(
        [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]],
        [[0, 1, 2], [0, 2, 3]],
        face_ids=np.array([np.uint64((1 << 63) + 1), np.uint64((1 << 63) + 2)], dtype=np.uint64),
    ).replace(face={"high_id": np.array([np.uint64((1 << 63) + 1), np.uint64((1 << 63) + 2)], dtype=np.uint64)})
    high_pic = kata.render(
        {"m": high_id_mesh}, cam, look={"shader": "attribute", "attribute": "high_id"}, size=(48, 48)
    )
    px_a = high_pic.images["color"].pixels[36, 36, :3]
    px_b = high_pic.images["color"].pixels[12, 12, :3]
    assert not np.array_equal(px_a, px_b)
    # Neither face is painted neutral dark gray (r == g == b ~ 118).
    assert int(px_a.max()) - int(px_a.min()) > 30
    assert int(px_b.max()) - int(px_b.min()) > 30

    # Topology column corner["point"] is excluded from available scalar columns and raises actionable ValueError.
    with pytest.raises(ValueError, match="not found") as exc_point:
        kata.render({"panel": quad}, cam, look={"shader": "attribute", "attribute": "point"}, size=(32, 32))
    assert "point" not in str(exc_point.value).split("available scalar columns:")[-1]

    # Unknown `only` pattern with attribute look defers to kata-view's canonical part-matching error.
    with pytest.raises(ValueError, match="matches no part"):
        kata.render(
            {"panel": quad},
            cam,
            look={"shader": "attribute", "attribute": "ao", "only": ["nonexistent"]},
            size=(32, 32),
        )
    # One name needs no list.
    with pytest.raises(ValueError, match='"nothing" matches no part'):
        kata.render(
            {"panel": quad},
            cam,
            look={"shader": "attribute", "attribute": "ao", "only": "nothing"},
            size=(32, 32),
        )


def test_attribute_diverging_colormap_and_fixed_range() -> None:
    # Three-column quad strip with values -2.0 (left), 0.0 (center), +2.0 (right).
    pts = np.array(
        [
            [-1.5, -0.5, 0.0],
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [1.5, -0.5, 0.0],
            [-1.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
            [0.5, 0.5, 0.0],
            [1.5, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    faces = [0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6]
    strip = kata.Geometry.polygons(pts, faces, 4).replace(
        face={"signed_val": np.array([-2.0, 0.0, 2.0], dtype=np.float32)}
    )
    cam = {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0, "aspect": 3.0}

    div = kata.render(
        {"strip": strip},
        cam,
        look={"shader": "attribute", "attribute": "signed_val", "colormap": "diverging", "range": [-2.0, 2.0]},
        size=(96, 32),
    )
    left = div.images["color"].pixels[16, 16, :3]
    mid = div.images["color"].pixels[16, 48, :3]
    right = div.images["color"].pixels[16, 80, :3]
    # Negative = blue, zero = pure neutral white, positive = red.
    assert int(left[2]) > int(left[0]) + 80
    assert bool(np.all(mid >= 253))
    assert int(right[0]) > int(right[2]) + 80
    assert div.look.value["colormap"] == "diverging"
    assert div.look.value["range"] == (-2.0, 2.0)

    # Round-trip look produces identical pixels.
    div_again = kata.render({"strip": strip}, div.camera, look=div.look, size=(96, 32))
    assert np.array_equal(div_again.images["color"].pixels, div.images["color"].pixels)

    # Auto-range with diverging centers symmetrically around zero so 0.0 stays pure white even for asymmetric data.
    asym = strip.replace(face={"signed_val": np.array([-1.0, 0.0, 4.0], dtype=np.float32)})
    asym_pic = kata.render(
        {"strip": asym},
        cam,
        look={"shader": "attribute", "attribute": "signed_val", "colormap": "diverging"},
        size=(96, 32),
    )
    asym_mid = asym_pic.images["color"].pixels[16, 48, :3]
    assert bool(np.all(asym_mid >= 253))
    assert any("diverging" in d and "[-4, 4]" in d for d in asym_pic.report.value["defaults"])

    # Fixed range keeps color mapping identical across two meshes with different scalar extents.
    mesh_a = _quad().replace(face={"val": np.array([1.0], dtype=np.float32)})
    mesh_b = _quad().replace(point={"val": np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)})
    mesh_c = _quad().replace(face={"val": np.array([5.0], dtype=np.float32)})
    q_cam = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0}
    fixed_look = {"shader": "attribute", "attribute": "val", "colormap": "diverging", "range": [-4.0, 4.0]}
    pic_a = kata.render({"a": mesh_a}, q_cam, look=fixed_look, size=(32, 32))
    pic_b = kata.render({"b": mesh_b}, q_cam, look=fixed_look, size=(32, 32))
    pic_c = kata.render({"c": mesh_c}, q_cam, look=fixed_look, size=(32, 32))
    assert np.array_equal(_center(pic_a), _center(pic_b))
    assert (int(_center(pic_c)[0]) - int(_center(pic_c)[2])) > (int(_center(pic_a)[0]) - int(_center(pic_a)[2])) + 40


def test_attribute_diverging_asymmetric_and_single_sign_ranges() -> None:
    pts = np.array(
        [
            [-1.5, -0.5, 0.0],
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [1.5, -0.5, 0.0],
            [-1.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
            [0.5, 0.5, 0.0],
            [1.5, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    strip = kata.Geometry.polygons(pts, [0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6], 4)
    cam = {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0, "aspect": 3.0}

    # Asymmetric range anchors 0.0 at pure white (TwoSlopeNorm), and 1D numpy ndarray range is accepted.
    asym_range = strip.replace(face={"signed_val": np.array([-1.0, 0.0, 5.0], dtype=np.float32)})
    asym_r_pic = kata.render(
        {"strip": asym_range},
        cam,
        look={
            "shader": "attribute",
            "attribute": "signed_val",
            "colormap": "diverging",
            "range": np.array([-1.0, 5.0], dtype=np.float32),
        },
        size=(96, 32),
    )
    assert int(asym_r_pic.images["color"].pixels[16, 16, 2]) > int(asym_r_pic.images["color"].pixels[16, 16, 0]) + 80
    assert bool(np.all(asym_r_pic.images["color"].pixels[16, 48, :3] >= 253))
    assert int(asym_r_pic.images["color"].pixels[16, 80, 0]) > int(asym_r_pic.images["color"].pixels[16, 80, 2]) + 80

    # Single-sign ranges stay on their sign half (non-negative -> white..red, non-positive -> blue..white).
    pos_only = strip.replace(face={"signed_val": np.array([1.0, 3.0, 5.0], dtype=np.float32)})
    pos_pic = kata.render(
        {"strip": pos_only},
        cam,
        look={"shader": "attribute", "attribute": "signed_val", "colormap": "diverging", "range": [1.0, 5.0]},
        size=(96, 32),
    )
    assert bool(np.all(pos_pic.images["color"].pixels[16, 16, :3] >= 253))
    assert int(pos_pic.images["color"].pixels[16, 80, 0]) > int(pos_pic.images["color"].pixels[16, 80, 2]) + 80

    neg_only = strip.replace(face={"signed_val": np.array([-5.0, -3.0, -1.0], dtype=np.float32)})
    neg_pic = kata.render(
        {"strip": neg_only},
        cam,
        look={"shader": "attribute", "attribute": "signed_val", "colormap": "diverging", "range": [-5.0, -1.0]},
        size=(96, 32),
    )
    assert int(neg_pic.images["color"].pixels[16, 16, 2]) > int(neg_pic.images["color"].pixels[16, 16, 0]) + 80
    assert bool(np.all(neg_pic.images["color"].pixels[16, 80, :3] >= 253))


def test_curvature_heatmap_and_attribute_colormap_errors() -> None:
    # End-to-end curvature heatmap on a fixed symmetric range: convex sphere renders red, inverted renders blue.
    sphere = _uv_sphere()
    convex_curv, _ = surface.curvature(sphere)
    inv_corners = sphere.corner["point"].reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
    concave_curv, _ = surface.curvature(sphere.replace(corner={"point": inv_corners}))
    curv_look = {"shader": "attribute", "attribute": "mean_curvature", "colormap": "diverging", "range": [-4.0, 4.0]}
    convex_pic = kata.render({"s": convex_curv}, [0, 0], look=curv_look, size=(48, 48))
    concave_pic = kata.render({"s": concave_curv}, convex_pic.camera, look=curv_look, size=(48, 48))
    convex_px = _center(convex_pic)
    concave_px = _center(concave_pic)
    assert int(convex_px[0]) > int(convex_px[2]) + 40
    assert int(concave_px[2]) > int(concave_px[0]) + 40

    # Validation errors.
    q_cam = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0}
    quad = _quad().replace(face={"signed_val": np.array([0.0], dtype=np.float32), "grp": np.array([1], dtype=np.int32)})
    with pytest.raises(ValueError, match="unknown look\\['colormap'\\]"):
        kata.render({"q": quad}, q_cam, look={"shader": "attribute", "attribute": "signed_val", "colormap": "bogus"})
    with pytest.raises(ValueError, match="lo < hi"):
        kata.render({"q": quad}, q_cam, look={"shader": "attribute", "attribute": "signed_val", "range": [2.0, -2.0]})
    with pytest.raises(ValueError, match="2-element"):
        kata.render({"q": quad}, q_cam, look={"shader": "attribute", "attribute": "signed_val", "range": [1.0]})
    with pytest.raises(TypeError, match="not booleans"):
        kata.render({"q": quad}, q_cam, look={"shader": "attribute", "attribute": "signed_val", "range": [False, True]})
    with pytest.raises(ValueError, match="shader"):
        kata.render({"q": quad}, q_cam, look={"shader": "clay", "colormap": "diverging"})
    with pytest.raises(ValueError, match="shader"):
        kata.render({"q": quad}, q_cam, look={"shader": "clay", "range": [-1.0, 1.0]})
    with pytest.raises(ValueError, match="continuous float"):
        kata.render({"q": quad}, q_cam, look={"shader": "attribute", "attribute": "grp", "colormap": "diverging"})


def test_matcap_shader_renders_glossy_view_space_studio_shading() -> None:
    sphere = _uv_sphere()
    clay = kata.render({"sphere": sphere}, [0, 0], look={"shader": "clay"}, size=(96, 96))
    matcap = kata.render({"sphere": sphere}, clay.camera, look={"shader": "matcap"}, size=(96, 96))

    assert not matcap.report.value["losses"]
    assert not matcap.report.value["missing"]
    assert matcap.look.value["shader"] == "matcap"
    _same_measurements(clay, matcap)

    hit_mask = matcap.images["id"].pixels[:, :, 0] >= 0
    assert int(hit_mask.sum()) > 500
    luma = matcap.images["color"].pixels[hit_mask, :3].mean(axis=1)
    assert float(luma.min()) < 110.0
    assert float(luma.max()) > 200.0
    assert float(luma.std()) > 30.0

    # View-space MatCap is invariant to scene directional lights.
    alt_light = {
        "lights": [{"frame": "camera", "direction": [0.0, -1.0, 0.0], "color": [1.0, 0.2, 0.2], "intensity": 3.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    matcap_alt = kata.render(
        {"sphere": sphere}, clay.camera, look={"shader": "matcap", "lighting": alt_light}, size=(96, 96)
    )
    assert np.array_equal(matcap.images["color"].pixels, matcap_alt.images["color"].pixels)


def test_hybrid_normal_map_opengl_green_up_and_vertex_tangent_tbn() -> None:
    # OpenGL/glTF +G normal map ([128, 220, 220]) tilts normals toward +Y (up): must be bright under top light
    # and dark under bottom light for both derivative TBN (no vertex tangent) and MikkTSpace vertex tangent.
    nrm_img = kata.Image(np.full((8, 8, 4), [128, 220, 220, 255], dtype=np.uint8), "linear")
    mat = kata.Data(
        {
            "open_pbr": {
                "base_color": [1.0, 1.0, 1.0],
                "specular_roughness": 1.0,
                "geometry_normal": {"image": "image/nrm", "scale": 1.0},
            }
        }
    )
    cam = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0}
    top_light = {
        "lights": [{"frame": "camera", "direction": [0.0, 1.0, 0.1], "color": [1.0, 1.0, 1.0], "intensity": 2.5}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    bot_light = {
        "lights": [{"frame": "camera", "direction": [0.0, -1.0, 0.1], "color": [1.0, 1.0, 1.0], "intensity": 2.5}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }

    quad_no_tan = _quad(material="material/nrm", with_uv=True)
    quad_with_tan = quad_no_tan.replace(corner={"tangent": np.tile([[1.0, 0.0, 0.0, 1.0]], (4, 1)).astype(np.float32)})

    top_lums: list[float] = []
    for geom in (quad_no_tan, quad_with_tan):
        vals = {"panel": geom, "material/nrm": mat, "image/nrm": nrm_img}
        pic_top = kata.render(vals, cam, look={"shader": "pbr", "lighting": top_light}, size=(32, 32))
        pic_bot = kata.render(vals, cam, look={"shader": "pbr", "lighting": bot_light}, size=(32, 32))
        top_lum = float(pic_top.images["color"].pixels[16, 16, :3].mean())
        bot_lum = float(pic_bot.images["color"].pixels[16, 16, :3].mean())
        assert top_lum > 100.0
        assert top_lum > bot_lum * 3.0
        top_lums.append(top_lum)
    assert abs(top_lums[0] - top_lums[1]) <= 2.0


def test_a_picture_with_parallax_moves_in_the_middle_as_the_view_turns_and_stays_at_its_edge() -> None:
    rows, columns = np.indices((128, 128)) - 63.5
    out = np.hypot(rows, columns)
    iris = np.full((128, 128, 3), 255, dtype=np.uint8)
    iris[out < 60] = [0, 255, 0]
    iris[out < 14] = [255, 0, 0]
    values: dict[str, Any] = {"panel": _quad(material="material/iris", with_uv=True), "image/iris": kata.Image(iris)}

    def material(parallax: dict[str, Any]) -> kata.Data:
        return kata.Data({"open_pbr": {"base_color": {"image": "image/iris"}}, "kata_toon": {"parallax": parallax}})

    def places(depth: object, azimuth: float, height: object = None) -> np.ndarray[Any, Any]:
        """Where on the quad the dot in the middle and the edge of the disc show, left and right."""
        parallax = {"depth": depth} | ({"height": height} if height is not None else {})
        camera = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=azimuth, height_m=1.1)
        shown = values | {"material/iris": material(parallax), "image/height": height_map}
        pixels = kata.render(shown, camera, look={"shader": "hybrid"}, size=(256, 256)).images["color"].pixels[128]
        red, green, blue = (pixels[:, channel].astype(int) for channel in range(3))
        dot = np.flatnonzero((red > 2 * green) & (red > 2 * blue))
        disc = np.flatnonzero((green > 2 * blue) | (red > 2 * blue))
        across = 1.1 / 256 / np.cos(np.radians(azimuth))
        return np.asarray((np.array([dot.mean(), disc.min(), disc.max()]) - 127.5) * across)

    height_map = kata.Image(np.full((8, 8), 128, dtype=np.uint8), "linear")
    flat = places(0.0, 40)
    np.testing.assert_allclose(flat, places(0.0, 0), atol=0.012)
    np.testing.assert_allclose(places(0.2, 0), flat, atol=0.012)
    # What lies deep comes out from behind the near side of the edge: a fifth of the width times the slant.
    for azimuth in (40, -40):
        sunk = places(0.2, azimuth)
        assert sunk[0] == pytest.approx(np.sign(azimuth) * 0.2 * np.tan(np.radians(40)), abs=0.02)
        np.testing.assert_allclose(sunk[1:], flat[1:], atol=0.012)
    # Seen from above, what lies deep shows higher up, and lower from below.
    for elevation in (40, -40):
        shown = values | {"material/iris": material({"depth": 0.2})}
        camera = kata.orbit_camera([0.0, 0.0, 0.0], elevation_deg=elevation, height_m=1.1)
        column = kata.render(shown, camera, look={"shader": "hybrid"}, size=(256, 256)).images["color"].pixels[:, 128]
        red, green, blue = (column[:, channel].astype(int) for channel in range(3))
        dot = np.flatnonzero((red > 2 * green) & (red > 2 * blue)).mean()
        up = (127.5 - dot) * 1.1 / 256 / np.cos(np.radians(40))
        assert up == pytest.approx(np.sign(elevation) * 0.2 * np.tan(np.radians(40)), abs=0.02)
    # A height map takes the place of the bowl, here with all of it half as deep.
    whole = places(0.2, 40, {"image": "image/height"})
    assert whole[0] == pytest.approx(0.1 * np.tan(np.radians(40)), abs=0.012)


def test_parallax_alone_leaves_the_light_as_it_is() -> None:
    values = {"panel": _quad(material="material/iris", with_uv=True)}
    pbr = {"open_pbr": {"base_color": [0.3, 0.5, 0.8]}}
    camera = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=30, height_m=1.1)
    plain, sunk = (
        kata.render(values | {"material/iris": kata.Data(data)}, camera, look={"shader": "hybrid"}, size=(64, 64))
        for data in (pbr, pbr | {"kata_toon": {"parallax": {"depth": 0.2}}})
    )
    np.testing.assert_array_equal(sunk.images["color"].pixels, plain.images["color"].pixels)


def test_hybrid_double_sided_backface_anisotropy_and_transfer_flow_tangent() -> None:
    inv_s2 = float(1.0 / np.sqrt(2.0))
    mat = kata.Data(
        {
            "open_pbr": {"base_color": [1.0, 1.0, 1.0]},
            "kata_toon": {
                "specular_band": {
                    "strength": 1.0,
                    "width": 0.1,
                    "shift": 0.0,
                    "color": [1.0, 1.0, 1.0],
                    "sharpness": 0.9,
                }
            },
            "draw": {"double_sided": True},
        }
    )
    quad = _quad(material="material/hair", with_uv=True).replace(
        corner={
            "tangent": np.tile([[1.0, 0.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
            "flow": np.tile([[inv_s2, inv_s2]], (4, 1)).astype(np.float32),
        }
    )

    # Diagonal 45-deg world tangent T = (+X + +Y)/sqrt(2).
    # Front camera (+Z): camera (right, up, forward) = (+X, +Y, +Z), so cam dir [-1, 1, 0.5] -> world (-1, +1, +0.5)
    # (H perp to T -> bright) and [1, 1, 0.5] -> world (+1, +1, +0.5) (H aligned with T -> dark).
    # Back camera (-Z): camera (right, up, forward) = (-X, +Y, -Z), so cam dir [+1, 1, 0.5] -> world (-1, +1, -0.5)
    # (H perp to T -> bright) and [-1, 1, 0.5] -> world (+1, +1, -0.5) (H aligned with T -> dark).
    cam_front = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0}
    cam_back = {"position": [0.0, 0.0, -2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0}

    def render_aniso(geom: kata.Geometry, cam: dict[str, object], light_dir: list[float]) -> float:
        lighting = {
            "lights": [{"frame": "camera", "direction": light_dir, "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
            "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
            "time": 0.0,
            "seed": 0,
        }
        pic = kata.render(
            {"panel": geom, "material/hair": mat},
            cam,
            look={"shader": "debug.anisotropy", "lighting": lighting},
            size=(32, 32),
        )
        return float(pic.images["color"].pixels[16, 16, :3].mean())

    front_perp = render_aniso(quad, cam_front, [-1.0, 1.0, 0.2])
    front_par = render_aniso(quad, cam_front, [1.0, 1.0, 0.2])
    back_perp = render_aniso(quad, cam_back, [1.0, 1.0, 0.2])
    back_par = render_aniso(quad, cam_back, [-1.0, 1.0, 0.2])
    assert front_perp > 180.0
    assert front_par < 40.0
    assert back_perp > 180.0
    assert back_par < 40.0

    # transfer_proxy_normals with transfer_flow=True AND transfer_tangent=True must not double-rotate flow.
    base_quad = _quad(material="material/hair", with_uv=True)
    proxy = base_quad.replace(
        corner={
            "shading_normal": np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
            "tangent": np.tile([[0.0, 1.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
        }
    )
    both, _ = shading.transfer_proxy_normals(base_quad, proxy, transfer_flow=True, transfer_tangent=True)
    flow_only, _ = shading.transfer_proxy_normals(base_quad, proxy, transfer_flow=True, transfer_tangent=False)
    tan_only, _ = shading.transfer_proxy_normals(base_quad, proxy, transfer_flow=False, transfer_tangent=True)

    # Tangent is +Y: light along (+1, 0, 0.2) has H perpendicular to +Y (bright); (0, +1, 0.2) is aligned (dark).
    for geom in (both, flow_only, tan_only):
        assert render_aniso(geom, cam_front, [1.0, 0.0, 0.2]) > 180.0
        assert render_aniso(geom, cam_front, [0.0, 1.0, 0.2]) < 40.0


def test_polygroup_parts_lighting_material_independence_and_roundtrip() -> None:
    left = _quad(offset=(-0.6, 0.0), ids=(10, 100), material="material/red")
    right = _quad(offset=(0.6, 0.0), ids=(20, 200), material="material/red")
    mat = kata.Data(
        {
            "open_pbr": {"base_color": [1.0, 0.0, 0.0], "geometry_opacity": 0.9},
            "draw": {"double_sided": True, "alpha_mode": "mask", "alpha_cutoff": 0.5},
        }
    )
    cam = {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.6}
    values = {"part/a": left, "part/b": right, "material/red": mat}

    clay = kata.render(values, cam, look={"shader": "clay"}, size=(64, 48))
    poly = kata.render(values, cam, look={"shader": "polygroup"}, size=(64, 48))
    assert poly.look.value["shader"] == "polygroup"
    assert poly.look.value["group_by"] == "part"
    for channel in ("id", "depth", "normal", "position"):
        assert np.array_equal(clay.images[channel].pixels, poly.images[channel].pixels, equal_nan=True), channel

    # Round-trip look produces identical pixels.
    again = kata.render(values, poly.camera, look=poly.look, size=(64, 48))
    assert np.array_equal(again.images["color"].pixels, poly.images["color"].pixels)

    # Distinct pastel matte clay colors for the two parts, never clipped or dark muddy.
    px_left = poly.images["color"].pixels[24, 18, :3].astype(np.int32)
    px_right = poly.images["color"].pixels[24, 46, :3].astype(np.int32)
    assert np.linalg.norm(px_left - px_right) > 40.0
    for px in (px_left, px_right):
        assert int(px.min()) > 90
        assert int(px.max()) < 245

    # Hiding part/b preserves part/a's exact color.
    only_a = kata.render(values, cam, look={"shader": "polygroup", "hide": ["part/b"]}, size=(64, 48))
    assert np.array_equal(only_a.images["color"].pixels[24, 18, :3], poly.images["color"].pixels[24, 18, :3])

    # Alpha cutout below alpha_cutoff discards in both polygroup and clay identically to id/mask.
    cut_values = {
        **values,
        "material/red": kata.Data(
            {
                "open_pbr": {"base_color": [1.0, 0.0, 0.0], "geometry_opacity": 0.2},
                "draw": {"double_sided": True, "alpha_mode": "mask", "alpha_cutoff": 0.9},
            }
        ),
    }
    cut_poly = kata.render(cut_values, cam, look={"shader": "polygroup"}, size=(48, 48))
    cut_clay = kata.render(cut_values, cam, look={"shader": "clay"}, size=(48, 48))
    assert np.array_equal(cut_poly.images["id"].pixels, cut_clay.images["id"].pixels)
    assert bool((cut_poly.images["id"].pixels[..., 0] < 0).all())
    assert bool((cut_poly.images["color"].pixels == cut_poly.images["color"].pixels[0, 0]).all())
    assert bool((cut_clay.images["color"].pixels == cut_clay.images["color"].pixels[0, 0]).all())

    # Studio clay shading responds to surface normal orientation on curved geometry.
    sphere = _uv_sphere()
    s_poly = kata.render({"ball": sphere}, [0, 0], look={"shader": "polygroup"}, size=(64, 64))
    hit = s_poly.images["id"].pixels[:, :, 0] >= 0
    luma = s_poly.images["color"].pixels[hit, :3].mean(axis=1)
    assert float(luma.max() - luma.min()) > 45.0


def _polygroup_grid() -> kata.Geometry:
    pts = [
        [-1.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ]
    faces = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]]
    return kata.Geometry.polygons(pts, faces, 4).replace(
        face={
            "curve_index": np.array([-1, 0, 1, 25], dtype=np.int32),
            "high_id": np.array(
                [0, 1, np.uint64((1 << 63) + 1), np.uint64((1 << 63) + 2)],
                dtype=np.uint64,
            ),
            "region/a": np.array([False, True, True, False], dtype=bool),
            "region/b": np.array([False, False, True, True], dtype=bool),
        },
        point={"ao": np.linspace(0.0, 1.0, len(pts), dtype=np.float32)},
    )


def test_polygroup_attribute_and_regions() -> None:
    grid = _polygroup_grid()
    cam = {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 2.2}
    # Sample centres of the 4 quadrants: bottom-left (f0), bottom-right (f1), top-left (f2), top-right (f3).
    samples = [(48, 16), (48, 48), (16, 16), (16, 48)]

    # 1. Integer attribute with negative unassigned (-1 -> neutral matte gray) and ID >= 24 hash fallback.
    strand_pic = kata.render({"g": grid}, cam, look={"shader": "polygroup", "attribute": "curve_index"}, size=(64, 64))
    assert strand_pic.look.value["attribute"] == "curve_index"
    assert "group_by" not in strand_pic.look.value
    strand_px = [strand_pic.images["color"].pixels[y, x, :3].astype(np.int32) for y, x in samples]
    # Unassigned face (-1) renders neutral gray (low chroma spread r ~= g ~= b).
    assert int(strand_px[0].max() - strand_px[0].min()) <= 6
    # All four faces have distinct colors, and IDs 0, 1, 25 are low-saturation pastels (not neon, not dark).
    for i in range(4):
        for j in range(i + 1, 4):
            assert np.linalg.norm(strand_px[i] - strand_px[j]) > 20.0
    for px in strand_px[1:]:
        assert int(px.max() - px.min()) > 15
        assert int(px.min()) > 85

    # High-bit uint64 IDs retain full hue separation in polygroup hash fallback.
    high_pic = kata.render({"g": grid}, cam, look={"shader": "polygroup", "attribute": "high_id"}, size=(64, 64))
    high_a = high_pic.images["color"].pixels[16, 16, :3].astype(np.int32)
    high_b = high_pic.images["color"].pixels[16, 48, :3].astype(np.int32)
    assert np.linalg.norm(high_a - high_b) > 25.0

    # Round-trip with attribute look works without mutual-exclusion error.
    strand_again = kata.render({"g": grid}, strand_pic.camera, look=strand_pic.look, size=(64, 64))
    assert np.array_equal(strand_again.images["color"].pixels, strand_pic.images["color"].pixels)

    # 2. region/* boolean masks via group_by="regions" and attribute="region/*" produce identical images.
    reg_group = kata.render({"g": grid}, cam, look={"shader": "polygroup", "group_by": "regions"}, size=(64, 64))
    reg_glob = kata.render({"g": grid}, cam, look={"shader": "polygroup", "attribute": "region/*"}, size=(64, 64))
    assert np.array_equal(reg_group.images["color"].pixels, reg_glob.images["color"].pixels)
    reg_px = [reg_group.images["color"].pixels[y, x, :3].astype(np.int32) for y, x in samples]
    # Face 0 (no region) is neutral gray; faces 1 ({a}), 2 ({a, b}), 3 ({b}) are three distinct pastel hues.
    assert int(reg_px[0].max() - reg_px[0].min()) <= 6
    for i in range(4):
        for j in range(i + 1, 4):
            assert np.linalg.norm(reg_px[i] - reg_px[j]) > 20.0

    # Unlit attribute shader also supports region/* globs.
    unlit_reg = kata.render({"g": grid}, cam, look={"shader": "attribute", "attribute": "region/*"}, size=(64, 64))
    assert not np.array_equal(unlit_reg.images["color"].pixels, reg_group.images["color"].pixels)
    assert not np.array_equal(
        unlit_reg.images["color"].pixels[48, 48, :3], unlit_reg.images["color"].pixels[16, 16, :3]
    )

    # Shared region name across two parts receives the exact same color; missing region slot gets neutral gray + warn.
    other = _quad(offset=(2.0, 0.0), ids=(40, 400)).replace(face={"region/a": np.array([True], dtype=bool)})
    plain = _quad(offset=(-2.0, 0.0), ids=(50, 500))
    wide_cam = {"position": [0.0, 0.0, 6.0], "look_at": [0.0, 0.0, 0.0], "height": 4.0}
    multi_reg = kata.render(
        {"g": grid, "other": other, "plain": plain},
        wide_cam,
        look={"shader": "polygroup", "group_by": "regions"},
        size=(96, 48),
    )
    assert any("plain" in w for w in multi_reg.report.value["warnings"])
    # Continuous float column works with shaded polygroup too.
    ao_poly = kata.render({"g": grid}, cam, look={"shader": "polygroup", "attribute": "ao"}, size=(48, 48))
    assert not np.array_equal(ao_poly.images["color"].pixels[40, 8, :3], ao_poly.images["color"].pixels[8, 40, :3])


def test_polygroup_components_curves_and_errors() -> None:
    grid = _polygroup_grid()
    cam = {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 2.2}

    # Connected components split topological islands without splitting across UV seams.
    islands = kata.Geometry.polygons(
        [
            [-0.9, -0.4, 0.0],
            [-0.1, -0.4, 0.0],
            [-0.1, 0.4, 0.0],
            [-0.9, 0.4, 0.0],
            [0.1, -0.4, 0.0],
            [0.9, -0.4, 0.0],
            [0.9, 0.4, 0.0],
            [0.1, 0.4, 0.0],
        ],
        [[0, 1, 2, 3], [4, 5, 6, 7]],
        4,
    ).replace(corner={"uv": np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0], [1, 1], [0, 1]], np.float32)})
    comp_pic = kata.render({"m": islands}, cam, look={"shader": "polygroup", "group_by": "component"}, size=(64, 48))
    assert any("2 component(s)" in d for d in comp_pic.report.value["defaults"])
    assert not np.array_equal(comp_pic.images["color"].pixels[24, 16, :3], comp_pic.images["color"].pixels[24, 48, :3])

    # Faceless curves support polygroup by component and edge["region/*"].
    two_curves = kata.Geometry(
        point={
            "id": np.array([1, 2, 3, 4], dtype=np.uint64),
            "position": np.array(
                [[-0.4, -0.4, 0.0], [-0.4, 0.4, 0.0], [0.4, -0.4, 0.0], [0.4, 0.4, 0.0]], dtype=np.float32
            ),
            "curve_width": np.full(4, 0.18, dtype=np.float32),
        },
        edge={
            "point": np.array([[0, 1], [2, 3]], dtype=np.uint32),
            "region/left": np.array([True, False], dtype=bool),
            "region/right": np.array([False, True], dtype=bool),
        },
    )
    c_comp = kata.render({"c": two_curves}, cam, look={"shader": "polygroup", "group_by": "component"}, size=(64, 48))
    c_reg = kata.render({"c": two_curves}, cam, look={"shader": "polygroup", "group_by": "regions"}, size=(64, 48))
    for pic in (c_comp, c_reg):
        assert not np.array_equal(pic.images["color"].pixels[24, 24, :3], pic.images["color"].pixels[24, 40, :3])

    # Validation errors.
    with pytest.raises(ValueError, match="mutually exclusive"):
        kata.render({"g": grid}, cam, look={"shader": "polygroup", "attribute": "curve_index", "group_by": "part"})
    with pytest.raises(ValueError, match="unknown look\\['group_by'\\]"):
        kata.render({"g": grid}, cam, look={"shader": "polygroup", "group_by": "bogus"})
    with pytest.raises(ValueError, match="polygroup"):
        kata.render({"g": grid}, cam, look={"shader": "clay", "group_by": "part"})
    with pytest.raises(ValueError, match="polygroup"):
        kata.render({"g": grid}, cam, look={"shader": "attribute", "attribute": "ao", "group_by": "part"})
    with pytest.raises(ValueError, match="no boolean mask columns matching"):
        kata.render({"g": grid}, cam, look={"shader": "polygroup", "attribute": "region/missing*"})
    with pytest.raises(ValueError, match="non-boolean column"):
        kata.render({"g": grid}, cam, look={"shader": "polygroup", "attribute": "curve_*"})
    with pytest.raises(ValueError, match="matches no part"):
        kata.render({"g": grid}, cam, look={"shader": "polygroup", "only": ["nonexistent"]})


def test_polygroup_preserves_vertex_alpha_zero_normals_and_edge_cases() -> None:
    from kata.view.colorize import _discrete_rgba  # noqa: PLC0415

    cam = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.2}

    # 1. Vertex alpha < alpha_cutoff stays discarded in geometry picking across all polygroup/attribute modes.
    masked_mat = kata.Data({"draw": {"alpha_mode": "mask", "alpha_cutoff": 0.5, "double_sided": True}})
    masked_quad = _quad(material="material/m").replace(
        point={
            "color": np.tile([[0.8, 0.8, 0.8, 0.1]], (4, 1)).astype(np.float32),
            "pt_group": np.array([0, 0, 1, 1], dtype=np.int32),
        },
        face={"group": np.array([2], dtype=np.int32), "region/a": np.array([True], dtype=bool)},
    )
    vals = {"panel": masked_quad, "material/m": masked_mat}
    clay = kata.render(vals, cam, look={"shader": "clay"}, size=(32, 32))
    assert int(clay.images["id"].pixels[16, 16, 0]) == -1
    for look in (
        {"shader": "polygroup"},
        {"shader": "polygroup", "group_by": "regions"},
        {"shader": "polygroup", "group_by": "component"},
        {"shader": "polygroup", "attribute": "group"},
        {"shader": "polygroup", "attribute": "pt_group"},
        {"shader": "attribute", "attribute": "group"},
    ):
        pic = kata.render(vals, cam, look=look, size=(32, 32))
        _same_measurements(clay, pic)

    # Faceless curves also preserve vertex alpha in geometry picking under edge_colors overrides.
    masked_curve = _curve_polyline(with_width=True, width=0.2).replace(
        point={"color": np.tile([[1.0, 1.0, 1.0, 0.1]], (3, 1)).astype(np.float32)},
        edge={"region/a": np.array([True, False], dtype=bool)},
        whole={"materials": ["material/m"]},
    )
    c_vals = {"c": masked_curve, "material/m": masked_mat}
    c_clay = kata.render(c_vals, cam, look={"shader": "clay"}, size=(32, 32))
    for look in (
        {"shader": "polygroup"},
        {"shader": "polygroup", "group_by": "component"},
        {"shader": "polygroup", "group_by": "regions"},
    ):
        _same_measurements(c_clay, kata.render(c_vals, cam, look=look, size=(32, 32)))

    # 2. Zero/degenerate normals remain finite and non-black in polygroup (never NaN).
    zero_norm_quad = _quad().replace(corner={"normal": np.zeros((4, 3), dtype=np.float32)})
    z_clay = kata.render({"q": zero_norm_quad}, cam, look={"shader": "clay"}, size=(32, 32))
    z_poly = kata.render({"q": zero_norm_quad}, cam, look={"shader": "polygroup"}, size=(32, 32))
    assert int(z_clay.images["color"].pixels[16, 16, :3].max()) > 90
    assert int(z_poly.images["color"].pixels[16, 16, :3].max()) > 90

    # 3. Empty discrete array returns empty (0, 4) float32 without crashing.
    for poly in (False, True):
        empty = _discrete_rgba(np.empty(0, dtype=np.int32), polygroup=poly)
        assert empty.shape == (0, 4)
        assert empty.dtype == np.float32


def test_polygroup_corner_2d_scalar_edge_collision_and_mixed_bool_int() -> None:
    cam = {"position": [0.0, 0.0, 2.5], "look_at": [0.0, 0.0, 0.0], "height": 1.6}

    # (C, 1) corner float/int/bool columns and same-name corner + edge collision read corner values cleanly.
    quad = _quad().replace(
        corner={
            "c_float": np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float32),
            "c_int": np.array([[0], [1], [1], [0]], dtype=np.int32),
            "c_bool": np.array([[False], [True], [True], [False]], dtype=bool),
            "shared": np.array([[0], [2], [2], [0]], dtype=np.int32),
        },
        edge={
            "point": np.array([[0, 1]], dtype=np.uint32),
            "shared": np.array([99], dtype=np.int32),
        },
    )
    for col in ("c_float", "c_int", "c_bool", "shared"):
        for shader in ("polygroup", "attribute"):
            pic = kata.render({"q": quad}, cam, look={"shader": shader, "attribute": col}, size=(48, 48))
            assert not np.array_equal(pic.images["color"].pixels[24, 14, :3], pic.images["color"].pixels[24, 34, :3])

    # Mixed bool and int columns across visible slots map False==0 and True==1 consistently.
    left = _quad(offset=(-0.6, 0.0), ids=(10, 100)).replace(face={"flag": np.array([True], dtype=bool)})
    right = _quad(offset=(0.6, 0.0), ids=(20, 200)).replace(face={"flag": np.array([1], dtype=np.int32)})
    for shader in ("polygroup", "attribute"):
        pic = kata.render({"a": left, "b": right}, cam, look={"shader": shader, "attribute": "flag"}, size=(64, 48))
        px_a = pic.images["color"].pixels[24, 16, :3]
        px_b = pic.images["color"].pixels[24, 48, :3]
        assert np.array_equal(px_a, px_b), (shader, px_a, px_b)


@pytest.mark.gpu
def test_baked_threshold_map_renders_through_hybrid_filtered_ramp_and_mask() -> None:
    from kata.algorithms import texture  # noqa: PLC0415

    # Bake a 64x64 linear horizontal threshold sweep (lit from left-to-right as light sweeps 0 -> 180 deg).
    w, h = 64, 64
    masks = []
    for split in (64, 48, 32, 16, 0):
        arr = np.zeros((h, w), dtype=np.float32)
        if split > 0:
            arr[:, :split] = 1.0
        masks.append(kata.Image(arr, "linear"))
    sdf_img, report = texture.bake_threshold_map(masks, angles=[0, 45, 90, 135, 180])
    assert report["non_monotonic_pixels"] == 0

    # Top half mask=0 (normal N.L), bottom half mask=1 (SDF).
    mask_arr = np.zeros((h, w), dtype=np.float32)
    mask_arr[h // 2 :, :] = 1.0
    mask_img = kata.Image(mask_arr, "linear")

    mat = shading.material_set(
        open_pbr={"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
        kata_toon={
            "shade_color": [0.0, 0.0, 1.0],
            "gi_equalization": 0.0,
            "ramp": {
                "stops": [
                    {"at": -0.1, "color": "shade"},
                    {"at": 0.0, "color": [0.0, 1.0, 0.0]},
                    {"at": 0.1, "color": "base"},
                ],
                "interpolation": "linear",
            },
            "shadow_threshold": {"image": "image/sdf"},
            "shadow_threshold_mask": {"image": "image/mask"},
        },
    )
    quad = _quad(material="material/face", with_uv=True)
    cam = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0}
    lighting = {
        "lights": [{"frame": "camera", "direction": [1.0, 0.0, 0.0], "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    pic = kata.render(
        {"panel": quad, "material/face": mat, "image/sdf": sdf_img, "image/mask": mask_img},
        cam,
        look={"shader": "hybrid", "lighting": lighting, "msaa": False},
        size=(64, 64),
    )
    rgb = pic.images["color"].pixels[..., :3]
    # Bottom half (mask=1): baked SDF is high on left (lit red), low on right (shadow blue), green mid-stop at center.
    assert int(rgb[52, 10, 0]) > 180
    assert int(rgb[52, 10, 2]) < 40
    assert int(rgb[52, 32, 1]) > 140
    assert int(rgb[52, 54, 2]) > 180
    assert int(rgb[52, 54, 0]) < 40
    # Top half (mask=0): N.L = 0 -> uniform green mid-stop across both left and right.
    assert int(rgb[10, 10, 1]) > 150
    assert int(rgb[10, 54, 1]) > 150


@pytest.mark.gpu
def test_hybrid_directional_threshold_follows_the_named_frame_of_each_material() -> None:
    ramp = np.tile(np.linspace(0.0, 1.0, 64, dtype=np.float32), (64, 1))
    values: dict[str, Any] = {"image/threshold": kata.Image(ramp, "linear")}
    for name, x in (("left", -0.5), ("right", 0.5)):
        values[name] = _quad((x, 0.0), material=f"material/{name}", with_uv=True)
        values[f"material/{name}"] = shading.material_set(
            open_pbr={"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
            kata_toon={
                "shade_color": [0.0, 0.0, 1.0],
                "gi_equalization": 0.0,
                "shadow_threshold": {"image": "image/threshold"},
                "reference_frame": f"{name}.prop",
            },
        )
    lighting = {
        "lights": [{"frame": "camera", "direction": [1.0, 0.0, 0.0], "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
        "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
        "time": 0.0,
        "seed": 0,
    }
    cam = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0, "aspect": 2.0}
    upright = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    turned = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]

    def draw(frames: dict[str, Any]) -> kata.Picture:
        look = {"shader": "hybrid", "lighting": lighting, "frames": frames}
        return kata.render(values, cam, look=look, size=(128, 64))

    pic = draw({"left.prop": upright, "right.prop": turned})
    row = pic.images["color"].pixels[32, :, :3].astype(int)
    assert row[8, 2] > 240
    assert row[56, 0] > 240
    # The light is on the turned object's left, so it reads the map mirrored about u = 0.5.
    np.testing.assert_allclose(row[64:], row[:64][::-1], atol=8)
    assert not pic.report.value["defaults"]
    assert set(pic.look.value["frames"]) == {"left.prop", "right.prop"}

    lacking = draw({"left.prop": upright})
    np.testing.assert_allclose(lacking.images["color"].pixels[32, 64:, :3], row[:64], atol=8)
    assert list(lacking.report.value["defaults"]) == [
        'material/right: kata_toon.reference_frame: "camera", as frames has no "right.prop"'
    ]


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("frames", "match"),
    [
        ({"prop": [[0, 0, 0], [0, 0, 0], [0, 0, 0]]}, "unit length"),
        ({"prop": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}, "unit length"),
        ({"prop": [[1, 0, 0], [1, 0, 0], [0, 0, 1]]}, "perpendicular"),
        ({"prop": [[1, 0, 0], [0.6, 0.8, 0], [0, 0, 1]]}, "perpendicular"),
        ({"prop": [[1, 0, 0], [0, 1, 0], [0, 0, -1]]}, "left-handed"),
        ({"prop": [[1, 0, 0], [0, 1, 0], [0, 0, float("nan")]]}, "not JSON compliant: nan"),
        ({"prop": [[1e40, 0, 0], [0, 1, 0], [0, 0, 1]]}, r"look\.frames\.prop.*out of range"),
        ({"camera": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}, "camera's own frame"),
        ({"": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}, "needs a name"),
    ],
)
def test_render_refuses_an_unusable_frame(frames: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        kata.render({"panel": _quad()}, look={"frames": frames}, size=(8, 8))


def test_material_data_rejects_non_finite_width() -> None:
    with pytest.raises(ValueError, match=r"\$\.kata_toon\.shadow_transition\.width.*finite"):
        kata.Data({"kata_toon": {"shadow_transition": {"width": float("nan")}}})


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("toon", "match"),
    [
        ({"reference_frame": ""}, "reference_frame must name a frame"),
        ({"shadow_transition": {"width": 1e40}}, "width must be a finite number"),
        ({"shadow_transition": {"horizontal_start": 0.9}}, "horizontal_start < horizontal_end"),
    ],
)
def test_render_refuses_a_material_written_without_material_set(toon: dict[str, Any], match: str) -> None:
    values = {"panel": _quad(material="material/m"), "material/m": kata.Data({"kata_toon": toon})}
    with pytest.raises(ValueError, match=match):
        kata.render(values, size=(8, 8))


_BUMP_CAM = {"position": [0.8, 0.6, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 2.2}


def _bump(*, normals: bool = True) -> kata.Geometry:
    """A sheet with a nose-like bump whose stored normals all say it is flat, as on a game face."""
    axis = np.linspace(-1.0, 1.0, 21)
    rows = [[[x, y, 0.4 * np.exp(-((x**2 + y**2) / 0.05))] for x in axis] for y in axis]
    sheet: kata.Geometry = surface.subd_evaluate(surface.subd_cage(rows), level=1)[0]
    flat = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(sheet.corner["point"]), 1))
    return sheet.replace(corner={"normal": flat}) if normals else sheet


def _color(values: dict[str, Any], **look: Any) -> np.ndarray[Any, np.dtype[np.int16]]:  # noqa: ANN401
    picture = kata.render(values, _BUMP_CAM, look=look, size=(160, 160))
    return picture.images["color"].pixels[..., :3].astype(np.int16)


@pytest.mark.parametrize("shader", ["clay", "matcap", "zebra", "polygroup"])
def test_shape_shaders_show_a_form_the_stored_normals_hide(shader: str) -> None:
    lying, honest = {"face": _bump()}, {"face": _bump(normals=False)}
    shown = _color(lying, shader=shader)
    stored = _color(lying, shader=shader, normals="stored")
    assert np.abs(shown - stored).max() > 40
    # Limit normals and normals worked out from the limit points draw the same picture.
    truth = _color(honest, shader=shader, normals="stored")
    assert np.mean(np.abs(shown - truth).max(axis=-1) > 12) < 0.01
    np.testing.assert_array_equal(shown, _color(honest, shader=shader))

    picture = kata.render(lying, _BUMP_CAM, look={"shader": shader}, size=(32, 32))
    assert "normals" not in picture.look.value
    assert any("stored" in line for line in picture.report.value["defaults"])
    again = kata.render(lying, _BUMP_CAM, look=picture.look, size=(32, 32))
    np.testing.assert_array_equal(again.images["color"].pixels, picture.images["color"].pixels)
    other = kata.render(lying, _BUMP_CAM, look={"shader": shader, "normals": "stored"}, size=(32, 32))
    _same_measurements(picture, other)


def test_a_reused_look_carries_normals_only_when_they_were_given() -> None:
    lying = {"face": _bump()}
    shape, finished = _color(lying, shader="clay"), _color(lying)
    for look, wanted in (({}, shape), ({"normals": "stored"}, _color(lying, shader="clay", normals="stored"))):
        first = kata.render(lying, _BUMP_CAM, look=look, size=(160, 160))
        np.testing.assert_array_equal(_color(lying, **{**first.look.value, "shader": "clay"}), wanted)
    clay = kata.render(lying, _BUMP_CAM, look={"shader": "clay"}, size=(160, 160))
    np.testing.assert_array_equal(_color(lying, **{**clay.look.value, "shader": "hybrid"}), finished)


def test_a_part_wound_inside_out_looks_wrong_and_is_named() -> None:
    right = _bump(normals=False)
    corner = {
        name: rows.reshape(-1, 4, *rows.shape[1:])[:, ::-1].reshape(rows.shape) for name, rows in right.corner.items()
    }
    wrong = right.replace(corner=corner)
    assert np.mean(_color({"face": right}, shader="clay")) - np.mean(_color({"face": wrong}, shader="clay")) > 10
    np.testing.assert_allclose(
        _color({"face": wrong}, shader="clay"), _color({"face": wrong}, shader="clay", normals="stored"), atol=12
    )

    def told(geometry: kata.Geometry) -> list[str]:
        picture = kata.render({"face": geometry}, _BUMP_CAM, look={"shader": "clay"}, size=(32, 32))
        return [line for line in picture.report.value["warnings"] if "wound against" in line]

    assert told(wrong) == ["face: its faces are wound against its stored normals, so it is lit from inside"]
    assert told(right) == told(_bump()) == []
    # Two sheets back to back that share their normals, as hair cards do, are not inside out.
    split = len(right.face["size"]) // 2
    mixed = {name: np.concatenate([right.corner[name][: 4 * split], corner[name][4 * split :]]) for name in corner}
    assert told(right.replace(corner=mixed)) == []


def test_the_finished_look_keeps_stored_and_proxy_normals() -> None:
    lying = _bump()
    np.testing.assert_array_equal(_color({"face": lying}), _color({"face": lying}, normals="stored"))
    assert np.abs(_color({"face": lying}) - _color({"face": lying}, normals="shape")).max() > 40

    up = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(lying.corner["point"]), 1))
    proxied = {"hair": lying.replace(corner={"shading_normal": up})}
    assert np.abs(_color(proxied, shader="clay", normals="stored") - _color(proxied, shader="clay")).max() > 40
    assert np.abs(_color(proxied) - _color(proxied, normals="shape")).max() > 40


def test_shape_normals_keep_hard_edges_and_cross_uv_and_part_seams() -> None:
    box = shading.recompute_normals(_box(), angle_deg=30.0)
    np.testing.assert_array_equal(
        _color({"box": box}, shader="clay"), _color({"box": box}, shader="clay", normals="stored")
    )
    assert np.abs(_color({"box": box}, shader="clay") - _color({"box": _box()}, shader="clay")).max() > 20

    # The same smooth sheet whole, with its points split at a UV seam, and as two parts.
    whole = _bump(normals=False)
    centre = whole.point["position"][whole.corner["point"].reshape(-1, 4)].mean(axis=1)
    left = centre[:, 0] < 0
    uv = np.repeat(left, 4)[:, None] * np.ones((1, 2), dtype=np.float32)
    ids = whole.face["id"]
    parts = {side: mesh.extract_faces(whole, faces=ids[mask])[0] for side, mask in (("left", left), ("right", ~left))}
    drawn = _color({"face": whole}, shader="clay")
    np.testing.assert_array_equal(_color({"face": whole.replace(corner={"uv": uv})}, shader="clay"), drawn)
    assert np.quantile(np.abs(_color(parts, shader="clay") - drawn), 0.995) <= 1


def test_morphs_move_every_part_that_has_them() -> None:
    camera = kata.orbit_camera([0, 0, 0], height_m=4.0)
    lift = {"morph/up": np.tile([0.0, 1.0, 0.0], (4, 1)), "morph/tip": np.tile([0.0, 0.0, 1.0], (4, 1))}
    parts = {
        "skin": _quad((-1, 0), ids=(10, 100)).replace(point=lift),
        "tooth": _quad((0, 0), ids=(20, 200)).replace(point={"morph/up": lift["morph/up"] / 2}),
        "nail": _quad((1, 0), ids=(30, 300)),
    }
    size = (128, 128)
    moved = {
        "skin": parts["skin"].replace(point={"position": parts["skin"].point["position"] + [0, 1, 0]}),
        "tooth": parts["tooth"].replace(point={"position": parts["tooth"].point["position"] + [0, 0.5, 0]}),
        "nail": parts["nail"],
    }
    drawn = kata.render(parts, camera, look={"morphs": {"up": 1.0}}, size=size)
    np.testing.assert_array_equal(
        drawn.images["color"].pixels, kata.render(moved, camera, size=size).images["color"].pixels
    )
    assert drawn.report.value["warnings"] == ()
    assert drawn.look.value["morphs"] == {"up": 1.0}
    half = kata.render(parts, camera, look={"morphs": {"up": 0.5, "tip": -1}}, size=size)
    np.testing.assert_allclose(
        half.shown["skin"].point["position"] - parts["skin"].point["position"], [[0, 0.5, -1]] * 4
    )
    np.testing.assert_allclose(
        half.shown["tooth"].point["position"] - parts["tooth"].point["position"], [[0, 0.25, 0]] * 4
    )
    hit = drawn.pick(32, 32)
    assert hit is not None
    assert hit["slot"] == "skin"
    rest = kata.render(parts, camera, size=size)
    assert rest.pick(32, 32) is None
    np.testing.assert_array_equal(
        kata.render(parts, camera, look={"morphs": {"up": 0.0}}, size=size).images["color"].pixels,
        rest.images["color"].pixels,
    )


def test_a_morph_turns_stored_normals_and_the_lines_of_a_cage() -> None:
    lean = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 0]], dtype=np.float32)
    flat = shading.recompute_normals(_quad()).replace(point={"morph/lean": lean})
    leant = shading.recompute_normals(flat.replace(point={"position": flat.point["position"] + lean}))
    look = {"normals": "stored", "shader": "flat"}
    a = _color({"p": flat}, **look, morphs={"lean": 1.0})
    np.testing.assert_allclose(a, _color({"p": leant}, **look), atol=1)
    creased = flat.replace(edge={"point": [[0, 1]], "crease": [2.0]})
    pictures = [
        kata.render({"p": part}, [0, 0], look={"cage": "p"} | extra, size=(96, 96)).images["color"].pixels
        for part, extra in (
            (creased, {"morphs": {"lean": 1.0}}),
            (creased.replace(point={"position": leant.point["position"]}), {}),
        )
    ]
    np.testing.assert_array_equal(pictures[0], pictures[1])


def test_a_morph_that_no_part_has_is_named_with_near_ones() -> None:
    part = _quad().replace(point={"morph/mouth.aa": np.ones((4, 3))})
    told = kata.render({"p": part}, look={"morphs": {"mouth.ab": 1.0}}, size=(16, 16)).report.value["warnings"]
    assert told == ("look['morphs'] 'mouth.ab': no part has this morph, so nothing moves; did you mean 'mouth.aa'?",)
    told = kata.render({"p": part}, look={"morphs": {"morph/mouth.aa": 1}}, size=(16, 16)).report.value["warnings"]
    assert "did you mean 'mouth.aa'?" in told[0]
    for wrong in (["mouth.aa"], "mouth.aa", {"mouth.aa": None}):
        with pytest.raises(ValueError, match="maps names to weights"):
            kata.render({"p": part}, look={"morphs": wrong}, size=(16, 16))
    with pytest.raises(ValueError, match="finite weight"):
        kata.render({"p": part}, look={"morphs": {"mouth.aa": float("nan")}}, size=(16, 16))


def test_a_closed_part_that_turns_inward_is_named_whatever_its_normals_say() -> None:
    def turned(geometry: kata.Geometry) -> kata.Geometry:
        corners = geometry.corner["point"].reshape(len(geometry.face["size"]), -1)[:, ::-1]
        shaded: kata.Geometry = shading.recompute_normals(
            kata.Geometry.polygons(geometry.point["position"], corners, corners.shape[1])
        )
        return shaded

    def told(geometry: kata.Geometry, shader: str = "hybrid") -> list[str]:
        warnings = kata.render({"box": geometry}, look={"shader": shader}, size=(16, 16)).report.value["warnings"]
        return [line for line in warnings if "turn inward" in line]

    box = shading.recompute_normals(_box())
    inside = turned(box)
    assert [line.split(":")[0] for line in told(inside)] == ["box"]
    assert told(inside, shader="clay")
    assert told(box) == []
    # Open, it has no inside to tell.
    opened, _ = mesh.extract_faces(inside, faces=inside.face["id"][1:])
    assert told(opened) == []
    tunnel, _ = mesh.extract_faces(inside, faces=[f for f in inside.face["id"].tolist() if f not in {0, 1}])
    assert told(tunnel) == []
    assert told(mesh.flip_faces(inside)[0]) == []


def test_render_refuses_a_value_still_paired_with_its_report() -> None:
    g = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    with pytest.raises(TypeError, match=r"'face' holds a pair.*first item"):
        kata.render({"face": (g, {"warnings": []})})


def test_a_joint_is_drawn_by_name_in_whatever_column_it_is() -> None:
    skin = {
        "skin_joint": [[1, 0], [0, 1], [0, 1], [1, 0]],
        "skin_weight": [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]],
    }
    quad = _quad(ids=(10, 100)).replace(point=skin, whole={"joints": ("hand.L", "tip.L")})
    cam = {"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0}

    def drawn(joint: str) -> kata.Picture:
        look = {"shader": "attribute", "attribute": joint, "range": [0, 1]}
        return kata.render(
            {"panel": quad, "bare": _quad(ids=(200, 300))}, cam, look={**look, "hide": ["bare"]}, size=(48, 48)
        )

    tip, hand = (
        drawn(f"weight/{joint}").images["color"].pixels[24, 24, :3].astype(int) for joint in ("tip.L", "hand.L")
    )
    assert tip[0] > 220
    assert hand[0] < 100
    with pytest.raises(ValueError, match="for one joint give 'weight/<joint name>'"):
        drawn("skin_weight")
    with pytest.raises(ValueError, match=r"weight/hand\.L, weight/tip\.L"):
        drawn("weight/hand.R")


def test_render_mask_channel_and_opaque_background_alpha() -> None:
    quad = _quad()
    cam = {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "fov": 45.0}
    pic_default = kata.render({"panel": quad}, cam, size=(48, 48))
    pic_bg = kata.render({"panel": quad}, cam, look={"background": [0.1, 0.2, 0.3], "grid": True}, size=(48, 48))

    for pic in (pic_default, pic_bg):
        assert bool(np.all(pic.images["color"].pixels[..., 3] == 255))
        mask = pic.images["mask"]
        assert mask.colorspace == "linear"
        assert mask.pixels.dtype == np.bool_
        assert mask.pixels.shape == (48, 48)
        assert bool(mask.pixels[24, 24]) is True
        assert bool(mask.pixels[0, 0]) is False
        np.testing.assert_array_equal(mask.pixels, pic.images["id"].pixels[..., 0] >= 0)
        np.testing.assert_array_equal(mask.pixels, np.isfinite(pic.images["position"].pixels[..., 0]))
    np.testing.assert_array_equal(pic_default.images["mask"].pixels, pic_bg.images["mask"].pixels)


@pytest.mark.skipif(sys.platform != "linux", reason="XDG_RUNTIME_DIR is Linux-specific")
def test_headless_render_succeeds_without_writable_xdg_runtime_dir(tmp_path: Path) -> None:
    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir(mode=0o500)
    script = (
        "import kata; "
        "g = kata.Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [[0,1,2]]); "
        "p = kata.render({'a': g}, size=(32, 32)); "
        "assert p.images['color'].pixels.shape == (32, 32, 4); "
        "assert p.images['mask'].pixels.any()"
    )
    cases: list[tuple[str, str | None]] = [
        ("unset", None),
        ("empty", ""),
        ("missing", str(tmp_path / "does-not-exist")),
        ("readonly", str(ro_dir)),
    ]
    try:
        for label, value in cases:
            env = dict(os.environ)
            if value is None:
                env.pop("XDG_RUNTIME_DIR", None)
            else:
                env["XDG_RUNTIME_DIR"] = value
            proc = subprocess.run(  # noqa: S603
                [sys.executable, "-c", script],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"{label}: rc={proc.returncode}\nstderr:\n{proc.stderr}"
            assert "Failed to create anonymous file" not in proc.stderr, (label, proc.stderr)
            assert "XDG_RUNTIME_DIR is invalid" not in proc.stderr, (label, proc.stderr)
    finally:
        ro_dir.chmod(0o700)


@pytest.mark.skipif(sys.platform != "linux", reason="XDG_RUNTIME_DIR and os.fork are Linux-specific")
def test_forked_child_exit_preserves_parent_xdg_runtime_dir() -> None:
    script = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "import kata\n"
        "runtime_dir = os.environ['XDG_RUNTIME_DIR']\n"
        "assert Path(runtime_dir).is_dir()\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    sys.exit(0)\n"
        "_, status = os.waitpid(pid, 0)\n"
        "assert os.waitstatus_to_exitcode(status) == 0\n"
        "assert Path(runtime_dir).is_dir(), 'forked child deleted parent XDG_RUNTIME_DIR'\n"
        "print(runtime_dir)\n"
    )
    env = dict(os.environ)
    env.pop("XDG_RUNTIME_DIR", None)
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode}\nstderr:\n{proc.stderr}"
    runtime_dir = proc.stdout.strip()
    assert runtime_dir
    assert not Path(runtime_dir).exists(), "owner process must remove temporary XDG_RUNTIME_DIR on exit"
