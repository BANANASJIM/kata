"""Signed hull depth from shading through each mesh format to the viewer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata import Data, Geometry
from kata.algorithms import shading
from tests.io.test_export import BONES, META, _gltf_json, _make_skeleton
from tests.view.test_view import _box

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1e40])
def test_depth_bias_rejects_nonfinite_float32(bad: float) -> None:
    mesh = _box().replace(face={"region/panel": [True] * 6})
    for offsets in (bad, {"panel": bad}, [bad] * 8):
        with pytest.raises(ValueError, match=r"z_offsets.*finite"):
            shading.outline_normals(mesh, z_offsets=offsets)
    with pytest.raises(ValueError, match=r"outline_z.*finite"):
        mesh.replace(point={"outline_z": [bad] * 8})


def test_depth_bias_requires_one_real_scalar_per_point() -> None:
    mesh = _box()
    for rows in (np.zeros(7), np.zeros((8, 1)), np.zeros((8, 2))):
        with pytest.raises(ValueError, match=r"outline_z.*one scalar per point"):
            mesh.replace(point={"outline_z": rows})
    with pytest.raises(TypeError, match=r"outline_z.*real"):
        mesh.replace(point={"outline_z": [False] * 8})


def test_signed_depth_survives_rebaking_and_all_mesh_formats(tmp_path: Path) -> None:
    offsets = np.linspace(-0.002, 0.003, 8, dtype=np.float32)
    mesh = shading.outline_normals(_box(), z_offsets=offsets)
    rebaked = shading.outline_normals(mesh, widths=1.0)
    np.testing.assert_array_equal(rebaked.point["outline_z"], offsets)
    values = {"part/item": rebaked, "skeleton": _make_skeleton(), "mapping": Data({"bones": BONES})}
    for blob, report in (kata.export_glb(values), kata.export_vrm(values, meta=META)):
        assert not any("outline_z" in loss.lower() for loss in report["losses"])
        root = _gltf_json(blob)
        attrs = root["meshes"][0]["primitives"][0]["attributes"]
        accessor = root["accessors"][attrs["_OUTLINE_Z"]]
        assert (accessor["type"], accessor["componentType"]) == ("SCALAR", 5126)
        parts, _ = kata.io.external.read_model(blob)
        item = parts["part/item"]
        assert isinstance(item, Geometry)
        np.testing.assert_array_equal(item.point["outline_z"], offsets, strict=True)
    out = tmp_path / "outline.usda"
    kata.export_usd(values, path=out)
    assert "primvars:kata:outlineZ" in out.read_text()
    scene, _ = kata.io.external.read(out)
    item = scene["part/item"]
    assert isinstance(item, Geometry)
    np.testing.assert_array_equal(item.point["outline_z"], offsets, strict=True)


@pytest.mark.gpu
def test_reloaded_hull_bias_changes_occlusion_in_kata_view() -> None:
    material = shading.material_set(
        open_pbr={"base_color": [0.8] * 3},
        kata_toon={
            "outline": {"mode": "hull", "unit": "world_mm", "width": 1.0, "color": [1, 0, 0], "lighting_mix": 0}
        },
    )
    box = shading.assign_material(_box(half=0.01), material="material/ink")[0]
    box = shading.outline_normals(box, z_offsets=-0.03)
    values = {
        "part/item": box,
        "material/ink": material,
        "skeleton": _make_skeleton(),
        "mapping": Data({"bones": BONES}),
    }
    camera = {"position": [0, 0, 1], "look_at": [0, 0, 0], "height": 0.04}

    def render(mesh: Geometry) -> NDArray[np.uint8]:
        picture = kata.render(
            {"item": mesh, "material/ink": material}, camera, look={"shader": "hybrid", "msaa": False}, size=(96, 96)
        )
        return picture.images["color"].pixels

    # Pull the back-facing hull farther forward than the thickness of the box.
    expected = render(box)
    assert expected[48, 48, 0] > 200
    assert expected[48, 48, 1] < 30
    assert render(box.replace(point={"outline_z": None}))[48, 48, 1] > 30
    for data, _ in (kata.export_glb(values), kata.export_vrm(values, meta=META)):
        scene, _ = kata.io.external.read_model(data)
        item = scene["part/item"]
        assert isinstance(item, Geometry)
        np.testing.assert_array_equal(render(item), expected)
