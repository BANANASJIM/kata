"""Tests for C11 shading algorithms (`kata.algorithms.shading`) and fingerprint isolation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import shading, shape, source
from kata.kernels import materialx
from kata.value import Geometry

if TYPE_CHECKING:
    from pathlib import Path


def _two_face_mesh() -> Geometry:
    base = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2, 0, 2, 3],
        face_ids=[10, 20],
    )
    return base.replace(face={"region/trim": [False, True], "region/main": [True, False]})


def test_material_from_mtlx_and_material_set_override_and_reject_anatomical_keys(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    xml = materialx.to_mtlx(
        "cloth_preset",
        {"open_pbr": {"base_color": [0.2, 0.3, 0.6], "specular_roughness": 0.65}},
    )
    preset = lib.add("preset/cloth", xml, kind="material_preset", source="test", author="test", license="MIT")

    c = kata.Character(lib).apply(shading.material_from_mtlx, "material/cloth", mtlx=preset)
    mat = c["material/cloth"]
    assert isinstance(mat, kata.Data)
    assert isinstance(mat.value, dict)
    assert "<materialx" not in str(mat.value)
    assert mat.value["open_pbr"]["base_color"] == pytest.approx([0.2, 0.3, 0.6])

    c2 = c.apply(
        shading.material_set,
        "material/cloth",
        open_pbr={"specular_roughness": 0.4, "base_metalness": 0.1},
        kata_toon={"shade_color": [0.1, 0.15, 0.35], "shading_toony": 0.85},
        draw={"double_sided": True, "alpha_mode": "mask", "alpha_cutoff": 0.5},
    )
    updated = c2["material/cloth"]
    assert isinstance(updated, kata.Data)
    assert updated.value["open_pbr"]["base_color"] == pytest.approx([0.2, 0.3, 0.6])
    assert updated.value["open_pbr"]["specular_roughness"] == pytest.approx(0.4)
    assert updated.value["kata_toon"]["shading_toony"] == pytest.approx(0.85)
    assert updated.value["draw"]["double_sided"] is True

    # Setting a field to None removes it.
    cleared = shading.material_set(updated, open_pbr={"base_metalness": None}, draw={"alpha_cutoff": None})
    assert "base_metalness" not in cleared.value["open_pbr"]
    assert "alpha_cutoff" not in cleared.value["draw"]

    # De-anatomized schema rejects legacy anatomical names.
    with pytest.raises(ValueError, match="kata_toon"):
        shading.material_set(kata_toon={"skin.scatter": 0.2})
    with pytest.raises(ValueError, match="draw"):
        shading.material_set(draw={"hair_occluder": True})
    with pytest.raises(ValueError, match="alpha_mode"):
        shading.material_set(draw={"alpha_mode": "invalid"})


def test_assign_material_whole_region_and_face_ids() -> None:
    mesh = _two_face_mesh()
    whole, rep = shading.assign_material(mesh, material="material/body")
    assert whole.whole["materials"] == ("material/body",)
    assert whole.face["material"].dtype == np.uint16
    assert whole.face["material"].tolist() == [0, 0]
    assert rep == {"assigned": 2, "missing": []}

    by_region, rep_r = shading.assign_material(whole, material="material/trim", region="trim")
    assert by_region.whole["materials"] == ("material/body", "material/trim")
    assert by_region.face["material"].tolist() == [0, 1]
    assert rep_r == {"assigned": 1, "missing": []}

    by_ids, rep_id = shading.assign_material(by_region, material="material/accent", faces=[10, 999])
    assert by_ids.whole["materials"] == ("material/body", "material/trim", "material/accent")
    assert by_ids.face["material"].tolist() == [2, 1]
    assert rep_id == {"assigned": 1, "missing": [999]}

    with pytest.raises(ValueError, match="material/<name>"):
        shading.assign_material(mesh, material="cloth")
    with pytest.raises(ValueError, match="both"):
        shading.assign_material(mesh, material="material/a", faces=[10], region="trim")


def test_outline_normals_welds_equal_positions_and_applies_region_widths() -> None:
    # Two orthogonal triangles sharing an edge whose vertices are split into separate rows.
    mesh = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        [0, 1, 2, 3, 4, 5],
    ).replace(face={"region/a": [True, False], "region/b": [False, True]})
    out = shading.outline_normals(mesh, widths={"a": 0.5, "b": 0.2})
    normals = out.point["outline_normal"]
    assert normals.dtype == np.float32
    # Points 0 and 3 sit at [0, 0, 0] and weld across the split into a diagonal unit normal.
    expected = np.array([1.0, 0.0, 1.0], dtype=np.float32)
    expected /= np.linalg.norm(expected)
    assert np.allclose(normals[0], expected, atol=1e-5)
    assert np.allclose(normals[3], expected, atol=1e-5)
    assert out.point["outline_width"].tolist() == pytest.approx([0.5, 0.5, 0.5, 0.2, 0.2, 0.2])

    # Shared point on a welded mesh takes the smallest width multiplier; unassigned points get 1.0.
    welded = _two_face_mesh()
    out_w = shading.outline_normals(welded, widths={"trim": 0.25})
    assert out_w.point["outline_width"].tolist() == pytest.approx([0.25, 1.0, 0.25, 0.25])


def test_editing_material_slot_never_recomputes_geometry_steps(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    mesh_asset = lib.add("part/panel", _two_face_mesh(), kind="geometry", source="test", author="test", license="MIT")
    preset_xml = materialx.to_mtlx("base_cloth", {"open_pbr": {"base_color": [0.7, 0.7, 0.7]}})
    preset_asset = lib.add(
        "preset/base_cloth", preset_xml, kind="material_preset", source="test", author="test", license="MIT"
    )

    c = (
        kata.Character(lib)
        .apply(source.load, "part/panel", id="load_mesh", value=mesh_asset)
        .apply(
            shape.transform,
            "part/panel",
            id="move_mesh",
            matrix=[[1, 0, 0, 0], [0, 1, 0, 0.1], [0, 0, 1, 0], [0, 0, 0, 1]],
        )
        .apply(shading.assign_material, "part/panel", id="bind_mat", material="material/cloth")
        .apply(shading.outline_normals, "part/panel", id="bake_outline")
        .apply(shading.material_from_mtlx, "material/cloth", id="load_mat", mtlx=preset_asset)
        .apply(
            shading.material_set,
            "material/cloth",
            id="tweak_mat",
            open_pbr={"specular_roughness": 0.45},
            kata_toon={"shading_toony": 0.9},
        )
    )
    assert set(c.receipt.recomputed) == {"tweak_mat"}

    # Revising appearance parameters only recomputes `tweak_mat`; no geometry step reruns.
    c2 = c.revise(
        "tweak_mat",
        open_pbr={"base_color": [0.9, 0.2, 0.3], "specular_roughness": 0.2},
        kata_toon={"shading_toony": 0.6},
    )
    assert c2.receipt.recomputed == ("tweak_mat",)
    updated = c2["material/cloth"]
    assert isinstance(updated, kata.Data)
    assert updated.value["open_pbr"]["base_color"] == pytest.approx([0.9, 0.2, 0.3])
    assert updated.value["kata_toon"]["shading_toony"] == pytest.approx(0.6)
    # Geometry slot value is untouched and identical.
    assert c2["part/panel"] is c["part/panel"]
