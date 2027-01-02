"""USD joint metadata must survive sorting, serialization, and re-evaluation of a fitted driver."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest
from pxr import Sdf, Usd, Vt

import kata
from kata import Data, Skeleton
from kata.algorithms import rig
from kata.kernels.usd._pxr import load_pxr
from kata.kernels.usd.kinematics import write_kinematics
from tests.algorithms.test_pose_driver import _make_helper_rig, _pose_with_helpers
from tests.io.test_export_usd import _build_out_of_order_rig

if TYPE_CHECKING:
    from pathlib import Path


def test_usd_remaps_follow_sources_and_targets_with_joint_order(tmp_path: Path) -> None:
    values, _ = _build_out_of_order_rig()
    skel = values["skeleton"]
    assert isinstance(skel, Skeleton)
    values["skeleton"] = Skeleton(
        skel.names,
        dict(skel.joint) | {"inherit_scale": [False, True, True, False, True, True], "follow": [2, -1, -1, 0, -1, 1]},
    )
    mapping = {
        "bones": {"pelvis": "pelvis"},
        "expressions": {"signal": [{"part": "arm", "morph": "smile", "weight": 0.5}]},
    }
    drivers = {"extra_1": {"source": "upper_arm.L", "weight": 0.75, "roll": "X"}}
    values["mapping"] = Data(mapping)
    values["drivers"] = Data(drivers)
    out = tmp_path / "sorted.usda"
    _, report = kata.export_usd(values, path=out)
    assert not report["losses"]
    stage = Usd.Stage.Open(str(out))
    prim = stage.GetPrimAtPath("/Character/Skeleton")
    for name, kind in (("inheritScale", Sdf.ValueTypeNames.BoolArray), ("follow", Sdf.ValueTypeNames.IntArray)):
        attr = prim.GetAttribute(f"kata:{name}")
        assert attr.IsCustom()
        assert attr.GetTypeName() == kind
    assert json.loads(prim.GetAttribute("kata:mapping").Get()) == mapping
    assert json.loads(prim.GetAttribute("kata:drivers").Get()) == drivers
    back, read = kata.io.external.read(out)
    assert not read["losses"]
    recovered = back["skeleton"]
    assert isinstance(recovered, Skeleton)
    assert recovered.names == ("pelvis", "upper_arm.L", "hand.L", "extra_0", "extra_1", "extra_2")
    np.testing.assert_array_equal(recovered.joint["inherit_scale"], [True, True, False, False, True, True])
    np.testing.assert_array_equal(recovered.joint["follow"], [-1, -1, 1, 2, -1, 0])
    for key, expected in (("mapping", mapping), ("drivers", drivers)):
        data = back[key]
        assert isinstance(data, Data)
        assert data.to_plain() == expected


@pytest.mark.parametrize(("ext", "kernel"), [("usdz", "wendland"), ("usda", "thin_plate"), ("usdc", "multiquadric")])
def test_fitted_driver_keeps_helper_motion_and_corrective_morph(
    tmp_path: Path, ext: Literal["usdz", "usda", "usdc"], kernel: Literal["wendland", "thin_plate", "multiquadric"]
) -> None:
    rest = _make_helper_rig()
    driver, _ = rig.fit_pose_driver(
        rest,
        driver_joints=["hinge"],
        driven_joints=["slide_helper", "rot_helper"],
        morphs=["bend"],
        samples={"bend": _pose_with_helpers(rest, angle_deg=60, slide_y=0.03, rot_only_deg=20)},
        kernel=kernel,
    )
    out = tmp_path / f"driver.{ext}"
    values: dict[str, Data | Skeleton] = {"skeleton": rest, "drivers": Data({"unused": {}})}
    if ext == "usdz":
        _, report = kata.export(values, ext, path=out, drivers=driver)
    elif ext == "usda":
        _, report = kata.export_usd(values, path=out, drivers=driver)
    else:
        _, report = kata.export_usd({"skeleton": rest, "drivers": driver}, path=out)
    assert not report["losses"]
    back, read = kata.io.external.read(out)
    assert not read["losses"]
    restored, rig_back = back["drivers"], back["skeleton"]
    assert isinstance(restored, Data)
    assert isinstance(rig_back, Skeleton)
    assert restored.value == driver.value
    assert restored.arrays.keys() == driver.arrays.keys()
    for key, array in driver.arrays.items():
        np.testing.assert_array_equal(restored.arrays[key], array, strict=True)
    before, _ = rig.eval_pose_driver(rest, driver, turns={"hinge": {"z": 45}})
    after, metrics = rig.eval_pose_driver(rig_back, restored, turns={"hinge": {"z": 45}})
    assert metrics["morph_weights"]["bend"] > 0.0
    assert before.value == after.value
    posed = rig.pose_skeleton(rig_back, pose=after)
    assert posed.joint["translation"][posed.names.index("slide_helper"), 1] > 0.2


def test_plain_skeleton_omits_custom_defaults(tmp_path: Path) -> None:
    out = tmp_path / "plain.usda"
    values: dict[str, Data | Skeleton] = {"skeleton": _make_helper_rig(), "mapping": Data({}), "drivers": Data({})}
    kata.export_usd(values, path=out)
    stage = Usd.Stage.Open(str(out))
    prim = stage.GetPrimAtPath("/Character/Skeleton")
    assert not prim.GetAuthoredPropertiesInNamespace("kata")
    back, _ = kata.io.external.read(out)
    assert set(back) == {"skeleton"}
    restored = back["skeleton"]
    assert isinstance(restored, Skeleton)
    assert restored.joint["inherit_scale"].all()
    assert (restored.joint["follow"] == -1).all()


def test_invalid_joint_columns_and_malformed_usd_metadata(tmp_path: Path) -> None:
    rest = _make_helper_rig()
    for columns in (
        {"follow": [1]},
        {"follow": [-1, 1, -1, -1]},
        {"follow": [-1, 4, -1, -1]},
        {"inherit_scale": [False]},
    ):
        with pytest.raises(ValueError, match=r"kata:(follow|inheritScale)"):
            kata.export_usd({"skeleton": Skeleton(rest.names, dict(rest.joint) | columns)})
    out = tmp_path / "invalid.usda"
    kata.export_usd({"skeleton": rest}, path=out)
    stage = Usd.Stage.Open(str(out))
    prim = stage.GetPrimAtPath("/Character/Skeleton")
    prim.CreateAttribute("kata:follow", Sdf.ValueTypeNames.IntArray).Set([-1, 77, -1, -1])
    prim.CreateAttribute("kata:drivers", Sdf.ValueTypeNames.String).Set("broken")
    stage.GetRootLayer().Save()
    back, report = kata.io.external.read(out)
    recovered = back["skeleton"]
    assert isinstance(recovered, Skeleton)
    assert (recovered.joint["follow"] == -1).all()
    assert "drivers" not in back
    for key in ("kata:follow", "kata:drivers"):
        assert any(key in line for line in report["losses"])


@pytest.mark.parametrize("key", ["mapping", "drivers"])
def test_usd_relationship_cannot_stand_in_for_a_table_array(tmp_path: Path, key: str) -> None:
    out = tmp_path / "relationship.usda"
    kata.export_usd({"skeleton": _make_helper_rig(), key: Data({"item": {}})}, path=out)
    stage = Usd.Stage.Open(str(out))
    prim = stage.GetPrimAtPath("/Character/Skeleton")
    rel = prim.CreateRelationship(f"kata:{key}:badrel", custom=True)
    rel.SetCustomDataByKey("kata:shape", Vt.IntArray([1]))
    stage.GetRootLayer().Save()

    back, report = kata.io.external.read(out)
    assert set(back) == {"skeleton"}
    assert any(f"kata:{key}:badrel" in loss for loss in report["losses"])


@pytest.mark.parametrize(
    ("value", "shape", "name", "reason"),
    [
        (None, Vt.IntArray([]), None, "value"),
        (Vt.FloatArray([1]), Vt.IntArray([1]), 12345, "kata:name"),
        (Vt.FloatArray([1]), Vt.IntArray([1]), "", "kata:name"),
        (Vt.StringArray(["bad"]), Vt.IntArray([1]), None, "float"),
        (Vt.StringArray([]), Vt.IntArray([0]), None, "float"),
        (Vt.DoubleArray([1, 2]), Vt.IntArray([-1, 2]), None, "kata:shape"),
        (Vt.DoubleArray([1, 2]), Vt.IntArray([1]), None, "kata:shape"),
        (Vt.DoubleArray([1]), Vt.BoolArray([True]), None, "kata:shape"),
        (Vt.DoubleArray([1]), Vt.FloatArray([1]), None, "kata:shape"),
        (Vt.DoubleArray([np.nan]), Vt.IntArray([1]), None, "finite"),
        (Vt.FloatArray([np.inf]), Vt.IntArray([1]), None, "finite"),
        (Vt.DoubleArray([-np.inf]), Vt.IntArray([1]), None, "finite"),
    ],
)
def test_invalid_usd_array_drops_only_its_table(
    tmp_path: Path, value: object, shape: object, name: object, reason: str
) -> None:
    out = tmp_path / "bad-array.usda"
    mapping = {"bones": {"root": "root"}}
    kata.export_usd({"skeleton": _make_helper_rig()}, path=out, drivers={"kind": "pose_driver"}, mapping=mapping)
    stage = Usd.Stage.Open(str(out))
    prim = stage.GetPrimAtPath("/Character/Skeleton")
    kind = Sdf.ValueTypeNames.DoubleArray if value is None else Sdf.GetValueTypeNameForValue(value)
    attr = prim.CreateAttribute("kata:drivers:weights", kind)
    if value is not None:
        attr.Set(value)
    attr.SetCustomDataByKey("kata:shape", shape)
    if name is not None:
        attr.SetCustomDataByKey("kata:name", name)
    stage.GetRootLayer().Save()

    back, report = kata.io.external.read(out)
    assert set(back) == {"skeleton", "mapping"}
    assert isinstance(back["mapping"], Data)
    assert back["mapping"].to_plain() == mapping
    assert any("kata:drivers" in loss and reason in loss for loss in report["losses"])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_usd_rejects_nonfinite_driver_arrays(bad: float, dtype: type[np.float32 | np.float64]) -> None:
    driver = Data({"kind": "pose_driver"}, {"weights": np.array([0.0, bad], dtype=dtype)})
    with pytest.raises(ValueError, match=r"kata:drivers.*weights.*finite"):
        kata.export_usd({"skeleton": _make_helper_rig()}, drivers=driver)


def test_usd_keeps_scalar_and_empty_float_arrays(tmp_path: Path) -> None:
    arrays = {"scalar": np.array(1.25, np.float32), "empty/table": np.empty((0, 3), np.float64)}
    out = tmp_path / "arrays.usdc"
    kata.export_usd({"skeleton": _make_helper_rig()}, path=out, drivers=Data({}, arrays))
    back, report = kata.io.external.read(out)
    assert not report["losses"]
    drivers = back["drivers"]
    assert isinstance(drivers, Data)
    for name, array in arrays.items():
        np.testing.assert_array_equal(drivers.arrays[name], array, strict=True)


def test_usd_roundtrips_aim_driver_and_texture_transform(tmp_path: Path) -> None:
    skel = rig.append_chains(chains=[[("shoulder", [0, 1, 0]), ("upper_arm", [0.2, 1, 0]), ("forearm", [0.5, 1, 0])]])
    twisted = rig.twist_chain(skel, "upper_arm", "forearm", count=1, mode="proximal")
    quad = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4).replace(
        corner={"uv": np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)},
        whole={"materials": ("material/skin",)},
    )
    tf = {"offset": [0.25, 0.5], "scale": [0.5, 2.0], "rotation": 0.5}
    values = {
        "skeleton": twisted["skeleton"],
        "drivers": twisted["drivers"],
        "part/quad": quad,
        "material/skin": Data({"open_pbr": {"base_color": {"image": "image/albedo", "transform": tf}}}),
        "image/albedo": kata.Image(np.full((2, 2, 4), [200, 150, 100, 255], dtype=np.uint8), "srgb"),
    }
    out = tmp_path / "aim_and_tf.usda"
    _, report = kata.export_usd(values, path=out)
    assert not report["losses"]

    # Verify both ND_place2d_vector2 (mtlx) and UsdTransform2d (preview) were authored.
    text = out.read_text(encoding="utf-8")
    assert "ND_place2d_vector2" in text
    assert "UsdTransform2d" in text

    back, read_report = kata.io.external.read(out)
    assert not read_report["losses"]
    back_drivers = back["drivers"]
    back_mat = back["material/skin"]
    assert isinstance(back_drivers, Data)
    assert isinstance(back_mat, Data)
    assert back_drivers.to_plain() == twisted["drivers"].to_plain()
    got_tf = back_mat.value["open_pbr"]["base_color"]["transform"]
    assert got_tf["offset"] == pytest.approx(tf["offset"])
    assert got_tf["scale"] == pytest.approx(tf["scale"])
    assert got_tf["rotation"] == pytest.approx(tf["rotation"])

    # Verify UsdPreviewSurface-only read also recovers UsdTransform2d cleanly.
    stage = Usd.Stage.Open(str(out))
    mat_prim = stage.GetPrimAtPath("/Character/Materials/skin")
    mat_prim.RemoveProperty("outputs:mtlx:surface")
    stage.GetRootLayer().Save()
    preview_back, _ = kata.io.external.read(out)
    preview_mat = preview_back["material/skin"]
    assert isinstance(preview_mat, Data)
    got_preview_tf = preview_mat.value["open_pbr"]["base_color"]["transform"]
    assert got_preview_tf["offset"] == pytest.approx(tf["offset"])
    assert got_preview_tf["scale"] == pytest.approx(tf["scale"])
    assert got_preview_tf["rotation"] == pytest.approx(tf["rotation"])


def _usd_vec2(prim: Usd.Prim, name: str, default: tuple[float, float]) -> tuple[float, float]:
    attr = prim.GetAttribute(f"inputs:{name}")
    if not attr or not attr.HasAuthoredValue():
        return default
    v = attr.Get()
    return (float(v[0]), float(v[1]))


def _usd_flt(prim: Usd.Prim, name: str, default: float = 0.0) -> float:
    attr = prim.GetAttribute(f"inputs:{name}")
    return float(attr.Get()) if attr and attr.HasAuthoredValue() else default


@pytest.mark.parametrize(
    "tf",
    [
        {"offset": [0.25, 0.5], "scale": [0.5, 2.0], "rotation": 0.35},
        {"offset": [-0.15, 0.3], "scale": [3.0, -0.5], "rotation": -1.1},
        {"scale": [1.0, 2.0]},
        {"offset": [0.4, 0.7], "scale": [0.0, 2.0], "rotation": 0.8},
        {"offset": [0.2, 0.8], "scale": [1.5, 0.0], "rotation": -0.4},
    ],
)
def test_usd_texture_transform_matches_gltf_usd_transform2d_and_mtlx_place2d(
    tmp_path: Path, tf: dict[str, Any]
) -> None:
    quad = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4).replace(
        corner={"uv": np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)},
        whole={"materials": ("material/skin",)},
    )
    values: dict[str, kata.Geometry | kata.Image | Data] = {
        "part/quad": quad,
        "material/skin": Data({"open_pbr": {"base_color": {"image": "image/albedo", "transform": tf}}}),
        "image/albedo": kata.Image(np.full((2, 2, 4), [200, 150, 100, 255], dtype=np.uint8), "srgb"),
    }
    out = tmp_path / "uv_xform.usda"
    _, report = kata.export_usd(values, path=out)
    assert not report["losses"]

    stage = Usd.Stage.Open(str(out))
    place = stage.GetPrimAtPath("/Character/Materials/skin/mtlx_place2d_base_color")
    xform = stage.GetPrimAtPath("/Character/Materials/skin/preview_xform_diffuseColor")
    assert place.IsValid()
    assert xform.IsValid()

    m_scale = _usd_vec2(place, "scale", (1.0, 1.0))
    m_offset = _usd_vec2(place, "offset", (0.0, 0.0))
    m_rot = _usd_flt(place, "rotate", 0.0)
    assert abs(m_scale[0]) > 1e-12
    assert abs(m_scale[1]) > 1e-12
    assert math.isfinite(m_scale[0])
    assert math.isfinite(m_scale[1])

    p_scale = _usd_vec2(xform, "scale", (1.0, 1.0))
    p_trans = _usd_vec2(xform, "translation", (0.0, 0.0))
    p_rot = _usd_flt(xform, "rotation", 0.0)

    ou, ov = tf.get("offset", [0.0, 0.0])
    su, sv = tf.get("scale", [1.0, 1.0])
    rot = float(tf.get("rotation", 0.0))
    cg, sg = math.cos(rot), math.sin(rot)
    cp, sp = math.cos(math.radians(p_rot)), math.sin(math.radians(p_rot))
    cm, sm = math.cos(math.radians(m_rot)), math.sin(math.radians(m_rot))

    for u, vg in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.37, 0.61), (-0.2, 1.4)):
        want_usd = (su * cg * u + sv * sg * vg + ou, 1.0 - (-su * sg * u + sv * cg * vg + ov))
        vu = 1.0 - vg
        px, py = p_scale[0] * u, p_scale[1] * vu
        assert (cp * px - sp * py + p_trans[0], sp * px + cp * py + p_trans[1]) == pytest.approx(want_usd, abs=1e-5)
        bx, by = u / m_scale[0], vu / m_scale[1]
        assert (cm * bx + sm * by - m_offset[0], -sm * bx + cm * by - m_offset[1]) == pytest.approx(want_usd, abs=1e-5)

    back_mtlx, _ = kata.io.external.read(out)
    mat_mtlx = back_mtlx["material/skin"]
    assert isinstance(mat_mtlx, Data)

    stage.GetPrimAtPath("/Character/Materials/skin").RemoveProperty("outputs:mtlx:surface")
    stage.GetRootLayer().Save()
    back_prev, _ = kata.io.external.read(out)
    mat_prev = back_prev["material/skin"]
    assert isinstance(mat_prev, Data)

    for mat in (mat_mtlx, mat_prev):
        recovered = mat.value["open_pbr"]["base_color"]["transform"]
        assert recovered.get("offset", [0.0, 0.0]) == pytest.approx([ou, ov], abs=1e-5)
        assert recovered.get("scale", [1.0, 1.0]) == pytest.approx([su, sv], abs=1e-5)
        assert recovered.get("rotation", 0.0) == pytest.approx(rot, abs=1e-5)


@pytest.mark.parametrize("ext", ["usdz", "usda", "usdc"])
def test_usd_roundtrips_multiple_pose_drivers_alongside_joint_rules(
    tmp_path: Path, ext: Literal["usdz", "usda", "usdc"]
) -> None:
    rest = _make_helper_rig()
    drv_a, _ = rig.fit_pose_driver(
        rest,
        driver_joints=["hinge"],
        driven_joints=["slide_helper"],
        morphs=["bend_a"],
        samples={"bend_a": _pose_with_helpers(rest, angle_deg=60, slide_y=0.03, rot_only_deg=0)},
    )
    drv_b, _ = rig.fit_pose_driver(
        rest,
        driver_joints=["hinge"],
        morphs=["bend_b"],
        samples={"bend_b": _pose_with_helpers(rest, angle_deg=60, slide_y=0.0, rot_only_deg=25)},
    )
    part = kata.Geometry.polygons([[0, 0, 0], [0.2, 0, 0], [0.2, 0.2, 0]], [0, 1, 2]).replace(
        point={
            "skin_joint": np.array([[1], [2], [3]], dtype=np.uint16),
            "skin_weight": np.array([[1.0], [1.0], [1.0]], dtype=np.float32),
            "morph/bend_a": np.array([[0.0, 0.02, 0.0], [0.0, 0.02, 0.0], [0.0, 0.02, 0.0]], dtype=np.float32),
            "morph/bend_b": np.array([[0.0, 0.0, 0.01], [0.0, 0.0, 0.01], [0.0, 0.0, 0.01]], dtype=np.float32),
        },
        whole={"joints": list(rest.names)},
    )
    rules = {"rot_helper": {"source": "hinge", "weight": 0.25, "roll": "Z"}}
    values: dict[str, kata.Geometry | Skeleton | Data] = {
        "part/arm": part,
        "skeleton": rest,
        "drivers": Data(rules),
        "rig/arm.L": drv_a,
        "rig_arm_L": drv_b,
    }
    out = tmp_path / f"multi_drivers.{ext}"
    _, report = kata.export_usd(values, path=out)
    assert not report["losses"]

    back, read = kata.io.external.read(out)
    assert not read["losses"]
    assert isinstance(back["drivers"], Data)
    assert back["drivers"].to_plain() == rules
    for slot, expected in (("rig/arm.L", drv_a), ("rig_arm_L", drv_b)):
        got = back[slot]
        assert isinstance(got, Data)
        assert got.value == expected.value
        assert got.arrays.keys() == expected.arrays.keys()
        for key, arr in expected.arrays.items():
            np.testing.assert_array_equal(got.arrays[key], arr, strict=True)

    turns = {"hinge": {"z": 45}}
    before = kata.posed(values, turns=turns)["part/arm"]
    after = kata.posed(back, turns=turns)["part/arm"]
    assert isinstance(before, kata.Geometry)
    assert isinstance(after, kata.Geometry)
    np.testing.assert_allclose(after.point["position"], before.point["position"], atol=1e-6)


def test_usd_explicit_drivers_keeps_pose_driver_slots(tmp_path: Path) -> None:
    rest = _make_helper_rig()
    drv, _ = rig.fit_pose_driver(
        rest,
        driver_joints=["hinge"],
        driven_joints=["slide_helper"],
        morphs=["bend"],
        samples={"bend": _pose_with_helpers(rest, angle_deg=60, slide_y=0.03, rot_only_deg=0)},
    )
    override_rules = {"rot_helper": {"source": "hinge", "weight": 0.5, "roll": "Z"}}
    values: dict[str, Skeleton | Data] = {
        "skeleton": rest,
        "drivers": Data({"rot_helper": {"source": "hinge", "weight": 0.1, "roll": "Z"}}),
        "rig/arm.L": drv,
    }
    out = tmp_path / "explicit_drivers.usdc"
    _, report = kata.export_usd(values, path=out, drivers=override_rules)
    assert not report["losses"]
    back, read = kata.io.external.read(out)
    assert not read["losses"]
    assert isinstance(back["drivers"], Data)
    assert back["drivers"].to_plain() == override_rules
    assert isinstance(back["rig/arm.L"], Data)
    assert back["rig/arm.L"].value == drv.value


@pytest.mark.parametrize("ext", ["usdz", "usda", "usdc"])
def test_usd_preserves_chained_pose_driver_order_when_names_are_reversed(
    tmp_path: Path, ext: Literal["usdz", "usda", "usdc"]
) -> None:
    skel = rig.append_chains(
        chains=[[("root", [0, 0, 0]), ("hinge", [1, 0, 0]), ("help", [1, 0.2, 0]), ("tip", [1, 0.4, 0])]]
    )
    bent_a = rig.pose_skeleton(skel, turns={"hinge": {"z": 90}, "help": {"z": 40}})
    drv_first, _ = rig.fit_pose_driver(skel, driver_joints=["hinge"], driven_joints=["help"], samples={"b": bent_a})
    bent_b = rig.pose_skeleton(skel, turns={"help": {"z": 40}, "tip": {"z": 60}})
    drv_second, _ = rig.fit_pose_driver(skel, driver_joints=["help"], driven_joints=["tip"], samples={"b": bent_b})
    part = kata.Geometry.polygons([[1, 0.4, 0], [1.2, 0.4, 0], [1, 0.6, 0]], [0, 1, 2]).replace(
        point={
            "skin_joint": np.full((3, 1), 3, dtype=np.uint16),
            "skin_weight": np.ones((3, 1), dtype=np.float32),
        },
        whole={"joints": list(skel.names)},
    )
    # Deliberately name the first stage after the second alphabetically.
    values: dict[str, kata.Geometry | Skeleton | Data] = {
        "part/a": part,
        "skeleton": skel,
        "z/first": drv_first,
        "a/second": drv_second,
    }
    turns = {"hinge": {"z": 90}}
    expected = kata.posed(values, turns=turns)["part/a"]
    reversed_order = {"part/a": part, "skeleton": skel, "a/second": drv_second, "z/first": drv_first}
    wrong = kata.posed(reversed_order, turns=turns)["part/a"]
    assert isinstance(expected, kata.Geometry)
    assert isinstance(wrong, kata.Geometry)
    assert np.linalg.norm(expected.point["position"] - wrong.point["position"], axis=1).max() > 0.1

    out = tmp_path / f"chained.{ext}"
    _, report = kata.export_usd(values, path=out)
    assert not report["losses"]
    back, read = kata.io.external.read(out)
    assert not read["losses"]
    keys = list(back)
    assert keys.index("z/first") < keys.index("a/second")
    actual = kata.posed(back, turns=turns)["part/a"]
    assert isinstance(actual, kata.Geometry)
    np.testing.assert_allclose(actual.point["position"], expected.point["position"], atol=1e-6)


@pytest.mark.parametrize("slot", ["", "part/drv", "image/drv"])
def test_usd_rejects_reserved_or_empty_pose_driver_slot_on_write(slot: str) -> None:
    rest = _make_helper_rig()
    drv = Data({"kind": "pose_driver"})
    expected = r"reserved slot name.*move it to another slot" if slot else r"invalid pose driver slot name.*non-empty"
    with pytest.raises(ValueError, match=expected):
        kata.export_usd({"skeleton": rest, slot: drv})


@pytest.mark.parametrize("slot", ["", "skeleton", "mapping", "drivers", "part/drv", "material/drv", "image/drv"])
def test_write_kinematics_rejects_reserved_or_empty_pose_driver_slot(slot: str) -> None:
    pxr = load_pxr()
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/Character/Skeleton", "Skeleton")
    expected = r"reserved slot name.*move it to another slot" if slot else r"invalid pose driver slot name.*non-empty"
    with pytest.raises(ValueError, match=expected):
        write_kinematics(pxr, prim, {"pose_drivers": {slot: ({"kind": "pose_driver"}, {})}}, [0], [0])


def test_usd_reports_dropped_pose_drivers_when_skeleton_absent() -> None:
    rest = _make_helper_rig()
    drv, _ = rig.fit_pose_driver(
        rest,
        driver_joints=["hinge"],
        morphs=["bend"],
        samples={"bend": _pose_with_helpers(rest, angle_deg=60, slide_y=0.0, rot_only_deg=0)},
    )
    tri = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    _, report = kata.export_usd({"part/tri": tri, "rig/shoulder.L": drv})
    assert any("rig/shoulder.L" in loss for loss in report["losses"])


def test_malformed_usd_pose_driver_drops_only_bad_entry(tmp_path: Path) -> None:
    rest = _make_helper_rig()
    good_drv, _ = rig.fit_pose_driver(
        rest,
        driver_joints=["hinge"],
        morphs=["bend"],
        samples={"bend": _pose_with_helpers(rest, angle_deg=60, slide_y=0.0, rot_only_deg=0)},
    )
    out = tmp_path / "corrupt_pose_drivers.usda"
    tri = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    kata.export_usd({"part/tri": tri, "skeleton": rest, "rig/good.L": good_drv}, path=out)

    stage = Usd.Stage.Open(str(out))
    prim = stage.GetPrimAtPath("/Character/Skeleton")
    # Bad JSON and non-finite JSON constants in both drivers and poseDrivers
    prim.CreateAttribute("kata:drivers", Sdf.ValueTypeNames.String, custom=True).Set('{"x":NaN}')
    prim.CreateAttribute("kata:poseDrivers:bad_json", Sdf.ValueTypeNames.String, custom=True).Set("not-json")
    prim.CreateAttribute("kata:poseDrivers:nan_json", Sdf.ValueTypeNames.String, custom=True).Set(
        '{"kind":"pose_driver","radius":NaN}'
    )
    # Non-string header and non-dict JSON header
    prim.CreateAttribute("kata:poseDrivers:int_hdr", Sdf.ValueTypeNames.Int, custom=True).Set(7)
    prim.CreateAttribute("kata:poseDrivers:list_hdr", Sdf.ValueTypeNames.String, custom=True).Set("[1,2]")
    # Wrong kind in JSON object
    prim.CreateAttribute("kata:poseDrivers:wrong_kind", Sdf.ValueTypeNames.String, custom=True).Set('{"kind":"other"}')
    # Relationship instead of attribute, and relationship under a valid header
    prim.CreateRelationship("kata:poseDrivers:bad_rel", custom=True)
    prim.CreateAttribute("kata:poseDrivers:rel_arr", Sdf.ValueTypeNames.String, custom=True).Set(
        '{"kind":"pose_driver"}'
    )
    prim.CreateRelationship("kata:poseDrivers:rel_arr:badrel", custom=True)
    # Extra nested namespace under poseDrivers
    prim.CreateAttribute("kata:poseDrivers:deep_ns", Sdf.ValueTypeNames.String, custom=True).Set(
        '{"kind":"pose_driver"}'
    )
    prim.CreateAttribute("kata:poseDrivers:deep_ns:a:b", Sdf.ValueTypeNames.DoubleArray, custom=True).Set(
        Vt.DoubleArray([1.0])
    )
    # Duplicate array kata:name inside one pose_driver table
    prim.CreateAttribute("kata:poseDrivers:dup_arr", Sdf.ValueTypeNames.String, custom=True).Set(
        '{"kind":"pose_driver"}'
    )
    for suffix in ("arr_a", "arr_b"):
        arr_attr = prim.CreateAttribute(
            f"kata:poseDrivers:dup_arr:{suffix}", Sdf.ValueTypeNames.DoubleArray, custom=True
        )
        arr_attr.Set(Vt.DoubleArray([1.0]))
        arr_attr.SetCustomDataByKey("kata:shape", Vt.IntArray([1]))
        arr_attr.SetCustomDataByKey("kata:name", "weights")
    # Non-finite float array under poseDrivers
    prim.CreateAttribute("kata:poseDrivers:nan_arr", Sdf.ValueTypeNames.String, custom=True).Set(
        '{"kind":"pose_driver"}'
    )
    nan_attr = prim.CreateAttribute("kata:poseDrivers:nan_arr:weights", Sdf.ValueTypeNames.DoubleArray, custom=True)
    nan_attr.Set(Vt.DoubleArray([np.nan]))
    nan_attr.SetCustomDataByKey("kata:shape", Vt.IntArray([1]))
    # Orphan array without header
    orphan = prim.CreateAttribute("kata:poseDrivers:orphan:weights", Sdf.ValueTypeNames.DoubleArray, custom=True)
    orphan.Set(Vt.DoubleArray([1.0]))
    orphan.SetCustomDataByKey("kata:shape", Vt.IntArray([1]))
    # Collides with existing mesh slot part/tri
    collide = prim.CreateAttribute("kata:poseDrivers:collide", Sdf.ValueTypeNames.String, custom=True)
    collide.Set('{"kind":"pose_driver"}')
    collide.SetCustomDataByKey("kata:name", "part/tri")
    # Empty custom name
    empty = prim.CreateAttribute("kata:poseDrivers:empty_name", Sdf.ValueTypeNames.String, custom=True)
    empty.Set('{"kind":"pose_driver"}')
    empty.SetCustomDataByKey("kata:name", "")
    # Invalid kata:order customData
    bad_order = prim.CreateAttribute("kata:poseDrivers:bad_order", Sdf.ValueTypeNames.String, custom=True)
    bad_order.Set('{"kind":"pose_driver"}')
    bad_order.SetCustomDataByKey("kata:order", -1)
    # Duplicate slot name
    dup = prim.CreateAttribute("kata:poseDrivers:zzz_dup", Sdf.ValueTypeNames.String, custom=True)
    dup.Set('{"kind":"pose_driver"}')
    dup.SetCustomDataByKey("kata:name", "rig/good.L")
    stage.GetRootLayer().Save()

    back, report = kata.io.external.read(out)
    assert set(back) == {"part/tri", "skeleton", "rig/good.L"}
    assert isinstance(back["part/tri"], kata.Geometry)
    assert isinstance(back["rig/good.L"], Data)
    assert back["rig/good.L"].value == good_drv.value
    losses = "\n".join(report["losses"])
    for needle in (
        "kata:drivers",
        "bad_json",
        "nan_json",
        "int_hdr",
        "list_hdr",
        "wrong_kind",
        "bad_rel",
        "rel_arr",
        "deep_ns",
        "dup_arr",
        "nan_arr",
        "orphan",
        "collide",
        "empty_name",
        "bad_order",
        "zzz_dup",
    ):
        assert needle in losses
