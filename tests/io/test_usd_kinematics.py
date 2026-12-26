"""USD joint metadata must survive sorting, serialization, and re-evaluation of a fitted driver."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
from pxr import Sdf, Usd, Vt

import kata
from kata import Data, Skeleton
from kata.algorithms import rig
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
