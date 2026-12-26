"""Custom Skeleton attributes in the same joint order as UsdSkel."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.usd._pxr import load_pxr
from kata.kernels.usd.paths import ScopeNamer

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from kata.kernels.usd._pxr import PxrModules

_INHERIT = "kata:inheritScale"
_FOLLOW = "kata:follow"
_TABLES = ("mapping", "drivers")


def _check_column(name: str, rows: NDArray[Any], count: int) -> None:
    dtype = np.bool_ if name == _INHERIT else np.int32
    if rows.shape != (count,) or rows.dtype != dtype:
        message = f"{name} requires one {np.dtype(dtype)} per joint ({count}), got {rows.shape} {rows.dtype}"
        raise ValueError(message)
    if name == _FOLLOW and np.any((rows < -1) | (rows >= count) | (rows == np.arange(count))):
        message = f"{name} targets must be -1 or a different joint index in [0, {count})"
        raise ValueError(message)


def _check_array(prefix: str, name: str, array: NDArray[Any]) -> None:
    if not isinstance(name, str) or not name:
        message = f"{prefix} requires a non-empty string for kata:name, got {name!r}"
        raise ValueError(message)
    if array.dtype not in (np.float64, np.float32):
        message = f"{prefix} array {name!r} requires float32 or float64, got {array.dtype}"
        raise TypeError(message)
    if not np.isfinite(array).all():
        message = f"{prefix} array {name!r} requires finite values"
        raise ValueError(message)


def _write_table(pxr: PxrModules, prim: Any, key: str, data: Any, arrays: Mapping[str, NDArray[Any]]) -> None:
    prefix = f"kata:{key}"
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    prim.CreateAttribute(prefix, pxr.sdf.ValueTypeNames.String, custom=True).Set(encoded)
    names = ScopeNamer(arrays)
    for name, array in arrays.items():
        _check_array(prefix, name, array)
        kind = "DoubleArray" if array.dtype == np.float64 else "FloatArray"
        attr = prim.CreateAttribute(f"{prefix}:{names[name]}", getattr(pxr.sdf.ValueTypeNames, kind), custom=True)
        attr.Set(getattr(pxr.vt, kind).FromNumpy(array.ravel()))
        # A flat array alone cannot distinguish (0, n) from (n, 0) in a fitted driver.
        attr.SetCustomDataByKey("kata:shape", pxr.vt.IntArray(array.shape))
        if name != names[name]:
            attr.SetCustomDataByKey("kata:name", name)


def write_kinematics(
    pxr: PxrModules, prim: Any, rig: Mapping[str, Any], order: list[int], old_to_new: list[int]
) -> None:
    if (inherit := rig.get("inherit_scales")) is not None:
        _check_column(_INHERIT, inherit, len(order))
        if not inherit.all():
            flags = pxr.vt.BoolArray.FromNumpy(inherit[order])
            prim.CreateAttribute(_INHERIT, pxr.sdf.ValueTypeNames.BoolArray, custom=True).Set(flags)
    if (follow := rig.get("follows")) is not None:
        _check_column(_FOLLOW, follow, len(order))
        if (follow >= 0).any():
            targets = pxr.vt.IntArray([old_to_new[i] if i >= 0 else -1 for i in follow[order]])
            prim.CreateAttribute(_FOLLOW, pxr.sdf.ValueTypeNames.IntArray, custom=True).Set(targets)
    for key in _TABLES:
        if key in rig:
            _write_table(pxr, prim, key, *rig[key])


def _read_table(prim: Any, prefix: str, raw: str) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    data = json.loads(raw)
    if not isinstance(data, dict):
        message = "expected a JSON object"
        raise TypeError(message)
    pxr = load_pxr()
    arrays = {}
    for attr in prim.GetAuthoredPropertiesInNamespace(prefix):
        if not isinstance(attr, pxr.usd.Attribute):
            message = f"{attr.GetName()} must be an attribute"
            raise TypeError(message)
        value = attr.Get()
        # NumPy infers float64 even for an empty USD string array.
        if not isinstance(value, (pxr.vt.FloatArray, pxr.vt.DoubleArray)):
            message = f"{attr.GetName()} requires a float[] or double[] value"
            raise TypeError(message)
        shape = np.asarray(attr.GetCustomDataByKey("kata:shape"))
        if (
            shape.ndim != 1
            or shape.dtype.kind not in "iu"
            or (shape < 0).any()
            or math.prod(shape.tolist()) != len(value)
        ):
            message = f"{attr.GetName()} has invalid kata:shape {shape} for {len(value)} values"
            raise ValueError(message)
        custom_name = attr.GetCustomDataByKey("kata:name")
        name = attr.GetBaseName() if custom_name is None else custom_name
        array = np.asarray(value)
        _check_array(prefix, name, array)
        arrays[name] = array.reshape(tuple(shape))
    return data, arrays


def read_kinematics(prim: Any, count: int, report: dict[str, list[str]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, name in (("inherit_scales", _INHERIT), ("follows", _FOLLOW)):
        if (raw := prim.GetAttribute(name).Get()) is None:
            continue
        rows = np.asarray(raw)
        try:
            _check_column(name, rows, count)
        except ValueError as err:
            report["losses"].append(f"USD skeleton: dropped {err}")
        else:
            result[key] = rows
    for key in _TABLES:
        prefix = f"kata:{key}"
        if (raw := prim.GetAttribute(prefix).Get()) is not None:
            try:
                result[key] = _read_table(prim, prefix, raw)
            except (TypeError, ValueError) as err:
                report["losses"].append(f"USD skeleton: dropped invalid {prefix} ({err})")
    return result
