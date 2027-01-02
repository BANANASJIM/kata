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
_POSE_DRIVERS = "kata:poseDrivers"
_POSE_DRIVER_DEPTH = 3
_RESERVED_SLOTS = frozenset({"skeleton", "mapping", "drivers"})
_RESERVED_PREFIXES = ("part/", "material/", "image/")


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


def _write_table(
    pxr: PxrModules,
    prim: Any,
    prefix: str,
    table: tuple[Any, Mapping[str, NDArray[Any]]],
    *,
    custom_name: str | None = None,
) -> Any:
    data, arrays = table
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    header = prim.CreateAttribute(prefix, pxr.sdf.ValueTypeNames.String, custom=True)
    header.Set(encoded)
    if custom_name is not None:
        header.SetCustomDataByKey("kata:name", custom_name)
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
    return header


def _reject_json_constant(token: str) -> Any:
    message = f"non-finite JSON constant {token!r}"
    raise ValueError(message)


def _check_pose_driver_slot(slot: object) -> str:
    if not isinstance(slot, str) or not slot:
        message = f"invalid pose driver slot name {slot!r}; use a non-empty slot name such as 'rig/shoulder.L'"
        raise ValueError(message)
    if slot in _RESERVED_SLOTS or slot.startswith(_RESERVED_PREFIXES):
        message = (
            f"reserved slot name {slot!r} cannot hold a pose driver in USD; "
            "move it to another slot such as 'rig/...' or pass it as drivers="
        )
        raise ValueError(message)
    return slot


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
            _write_table(pxr, prim, f"kata:{key}", rig[key])
    if pose_drivers := rig.get("pose_drivers"):
        for slot in pose_drivers:
            _check_pose_driver_slot(slot)
        slot_names = ScopeNamer(pose_drivers)
        for order_index, (slot, table) in enumerate(pose_drivers.items()):
            usd_id = slot_names[slot]
            header = _write_table(
                pxr,
                prim,
                f"{_POSE_DRIVERS}:{usd_id}",
                table,
                custom_name=slot if slot != usd_id else None,
            )
            # `kata.posed` evaluates chained pose drivers in slot order; record that order explicitly.
            header.SetCustomDataByKey("kata:order", order_index)


def _read_table(prim: Any, prefix: str, raw: str) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    data = json.loads(raw, parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        message = "expected a JSON object"
        raise TypeError(message)
    pxr = load_pxr()
    arrays: dict[str, NDArray[Any]] = {}
    for attr in prim.GetAuthoredPropertiesInNamespace(prefix):
        if attr.GetNamespace() != prefix:
            message = f"{attr.GetName()} has unexpected nested namespace"
            raise ValueError(message)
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
        if name in arrays:
            message = f"{attr.GetName()} duplicates array name {name!r}"
            raise ValueError(message)
        arrays[name] = array.reshape(tuple(shape))
    return data, arrays


def _pose_driver_slot(prop: Any, pxr: PxrModules, usd_id: str, taken: set[str]) -> tuple[str, str]:
    if not isinstance(prop, pxr.usd.Attribute):
        message = "must be an attribute"
        raise TypeError(message)
    raw = prop.Get()
    if not isinstance(raw, str):
        message = "expected a JSON string"
        raise TypeError(message)
    custom_name = prop.GetCustomDataByKey("kata:name")
    slot = _check_pose_driver_slot(usd_id if custom_name is None else custom_name)
    if slot in taken:
        message = f"duplicate slot name {slot!r}"
        raise ValueError(message)
    return slot, raw


def _read_pose_driver(
    prim: Any, prop: Any, pxr: PxrModules, usd_id: str, taken: set[str]
) -> tuple[str, tuple[dict[str, Any], dict[str, NDArray[Any]]]]:
    slot, raw = _pose_driver_slot(prop, pxr, usd_id, taken)
    data, arrays = _read_table(prim, f"{_POSE_DRIVERS}:{usd_id}", raw)
    if data.get("kind") != "pose_driver":
        message = f"expected kind='pose_driver', got {data.get('kind')!r}"
        raise ValueError(message)
    return slot, (data, arrays)


def _pose_driver_order(prop: Any, pxr: PxrModules, usd_id: str) -> tuple[int, int, str]:
    if not isinstance(prop, pxr.usd.Attribute):
        return (1, 0, usd_id)
    raw_order = prop.GetCustomDataByKey("kata:order")
    if raw_order is None:
        return (1, 0, usd_id)
    if isinstance(raw_order, bool) or not isinstance(raw_order, int) or raw_order < 0:
        message = f"invalid kata:order {raw_order!r}"
        raise ValueError(message)
    return (0, raw_order, usd_id)


def _read_pose_drivers(
    prim: Any, report: dict[str, list[str]]
) -> dict[str, tuple[dict[str, Any], dict[str, NDArray[Any]]]]:
    pxr = load_pxr()
    groups: dict[str, Any | None] = {}
    for prop in prim.GetAuthoredPropertiesInNamespace(_POSE_DRIVERS):
        parts = prop.SplitName()
        usd_id = parts[2]
        groups.setdefault(usd_id, None)
        if len(parts) == _POSE_DRIVER_DEPTH:
            groups[usd_id] = prop
    ordered: list[tuple[tuple[int, int, str], str, Any]] = []
    for usd_id in sorted(groups):
        prefix = f"{_POSE_DRIVERS}:{usd_id}"
        prop = groups[usd_id]
        if prop is None:
            report["losses"].append(f"USD skeleton: dropped invalid {prefix} (missing header attribute)")
            continue
        try:
            ordered.append((_pose_driver_order(prop, pxr, usd_id), usd_id, prop))
        except ValueError as err:
            report["losses"].append(f"USD skeleton: dropped invalid {prefix} ({err})")
    pose_drivers: dict[str, tuple[dict[str, Any], dict[str, NDArray[Any]]]] = {}
    for _, usd_id, prop in sorted(ordered, key=lambda item: item[0]):
        prefix = f"{_POSE_DRIVERS}:{usd_id}"
        try:
            slot, table = _read_pose_driver(prim, prop, pxr, usd_id, set(pose_drivers))
            pose_drivers[slot] = table
        except (TypeError, ValueError) as err:
            report["losses"].append(f"USD skeleton: dropped invalid {prefix} ({err})")
    return pose_drivers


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
    if pose_drivers := _read_pose_drivers(prim, report):
        result["pose_drivers"] = pose_drivers
    return result
