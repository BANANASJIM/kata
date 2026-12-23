"""Pure-data VRMC_springBone 1.0 chain normalization and profile interpolation helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

_MIN_CHAIN_JOINTS = 2
_PAIR_LEN = 2
_VEC3_LEN = 3


def parse_finite_real(item: Any, label: str) -> float:
    """Validate that `item` is a finite real scalar (rejecting booleans) and return it as `float`."""
    if isinstance(item, bool | np.bool_) or not isinstance(item, int | float | np.integer | np.floating):
        msg = f"{label} must be real numbers, got {type(item).__name__}"
        raise TypeError(msg)
    val = float(item)
    if not math.isfinite(val):
        msg = f"{label} must be finite, got {item!r}"
        raise ValueError(msg)
    return val


def resolve_joint_profile(value: float | Sequence[float], count: int, name: str) -> list[float]:
    """Expand a scalar, `(root, tip)` linear ramp pair, or per-joint sequence to `count` floats."""
    if isinstance(value, bool | np.bool_):
        msg = f"{name} must be a real number or sequence of real numbers, got bool"
        raise TypeError(msg)
    if isinstance(value, int | float | np.integer | np.floating):
        return [parse_finite_real(value, name)] * count
    if isinstance(value, str | bytes | bytearray) or not isinstance(value, Sequence | np.ndarray):
        msg = f"{name} must be a real number, (root, tip) pair, or per-joint sequence, got {type(value).__name__}"
        raise TypeError(msg)
    items = [parse_finite_real(item, f"{name} profile entries") for item in value]
    if len(items) == count:
        return items
    if len(items) == _PAIR_LEN:
        root_v, tip_v = items
        if count <= 1:
            return [root_v] * count
        active = count - 1
        if active == 1:
            return [root_v, tip_v]
        # Interpolate (root, tip) across the active non-leaf joints and repeat tip on the terminal leaf.
        ramp = [root_v + (tip_v - root_v) * (idx / (active - 1)) for idx in range(active)]
        ramp.append(tip_v)
        return ramp
    msg = f"{name} profile must be a scalar, a (root, tip) pair, or match chain length {count}; got length {len(items)}"
    raise ValueError(msg)


def _chain_collider_groups(
    chain_name: str,
    collider_groups: Sequence[str] | Mapping[str, Sequence[str]],
) -> list[str]:
    if isinstance(collider_groups, Mapping):
        if chain_name not in collider_groups:
            return []
        return [str(g) for g in collider_groups[chain_name]]
    return [str(g) for g in collider_groups]


def normalize_chains_to_springs(  # noqa: PLR0913
    chains: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
    *,
    collider_groups: Sequence[str] | Mapping[str, Sequence[str]],
    stiffness_force: float | Sequence[float],
    drag_force: float | Sequence[float],
    gravity_power: float | Sequence[float],
    gravity_dir: Sequence[float],
    hit_radius: float | Sequence[float],
    center: str | None = None,
) -> list[dict[str, Any]]:
    """Build `VRMC_springBone` 1.0 `springs` entries from named or anonymous joint-name chains."""
    if isinstance(chains, str | bytes | bytearray):
        msg = "chains must be a mapping of chain names or sequence of joint-name sequences"
        raise TypeError(msg)
    if center is not None and (not isinstance(center, str) or not center):
        msg = f"center must be a non-empty joint name or None, got {center!r}"
        raise ValueError(msg)
    gdir = [parse_finite_real(v, "gravity_dir") for v in gravity_dir]
    if len(gdir) != _VEC3_LEN:
        msg = f"gravity_dir must have length 3, got {len(gdir)}"
        raise ValueError(msg)
    items: list[tuple[str, Sequence[str]]] = (
        [(str(name), seq) for name, seq in chains.items()]
        if isinstance(chains, Mapping)
        else [(f"chain_{i}", seq) for i, seq in enumerate(chains)]
    )
    springs: list[dict[str, Any]] = []
    for name, seq in items:
        if isinstance(seq, str | bytes | bytearray) or not isinstance(seq, Sequence):
            msg = f"chain {name!r} must be a sequence of joint names, got {type(seq).__name__}"
            raise TypeError(msg)
        count = len(seq)
        if count < _MIN_CHAIN_JOINTS:
            msg = f"chain {name!r} must contain at least {_MIN_CHAIN_JOINTS} joints; got {count}"
            raise ValueError(msg)
        stiff_prof = resolve_joint_profile(stiffness_force, count, "stiffness_force")
        drag_prof = resolve_joint_profile(drag_force, count, "drag_force")
        grav_prof = resolve_joint_profile(gravity_power, count, "gravity_power")
        rad_prof = resolve_joint_profile(hit_radius, count, "hit_radius")
        joints_list = [
            {
                "joint": str(j),
                "hit_radius": rad_prof[idx],
                "stiffness": stiff_prof[idx],
                "gravity_power": grav_prof[idx],
                "gravity_dir": list(gdir),
                "drag_force": drag_prof[idx],
            }
            for idx, j in enumerate(seq)
        ]
        springs.append(
            {
                "name": name,
                "joints": joints_list,
                "collider_groups": _chain_collider_groups(name, collider_groups),
                "center": center,
            }
        )
    return springs


def _validate_collider_groups(
    active_groups: Sequence[str] | Mapping[str, Sequence[str]],
    available: Mapping[str, Any],
) -> None:
    if isinstance(active_groups, Mapping):
        referenced = {str(g) for gs in active_groups.values() for g in gs}
    else:
        if isinstance(active_groups, str | bytes | bytearray):
            msg = "collider_groups must be a sequence of group names or a per-chain mapping"
            raise TypeError(msg)
        referenced = {str(g) for g in active_groups}
    unknown_groups = sorted(referenced - set(available))
    if unknown_groups:
        msg = f"unknown collider_groups {unknown_groups}; available collider_groups: {sorted(available)}"
        raise ValueError(msg)


def merge_spring_bones(  # noqa: PLR0913
    *,
    chains: Mapping[str, Sequence[str]] | Sequence[Sequence[str]] | None = None,
    base_spring_bones: Mapping[str, Any] | None = None,
    colliders: Mapping[str, Any] | None = None,
    collider_groups: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
    stiffness_force: float | Sequence[float] = 1.0,
    drag_force: float | Sequence[float] = 0.4,
    gravity_power: float | Sequence[float] = 0.5,
    gravity_dir: Sequence[float] = (0.0, -1.0, 0.0),
    hit_radius: float | Sequence[float] = 0.02,
    center: str | None = None,
) -> dict[str, Any]:
    """Assemble a plain `VRMC_springBone` 1.0 dictionary from optional base data, colliders, and chains."""
    sb: dict[str, Any] = {"colliders": {}, "collider_groups": {}, "springs": []}
    if base_spring_bones is not None:
        sb["colliders"].update(dict(base_spring_bones.get("colliders", {})))
        sb["collider_groups"].update(
            {str(k): [str(c) for c in v] for k, v in base_spring_bones.get("collider_groups", {}).items()}
        )
        sb["springs"].extend(
            {**spring, "collider_groups": [str(g) for g in spring.get("collider_groups", ())]}
            for spring in base_spring_bones.get("springs", ())
        )

    added_groups: list[str] = []
    if colliders is not None:
        col_defs = dict(colliders.get("colliders", {}))
        col_groups = {str(k): [str(c) for c in v] for k, v in colliders.get("collider_groups", {}).items()}
        if col_defs and not col_groups:
            col_groups = {"default": sorted(col_defs)}
        sb["colliders"].update(col_defs)
        for gname, members in col_groups.items():
            existing = sb["collider_groups"].get(gname, [])
            sb["collider_groups"][gname] = list(dict.fromkeys([*existing, *members]))
        added_groups = sorted(col_groups)

    if chains is not None:
        active_groups: Sequence[str] | Mapping[str, Sequence[str]] = (
            sorted(sb["collider_groups"]) if collider_groups is None else collider_groups
        )
        _validate_collider_groups(active_groups, sb["collider_groups"])
        sb["springs"].extend(
            normalize_chains_to_springs(
                chains,
                collider_groups=active_groups,
                stiffness_force=stiffness_force,
                drag_force=drag_force,
                gravity_power=gravity_power,
                gravity_dir=gravity_dir,
                hit_radius=hit_radius,
                center=center,
            )
        )
    elif base_spring_bones is not None and (added_groups or collider_groups is not None):
        extra_groups: Sequence[str] | Mapping[str, Sequence[str]] = (
            added_groups if collider_groups is None else collider_groups
        )
        _validate_collider_groups(extra_groups, sb["collider_groups"])
        for spring in sb["springs"]:
            sname = str(spring.get("name") or "")
            to_attach = _chain_collider_groups(sname, extra_groups)
            if to_attach:
                spring["collider_groups"] = list(dict.fromkeys([*spring["collider_groups"], *to_attach]))
    return sb
