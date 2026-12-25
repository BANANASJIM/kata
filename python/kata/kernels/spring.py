"""Springs as `VRMC_springBone` 1.0 has them: chains, the numbers along them, and what they touch at rest."""

from __future__ import annotations

import fnmatch
import itertools
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import strands

if TYPE_CHECKING:
    from numpy.typing import NDArray

_MIN_CHAIN_JOINTS = 2
_PAIR_LEN = 2
_VEC3_LEN = 3
_TINY = 1e-12
_REACHED_M = 1e-4
# The cards around a joint count for its radius up to here; more would hold a wide bunch off a raised arm.
_WIDEST_HIT_M = 0.06
# Without gravity a style hangs at rest as it was modelled, which is how hair is commonly set up.
_STIFFNESS, _DRAG, _GRAVITY, _HIT_RADIUS_M = 1.0, 0.4, 0.0, 0.02

type Profile = float | Sequence[float]
type Profiles = Profile | Mapping[str, Profile]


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


def _for_each_chain(value: Profiles | None, chains: Sequence[str], default: Any, name: str) -> dict[str, Any]:
    """The value of each chain: one for all, or by names where `*` stands for anything; the last that fits counts."""
    if not isinstance(value, Mapping):
        return dict.fromkeys(chains, default if value is None else value)
    out = dict.fromkeys(chains, default)
    for pattern, given in value.items():
        if not (found := fnmatch.filter(chains, pattern)):
            msg = f"{name}: no chain is named {pattern!r}; the chains are {sorted(chains)}"
            raise ValueError(msg)
        out |= dict.fromkeys(found, given)
    return out


def clearances(
    worlds: Mapping[str, Any], colliders: Mapping[str, Any], point: Any
) -> dict[str, tuple[float, NDArray[np.float64]]]:
    """How far a point is from the skin of each collider, less than 0 inside, and the way there. `worlds` has the matrix
    of each joint."""
    out: dict[str, tuple[float, NDArray[np.float64]]] = {}
    for name, collider in colliders.items():
        world, shape = np.asarray(worlds[str(collider["joint"])], dtype=np.float64), collider["shape"]
        ends = [
            world[:3, :3] @ np.asarray(shape[key], float) + world[:3, 3] for key in ("offset", "tail") if key in shape
        ]
        along = ends[-1] - ends[0]
        share = np.clip((point - ends[0]) @ along / max(along @ along, _TINY), 0.0, 1.0)
        scale = np.linalg.norm(world[:3, :3], axis=0).max()
        way = ends[0] + share * along - point
        far = float(np.linalg.norm(way))
        out[name] = (far - shape["radius"] * scale, way / max(far, _TINY))
    return out


def _free_radii(
    joints: Sequence[str],
    active: Mapping[str, Any],
    worlds: Mapping[str, Any] | None,
    around: Mapping[str, NDArray[Any]] | None,
) -> float | list[float]:
    """For each joint the usual radius, or as far as the strands `around` it reach towards the nearest collider, and no
    more than it has room for where the chain hangs at rest."""
    if worlds is None or not active or any(joint not in worlds for joint in joints):
        return _HIT_RADIUS_M
    radii = []
    # A joint has the radius of the one after it, which is what it swings.
    for joint, after in itertools.pairwise(joints):
        root, tail = (np.asarray(worlds[name], dtype=np.float64)[:3, 3] for name in (joint, after))
        gap, way = min(clearances(worlds, active, tail).values(), key=lambda item: item[0])
        wanted = _HIT_RADIUS_M
        if around is not None:
            held = [around[name] for name in (joint, after) if name in around]
            offset = np.concatenate(held) - tail if held else np.zeros((0, 3))
            bone = (tail - root) / max(np.linalg.norm(tail - root), _TINY)
            aside = offset - np.outer(offset @ bone, bone)
            wanted = max(wanted, min(_WIDEST_HIT_M, float((aside @ way).max(initial=0.0))))
        radii.append(float(np.clip(gap, 0.0, wanted)))
    return [*radii, radii[-1]]


def pushed_at_rest(sb: Mapping[str, Any], worlds: Mapping[str, Any]) -> dict[str, str]:
    """The collider that reaches deepest into each spring as it stands, for those that one reaches."""
    out: dict[str, str] = {}
    for index, spring in enumerate(sb["springs"]):
        active = {
            name: sb["colliders"][name] for group in spring["collider_groups"] for name in sb["collider_groups"][group]
        }
        deepest = -_REACHED_M
        for row, after in itertools.pairwise(spring["joints"]):
            for name, (gap, _) in clearances(worlds, active, np.asarray(worlds[after["joint"]])[:3, 3]).items():
                if gap - row["hit_radius"] < deepest:
                    deepest, out[spring.get("name") or f"spring[{index}]"] = gap - row["hit_radius"], name
    return out


def chains_to_springs(  # noqa: PLR0913
    chains: Mapping[str, Mapping[str, Any]],
    colliders: Mapping[str, Any],
    members: Mapping[str, Sequence[str]],
    *,
    collider_groups: Sequence[str] | Mapping[str, Sequence[str]],
    stiffness_force: Profiles | None,
    drag_force: Profiles | None,
    gravity_power: Profiles | None,
    gravity_dir: Sequence[float],
    hit_radius: Profiles | None,
    center: str | None,
    worlds: Mapping[str, Any] | None,
    around: Mapping[str, NDArray[Any]] | None,
) -> list[dict[str, Any]]:
    """The `springs` of `VRMC_springBone` 1.0 for a table of chains."""
    if center is not None and (not isinstance(center, str) or not center):
        msg = f"center must be a non-empty joint name or None, got {center!r}"
        raise ValueError(msg)
    gdir = [parse_finite_real(v, "gravity_dir") for v in gravity_dir]
    if len(gdir) != _VEC3_LEN:
        msg = f"gravity_dir must have length 3, got {len(gdir)}"
        raise ValueError(msg)
    names = list(chains)
    given = {
        "stiffness": _for_each_chain(stiffness_force, names, _STIFFNESS, "stiffness_force"),
        "drag_force": _for_each_chain(drag_force, names, _DRAG, "drag_force"),
        "gravity_power": _for_each_chain(gravity_power, names, _GRAVITY, "gravity_power"),
        "hit_radius": _for_each_chain(hit_radius, names, None, "hit_radius"),
    }
    springs: list[dict[str, Any]] = []
    for name, row in chains.items():
        joints = row["joints"]
        if len(joints) < _MIN_CHAIN_JOINTS:
            msg = f"chain {name!r} must contain at least {_MIN_CHAIN_JOINTS} joints; got {len(joints)}"
            raise ValueError(msg)
        groups = _chain_collider_groups(name, collider_groups)
        if given["hit_radius"][name] is None:
            active = {each: colliders[each] for group in groups for each in members[group]}
            given["hit_radius"][name] = _free_radii(joints, active, worlds, around)
        profiles = {key: resolve_joint_profile(values[name], len(joints), key) for key, values in given.items()}
        springs.append(
            {
                "name": name,
                "joints": [
                    {"joint": joint, "gravity_dir": list(gdir), **{key: row[k] for key, row in profiles.items()}}
                    for k, joint in enumerate(joints)
                ],
                "collider_groups": groups,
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
    chains: Mapping[str, Any] | Sequence[Sequence[str]] | None = None,
    base_spring_bones: Mapping[str, Any] | None = None,
    colliders: Mapping[str, Any] | None = None,
    collider_groups: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
    stiffness_force: Profiles | None = None,
    drag_force: Profiles | None = None,
    gravity_power: Profiles | None = None,
    gravity_dir: Sequence[float] = (0.0, -1.0, 0.0),
    hit_radius: Profiles | None = None,
    center: str | None = None,
    worlds: Mapping[str, Any] | None = None,
    around: Mapping[str, NDArray[Any]] | None = None,
) -> dict[str, Any]:
    """Assemble a plain `VRMC_springBone` 1.0 dictionary from optional base data, colliders, and chains.

    `worlds` has the matrix of each joint at rest, to leave chains the room they have there, and `around` the points
    of strands that each joint moves.
    """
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
            chains_to_springs(
                strands.rows(chains),
                sb["colliders"],
                sb["collider_groups"],
                collider_groups=active_groups,
                stiffness_force=stiffness_force,
                drag_force=drag_force,
                gravity_power=gravity_power,
                gravity_dir=gravity_dir,
                hit_radius=hit_radius,
                center=center,
                worlds=worlds,
                around=around,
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
