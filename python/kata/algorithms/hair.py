"""Hair built from editable guides or paired lock rails."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from kata.core import packing
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import native

_MIN_POINTS = 2
_PROFILES = ("width", "thickness", "twist")


def _curves(lines: list[Any]) -> Geometry:
    if not lines:
        message = "Give at least one curve"
        raise ValueError(message)
    ends = np.cumsum([len(line) for line in lines])
    starts = np.delete(np.arange(ends[-1]), ends - 1)
    return Geometry.polygons(np.concatenate(lines), []).replace(
        edge={"point": np.column_stack((starts, starts + 1))}, whole={"deliver": False}
    )


@register(id="hair_guides")
def hair_guides(*, guides: Mapping[str, Mapping[str, Any]]) -> Geometry:
    """Build named edge curves. Width, thickness and twist (degrees) are scalars or samples per point.

    Each guide needs points and width. Optional across sets the initial transverse direction, sides
    controls tube resolution and section supplies custom cross-section coordinates.

    >>> g = hair_guides(guides={"bang": {"points": [[0,1,0], [0,0,0]], "width": 0.2}})
    >>> g.edge["point"].tolist()
    [[0, 1]]
    """
    lines = []
    metadata = {}
    profiles: dict[str, list[Any]] = {name: [] for name in _PROFILES}
    start = 0
    for name, spec in sorted(guides.items()):
        points = spec["points"]
        count = len(points)
        if count < _MIN_POINTS:
            message = f"{name} needs at least two guide points"
            raise ValueError(message)
        lines.append(points)
        options = {k: v for k, v in spec.items() if k not in (*_PROFILES, "points")}
        metadata[name] = {**options, "start": start, "stop": start + count}
        for key, rows in profiles.items():
            samples = spec[key] if key == "width" else spec.get(key, 0)
            rows.append(np.broadcast_to(samples, count))
        start += count
    return _curves(lines).replace(
        point={f"hair_{key}": np.concatenate(rows) for key, rows in profiles.items()},
        whole={"hair_guides": metadata},
    )


def _rig(skeleton: Skeleton | None) -> dict[str, Any] | None:
    return packing.from_skeleton(skeleton) if skeleton and skeleton.names else None


@register(id="hair_cards", live=("guides",))
def hair_cards(
    guides: Geometry,
    skeleton: Skeleton | None = None,
    *,
    head: str | None = None,
    chains: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    chain_prefix: str = "hair",
) -> tuple[Geometry | dict[str, Geometry | Skeleton], dict[str, Any]]:
    """Sweep strips or thick tubes. Each chain lists guides and joints under head and adds a skeleton output.

    >>> from kata.algorithms.hair import hair_guides
    >>> g = hair_guides(guides={"bang": {"points": [[0,1,0], [0,0,0]], "width": 0.2}})
    >>> hair_cards(g)[0].face["region/bang"].tolist()
    [True, True]
    """
    curves = {}
    for name, spec in guides.whole["hair_guides"].items():
        options = dict(spec)
        rows = slice(options.pop("start"), options.pop("stop"))
        curves[name] = {
            **options,
            "points": guides.point["position"][rows],
            **{key: guides.point[f"hair_{key}"][rows] for key in _PROFILES},
        }
    group = {"guides": curves, "head": head, "chains": chains or {}}
    mesh, rig = native.hair_cards(group, _rig(skeleton), chain_prefix)
    if chains is not None:
        if rig is None:
            message = "Hair chains require a skeleton"
            raise ValueError(message)
        skeleton = packing.appended_skeleton(skeleton, rig)
    geometry = packing.to_geometry(mesh, {"joints": skeleton.names} if head and skeleton else {})
    if chains is not None and skeleton is not None:
        return {"geometry": geometry, "skeleton": skeleton}, {}
    return geometry, {}


@register(id="hair_style")
def hair_style(  # noqa: PLR0913
    *,
    scalp: Mapping[str, Any],
    locks: Mapping[str, Any] | None = None,
    forks: Sequence[tuple[str, str, int]] = (),
    masses: Mapping[str, Any] | None = None,
    fan: Mapping[str, Any] | None = None,
    steps: int = 4,
    columns: int = 7,
) -> Data:
    """Resolve strokes, a fan and explicit lock rails. Forks share the first lock's right edge with the next left.

    Scalp gives center and radii. Each lock has left and right controls, a tip, and optional thickness
    and tip_span. Roots are scalp-relative. A fork (a, b, end) shares controls through end inclusive.

    >>> s = hair_style(scalp={"center":[0,0,0],"radii":[1,1,1]}, fan={"count":3,"split":0,"hem":-1})
    >>> len(s.value["locks"])
    3
    """
    return Data(
        native.hair_style_resolve(
            {
                "scalp": scalp,
                "locks": locks or {},
                "forks": forks,
                "masses": masses or {},
                "fan": fan,
                "steps": steps,
                "columns": columns,
            }
        )
    )


@register(id="hair_style_edit")
def hair_style_edit(
    style: Data, *, edits: Sequence[Mapping[str, Any]] = (), relayout: Mapping[str, Any] | None = None
) -> tuple[Data, dict[str, Any]]:
    """Apply set, delta and freeze edits by lock ID before replacing unfrozen controls.

    Use an inclusive range for left, right or ridge edits. Tip edits need no range.

    >>> from kata.algorithms.hair import hair_style
    >>> s = hair_style(scalp={"center":[0,0,0],"radii":[1,1,1]}, fan={"count":3,"split":0,"hem":-1})
    >>> hair_style_edit(s, edits=[{"id":"fan.0","freeze":True}])[1]
    {'requested': ['fan.0']}
    """
    updated, requested = native.hair_style_edit(style.value, {"edits": edits, "relayout": relayout})
    return Data(updated), {"requested": requested}


@register(id="hair_sheet", live=("style",))
def hair_sheet(
    style: Data, skeleton: Skeleton | None = None, *, head: str | None = None
) -> tuple[Geometry, dict[str, Any]]:
    """Loft lock rails into station-identified sheets. Return outer and inner charts and shared point ID pairs.

    >>> from kata.algorithms.hair import hair_style
    >>> s = hair_style(scalp={"center":[0,0,0],"radii":[1,1,1]}, fan={"count":3,"split":0,"hem":-1})
    >>> len(hair_sheet(s)[1]["charts"])
    3
    """
    mesh, report = native.hair_sheet_build({**style.value, "head": head}, _rig(skeleton))
    return packing.to_geometry(mesh, {"joints": skeleton.names} if head and skeleton else {}), report


@query(id="hair_style_rails")
def hair_style_rails(style: Data, skeleton: Skeleton | None = None, *, head: str | None = None) -> Geometry:
    """Inspect left and right control polylines through their tip endpoints in model space.

    >>> from kata.algorithms.hair import hair_style
    >>> s = hair_style(scalp={"center":[0,0,0],"radii":[1,1,1]}, fan={"count":3,"split":0,"hem":-1})
    >>> hair_style_rails(s).whole["deliver"]
    False
    """
    scalp = style.value["scalp"]
    lines = []
    for lock in style.value["locks"].values():
        for side, sign in (("left", -1), ("right", 1)):
            tip = lock["tip"] + sign * np.asarray(lock["tip_span"]) / 2
            line = np.array([*lock[side], tip])
            line[0] = scalp["center"] + line[0] * scalp["radii"]
            lines.append(line)
    rails = _curves(lines)
    if head is None:
        return rails
    if skeleton is None:
        message = "A head joint requires a skeleton"
        raise ValueError(message)
    bind = np.linalg.inv(skeleton.joint["inverse_bind"][skeleton.names.index(head)])
    return rails.replace(point={"position": rails.point["position"] @ bind[:3, :3].T + bind[:3, 3]})
