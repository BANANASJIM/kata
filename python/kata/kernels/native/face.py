from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

from kata import _kata
from kata.kernels.native.conversion import Mesh, _mesh, _optional_skeleton, _part, _rig, _skeleton

if TYPE_CHECKING:
    from collections.abc import Mapping


def _marked(part: Any) -> dict[str, Any]:
    return _mesh(part) | {"regions": part.regions, "landmarks": part.landmarks}


def _parts(parts: Mapping[str, Mesh]) -> dict[str, Any]:
    return {name: _part(mesh) for name, mesh in parts.items()}


def validate_expression_options(options: Mapping[str, Mapping[str, Any]]) -> None:
    """Check expression options against the export model without changing authored values."""
    _kata.kernel_validate_expression_options(options)


def brow_design() -> dict[str, Any]:
    """Every key of the brow design with its default, unit and meaning."""
    return _kata.kernel_brow_design()


def brow_rig(
    face: Mesh,
    known: Mapping[str, Any] | None,
    design: Mesh | None,
    brows: Mapping[str, Any],
    *,
    cheek_lift: bool,
) -> tuple[Mesh, list[str], dict[str, Any], dict[str, Any]]:
    part, names, report, state = _kata.kernel_brow_rig(_part(face), known, design, brows, cheek_lift)
    return _marked(part), names, report, state


def eye_design() -> dict[str, Any]:
    """Every key of the eye design with its default, unit and meaning."""
    return _kata.kernel_eye_design()


def eye_rig(  # noqa: PLR0913, PLR0917
    face: Mesh,
    skeleton: Mesh | None,
    known: Mapping[str, Any] | None,
    design: Mesh | None,
    lids: Mapping[str, Any],
    joints: Mapping[str, str],
    supports: Mapping[str, Mesh],
) -> tuple[Mesh, Mesh, dict[str, list[tuple[str, float]]], dict[str, Any], dict[str, Any]]:
    part, rig, expressions, report, eyes = _kata.kernel_eye_rig(
        _part(face), _optional_skeleton(skeleton), known, design, lids, dict(joints), _parts(supports)
    )
    return _marked(part), _rig(rig), expressions, report, eyes


def eye_layers(  # noqa: PLR0913, PLR0917
    face: Mesh,
    skeleton: Mesh,
    known: Mapping[str, Any],
    design: Mesh | None,
    selection: Mesh,
    joints: Mapping[str, str],
    supports: Mapping[str, Mesh],
) -> tuple[dict[str, Mesh], dict[str, Any]]:
    parts, report = _kata.kernel_eye_layers(
        _part(face), _skeleton(skeleton), known, design, selection, dict(joints), _parts(supports)
    )
    return {role: _marked(part) for role, part in parts.items()}, report


def mouth_design() -> dict[str, Any]:
    """Every key of the mouth design with its default, unit and meaning."""
    return _kata.kernel_mouth_design()


def mouth_rig(  # noqa: PLR0913, PLR0917
    face: Mesh,
    skeleton: Mesh | None,
    known: Mapping[str, Any] | None,
    design: Mesh | None,
    lips: Mapping[str, Any],
    opening: Mapping[str, Any] | None,
    joints: Mapping[str, str],
    *,
    keep_existing: bool = True,
) -> tuple[Mesh, Mesh, dict[str, list[tuple[str, float]]], dict[str, Any], dict[str, Any]]:
    part, rig, expressions, report, mouth = _kata.kernel_mouth_rig(
        _part(face), _optional_skeleton(skeleton), known, design, lips, opening, dict(joints), keep_existing
    )
    return _marked(part), _rig(rig), expressions, report, mouth


def mouth_layers(  # noqa: PLR0913, PLR0917
    face: Mesh,
    skeleton: Mesh,
    known: Mapping[str, Any],
    design: Mesh | None,
    selection: Mesh,
    joints: Mapping[str, str],
) -> tuple[dict[str, Mesh], dict[str, Any]]:
    parts, report = _kata.kernel_mouth_layers(_part(face), _skeleton(skeleton), known, design, selection, dict(joints))
    return {role: _marked(part) for role, part in parts.items()}, report


def face_measure(parts: Mapping[str, Mesh], skeleton: Mesh | None, mapping: Mesh, options: Mesh) -> dict[str, Any]:
    return _kata.kernel_face_measure(_parts(parts), _optional_skeleton(skeleton), mapping, options)


def anatomy_extract(
    parts: Mapping[str, Mesh], standard: Mesh, target: str, expressions: Mesh, hints: Mesh
) -> dict[str, Any]:
    return _kata.kernel_anatomy_extract(_parts(parts), standard, target, expressions, hints)


@functools.lru_cache(maxsize=1)
def protocol() -> dict[str, Any]:
    """The names and rest pose a delivered character follows, from `assets/protocol.json`. Read it, never change it."""
    return _kata.kernel_protocol()


def landmark_names() -> dict[str, list[str]]:
    """The standard landmark names, by the part of the body they are on."""
    return _kata.kernel_landmark_names()


def part_role(path: str) -> str | None:
    """The role of a part path the protocol gives, such as `head.face`, `eye.L.iris` or `hair.front`, else None."""
    return _kata.kernel_part_role(path)


def annotate(
    parts: Mapping[str, Mesh], skeleton: Mesh | None, mapping: Mesh, source: str | None, *, rest: bool
) -> dict[str, Any]:
    out = _kata.kernel_annotate(_parts(parts), _optional_skeleton(skeleton), mapping, source, rest)
    out["parts"] = {path: _marked(part) for path, part in out["parts"].items()}
    if out["skeleton"] is not None:
        out["skeleton"] = _rig(out["skeleton"])
    return out
