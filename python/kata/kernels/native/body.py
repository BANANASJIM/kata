from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from kata import _kata
from kata.kernels.native.conversion import Mesh, _mesh, _part, _skeleton

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def body_proportion(  # noqa: PLR0913
    layout: Mapping[str, Any],
    controls: Mapping[str, Any],
    meshes: Mapping[str, Mesh],
    skeleton: Mapping[str, Any] | None,
    *,
    respect_stiffness: bool = True,
    skin: Mesh | None = None,
    mirror: bool = False,
    pinned_cuffs: Sequence[Mapping[str, Any]] | None = None,
    cuff_mode: Literal["rigid", "fixed"] = "rigid",
) -> tuple[dict[str, Mesh], dict[str, Any], dict[str, Any]]:
    moved, rig, report = _kata.kernel_body_proportion(
        layout,
        controls,
        {k: _part(v) for k, v in meshes.items()},
        None if skeleton is None else _skeleton(skeleton),
        respect_stiffness=respect_stiffness,
        skin=None if skin is None else _part(skin),
        mirror=mirror,
        pinned_cuffs=pinned_cuffs,
        cuff_mode=cuff_mode,
    )
    joint = {} if rig is None else {"translation": rig.translations, "inverse_bind": rig.inverse_binds}
    return {k: _mesh(v) for k, v in moved.items()}, joint, report


def body_cuff_check(  # noqa: PLR0913
    mesh: Mesh,
    *,
    cuffs: Mapping[str, Sequence[int]] | None = None,
    reference: Mesh | None = None,
    reference_cuffs: Mapping[str, Sequence[int]] | None = None,
    joints: Mapping[str, Sequence[float]] | None = None,
    symmetry_axis: int = 0,
) -> dict[str, Any]:
    return _kata.kernel_body_cuff_check(
        _part(mesh),
        cuffs=cuffs,
        reference=None if reference is None else _part(reference),
        reference_cuffs=reference_cuffs,
        joints=joints,
        symmetry_axis=symmetry_axis,
    )
