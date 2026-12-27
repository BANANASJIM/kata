from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kata import _kata
from kata.kernels.native.conversion import Mesh, _mesh, _part

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from numpy.typing import ArrayLike, NDArray


def curl_noise_3d(  # noqa: PLR0913
    points: ArrayLike,
    *,
    kind: str = "perlin",
    seed: int = 0,
    frequency: float = 4.0,
    octaves: int = 2,
    lacunarity: float = 2.0,
    gain: float = 0.5,
) -> NDArray[np.float32]:
    return _kata.kernel_curl_noise_3d(
        points,
        kind=kind,
        seed=seed,
        frequency=frequency,
        octaves=octaves,
        lacunarity=lacunarity,
        gain=gain,
    )


def curve_resample(curves: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_resample(_part(curves), spec)
    return _mesh(part), report


def curve_field_deform(curves: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_field_deform(_part(curves), spec)
    return _mesh(part), report


def curve_helix(curves: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_helix(_part(curves), spec)
    return _mesh(part), report


def curve_braid(
    curves: Mesh,
    spec: Mapping[str, Any],
    *,
    surface: Mesh | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_braid(
        _part(curves),
        spec,
        surface=None if surface is None else _part(surface),
    )
    return _mesh(part), report


def curve_gather(curves: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_gather(_part(curves), spec)
    return _mesh(part), report


def curve_sub_strands(curves: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_sub_strands(_part(curves), spec)
    return _mesh(part), report


def curve_clump_bundle(curves: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_clump_bundle(_part(curves), spec)
    return _mesh(part), report


def curve_resolve_overlap(
    curves: Mesh,
    spec: Mapping[str, Any],
    *,
    surface: Mesh | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_resolve_overlap(_part(curves), spec, None if surface is None else _part(surface))
    return _mesh(part), report


def curve_fair(curves: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_fair(_part(curves), spec)
    return _mesh(part), report


def curve_curvature(curves: Mesh) -> dict[str, Any]:
    return _kata.kernel_curve_curvature(_part(curves))


def curve_indent_by_collider(
    curves: Mesh,
    surface: Mesh,
    pressers: Sequence[Mesh],
    spec: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_indent_by_collider(
        _part(curves),
        _part(surface),
        [_part(p) for p in pressers],
        spec,
    )
    return _mesh(part), report


def curve_wrap_surface(surface: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_wrap_surface(_part(surface), spec)
    return _mesh(part), report


def curve_knot(
    spec: Mapping[str, Any],
    *,
    surface: Mesh | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_knot(
        spec,
        surface=None if surface is None else _part(surface),
    )
    return _mesh(part), report


def curve_interpolate_guides(
    guides: Mesh,
    roots: Mesh,
    surface: Mesh,
    spec: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_interpolate_guides(_part(guides), _part(roots), _part(surface), spec)
    return _mesh(part), report


def curve_clump(
    curves: Mesh,
    spec: Mapping[str, Any],
    *,
    clump_guides: Mesh | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_clump(
        _part(curves),
        spec,
        clump_guides=None if clump_guides is None else _part(clump_guides),
    )
    return _mesh(part), report


def curve_align_normal(
    curves: Mesh,
    surface: Mesh,
    spec: Mapping[str, Any],
    *,
    outer_shell: Mesh | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_curve_align_normal(
        _part(curves),
        _part(surface),
        spec,
        outer_shell=None if outer_shell is None else _part(outer_shell),
    )
    return _mesh(part), report
