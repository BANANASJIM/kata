from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from kata import _kata
from kata.kernels.native.conversion import Mesh, _mesh, _part

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from numpy.typing import ArrayLike, NDArray


def layer_seat(
    mesh: Mesh, driver: Mesh, settings: Mapping[str, Any], region: str | None
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    part, pins = _kata.kernel_layer_seat(_part(mesh), _part(driver), settings, region)
    return part.positions, pins


def layer_transfer(
    mesh: Mesh, driver: Mesh, *, keep_skin: bool, anchors: Sequence[Mapping[str, Any]] | None, region: str | None
) -> dict[str, Any]:
    return _mesh(_kata.kernel_layer_transfer(_part(mesh), _part(driver), keep_skin, anchors, region))


def quad_patch(sides: Sequence[ArrayLike]) -> tuple[Mesh, dict[str, Any]]:
    part, report = _kata.kernel_quad_patch(sides)
    return _mesh(part), report


def cage_topology(cage: Mesh) -> dict[str, Any]:
    return _kata.kernel_cage_topology(cage)


def trace_loop(cage: Mesh, edge: tuple[int, int], mode: str) -> dict[str, Any]:
    return _kata.kernel_trace_loop(cage, edge, mode)


def topology_edit(cage: Mesh, name: str, params: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    stencil, report = _kata.kernel_topology_edit(cage, name, params)
    return stencil, report


def curve_bind_refine(
    cage: Mesh, curve: Mapping[str, Any], spec: Mapping[str, Any]
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    return _kata.kernel_curve_bind_refine(cage, curve, spec)


def curve_bind_fit(cage: Mesh, spec: Mapping[str, Any]) -> tuple[Mesh, dict[str, Any]]:
    part, report = _kata.kernel_curve_bind_fit(_part(cage), spec)
    return _mesh(part), report


curve_fit = _kata.kernel_curve_fit
curve_sample = _kata.kernel_curve_sample
curve_through = _kata.kernel_curve_through
joined_borders = _kata.kernel_joined_borders
round_facets = _kata.kernel_round_facets
surface_basis = _kata.kernel_surface_basis
surface_relief = _kata.kernel_surface_relief


def curve_trace(
    mesh: Mesh, spec: Mapping[str, Any]
) -> tuple[dict[str, Any], NDArray[np.float32], NDArray[np.float32], bool, dict[str, Any]]:
    return _kata.kernel_curve_trace(_part(mesh), spec)


def surface_section(mesh: Mesh, plane: Mapping[str, Any]) -> dict[str, Any]:
    return _kata.kernel_surface_section(_part(mesh), plane)


def surface_rings(mesh: Mesh, along: ArrayLike) -> dict[str, Any]:
    return _kata.kernel_surface_rings(_part(mesh), along)


def sheet_sections(
    sections: Sequence[Mapping[str, Any]], columns: int, inherited: Sequence[Sequence[float]] | None
) -> list[list[list[float]]]:
    return _kata.kernel_sheet_sections(sections, columns, inherited)


def subd_cage(rows: ArrayLike, *, closed: bool) -> Mesh:
    return _mesh(_kata.kernel_subd_cage(rows, closed))


def surface_loft_grid(patch: Mapping[str, Any]) -> Mesh:
    return _mesh(_kata.kernel_surface_loft_grid(patch))


def surface_patch(patch: Mapping[str, Any]) -> tuple[Mesh, dict[str, Any]]:
    part, report = _kata.kernel_surface_patch(patch)
    return _mesh(part), report


def subd_max_sharpness() -> int:
    """Largest crease or corner sharpness that subdivision accepts."""
    return _kata.kernel_subd_max_sharpness()


def subd_evaluate(cage: Mesh, level: int, *, derivatives: bool) -> tuple[Mesh, dict[str, Any]]:
    part, report = _kata.kernel_subd_evaluate(_part(cage), level, derivatives)
    return {**_mesh(part), "landmarks": part.landmarks}, report


def subd_fit(cage: Mesh, target: Mesh | None, settings: Mapping[str, Any] | None) -> tuple[Mesh, dict[str, Any]]:
    part, report = _kata.kernel_subd_fit(_part(cage), None if target is None else _part(target), settings)
    return _mesh(part), report


def subd_measure(  # noqa: PLR0913
    cage: Mesh,
    start: Mesh | None,
    target: Mesh | None,
    level: int,
    settings: Mapping[str, Any] | None,
    *,
    at: Mapping[str, Any] | None,
) -> dict[str, Any]:
    first, second = (None if mesh is None else _part(mesh) for mesh in (start, target))
    return _kata.kernel_subd_measure(_part(cage), first, second, level, settings, at)


def subd_curves(
    cage: Mesh,
    lines: Mapping[str, Sequence[int]],
    start: Mesh | None,
    settings: Mapping[str, Any] | None,
    tolerance_m: float | Mapping[str, float] | None,
) -> dict[str, Any]:
    first = None if start is None else _part(start)
    return _kata.kernel_subd_curves(_part(cage), lines, first, settings, tolerance_m)


def subd_shapes(start: Mesh, cage: Mesh, shapes: Sequence[tuple[ArrayLike, ArrayLike]], level: int) -> list[Any]:
    """Where each shape of a cage passes through itself and the same shape of the start does not."""
    return _kata.kernel_subd_shapes(_part(start), _part(cage), shapes, level)


def subd_fair(cage: Mesh, settings: Mapping[str, Any], level: int) -> tuple[Mesh, dict[str, Any]]:
    part, report = _kata.kernel_subd_fair(_part(cage), settings, level)
    return _mesh(part), report


Part = _kata.Part
record_active = _kata.kernel_record_active
record_began = _kata.kernel_record_began
record_ended = _kata.kernel_record_ended
record_note = _kata.kernel_record_note


def surface_panels(
    spec: Mapping[str, Any],
    *,
    body: Mesh | None = None,
    names: Sequence[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, layout = _kata.kernel_surface_panels(spec, None if body is None else _part(body), names)
    return _mesh(part), layout


def surface_offset(cage: Mesh, distance_m: float, *, scale: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_surface_offset(_part(cage), distance_m, scale)
    return _mesh(part), report


def surface_shell(
    cage: Mesh,
    thickness_m: float,
    *,
    scale: str | None = None,
    rim: Sequence[Sequence[int]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_surface_shell(_part(cage), thickness_m, scale, rim)
    return _mesh(part), report


def surface_clearance(
    mesh: Mesh,
    surface: Mesh,
    wanted: Sequence[float],
    *,
    region: str | None = None,
    mask: Sequence[bool] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_surface_clearance(_part(mesh), _part(surface), wanted, region, mask)
    return _mesh(part), report


def surface_settle(
    mesh: Mesh,
    rest: Mesh,
    solve: Mapping[str, Any],
    colliders: Mapping[str, Mesh],
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_surface_settle(
        _part(mesh), _part(rest), solve, {name: _part(col) for name, col in colliders.items()}
    )
    return _mesh(part), report


def surface_contact_review(
    mesh: Mesh,
    rest: Mesh,
    contacts: Sequence[Mapping[str, Any]],
    colliders: Mapping[str, Mesh],
) -> dict[str, Any]:
    return _kata.kernel_surface_contact_review(
        _part(mesh), _part(rest), contacts, {name: _part(col) for name, col in colliders.items()}
    )


def vector_heat_field(  # noqa: PLR0913
    surface: Mesh,
    constraints: Sequence[tuple[ArrayLike, ArrayLike]],
    *,
    parting_edges: Sequence[Sequence[int]] | None = None,
    point_regions: Sequence[int] | None = None,
    triangle_regions: Sequence[int] | None = None,
    level: Literal["vertex", "corner"] = "vertex",
) -> NDArray[np.float32]:
    return _kata.kernel_vector_heat_field(
        _part(surface),
        constraints,
        parting_edges=parting_edges,
        point_regions=point_regions,
        triangle_regions=triangle_regions,
        level=level,
    )


def surface_curvature(surface: Mesh) -> tuple[NDArray[np.float32], NDArray[np.float32], dict[str, Any]]:
    return _kata.kernel_surface_curvature(_part(surface))


def surface_scatter_points(surface: Mesh, spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_surface_scatter_points(_part(surface), spec)
    return _mesh(part), report


def heat_distance(surface: Mesh, seeds: ArrayLike) -> NDArray[np.float64]:
    return _kata.kernel_heat_distance(_part(surface), seeds)


def tufted_fiedler(surface: Mesh) -> NDArray[np.float64]:
    return _kata.kernel_tufted_fiedler(_part(surface))


def marching_isolines(surface: Mesh, values: Sequence[float], isovalues: Sequence[float]) -> list[list[list[float]]]:
    return _kata.kernel_marching_isolines(_part(surface), values, isovalues)


def stripe_polylines(surface: Mesh, tangent_field: ArrayLike, frequency: float) -> list[list[list[float]]]:
    return _kata.kernel_stripe_polylines(_part(surface), tangent_field, frequency)


def surface_trace_guides(
    surface: Mesh,
    spec: Mapping[str, Any],
    *,
    obstacles: Sequence[Mesh] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    obs = None if obstacles is None else [_part(m) for m in obstacles]
    part, report = _kata.kernel_surface_trace_guides(_part(surface), spec, obs)
    return _mesh(part), report


def surface_grid_curves(
    surface: Mesh, spec: Mapping[str, Any], *, body: Mesh | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_surface_grid_curves(_part(surface), spec, body=None if body is None else _part(body))
    return _mesh(part), report


def extract_strands(
    mesh: Mesh,
    spec: Mapping[str, Any],
    *,
    surface: Mesh | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    curves, fallback_shell, report = _kata.kernel_extract_strands(
        _part(mesh), spec, None if surface is None else _part(surface)
    )
    return _mesh(curves), _mesh(fallback_shell), report
