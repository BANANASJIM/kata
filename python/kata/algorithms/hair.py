"""Anime hair guide construction, closed-section card sweeping, continuous canopy detachment, and rail lofting."""

import itertools
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from kata.core import packing
from kata.core.algorithm import register
from kata.core.value import Geometry
from kata.kernels import native

_MIN_POINTS = 2
_POINTS_NDIM = 2
_VEC3_DIM = 3
_NORM_EPS = 1e-9
_AXIS_DOT_LIMIT = 0.9
_DEFAULT_WIDTH_M = 0.02
_DEFAULT_THICKNESS_M = 0.005
_GUIDE_SPEC_KEYS = frozenset({"points", "parent", "branch_at", "width", "thickness", "twist", "normal"})


def _validate_guide_spec_keys(name: str, spec: Mapping[str, Any]) -> None:
    if not isinstance(spec, Mapping):
        message = f"{name}: guide spec must be a mapping, got {type(spec).__name__}"
        raise TypeError(message)
    if "points" not in spec:
        message = f"{name}: guide spec is missing required key 'points'"
        raise ValueError(message)
    unknown = sorted(set(spec.keys()) - _GUIDE_SPEC_KEYS)
    if unknown:
        allowed = sorted(_GUIDE_SPEC_KEYS)
        message = f"{name}: unknown guide spec key(s) {unknown}; allowed keys: {allowed}"
        raise ValueError(message)


def _surface_whole(curves: Geometry) -> dict[str, Any]:
    return {k: v for k, v in curves.whole.items() if k != "deliver"}


def _broadcast_scalar_column(value: Any, count: int, name: str) -> NDArray[np.float32]:
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 0:
        out = np.full(count, float(arr), dtype=np.float32)
    elif arr.shape == (count,):
        out = arr
    else:
        message = f"{name} needs a scalar or length-{count} sequence, got shape {arr.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(out).all()):
        message = f"{name} must be finite"
        raise ValueError(message)
    return out


def _broadcast_normals(value: Any, pts: NDArray[np.float32]) -> NDArray[np.float32]:
    count = len(pts)
    if value is None:
        tangent = pts[1] - pts[0]
        t_norm = float(np.linalg.norm(tangent))
        t_unit = tangent / t_norm if t_norm > _NORM_EPS else np.array([0.0, -1.0, 0.0], dtype=np.float32)
        ref = (
            np.array([0.0, 0.0, 1.0], dtype=np.float32)
            if abs(float(t_unit[2])) < _AXIS_DOT_LIMIT
            else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        )
        nrm = ref - t_unit * float(np.dot(ref, t_unit))
        nrm /= max(float(np.linalg.norm(nrm)), _NORM_EPS)
        return np.broadcast_to(nrm, (count, _VEC3_DIM)).astype(np.float32).copy()
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape == (_VEC3_DIM,):
        out = np.broadcast_to(arr, (count, _VEC3_DIM)).copy()
    elif arr.shape == (count, _VEC3_DIM):
        out = arr.copy()
    else:
        message = f"normal needs shape (3,) or ({count}, 3), got {arr.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(out).all()):
        message = "normal must be finite"
        raise ValueError(message)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    if bool((norms <= _NORM_EPS).any()):
        message = "normal vectors must be nonzero"
        raise ValueError(message)
    return np.asarray(out / norms, dtype=np.float32)


def _order_guide_specs(guides: Mapping[str, Mapping[str, Any]]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    remaining = sorted(guides.keys())
    while remaining:
        next_remaining: list[str] = []
        progressed = False
        for name in remaining:
            parent_name = guides[name].get("parent")
            if parent_name is None or parent_name in seen:
                ordered.append(name)
                seen.add(name)
                progressed = True
            else:
                next_remaining.append(name)
        if not progressed:
            message = f"Guide parent cycle or unknown parent among {next_remaining}"
            raise ValueError(message)
        remaining = next_remaining
    return ordered


def _validated_guide_points(name: str, spec: Mapping[str, Any], *, min_count: int) -> NDArray[np.float32]:
    pts = np.asarray(spec["points"], dtype=np.float32)
    if pts.ndim != _POINTS_NDIM or pts.shape[1] != _VEC3_DIM:
        message = f"{name}: points must have shape (N, 3), got {pts.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(pts).all()):
        message = f"{name}: points must be finite"
        raise ValueError(message)
    if len(pts) < min_count:
        message = (
            f"{name} needs at least two guide points"
            if min_count == _MIN_POINTS
            else f"{name} needs at least one branch point"
        )
        raise ValueError(message)
    return pts


def _resolve_junction_vertex(name: str, spec: Mapping[str, Any], guide_vertices: Mapping[str, list[int]]) -> int:
    parent_name = str(spec["parent"])
    parent_verts = guide_vertices[parent_name]
    branch_at = int(spec.get("branch_at", len(parent_verts) - 1))
    if branch_at < 0:
        branch_at += len(parent_verts)
    if not 0 <= branch_at < len(parent_verts):
        message = f"{name}: branch_at {branch_at} out of range for parent {parent_name!r}"
        raise ValueError(message)
    return parent_verts[branch_at]


@register(id="hair_guides")
def hair_guides(*, guides: Mapping[str, Mapping[str, Any]]) -> Geometry:
    """Build directed-tree edge-curve `Geometry` IR with standard curve attributes and region masks.

    Each named guide specifies `points` (at least 2 for roots, or 1+ when branching from `parent` at
    `branch_at`), optional `width`, `thickness`, `twist` (degrees), and `normal` (outward reference
    normal). Outputs standard `curve_width`, `curve_thickness`, `curve_twist`, `curve_normal`,
    `edge["region/<name>"]`, and `whole["deliver"] == False`.

    >>> g = hair_guides(guides={"bang": {"points": [[0, 1, 0], [0, 0, 0]], "width": 0.04}})
    >>> g.edge["point"].tolist(), g.whole["deliver"], bool(g.edge["region/bang"].all())
    ([[0, 1]], False, True)
    """
    if not guides:
        message = "Give at least one guide"
        raise ValueError(message)
    for name, spec in guides.items():
        _validate_guide_spec_keys(name, spec)

    positions: list[NDArray[np.float32]] = []
    widths: list[NDArray[np.float32]] = []
    thicknesses: list[NDArray[np.float32]] = []
    twists: list[NDArray[np.float32]] = []
    normals: list[NDArray[np.float32]] = []
    edges: list[tuple[int, int]] = []
    edge_owners: list[str] = []
    guide_vertices: dict[str, list[int]] = {}
    offset = 0

    for name in _order_guide_specs(guides):
        spec = guides[name]
        is_root = spec.get("parent") is None
        pts = _validated_guide_points(name, spec, min_count=_MIN_POINTS if is_root else 1)
        new_ids = list(range(offset, offset + len(pts)))
        positions.append(pts)
        widths.append(_broadcast_scalar_column(spec.get("width", _DEFAULT_WIDTH_M), len(pts), f"{name}.width"))
        thicknesses.append(
            _broadcast_scalar_column(spec.get("thickness", _DEFAULT_THICKNESS_M), len(pts), f"{name}.thickness")
        )
        twists.append(_broadcast_scalar_column(spec.get("twist", 0.0), len(pts), f"{name}.twist"))
        if is_root:
            normals.append(_broadcast_normals(spec.get("normal"), pts))
            chain_ids = new_ids
        else:
            junc_v = _resolve_junction_vertex(name, spec, guide_vertices)
            provided_normal = spec.get("normal")
            if provided_normal is None:
                parent_pos = np.concatenate(positions, axis=0)[junc_v]
                ref_pts = np.vstack([parent_pos[None, :], pts])
                normals.append(_broadcast_normals(None, ref_pts)[1:])
            else:
                normals.append(_broadcast_normals(provided_normal, pts))
            chain_ids = [junc_v, *new_ids]
        for a, b in itertools.pairwise(chain_ids):
            edges.append((a, b))
            edge_owners.append(name)
        guide_vertices[name] = chain_ids
        offset += len(pts)

    edge_table: dict[str, Any] = {"point": np.asarray(edges, dtype=np.uint32)}
    for name in sorted(guides.keys()):
        edge_table[f"region/{name}"] = np.asarray([owner == name for owner in edge_owners], dtype=bool)

    return Geometry.polygons(np.concatenate(positions, axis=0), []).replace(
        point={
            "curve_width": np.concatenate(widths),
            "curve_thickness": np.concatenate(thicknesses),
            "curve_twist": np.concatenate(twists),
            "curve_normal": np.concatenate(normals, axis=0),
        },
        edge=edge_table,
        whole={"deliver": False},
    )


def _pack_curves(curves: Geometry) -> dict[str, Any]:
    if "point" not in curves.corner or "size" not in curves.face:
        curves = curves.replace(
            corner={"point": np.empty(0, dtype=np.uint32)},
            face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
        )
    return packing.from_geometry(curves)


@register(id="hair_cards", live=("guides",))
def hair_cards(  # noqa: PLR0913
    guides: Geometry,
    *,
    section: Literal["flat", "crescent", "diamond", "m_ridge", "fluted_canopy"] = "crescent",
    tip: Literal["welded_point", "quad_chisel", "blunt_cap"] = "welded_point",
    width_scale: float = 1.0,
    thickness_scale: float = 1.0,
    root_thickness_floor: float = 0.01,
    uv_pad: float = 0.005,
    uv_layout: Literal["single_row", "atlas_rows", "shared_slots"] = "atlas_rows",
    uv_density: Literal["area", "equal"] = "area",
    uv_slots: int = 8,
    cap_roots: bool = True,
    custom_section: Sequence[Sequence[float]] | None = None,
    custom_closed: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Sweep directed-tree edge-curve `Geometry` IR into anime hair cards with manifold Y-splits and dual UV.

    Honors per-point `curve_normal` projected onto each vertex's tangent plane (falling back to Bishop RMF
    only when absent or collinear). Supports closed 6-8-vert anime cross-sections (`"crescent"`,
    `"diamond"`, `"m_ridge"`, `"fluted_canopy"`), open `"flat"`, or a `custom_section`, with crisp
    crease-split ridge normals, manifold `out_degree >= 2` splits, clean tips (`"welded_point"`,
    `"quad_chisel"`, `"blunt_cap"`), root-to-tip tapered `root_thickness_floor`
    (`(1 - u) * half_width * root_thickness_floor` on closed sections), dual UV (`uv` strand atlas
    supporting `"single_row"`, `"atlas_rows"`, or `"shared_slots"` with `uv_density` `"area"` LPT
    area-proportional row packing or `"equal"` uniform rows + `uv1` highlight band / inner-outer wall
    split), `tangent`, `flow`, `point["curve_u"]`, `point["curve_root_uv"]` (when present on guides),
    `face["strand_index"]`, `face["region/outer"]`, `face["region/inner"]`, propagated discrete curve
    integer attributes (`curve_group`, `curve_structure`, `curve_bundle_role`, `curve_braid_strand`,
    etc.) onto `face[...]`, preserved `whole["materials"]`, and propagated `morph/*` targets. Bind
    secondary chains generically with `rig.cluster_chains` and `skin.bind_chains`.

    >>> from kata.algorithms.hair import hair_guides
    >>> g = hair_guides(guides={"bang": {"points": [[0, 1, 0], [0, 0.5, 0], [0, 0, 0]], "width": 0.04}})
    >>> cards, report = hair_cards(g, section="crescent", tip="welded_point")
    >>> report["strands"], {"uv", "uv1", "tangent", "flow"} <= cards.corner.keys()
    (1, True)
    """
    spec: dict[str, Any] = {
        "section": section,
        "custom_section": None if custom_section is None else [[float(p[0]), float(p[1])] for p in custom_section],
        "custom_closed": custom_closed,
        "tip": tip,
        "width_scale": width_scale,
        "thickness_scale": thickness_scale,
        "root_thickness_floor": root_thickness_floor,
        "uv_pad": uv_pad,
        "uv_layout": uv_layout,
        "uv_density": uv_density,
        "uv_slots": uv_slots,
        "cap_roots": cap_roots,
    }
    mesh, report = native.hair_cards(_pack_curves(guides), spec)
    return packing.to_geometry(mesh, _surface_whole(guides)), report


@register(id="hair_canopy", live=("guides",))
def hair_canopy(  # noqa: PLR0913
    guides: Geometry,
    *,
    split_u: float | Sequence[float] = 0.30,
    wrap: bool = False,
    flute_depth: float = 0.25,
    section: Literal["flat", "crescent", "diamond", "m_ridge", "fluted_canopy"] = "crescent",
    tip: Literal["welded_point", "quad_chisel", "blunt_cap"] = "welded_point",
    width_scale: float = 1.0,
    thickness_scale: float = 1.0,
    root_thickness_floor: float = 0.01,
    uv_pad: float = 0.005,
    uv_layout: Literal["single_row", "atlas_rows", "shared_slots"] = "atlas_rows",
    uv_density: Literal["area", "equal"] = "area",
    uv_slots: int = 8,
    cap_roots: bool = True,
    custom_section: Sequence[Sequence[float]] | None = None,
    custom_closed: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Sweep ordered adjacent guide curves as a continuous upper-crown canopy that detaches into locks at `split_u`.

    For `u in [0, split_u]`, adjacent strands share welded outer and inner seam vertices with smooth
    normals and shallow `flute_depth` sculpting (eliminating dark canyon seams and broken angel-ring
    highlights). At `u == split_u` (uniform scalar or per-strand sequence), each seam manifoldly
    detaches into independent closed volumetric locks (`u in [split_u, 1.0]`) supporting all `hair_cards`
    cross-sections, tips, and downstream `out_degree >= 2` Y-splits below `split_u`. Set `wrap=True` to
    close a 360-degree crown ring with a continuous apex dome cap. Emits the full `hair_cards` attribute
    contract (`uv`, zero-overlap `uv1`, `tangent`, `flow`, `curve_u`, `curve_root_uv`, `strand_index`,
    `region/outer`, `region/inner`, discrete curve integer attributes, `morph/*`, and `whole["materials"]`).

    >>> from kata.algorithms.hair import hair_guides
    >>> g = hair_guides(guides={
    ...     "a": {"points": [[-0.03, 1, 0], [-0.03, 0.5, 0.01], [-0.03, 0, 0]], "width": 0.03},
    ...     "b": {"points": [[0.03, 1, 0], [0.03, 0.5, 0.01], [0.03, 0, 0]], "width": 0.03},
    ... })
    >>> canopy, report = hair_canopy(g, split_u=0.35, flute_depth=0.25)
    >>> report["strands"], report["seams_welded"], {"uv", "uv1", "tangent", "flow"} <= canopy.corner.keys()
    (2, 1, True)
    """
    if isinstance(split_u, bool):
        message = "split_u must be a float or sequence of floats, not bool"
        raise TypeError(message)
    if isinstance(split_u, (int, float, np.integer, np.floating)):
        split_scalar = float(split_u)
        split_per_strand: list[float] | None = None
    else:
        split_scalar = 0.30
        split_per_strand = [float(v) for v in split_u]
    spec: dict[str, Any] = {
        "split_u": split_scalar,
        "split_u_per_strand": split_per_strand,
        "wrap": wrap,
        "flute_depth": flute_depth,
        "section": section,
        "custom_section": None if custom_section is None else [[float(p[0]), float(p[1])] for p in custom_section],
        "custom_closed": custom_closed,
        "tip": tip,
        "width_scale": width_scale,
        "thickness_scale": thickness_scale,
        "root_thickness_floor": root_thickness_floor,
        "uv_pad": uv_pad,
        "uv_layout": uv_layout,
        "uv_density": uv_density,
        "uv_slots": uv_slots,
        "cap_roots": cap_roots,
    }
    mesh, report = native.hair_canopy(_pack_curves(guides), spec)
    return packing.to_geometry(mesh, _surface_whole(guides)), report


@register(id="hair_sheet", live=("rails",))
def hair_sheet(  # noqa: PLR0913
    rails: Geometry,
    *,
    pairs: Sequence[tuple[int, int]] | None = None,
    section: Literal["flat", "crescent", "diamond", "m_ridge", "fluted_canopy"] = "crescent",
    tip: Literal["welded_point", "quad_chisel", "blunt_cap"] = "welded_point",
    thickness_m: float | None = None,
    root_thickness_floor: float = 0.01,
    samples: int | None = None,
    uv_pad: float = 0.005,
    uv_layout: Literal["single_row", "atlas_rows", "shared_slots"] = "atlas_rows",
    uv_density: Literal["area", "equal"] = "area",
    uv_slots: int = 8,
    custom_section: Sequence[Sequence[float]] | None = None,
    custom_closed: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Loft paired left/right directed edge-curve rails sharing the `hair_cards` section, tip, and dual UV core.

    Pairs consecutive chains `(0, 1), (2, 3), ...` unless explicit 0-based `pairs` are provided. Shares
    `uv_layout` (`"single_row"`, `"atlas_rows"`, or `"shared_slots"`), `uv_density` (`"area"` or
    `"equal"`), and `uv_slots` with `hair_cards`, emits padded multi-row `uv1` (outer `[0, 0.5]`, inner
    `[0.5, 1.0]`, zero overlap), uses per-point rail `curve_normal` for sheet orientation, tapers
    `root_thickness_floor` from root (`u = 0`) to zero at tip (`u = 1`), propagates
    `point["curve_root_uv"]` (when present on rails) and discrete integer curve attributes onto
    `face[...]`, and preserves `whole["materials"]`.

    >>> from kata.algorithms.hair import hair_guides
    >>> r = hair_guides(guides={
    ...     "left": {"points": [[-0.03, 1, 0], [-0.02, 0.5, 0], [-0.01, 0, 0]]},
    ...     "right": {"points": [[0.03, 1, 0], [0.02, 0.5, 0], [0.01, 0, 0]]},
    ... })
    >>> sheet, report = hair_sheet(r, section="diamond", tip="quad_chisel")
    >>> report["pairs"], {"uv", "uv1", "tangent", "flow"} <= sheet.corner.keys()
    (1, True)
    """
    spec: dict[str, Any] = {
        "pairs": None if pairs is None else [[int(a), int(b)] for a, b in pairs],
        "section": section,
        "custom_section": None if custom_section is None else [[float(p[0]), float(p[1])] for p in custom_section],
        "custom_closed": custom_closed,
        "tip": tip,
        "thickness_m": thickness_m,
        "root_thickness_floor": root_thickness_floor,
        "samples": samples,
        "uv_pad": uv_pad,
        "uv_layout": uv_layout,
        "uv_density": uv_density,
        "uv_slots": uv_slots,
    }
    mesh, report = native.hair_sheet(_pack_curves(rails), spec)
    return packing.to_geometry(mesh, _surface_whole(rails)), report
