"""Hair meshes from guide curves: locks between three lines, locks along one line."""

import hashlib
import itertools
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

import numpy as np
from numpy.typing import NDArray

from kata.core import packing
from kata.core.algorithm import points_from, register
from kata.core.arguments import (
    AT_LEAST_ZERO,
    UNIT,
    Finite,
    NonNegative,
    NonNegativeInt,
    Positive,
    PositiveInt,
    Range,
    UnitInterval,
    integer,
    real,
)
from kata.core.value import Geometry
from kata.kernels import native, sheet, strands
from kata.kernels.mesh import mirror as mesh_mirror

_MAX_GROOVES = strands.CONFIG["grooves"]["max_grooves"]
_Grooves = Annotated[int, Range(ge=0, le=_MAX_GROOVES)]
_Profile = float | Sequence[float]
_Rail = int | str
_RailGroup = tuple[_Rail, _Rail] | tuple[_Rail, _Rail, _Rail]
_Section = Literal["flat", "crescent", "diamond", "blade", "m_ridge", "wedge"]
_Tip = Literal["welded_point", "quad_chisel", "blunt_cap"]
_CutTip = Literal["feathered", "blunt"]
_UvLayout = Literal["single_row", "atlas_rows", "shared_slots"]
_UvDensity = Literal["area", "equal"]
_UvPad = Annotated[float, Range(ge=0, lt=0.45)]
_TAPER = Range(ge=0, lt=1)
_TaperFrom = Annotated[float, _TAPER]
_MaxTurn = Annotated[float, Range(gt=0, lt=180)]
_ReleaseRings = Annotated[int, Range(ge=1, le=64)]

_MIN_POINTS = 2
_POINTS_NDIM = 2
_VEC3_DIM = 3
_NORM_EPS = 1e-9
_AXIS_DOT_LIMIT = 0.9
_MIRROR_X = (-1.0, 1.0, 1.0)
# A mirrored guide nearer to the middle than this share of its width lies on the one it is made from.
_ON_ITSELF = 0.25
_DEFAULT_WIDTH_M = 0.02
_GUIDE_SPEC_KEYS = frozenset(
    {"points", "parent", "branch_at", "width", "thickness", "twist", "normal", "taper_from", "tip_width", "cut"}
)


# What a guide says of its own tip, and the point column that holds 1 more than it, or 0 where a guide says nothing: so
# do guides that come from another part without the column.
_TIP_COLUMNS = {"taper_from": "curve_taper_from", "tip_width": "curve_tip_width"}


def _own_share(name: str, key: str, spec: Mapping[str, Any]) -> float:
    if spec.get(key) is None:
        return 0.0
    return 1 + real(spec[key], f"{name}.{key}", _TAPER if key == "taper_from" else UNIT)


def _cut_column(cuts: Sequence[Any], counts: Sequence[int]) -> dict[str, NDArray[np.float32]]:
    """The outlines of the ends as their column holds them, 0 where there are no more corners."""
    if all(cut is None for cut in cuts):
        return {}
    rows = np.zeros((len(cuts), 2 * strands.CUT_CORNERS), dtype=np.float32)
    for row, cut in zip(rows, cuts, strict=True):
        if cut is not None:
            row[: 2 * len(cut)] = np.ravel(cut)
    return {"curve_cut": np.repeat(rows, counts, axis=0)}


def _validate_guide_spec_keys(name: str, spec: Mapping[str, Any]) -> None:
    if not isinstance(spec, Mapping):
        message = f"{name}: guide spec must be a mapping, got {type(spec).__name__}"
        raise TypeError(message)
    unknown = sorted(set(spec.keys()) - _GUIDE_SPEC_KEYS)
    if unknown:
        allowed = sorted(_GUIDE_SPEC_KEYS)
        message = f"{name}: unknown guide spec key(s) {unknown}; allowed keys: {allowed}"
        raise ValueError(message)


def _stable_guide_point_id(name: str, sample_index: int) -> int:
    digest = hashlib.blake2b(f"hair_guide:{name}\0{sample_index}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _parse_custom_section(raw: Sequence[Sequence[float]] | None) -> list[list[float]] | None:
    if raw is None:
        return None
    for idx, pt in enumerate(raw):
        if len(pt) != _MIN_POINTS:
            message = f"custom_section[{idx}] must be a 2-element [x, y] sequence"
            raise ValueError(message)
    return [list(pt) for pt in raw]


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


def _shares(points: NDArray[np.float32]) -> NDArray[np.float64]:
    """How far along the line through them the points lie, from 0 to 1."""
    reached = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points.astype(np.float64), axis=0), axis=1))]
    return np.asarray(reached / max(reached[-1], _NORM_EPS))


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


def _mirrored_guide(spec: Mapping[str, Any], _name: str) -> dict[str, Any]:
    out = {**spec, "points": np.asarray(spec["points"], dtype=np.float64) * _MIRROR_X}
    if spec.get("normal") is not None:
        out["normal"] = np.asarray(spec["normal"], dtype=np.float64) * _MIRROR_X
    if "twist" in spec:
        out["twist"] = -np.asarray(spec["twist"], dtype=np.float64)
    if spec.get("cut") is not None:
        out["cut"] = strands.turned(spec["cut"])
    if spec.get("parent") is not None:
        out["parent"] = mesh_mirror.swap_side_name(str(spec["parent"]))
    return out


@register(id="hair_guides")
def hair_guides(*, guides: Mapping[str, Mapping[str, Any] | None], mirror: bool = False) -> Geometry:
    """Draw hair by its center lines: named guide curves with points, width and twist, for bangs, side locks, back.

    Build directed-tree edge-curve `Geometry` IR with standard curve attributes and region masks.

    Each named guide specifies `points` (at least 2 for roots, or 1+ when branching from `parent` at
    `branch_at`), optional `width`, `thickness` in metres, `twist` (degrees), and `normal` (outward reference normal).
    Each takes one value or one for every point. Without `thickness` a lock is as thick as those of game models: 6 mm
    where it is 10 mm wide, 14 at 30 and 30 at 80, thinner at the root and the tip. The points run down its middle.
    `taper_from` and `tip_width` are those of `hair_cards` for this guide alone.
    `cut` is the outline of its end from left to right as seen from outside. `hair_cards` has a table of the ends.
    With `mirror=True`, `"lock.L"` makes a `"lock.R"` across x = 0. A `"lock.R"` of your own gives only what is
    different there, `"points"` as well as any other key, and follows `"lock.L"` in the rest. None leaves it out.
    A few points and one width are enough for `hair_cards`: it runs a smooth curve through the points and narrows the
    lock to its tip. For locks that lie on a shape, use `surface.surface_grid_curves`.
    Outputs standard `curve_width`, `curve_thickness`, `curve_twist`, `curve_normal`, `edge["region/<name>"]`, and
    `whole["deliver"] == False`.

    >>> g = hair_guides(guides={"bang": {"points": [[0, 1, 0], [0, 0, 0]], "width": 0.04}})
    >>> g.edge["point"].tolist(), g.whole["deliver"], bool(g.edge["region/bang"].all())
    ([[0, 1]], False, True)
    """
    if not guides:
        message = "Give at least one guide"
        raise ValueError(message)
    for name, spec in guides.items():
        if spec is not None:
            _validate_guide_spec_keys(name, spec)
    checked = strands.outlined(guides)
    if mirror:
        mesh_mirror.need_sides(guides)
    made = (
        mesh_mirror.both_sides(checked, "points", _mirrored_guide)
        if mirror
        else mesh_mirror.one_by_one(checked, "points")
    )
    for name in made.mirrored:
        spec = made.items[name]
        if np.abs(np.asarray(spec["points"])[:, 0]).max() < _ON_ITSELF * np.max(spec.get("width", _DEFAULT_WIDTH_M)):
            other = mesh_mirror.swap_side_name(name)
            message = f"{name!r} would lie on {other!r}: a guide in the middle needs no side in its name"
            raise ValueError(message)
    try:
        return _tree(made.items)
    except ValueError as error:
        raise made.told(error) from None


def _tree(guides: Mapping[str, Mapping[str, Any]]) -> Geometry:
    """The curves of guides, each with its own points."""
    positions: list[NDArray[np.float32]] = []
    point_ids: list[int] = []
    widths: list[NDArray[np.float32]] = []
    thicknesses: list[NDArray[np.float32]] = []
    twists: list[NDArray[np.float32]] = []
    normals: list[NDArray[np.float32]] = []
    edges: list[tuple[int, int]] = []
    edge_owners: list[str] = []
    guide_vertices: dict[str, list[int]] = {}
    offset = 0
    cuts = [guides[name].get("cut") for name in _order_guide_specs(guides)]
    tips: dict[str, list[NDArray[np.float32]]] = {
        key: [] for key in _TIP_COLUMNS if any(key in spec for spec in guides.values())
    }

    for name in _order_guide_specs(guides):
        spec = guides[name]
        is_root = spec.get("parent") is None
        pts = _validated_guide_points(name, spec, min_count=_MIN_POINTS if is_root else 1)
        new_ids = list(range(offset, offset + len(pts)))
        positions.append(pts)
        point_ids.extend(_stable_guide_point_id(name, sample_idx) for sample_idx in range(len(pts)))
        width = _broadcast_scalar_column(spec.get("width", _DEFAULT_WIDTH_M), len(pts), f"{name}.width")
        if bool((width < 0).any()):
            message = f"{name}.width must be nonnegative"
            raise ValueError(message)
        thickness = spec.get("thickness")
        if thickness is None:
            thickness = native.strand_thickness(width, _shares(pts) if is_root else np.ones(len(pts)))
        widths.append(width)
        thicknesses.append(_broadcast_scalar_column(thickness, len(pts), f"{name}.thickness"))
        twists.append(_broadcast_scalar_column(spec.get("twist", 0.0), len(pts), f"{name}.twist"))
        for key, column in tips.items():
            column.append(np.full(len(pts), _own_share(name, key, spec), dtype=np.float32))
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

    return Geometry.polygons(
        np.concatenate(positions, axis=0), [], point_ids=np.asarray(point_ids, dtype=np.uint64)
    ).replace(
        point={
            "curve_width": np.concatenate(widths),
            "curve_thickness": np.concatenate(thicknesses),
            "curve_twist": np.concatenate(twists),
            "curve_normal": np.concatenate(normals, axis=0),
            **{_TIP_COLUMNS[key]: np.concatenate(column) for key, column in tips.items()},
            **_cut_column(cuts, [len(points) for points in positions]),
        },
        edge=edge_table,
        whole={"deliver": False},
    )


_RESERVED_UV_SLOT_ATTRS = frozenset({"id", "curve_index"})


def _validate_uv_slot_attr(curves: Geometry, uv_slot_attr: str | None) -> str | None:
    if uv_slot_attr is None:
        return None
    if not isinstance(uv_slot_attr, str) or not uv_slot_attr:
        message = f"uv_slot_attr must be a non-empty string or None, got {uv_slot_attr!r}"
        raise ValueError(message)
    if uv_slot_attr in _RESERVED_UV_SLOT_ATTRS or uv_slot_attr.startswith("region/"):
        message = f"uv_slot_attr {uv_slot_attr!r} is a reserved column and cannot be used for shared UV slot grouping"
        raise ValueError(message)
    col = curves.point.get(uv_slot_attr)
    if col is None:
        col = curves.edge.get(uv_slot_attr)
    if col is None:
        message = f"uv_slot_attr {uv_slot_attr!r} not found as a point or edge column on curves"
        raise ValueError(message)
    arr = np.asarray(col)
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.bool_):
        message = f"uv_slot_attr {uv_slot_attr!r} must be a 1D integer column, got shape={arr.shape}, dtype={arr.dtype}"
        raise ValueError(message)
    return uv_slot_attr


@register(id="hair_cards", live=("guides", "body", "cover"), point_sources=points_from("guides"))
def hair_cards(  # noqa: PLR0913
    guides: Geometry,
    *,
    body: Geometry | None = None,
    cover: Geometry | None = None,
    section: _Section = "crescent",
    grooves: _Grooves = 0,
    groove_depth: UnitInterval = 0.5,
    groove_open_u: UnitInterval = 0.5,
    tip: _Tip | None = None,
    tip_width: UnitInterval | None = None,
    tip_thickness: UnitInterval | None = None,
    taper_from: _TaperFrom | None = None,
    root_flatness: UnitInterval = 0.0,
    cut_tip: _CutTip = "feathered",
    max_turn_deg: _MaxTurn | None = 10.0,
    root_thickness_floor: UnitInterval = 0.01,
    uv_pad: _UvPad = 0.005,
    uv_layout: _UvLayout = "atlas_rows",
    uv_density: _UvDensity = "area",
    uv_slots: PositiveInt = 8,
    uv_slot_attr: str | None = None,
    cap_roots: bool = True,
    release_aspect: Positive = 1.0,
    release_rings: _ReleaseRings = 4,
    custom_section: Sequence[Sequence[Finite]] | None = None,
    custom_closed: bool = True,
    custom_creases: Sequence[NonNegativeInt] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Sweep a solid lock along each hair guide, with one section shape, forks, tips and UVs.

    Sweep directed-tree edge-curve `Geometry` IR into anime hair cards with manifold Y-splits and dual UV.

    A card runs along a smooth curve through the guide points. It gets more rings where the curve turns by more than
    `max_turn_deg` from one to the next, down to a twentieth of its width apart. `max_turn_deg=None` sweeps straight
    from point to point. `curve_width` and `curve_thickness` are the width and height of the finished card. Its middle
    runs along the guide, except for the strips of a surface, whose outside lies on that surface.

    How strands end. `tip_width`, `tip_thickness` (decoupled thickness taper, defaulting to `tip_width`),
    `taper_from`, `root_flatness` (smoothly flattens crest thickness near `u -> 0`), and `cut_tip` (`"feathered"`
    welds `cut` prongs and notches into a razor-sharp knife edge by default; `"blunt"` caps them flat) shape the strand
    ends. Per-guide `tip_width` and `taper_from` override the call defaults; `cut` is per guide.

    | End | Write |
    | --- | --- |
    | a point | nothing, or `"tip_width": 0` for one among flat ones |
    | straight, half as wide as the strand | `tip_width=0.5` |
    | wide blade, razor-thin thickness | `tip_width=0.5, tip_thickness=0.05` |
    | straight, as wide as the strand | `tip="blunt_cap"`, or `"tip_width": 1` for one |
    | narrow only from 0.8 of the length on (0.5 by default) | `taper_from=0.8` |
    | aslant | `"cut": [[0, 1], [1, 0.9]]` |
    | two points with a hollow between them | `"cut": [[0, 1], [0.5, 0.85], [1, 0.97]]` |
    | three points | `"cut": [[0, 0.96], [0.25, 0.85], [0.5, 1], [0.75, 0.87], [1, 0.93]]` |
    | narrower and cut | `cut` and a `"tip_width"` above 0 |
    | a small chisel, or drawn together in the last ring | `tip="quad_chisel"`, `tip="welded_point"` |

    A corner of `cut` is a share of the width, from left to right as seen from outside, and the share of the length down
    to which the strand goes there. A section takes as many corners as it has points across: 5 in a crescent, blade,
    diamond, or wedge, 7 in `m_ridge`, 2 if flat. Widths that were given point by point are kept, unless `tip_width`,
    `tip_thickness`, or `taper_from` is given.

    How strands get their shape. Built-in closed cross-sections are `"crescent"` (smooth full outer arch),
    `"diamond"` (faceted dorsal apex crease), `"blade"` (concave underside + crisp dorsal ridge crease), `"m_ridge"`
    (dual ridges flanking a recessed central valley + concave underside), and `"wedge"` (asymmetric beveled ridge +
    concave underside; keeps its bevel side consistent in each strand's local frame, including mirrored guides), plus
    open `"flat"` or `custom_section` with optional 0-based `custom_creases` vertex indices.
    `grooves` cuts longitudinal grooves into `"crescent"`, `"blade"`, or `"m_ridge"`, controlled by
    `groove_depth` and `groove_open_u` (the curve parameter where grooves reach full depth).

    `cover` is the layer of cards that lies over these strands. It changes nothing: `report["warnings"]` then names each
    strand whose middle or edge lies outside one of its locks, from the root on or where it comes through, and
    `report["cover"]` counts how many `strands` were held against it, how many run `under` it and how many lie
    `outside`.

    Each zone in `report["diagnostics"]["zones"]` counts an outer polygon once in `inverted_faces` if any
    triangle faces inward or a quad's two triangles face opposite ways across the diagonal. Triangles without
    area count separately in `degenerate_triangles`.
    `report["warnings"]` gives counts and `curve_u` ranges by strand. For many folded strands it gives the
    total and locates the worst strand. Repeated names include the strand's `curve_index`.
    It also flags bends too tight for the requested rings, heavy adaptive subdivision and,
    given a `body`, strands whose middle or edge runs under its skin below the root. Raise `max_turn_deg` or
    set it to `None` to reduce subdivision. Strands may cross each other in layered hair.

    Honors per-point `curve_normal` projected onto each vertex's tangent plane (falling back to Bishop RMF
    only when absent or collinear). Emits angle-weighted crease-split normals, smooth organic manifold
    `out_degree >= 2` Y-splits, clean tips (`"welded_point"`, `"quad_chisel"`, `"blunt_cap"`), root-to-tip
    tapered `root_thickness_floor`, dual UV (`uv` strand atlas supporting `"single_row"`, `"atlas_rows"`, or
    `"shared_slots"` with `uv_density` `"area"` or `"equal"` + `uv1` outer/inner wall split), `tangent`,
    `flow`, `point["curve_u"]`, `point["curve_root_uv"]` (when present on guides), `face["curve_index"]`,
    `face["region/outer"]`, `face["region/inner"]`, propagated discrete curve integer attributes onto
    `face[...]`, preserved `whole["materials"]`, and propagated `morph/*` targets. Bind secondary chains
    generically with `rig.cluster_chains` and `skin.bind_chains`.

    Below a Y-split the children part over `release_aspect` times the distance between their centers, in
    `release_rings` rings that turn smoothly from slices of the trunk into the children's own sections.

    `report["diagnostics"]` measures the swept mesh without judging it: `max_segment_turn_deg` of the guides,
    `max_normal_step_m` and `max_lateral_step_m` of one section column across one station interval, `zones`
    (`"body"`, `"fork_stitch"`, `"release"`, `"root_cap"`, `"tip"`) with `max_fold_deg`,
    `min_ring_dihedral_deg`, `inverted_faces` and `first_inverted`, and `open_boundary_loops`,
    `open_boundary_edges` and `nonmanifold_edges`. Every extreme holds its `value` and its place: `strand` (-1 when
    nothing qualified), `segment`, `station`, `curve_u` and `column`. `report["forks"]` has one record per Y-split
    with `release_len_m`, `stitch_span_m`, `max_fold_deg` and `max_normal_step_m`.

    >>> from kata.algorithms.hair import hair_guides
    >>> g = hair_guides(guides={"bang": {"points": [[0, 0.2, 0], [0.01, 0.1, 0.02], [0, 0, 0]], "width": 0.03}})
    >>> cards, report = hair_cards(g, section="blade", tip="welded_point")
    >>> report["strands"], {"uv", "uv1", "tangent", "flow"} <= cards.corner.keys()
    (1, True)
    >>> [zone["zone"] for zone in report["diagnostics"]["zones"]], report["diagnostics"]["open_boundary_edges"]
    (['body', 'root_cap', 'tip'], 0)
    """
    spec: dict[str, Any] = {
        "section": section,
        "custom_section": _parse_custom_section(custom_section),
        "custom_closed": custom_closed,
        "custom_creases": custom_creases,
        "grooves": grooves,
        "groove_depth": groove_depth,
        "groove_open_u": groove_open_u,
        "tip": tip,
        "tip_width": tip_width,
        "tip_thickness": tip_thickness,
        "taper_from": taper_from,
        "root_flatness": root_flatness,
        "cut_tip": cut_tip,
        "max_turn_deg": max_turn_deg,
        "root_thickness_floor": root_thickness_floor,
        "uv_pad": uv_pad,
        "uv_layout": uv_layout,
        "uv_density": uv_density,
        "uv_slots": uv_slots,
        "uv_slot_attr": _validate_uv_slot_attr(guides, uv_slot_attr),
        "cap_roots": cap_roots,
        "release_aspect": release_aspect,
        "release_rings": release_rings,
    }
    skin = None if body is None else packing.surface(body)
    over = None if cover is None else packing.surface(cover)
    mesh, report = native.hair_cards(packing.lines(guides), spec, body=skin, cover=over)
    return packing.to_geometry(mesh, _surface_whole(guides)), report


def _named_sheet(
    rails: Geometry, spec: dict[str, Any], grooves: Mapping[str, _Profile], cover: Geometry | None
) -> tuple[Geometry, dict[str, Any]]:
    names, paths = sheet.paths(rails.edge)
    links = rails.edge["point"]
    positions = rails.point["position"]
    if spec["tip"] == "blunt_cap" and "curve_uncut_offset" in rails.point:
        positions = positions + rails.point["curve_uncut_offset"]
    pos, shared = sheet.seams(names, paths, links, positions, grooves)
    points, edges = sheet.expand({**rails.point, "position": pos}, rails.edge, paths)
    groups = [[f"{name}/{side}" for side in "ABT"] for name in names]
    counts = [len(paths[group[0]]) + 1 for group in groups]
    if spec["tip"] == "welded_point":
        sheet.taper(points, counts, shared, strands.CONFIG["taper"]["full_share"])
    try:
        mesh, report = native.hair_sheet(packing.lines(Geometry(point=points, edge=edges)), dict(spec, pairs=groups))
    except ValueError as error:
        message = re.sub(r"pair (\d+)", lambda m: names[int(m[1])], str(error))
        raise ValueError(message) from None
    result = packing.to_geometry(mesh, _surface_whole(rails))
    if shared:
        result = result.replace(
            corner=sheet.shade(
                result.point["position"], result.corner, result.face, pos, shared, counts, spec["samples"]
            )
        )
    report["seams"] = {
        key: {"paths": [groups[i][1], groups[j][0]], "split_u": (len(path) - 1) / (counts[i] - 1)}
        for key, (i, j, path) in shared.items()
    }
    report["names"] = names
    starts = []
    for group in groups:
        paths_at = [paths[k] for k in group]
        left, right, crest = [pos[np.r_[links[path[0], 0], links[path, 1]]] for path in paths_at]
        rise = crest - (left + right) / 2
        # A whorl has no cross-section at the first point. Use the first non-flat station.
        index = int(np.argmax(np.any(rise != 0, axis=1)))
        starts.append([left[index], right[index], crest[index]])
    report["exposed_roots"] = sheet.exposed(
        names,
        np.asarray(starts),
        (
            result.point["position"],
            packing.triangles(result),
            np.repeat(result.face["curve_index"], result.face["size"] - 2),
        ),
        None if cover is None else (cover.point["position"], packing.triangles(cover)),
    )
    return result, report


@register(id="hair_sheet", live=("rails", "cover"))
def hair_sheet(  # noqa: PLR0913
    rails: Geometry,
    *,
    pairs: Sequence[_RailGroup | NDArray[Any]] | NDArray[Any] | Literal["named"] | None = None,
    groove_m: Mapping[str, _Profile] | None = None,
    cover: Geometry | None = None,
    section: _Section = "crescent",
    tip: _Tip = "welded_point",
    thickness_m: NonNegative | None = None,
    root_flatness: UnitInterval = 0.0,
    root_thickness_floor: UnitInterval = 0.01,
    samples: Annotated[int, Range(ge=2)] | None = None,
    uv_pad: _UvPad = 0.005,
    uv_layout: _UvLayout = "atlas_rows",
    uv_density: _UvDensity = "area",
    uv_slots: PositiveInt = 8,
    uv_slot_attr: str | None = None,
    custom_section: Sequence[Sequence[Finite]] | None = None,
    custom_closed: bool = True,
    custom_creases: Sequence[NonNegativeInt] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Make hair lock by lock, as bangs, a bob, long hair, a ponytail or twin tails, each from two edges and a crest.

    Loft two edge rails and an optional third crest rail for varying thickness and ridge position.

    With `pairs="named"`, each strip has three paths like `back/2/A`, `back/2/B` and `back/2/T`.
    They include their ancestors. Fork `back/2/B` and `back/3/A` from `back/edge/3` with `hair_guides(parent=...)`
    inside the guide specs, or let both paths include the same edges in their regions. Their outer shading
    stays continuous until release. `groove_m={"back/edge/3": [0, 0.001, 0]}` lowers that shared rim by
    a profile in metres from root to fork. `seams` reports the paths and split fractions, `names` gives
    the order of `curve_index`, and `exposed_roots` lists roots whose outward crest ray misses all other
    strips and optional `cover`. Check oblique views too. Free ends narrow in width and height together
    after the shared part. Already pointed ends keep their curves. Use `tip="blunt_cap"` for a cut edge.

    Give `pairs` by guide name or zero-based chain index. A name must mark exactly one whole edge chain.
    Without `pairs`, consecutive chains form pairs. Specify groups explicitly if the number of chains
    could also describe triples (6, 12, ...).
    For a three-line lock pass `(left, right, crest)` with the same number of points on each rail.
    A NumPy array may supply the groups or individual rows. Consecutive stations repeated on all three
    rails count once. The remaining points correspond by index, including when resampling.
    The crest projected into each cross-section
    sets its outer peak between the edges, replacing rail thickness and normal. Keep it on the same
    side throughout. The ends may meet. Use crescent, diamond or blade and omit `thickness_m`.
    With `hair_guides`, indices follow sorted guide names, not insertion order. All three lines must
    run from root to tip. For an open end, use `blunt_cap` to follow the last crest. `welded_point`
    ends at the rim midpoint and `quad_chisel` uses a narrow centered section. Morph deltas come from
    the two edges only. A morph on the crest alone has no effect.

    For triples, `report["max_crest_deviation_m"]` measures the largest distance from a sampled crest
    station to its output peak, including projection, thickness floors and tip shaping. If large, check
    rail direction and point spacing. This compares corresponding stations, not nearest surface points.

    Two rails support all `hair_cards` sections (`"crescent"`, `"diamond"`, `"blade"`, `"m_ridge"`, `"wedge"`, `"flat"`,
    `custom_section` + `custom_creases`), `root_flatness`, `uv_layout` (`"single_row"`, `"atlas_rows"`, or
    `"shared_slots"`), `uv_density` (`"area"` or `"equal"`), and `uv_slots`. The sheet emits padded multi-row `uv1`
    (outer `[0, 0.5]`, inner `[0.5, 1.0]`, zero overlap), uses per-point rail `curve_normal` for sheet
    orientation, tapers `root_thickness_floor` from root (`u = 0`) to zero at tip (`u = 1`), propagates
    `point["curve_root_uv"]` (when present on rails) and discrete integer curve attributes onto `face[...]`,
    and preserves `whole["materials"]`.

    >>> from kata.algorithms.hair import hair_guides
    >>> r = hair_guides(guides={
    ...     "left": {"points": [[-0.03, 1, 0], [-0.02, 0.5, 0], [-0.01, 0, 0]]},
    ...     "right": {"points": [[0.03, 1, 0], [0.02, 0.5, 0], [0.01, 0, 0]]},
    ... })
    >>> sheet, report = hair_sheet(r, section="diamond", tip="quad_chisel")
    >>> report["pairs"], {"uv", "uv1", "tangent", "flow"} <= sheet.corner.keys()
    (1, True)

    >>> rails = hair_guides(guides={
    ...     "left": {"points": [[-0.001, 0.1, 0], [-0.01, 0.05, 0], [0, 0, 0]]},
    ...     "right": {"points": [[0.001, 0.1, 0], [0.01, 0.05, 0], [0, 0, 0]]},
    ...     "crest": {"points": [[0, 0.1, 0], [0.004, 0.05, 0.006], [0, 0, 0]]},
    ... })
    >>> lock, report = hair_sheet(rails, pairs=[("left", "right", "crest")])
    >>> report["max_crest_deviation_m"] < 0.001
    True
    """
    groups = None
    named = isinstance(pairs, str) and pairs == "named"
    if isinstance(pairs, str) and not named:
        message = "Give pairs='named' or a sequence of rail groups"
        raise ValueError(message)
    if pairs is None and any(k.startswith("region/") and k.endswith("/T") for k in rails.edge):
        message = "For named A, B and T paths give pairs='named', or pass explicit rail groups"
        raise ValueError(message)
    if not named and (groove_m is not None or cover is not None):
        message = "Use pairs='named' for groove_m or cover"
        raise ValueError(message)
    if pairs is not None and not isinstance(pairs, str):
        groups = []
        for i, row in enumerate(pairs):
            group = row.tolist() if isinstance(row, np.ndarray) else row
            if not isinstance(group, Sequence) or isinstance(group, str):
                message = f"pairs[{i}] is {group!r}, use pairs=[(left, right)] or pairs=[(left, right, crest)]"
                raise TypeError(message)
            groups.append([k if isinstance(k, str) else integer(k, f"pairs[{i}]", AT_LEAST_ZERO) for k in group])
    spec: dict[str, Any] = {
        "pairs": groups,
        "section": section,
        "custom_section": _parse_custom_section(custom_section),
        "custom_closed": custom_closed,
        "custom_creases": custom_creases,
        "tip": tip,
        "thickness_m": thickness_m,
        "root_flatness": root_flatness,
        "root_thickness_floor": root_thickness_floor,
        "samples": samples,
        "uv_pad": uv_pad,
        "uv_layout": uv_layout,
        "uv_density": uv_density,
        "uv_slots": uv_slots,
        "uv_slot_attr": _validate_uv_slot_attr(rails, uv_slot_attr),
    }
    if named:
        return _named_sheet(rails, spec, groove_m or {}, cover)
    mesh, report = native.hair_sheet(packing.lines(rails), spec)
    return packing.to_geometry(mesh, _surface_whole(rails)), report
