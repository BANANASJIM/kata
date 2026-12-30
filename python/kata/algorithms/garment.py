"""Pattern geometry, membrane preparation and garment inspection."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from kata.core import packing, selection
from kata.core.algorithm import points_from, query, register
from kata.core.value import Data, Geometry
from kata.kernels import native, normals
from kata.kernels.garment import draft
from kata.kernels.mesh import extract, topology

_UINT64_MAX = (1 << 64) - 1


_VEC3_LEN = 3


def _validate_nonneg_real(value: Any, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        message = f"{name} must be a real number, got {type(value).__name__}"
        raise TypeError(message)
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        message = f"{name} must be finite and non-negative, got {value!r}"
        raise ValueError(message)
    return out


def _contains_bool(value: Any) -> bool:
    if isinstance(value, bool | np.bool_):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype == np.dtype(bool) or (
            value.dtype == np.dtype(object) and any(_contains_bool(v) for v in value.ravel())
        )
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return any(_contains_bool(v) for v in value)
    return False


def _validate_gravity(gravity: Any) -> np.ndarray:
    if isinstance(gravity, str | bytes | bytearray):
        message = "gravity must be a 3-vector of finite real numbers"
        raise TypeError(message)
    if _contains_bool(gravity):
        message = "gravity must be numeric, not bool"
        raise TypeError(message)
    vec = np.asarray(gravity, dtype=np.float64)
    if vec.shape != (_VEC3_LEN,):
        message = f"gravity must have shape (3,), got {vec.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(vec).all()):
        message = "gravity must be finite"
        raise ValueError(message)
    return vec


def _validate_density(density: Any) -> float:
    if isinstance(density, bool | np.bool_) or not isinstance(density, int | float | np.integer | np.floating):
        message = "density_kg_m2 must be a finite positive number"
        raise TypeError(message)
    value = float(density)
    if not math.isfinite(value) or value <= 0.0:
        message = "density_kg_m2 must be positive and finite"
        raise ValueError(message)
    return value


def _validate_fixed(geometry: Geometry, fixed: str | Sequence[int | str] | selection.Selector) -> list[int]:
    resolved = selection.point_ids(geometry, fixed, label="fixed", allow_face_regions=True)
    rows, _ = selection.lookup_ids(geometry.point["id"], resolved, name="fixed", label="fixed point")
    return [int(pid) for pid in geometry.point["id"][rows].tolist()]


@register(id="garment_assemble")
def garment_assemble(
    *, pattern: Mapping[str, Any], weld_seams: bool = True, deliver: bool = True
) -> tuple[Geometry, dict[str, Any]]:
    """Sample panel rows in XYZ against flat rest dimensions in metres. Seams pair named interfaces.

    Welding shares point IDs across panel boundaries. A welded multi-panel sheet uses its assembled
    shape for the 3D rest field. Cloth strain and mass use each panel's own flat cut.
    With weld_seams=False, pass report["seams"][name] as the point pairs of a soft_solve seam.

    `pattern` nested dict schema:
    - `panels`: `{name: {...}}` (required, non-empty). Each panel takes:
      - `rest`: `[width_m, height_m]`, a 2D material grid `[[[u, v], ...], ...]`, or `{"outline": [[u, v], ...]}`.
      - `rows`: 3D placement grid `[[[x, y, z], ...], ...]` (>=2x2), OR `route`: `{"path": [[x, y, z], ...],
        "across": [x, y, z], "twist": deg_or_list, "width": m_or_list}` (rectangular strip).
      - Optional: `resolution: [rows, cols]` (>=2), `grain: float` (deg, default 0), `shape_rest: [top, bottom]`
        (weights in `[0, 1]`), `uv: [u0, v0, u1, v1]`, `pins: [[u, v], ...]`, `pulls: [{"uv", "to", "stiffness"}]`.
      - Optional `pleat`: `{"kind": "knife"|"box"|"accordion"|"gather"|"ruffle", "count": int, "intervals": [int],
        "press": float, "release": [start_m, end_m], "heading": float, "stitch": float, "spacing": float,
        "reverse": bool, "memory": float}` (`memory` in `[0, 1]`, default `1.0`; `spacing > 0` for knife/box).
    - `interfaces`: `{name: {...}}` (optional). Each interface takes `edges: [{"panel": name,
      "edge": "left"|"right"|"top"|"bottom", "range": [start, end]}]` (or `perimeter: {"panel", "range"}` for
      outlines), optional `gather: float` (>0, default 1.0), `allowance: float` (>=0), and optional `machine`:
      `{"pitch": float, "tension": float, "feed": float, "rows": [inset_m, ...], "elastic": {"ratio": float,
      "stiffness": float}, "foot": float, "lift": float, "turn": deg, "press": float}` (`pitch > 0`, `tension >= 0`,
      `elastic` ratio & stiffness > 0, `press` requires `turn` in `(-180, 180)`).
    - `seams`: `{name: [interface_a, interface_b]}` (optional); `pins`: `[interface_name, ...]` (optional).

    >>> rows = [[[0,1,0],[1,1,0]],[[0,0,0],[1,0,0]]]
    >>> g, report = garment_assemble(pattern={"panels":{"front":{"rows":rows,"rest":[1,1]}}})
    >>> len(report["panel_point_ids"]["front"])
    4
    """
    mesh, report = native.garment_assemble(pattern, weld_seams=weld_seams)
    rest = np.asarray(report.pop("rest"), dtype=np.float32)
    if weld_seams and report["seams"]:
        rest = mesh["positions"]
    mesh["attributes"]["rest"] = {"level": "point", "values": rest}
    edges = np.asarray(report.pop("edges"), dtype=np.uint64).reshape(-1, 2)
    mesh["attributes"]["seam"] = {"level": "edge", "edges": edges, "values": np.ones(len(edges), bool)}
    return packing.to_geometry(mesh, {"deliver": deliver, "pattern": pattern}), report


@register(id="garment_prepare_soft")
def garment_prepare_soft(  # noqa: PLR0913
    geometry: Geometry,
    fabric: Data,
    *,
    calibration: Mapping[str, float] | None = None,
    gravity: Sequence[float] = (0.0, -9.81, 0.0),
    fixed: str | Sequence[int | str] | selection.Selector = (),
    guide_n_m: float = 0.0,
    thickness_m: float | None = None,
) -> tuple[dict[str, Geometry | Data], dict[str, Any]]:
    """Prepare a membrane with panel-local rest metrics, grain springs, pleat hinges, and machine/elastic cords.

    Pass `bodies={"cloth": parts["body"]}` to `soft_solve`. In a recipe write the `body` output to a slot and
    read it as `bodies={"cloth": kata.Live("cloth_cfg")}` so edits to the cut, fabric and gravity reach the solve.

    `fabric` is a `Data` dict with `stretch_n_m: [warp, weft]`, `shear_n_m: float`, `bend_nm: float | [warp, weft]`,
    `density_kg_m2: float` (> 0), and `thickness_m: float` (overridable via `thickness_m=`). Uses shear for tension
    and mean stretch for area. When `geometry.whole["pattern"]` is present, compiles panel-local `tri_rest`,
    directional warp/weft `segments`, `pleat` and hem `hinges`, and `machine` stitch / `elastic` tension-only cords.
    Optional `calibration` multipliers (`tension_n_m`, `area_n_m`, `bending_nm`) scale the respective moduli.
    `fixed` accepts stable point IDs, line/landmark/face-region names, or a `Selector` expression.
    `loads_n` in newtons use each point's share of the rest area under `gravity`.

    >>> from kata import Geometry, Data
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]],[0,1,2])
    >>> fabric = Data(dict(stretch_n_m=[100,120],shear_n_m=40,bend_nm=0.001,density_kg_m2=0.2,thickness_m=0.001))
    >>> parts, report = garment_prepare_soft(g,fabric)
    >>> round(report["mass_kg"],3)
    0.1
    """
    props = fabric.value
    density = _validate_density(props["density_kg_m2"])
    gravity_vec = _validate_gravity(gravity)
    guide_val = _validate_nonneg_real(guide_n_m, "guide_n_m")
    thick_val = _validate_nonneg_real(props["thickness_m"] if thickness_m is None else thickness_m, "thickness_m")
    fixed_ids = _validate_fixed(geometry, fixed)
    factors = calibration or {}
    unknown = factors.keys() - {"area_n_m", "tension_n_m", "bending_nm"}
    if unknown:
        message = f"unknown calibration keys {sorted(unknown)}"
        raise ValueError(message)
    material = {
        "kind": "membrane",
        "tension_n_m": props["shear_n_m"] * factors.get("tension_n_m", 1.0),
        "area_n_m": float(np.mean(props["stretch_n_m"])) * factors.get("area_n_m", 1.0),
    }
    native.soft_material(material)
    rest = geometry.point.get("rest", geometry.point["position"])
    triangles = packing.triangles(geometry)
    sheet: dict[str, Any] = {}
    if "pattern" in geometry.whole:
        bend = np.broadcast_to(props["bend_nm"], (2,)) * factors.get("bending_nm", 1.0)
        sheet = native.garment_prepare(
            geometry.whole["pattern"],
            geometry.point["id"].tolist(),
            triangles.tolist(),
            {"stretch_n_m": props["stretch_n_m"], "bend_nm": bend.tolist()},
        )
        areas = np.array([t["area"] for t in sheet["tri_rest"]])
    else:
        a, b, c = np.asarray(rest, dtype=float)[triangles].transpose(1, 0, 2)
        areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    masses = np.zeros(len(rest))
    np.add.at(masses, triangles, (areas * density / 3)[:, None])
    loads = masses[:, None] * gravity_vec
    body = Data(
        {
            **sheet,
            "fixed": fixed_ids,
            "thickness_m": thick_val,
            "guide_n_m": guide_val,
            "bending_nm": float(np.mean(props["bend_nm"])) * factors.get("bending_nm", 1.0),
            "loads_n": {str(int(pid)): load.tolist() for pid, load in zip(geometry.point["id"], loads, strict=True)},
        }
    )
    soft = geometry.replace(point={"rest": rest}, whole={"soft": material})
    return {"geometry": soft, "body": body}, {"mass_kg": float(masses.sum()), "area_m2": float(areas.sum())}


def _location(geometry: Geometry, point: Any) -> Any:
    positions = geometry.point["position"]
    if isinstance(point, str):
        landmarks = geometry.whole.get("landmarks", {})
        if point not in landmarks:
            known = sorted(landmarks)
            message = f"unknown landmark {point!r}{selection.did_you_mean(point, known)}; available landmarks: {known}"
            raise ValueError(message)
        (anchor,) = packing.anchor_rows(geometry, [landmarks[point]])
        triangle = packing.triangles(geometry)[anchor["face"]]
        return (np.asarray(anchor["barycentric"]) @ positions[triangle]).tolist()
    if isinstance(point, Mapping):
        if selection.is_selector(point):
            point = selection.single_point_id(geometry, point, label="pairs", allow_face_regions=True)
        elif set(point.keys()) == {"point_id"}:
            point = point["point_id"]
        else:
            message = (
                "pairs mapping entry must be {'point_id': id} or a Selector "
                f"(union/intersect/exclude), got keys {sorted(point)}"
            )
            raise ValueError(message)
    if isinstance(point, bool | np.bool_):
        message = f"point_id must be an integer, not bool ({point!r})"
        raise TypeError(message)
    if isinstance(point, int | np.integer):
        if point < 0 or point > _UINT64_MAX:
            message = f"unknown point_id {point}"
            raise ValueError(message)
        rows = np.flatnonzero(geometry.point["id"] == np.uint64(point))
        if not rows.size:
            message = f"unknown point_id {point}"
            raise ValueError(message)
        return positions[rows[0]].tolist()
    return point


@register(id="garment_align", point_sources=points_from("geometry"))
def garment_align(
    geometry: Geometry, target: Geometry | None = None, *, pairs: Sequence[tuple[Any, Any]]
) -> tuple[Geometry, dict[str, Any]]:
    """Fit a similarity to XYZ, point IDs, landmark names, or single-point `Selector` mappings.

    `residual_m` is the largest pair error.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]],[0,1,2])
    >>> _, report = garment_align(g,pairs=[(0,[0,0,1])])
    >>> report["translation"]
    [0.0, 0.0, 1.0]
    """
    samples = [(_location(geometry, p), _location(target or geometry, q)) for p, q in pairs]
    mesh, report = native.garment_align(packing.from_geometry(geometry), samples)
    return packing.to_geometry(mesh, geometry.whole), report


def _panels(geometry: Geometry) -> dict[str, Any]:
    return packing.from_geometry(geometry) | {"regions": packing.surface(geometry)["regions"]}


@register(id="garment_fold")
def garment_fold(
    geometry: Geometry,
    *,
    folds: Mapping[str, Mapping[str, Any]],
    pinned: str | Sequence[int | str] | selection.Selector = (),
) -> Geometry:
    """Displace along normals by fold depth in metres around UV polylines.

    `pinned` takes stable point IDs, line/landmark/face-region names, or a `Selector` expression.

    >>> from kata.algorithms.garment import garment_assemble
    >>> rows = [[[0,1,0],[1,1,0]],[[0,0,0],[1,0,0]]]
    >>> g, _ = garment_assemble(pattern={"panels":{"front":{"rows":rows,"rest":[1,1]}}})
    >>> fold = dict(panel="front",line=[[0,0],[0,1]],width=.2,depth=.01)
    >>> len(garment_fold(g,folds={"crease":fold}).point["id"])
    4
    """
    resolved = selection.point_ids(geometry, pinned, label="pinned", allow_face_regions=True)
    rows, _ = selection.lookup_ids(geometry.point["id"], resolved, name="pinned", label="pinned point")
    pinned_ids = [int(pid) for pid in geometry.point["id"][rows].tolist()]
    return packing.to_geometry(native.garment_fold(_panels(geometry), folds, pinned_ids), geometry.whole)


@register(id="garment_shell")
def garment_shell(geometry: Geometry, *, thickness_m: float) -> Geometry:
    """Add a lining and rim. The outer sheet keeps its point and face IDs.

    See also: `surface.surface_shell`, `surface.surface_offset`, `shape.offset`.

    >>> from kata.algorithms.garment import garment_assemble
    >>> rows = [[[0,1,0],[1,1,0]],[[0,0,0],[1,0,0]]]
    >>> g, _ = garment_assemble(pattern={"panels":{"front":{"rows":rows,"rest":[1,1]}}})
    >>> len(garment_shell(g,thickness_m=.002).point["id"])
    8
    """
    return packing.to_geometry(native.garment_shell(_panels(geometry), thickness_m), geometry.whole)


@query(id="garment_measure")
def garment_measure(
    geometry: Geometry,
    rest: Geometry | None = None,
    *,
    pattern: Mapping[str, Any] | None = None,
    contacts: Sequence[Mapping[str, Any]] = (),
    **colliders: Geometry,
) -> dict[str, Any]:
    """Inspect strain and self crossings. Supply the pattern for panel and sewing metrics.
    Supply contacts by part name for clearance. Face IDs, including the two incident faces in
    stack and thread worst pairs, work with mesh.locate. face_strain is the peak absolute principal
    stretch error in polygon order, relative to the flat cut for pattern panels or rest otherwise.
    Unmeasured faces have None.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]],[0,1,2])
    >>> garment_measure(g)["self_crossings"]
    0
    """

    def measured(g: Geometry) -> dict[str, Any]:
        return packing.surface(g) | {
            "point_ids": g.point["id"],
            "face_ids": g.face["id"],
            "polygon_sizes": g.face["size"],
        }

    mesh = measured(geometry)
    reference = (
        packing.surface(rest)
        if rest is not None
        else mesh | {"positions": geometry.point.get("rest", mesh["positions"])}
    )
    normalized_contacts = [
        {**contact, "region": selection.region_name(contact["region"], label=f"contacts[{idx}]['region']")}
        if isinstance(contact, Mapping) and "region" in contact and contact["region"] is not None
        else contact
        for idx, contact in enumerate(contacts)
    ]
    return native.garment_measure(
        mesh, reference, pattern, normalized_contacts, {k: measured(v) for k, v in colliders.items()}
    )


@query(id="garment_seam_anchors")
def garment_seam_anchors(
    geometry: Geometry, *, pattern: Mapping[str, Any], seam: str, at: Sequence[float]
) -> list[dict[str, Any]]:
    """Sample a seam or interface by fractional material arc length as stable face anchors.

    >>> from kata.algorithms.garment import garment_assemble
    >>> rows = [[[0,1,0],[1,1,0]],[[0,0,0],[1,0,0]]]
    >>> hem = dict(edges=[dict(panel="front",edge="bottom")])
    >>> pattern = dict(panels={"front":dict(rows=rows,rest=[1,1])},interfaces={"hem":hem})
    >>> g, _ = garment_assemble(pattern=pattern)
    >>> garment_seam_anchors(g,pattern=pattern,seam="hem",at=[.5])[0]["triangle"]
    0
    """
    anchors = native.garment_seam_anchors(packing.from_geometry(geometry), pattern, seam, at)
    packing.polygon_anchors(geometry, anchors)
    return anchors


def _panel_faces(
    body: Geometry,
    panels: Mapping[str, str | Sequence[int | str] | selection.Selector]
    | str
    | Sequence[int | str]
    | selection.Selector,
) -> tuple[list[str], np.ndarray, list[list[int]]]:
    panel_map: Mapping[str, Any]
    if isinstance(panels, Mapping) and selection.is_selector(panels):
        if panels.keys() - selection.Selector.__annotations__.keys():
            message = (
                "panels cannot mix Selector keys (union/intersect/exclude) with panel names; "
                f"pass a single Selector or {{panel_name: selector}}, got keys {sorted(panels)}"
            )
            raise ValueError(message)
        panel_map = {"panel": panels}
    elif not isinstance(panels, Mapping):
        name = panels.removeprefix(selection.REGION_PREFIX) if isinstance(panels, str) else "panel"
        panel_map = {name: panels}
    else:
        panel_map = dict(panels)
    if not panel_map:
        message = "panels needs at least one face selection"
        raise ValueError(message)
    labels = np.full(len(body.face["id"]), -1, dtype=np.intp)
    borders = []
    names = sorted(panel_map)
    for index, name in enumerate(names):
        selection.check_name(name, "panel")
        ids = packing.parse_uint64_ids(selection.face_ids(body, panel_map[name]), name=name, allow_empty=False)
        mask = extract.extract_mask_by_faces(body.face["id"], ids)
        if (labels[mask] >= 0).any():
            message = f"panel {name!r} overlaps another panel, select each face only once"
            raise ValueError(message)
        labels[mask] = index
        polygons = [row.tolist() for row in selection.corner_points(body, np.flatnonzero(mask))]
        loops = topology.polygon_boundary_loops(polygons)
        if len(loops) != 1:
            message = f"panel {name!r} has {len(loops)} boundary loops, cut seams to make each panel a single disk"
            raise ValueError(message)
        borders.append(loops[0])
    return names, labels, borders


def _panel_offsets(names: list[str], offset_m: float | Mapping[str, float]) -> np.ndarray:
    if isinstance(offset_m, Mapping) and set(offset_m) != set(names):
        message = f"offset_m needs one distance per panel: {names}"
        raise ValueError(message)
    distances = np.array(
        [
            _validate_nonneg_real(offset_m[name] if isinstance(offset_m, Mapping) else offset_m, "offset_m")
            for name in names
        ]
    )
    if (distances == 0).any():
        message = "offset_m must be positive to separate the sheet from the carrier"
        raise ValueError(message)
    return distances


def _draft_positions(body: Geometry, layout: draft.Cut, distances: np.ndarray, smooth_iters: int) -> np.ndarray:
    xyz = body.point["position"]
    triangles = packing.triangles(body)
    proxy = xyz.astype(float)
    if smooth_iters:
        delta, _ = native.fair(
            xyz,
            triangles,
            np.ones(len(xyz)),
            mode="uniform",
            polygon_sizes=body.face["size"],
            iterations=smooth_iters,
            preserve_volume=0.0,
        )
        proxy += delta
    directions = normals.laplacian_smooth_groups(
        native.vertex_normals(proxy, triangles).astype(float),
        body.corner["point"],
        body.face["size"],
        normals.position_groups(xyz),
        smooth_iters,
    )
    return draft.offset(layout, xyz, proxy, directions, distances)


def _draft_contact(sheet: Geometry, body: Geometry) -> dict[str, Any]:
    mesh = packing.from_geometry(sheet)
    carrier = {
        "positions": body.point["position"],
        "indices": packing.triangles(body),
        "point_ids": body.point["id"],
        "face_ids": body.face["id"],
        "polygon_sizes": body.face["size"],
    }
    review = native.surface_contact_review(mesh, mesh, [{"part": "body", "side": "normal"}], {"body": carrier})
    contact = review["contacts"][0]
    worst = contact["worst"]
    if review["unresolved"] or worst["gap_m"] <= 0:
        message = (
            f"draft is not clear: self-crossings {review['self_crossings']} (first {review['first_self']}), "
            f"body crossings {contact['crossings']} (first {contact['first']}), worst sample {worst}. "
            "Check winding, reduce offset_m or split the selection at a tight fold."
        )
        raise ValueError(message)
    return {
        "self_crossings": review["self_crossings"],
        "body_crossings": contact["crossings"],
        "min_gap_m": native.contact_gap(mesh, carrier),
    }


@register(id="draft_from_body")
def draft_from_body(  # noqa: PLR0913
    body: Geometry,
    *,
    panels: Mapping[str, str | Sequence[int | str] | selection.Selector]
    | str
    | Sequence[int | str]
    | selection.Selector,
    offset_m: float | Mapping[str, float] = 0.004,
    ease: float | tuple[float, float] = 1.0,
    seams: bool = True,
    smooth_iters: int = 2,
) -> tuple[Geometry, dict[str, Any]]:
    """Draft fitted panels from face regions, stable face IDs, or face `Selector` expressions with SLIM rest patterns.

    Give each disk a name in `panels` (mapping each panel name to a region name, face ID sequence, or face
    `Selector`), or pass a single region (its name is kept), face ID list, or top-level face `Selector` (named
    `panel`). Winding sets the outward direction. Smooth a copy of the carrier and its normals for `smooth_iters`
    passes each. Lift grooves toward that copy before applying positive `offset_m` along the normals, either one
    distance or a distance per panel.
    `min_gap_m` is the minimum triangle distance to the entire carrier. It can be smaller than the
    offset on curves. Crossings and touching surfaces at the default solver limits are refused.

    `point["rest"]` holds (u, v, 0) in metres, upright along +Y where possible. `ease` scales these
    lengths uniformly or along (u, v) after matching each panel's 3D area. The packed `corner["uv"]`
    and 3D placement stay the same. `stretch_l2` and `max_distortion` (worst principal stretch ratio)
    measure the cut before ease.

    Original face IDs are kept. Point IDs derive from panel names and source IDs. Adjacent panels
    have separate material points with a narrow opening for contact. With `seams=True`, `edge["seam"]`
    marks both banks and `report["seams"]` gives stable point ID pairs for a
    `soft_solve` seam on the same body. Pass the sheet directly to `garment_prepare_soft`.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], [0,1,2,3], 4)
    >>> sheet, report = draft_from_body(g, panels={"front": [0]}, ease=1.03)
    >>> sheet.face["region/front"].tolist(), report["self_crossings"]
    ([True], 0)
    """
    if not isinstance(seams, bool | np.bool_):
        message = "seams must be a bool"
        raise TypeError(message)
    if isinstance(smooth_iters, bool | np.bool_) or not isinstance(smooth_iters, int | np.integer) or smooth_iters < 0:
        message = "smooth_iters must be a non-negative integer"
        raise ValueError(message)
    scales = np.asarray(ease)
    if (
        _contains_bool(ease)
        or scales.dtype.kind not in "iuf"
        or scales.shape not in ((), (2,))
        or not np.all(np.isfinite(scales) & (scales > 0))
    ):
        message = "ease must be a positive finite scale or pair of scales"
        raise ValueError(message)
    names, labels, borders = _panel_faces(body, panels)
    distances = _panel_offsets(names, offset_m)
    keep = labels >= 0
    sizes = body.face["size"][keep]
    corners = body.corner["point"][np.repeat(keep, body.face["size"])]
    try:
        layout = draft.cut(corners, sizes, labels[keep], borders)
    except draft.NonManifoldSeamError as exc:
        a, b = body.point["id"][list(exc.edge)]
        message = f"non-manifold edge with point IDs {a} and {b} belongs to more than two panels"
        raise ValueError(message) from exc
    positions = _draft_positions(body, layout, distances, smooth_iters)
    ids = body.point["id"][layout.source].copy()
    for i, name in enumerate(names):
        rows = layout.panel == i
        ids[rows] = topology.derive_part_ids(topology.ID_KIND_POINT, name, ids[rows])
    ids = topology.ensure_unique_u64(ids)
    sheet = Geometry.polygons(positions, layout.corners, sizes, point_ids=ids, face_ids=body.face["id"][keep])
    contact = _draft_contact(sheet, body)
    uv, report = native.uv_unwrap(positions, sizes, layout.corners, rotation="none", align="upright_y")
    if report["islands"] != len(names):
        message = "each panel must be a connected disk, split disconnected faces into named panels"
        raise ValueError(message)
    point_uv = np.empty((len(ids), 2), dtype=uv.dtype)
    point_uv[layout.corners] = uv
    rest, distortion = draft.metric_pattern(positions, packing.triangles(sheet), point_uv, layout.panel, scales)
    sheet = sheet.replace(
        point={"rest": rest},
        corner={"uv": uv},
        face={f"region/{name}": labels[keep] == i for i, name in enumerate(names)},
        edge={"point": layout.edges, "seam": np.ones(len(layout.edges), bool)} if seams else {},
    )
    return sheet, report | contact | {
        "max_distortion": distortion,
        "seams": ids[layout.pairs].tolist() if seams else [],
    }
