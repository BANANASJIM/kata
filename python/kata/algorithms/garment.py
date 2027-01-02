"""Clothes from sewing patterns: panels, seams, pleats, fabric, lining, fit."""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any

import numpy as np

from kata.core import packing, selection
from kata.core.algorithm import points_from, query, register
from kata.core.arguments import ABOVE_ZERO, AT_LEAST_ZERO, NonNegative, NonNegativeInt, Vec3, real
from kata.core.value import Data, Geometry
from kata.kernels import native, normals
from kata.kernels.garment import borders as panel_borders
from kata.kernels.garment import draft
from kata.kernels.mesh import extract, topology

_UINT64_MAX = (1 << 64) - 1


def _validate_fixed(geometry: Geometry, fixed: str | Sequence[int | str] | selection.Selector) -> list[int]:
    resolved = selection.point_ids(geometry, fixed, label="fixed", allow_face_regions=True)
    rows, _ = selection.lookup_ids(geometry.point["id"], resolved, name="fixed", label="fixed point")
    return [int(pid) for pid in geometry.point["id"][rows].tolist()]


@register(id="garment_assemble")
def garment_assemble(
    *, pattern: Mapping[str, Any], weld_seams: bool = True, deliver: bool = True
) -> tuple[Geometry, dict[str, Any]]:
    """Sew a garment from flat pattern panels that you place round the body: seams, pleats, gathers, elastic.

    Sample panel rows in XYZ against flat rest dimensions in metres. Seams pair named interfaces.

    After draping a welded grid, give the geometry and this report to `panel_curves` for editable lines.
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


@query(id="panel_curves")
def panel_curves(geometry: Geometry, assembly: Mapping[str, Any]) -> dict[str, Any]:
    """Read draped panels back as editable vertical lines, keeping sewn edges together.

    Pass the geometry after draping (with the original point IDs) and the report of `garment_assemble`
    with welded rectangular grids. The result goes straight to `surface.surface_panels`. Each column in
    `panels[name]["lines"]` lists anchor names from top to bottom. Edit a position in `anchors` once for
    every line that uses it. All stations are kept exactly. Columns may reverse to keep face winding
    consistent across each connected set of panels. Only shared point IDs define seams, so a
    slit stays open even when its edges touch. Outline cuts and unwelded seams need a grid first.

    >>> from kata.algorithms import garment, surface
    >>> rows = [[[0,1,0],[1,1,0]],[[0,0,0],[1,0,0]]]
    >>> sheet, info = garment.garment_assemble(pattern={"panels": {"tab": {"rows": rows, "rest": [1,1]}}})
    >>> drawing = panel_curves(sheet, info)
    >>> drawing["anchors"][drawing["panels"]["tab"]["lines"][0][-1]][2] = 0.02
    >>> surface.surface_panels(**drawing)[0].face["size"].tolist()
    [4]
    """
    if any(a != b for pairs in assembly["seams"].values() for a, b in pairs):
        message = "Use garment_assemble with weld_seams=True before reading the draped panels"
        raise ValueError(message)
    grids = {}
    for name, chart in assembly["charts"].items():
        if chart["rows"] == 1:
            message = f"panel {name!r} needs a rectangular grid to read its columns"
            raise ValueError(message)
        ids = packing.parse_uint64_ids(assembly["panel_point_ids"][name], name=name)
        grids[name] = ids.reshape(chart["rows"], chart["columns"])
    used = np.unique(np.concatenate([grid.ravel() for grid in grids.values()]))
    positions = geometry.point["position"][packing.id_rows(geometry.point["id"], used)]
    anchors = {str(key): point.tolist() for key, point in zip(used, positions, strict=True)}
    grids, seams = panel_borders.sewn(grids)
    panels = {name: {"lines": grid.T.astype(str).tolist()} for name, grid in grids.items()}
    return {"panels": panels, "anchors": anchors, "seams": seams, "quads": True}


@register(id="garment_prepare_soft")
def garment_prepare_soft(  # noqa: PLR0913
    geometry: Geometry,
    fabric: Data,
    *,
    calibration: Mapping[str, float] | None = None,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    fixed: str | Sequence[int | str] | selection.Selector = (),
    guide_n_m: NonNegative = 0.0,
    thickness_m: NonNegative | None = None,
) -> tuple[dict[str, Geometry | Data], dict[str, Any]]:
    """Set the fabric of a garment for `soft_solve`, which drapes it: stretch, bending, weight, pleats, elastic cords.

    Prepare a membrane with panel-local rest metrics, grain springs, pleat hinges, and machine/elastic cords.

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
    density = real(props["density_kg_m2"], "density_kg_m2", ABOVE_ZERO)
    gravity_vec = np.asarray(gravity, dtype=np.float64)
    if thickness_m is None:
        thickness_m = real(props["thickness_m"], "thickness_m", AT_LEAST_ZERO)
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
            "thickness_m": thickness_m,
            "guide_n_m": guide_n_m,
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
    """Move, turn and scale a garment, hat or head as a whole so that its markers meet places on the body.

    Fit a similarity to XYZ, point IDs, landmark names, or single-point `Selector` mappings.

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
    """Press folds or creases into cloth along lines drawn in its UV space.

    Displace along normals by fold depth in metres around UV polylines. This dents or raises cloth that lies open, as
    a crease line or a soft fold, and adds no cloth. For pleats, where the cloth lies in layers, give the panel a
    `pleat` in `garment_assemble`.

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
def garment_shell(geometry: Geometry, *, thickness_m: NonNegative) -> Geometry:
    """Give finished cloth thickness: add a lining inside and a rim. The outer sheet keeps its point and face IDs.

    For cloth that is folded into its final shape: in tight folds the lining is thinner, so that it does not cross
    itself, and the rim has triangles. Every open edge is closed. To subdivide or edit the result later, to choose the
    edges that close, or to vary the thickness, use `surface.surface_shell`, which makes quads only.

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
    """Check the fit of a garment: where the cloth is stretched or tight, crosses itself, or is in the body.

    Inspect strain and self crossings. Supply the pattern for panel and sewing metrics.
    The body counts only if `contacts` names it, as `contacts=[{"part": "body"}], body=body`. A contact can also have
    `region`, `side`, `clearance` and `reach`, as in `surface.surface_settle`.
    Face IDs, including the two incident faces in stack and thread worst pairs, work with mesh.locate.
    face_strain is the peak absolute principal stretch error in polygon order, relative to the flat cut for
    pattern panels or rest otherwise.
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
    """Pick points along a seam, by a share of its length, to attach a button, lace or trim there.

    Sample a seam or interface by fractional material arc length as stable face anchors.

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
        try:
            loops = topology.polygon_boundary_loops(polygons)
        except topology.NonManifoldBoundaryError as exc:
            point = body.point["id"][exc.vertex]
            faces = body.face["id"][mask][[exc.vertex in face for face in polygons]]
            message = f"panel {name!r} has a non-manifold boundary vertex at point ID {point}, faces {faces.tolist()}"
            raise ValueError(message) from exc
        if len(loops) != 1:
            message = f"panel {name!r} has {len(loops)} boundary loops, cut seams to make each panel a single disk"
            raise ValueError(message)
        borders.append(loops[0])
    return names, labels, borders


def _panel_offsets(names: list[str], offset_m: float | Mapping[str, float]) -> np.ndarray:
    if not isinstance(offset_m, Mapping):
        return np.full(len(names), offset_m)
    if set(offset_m) != set(names):
        message = f"offset_m needs one distance per panel: {names}"
        raise ValueError(message)
    return np.array([offset_m[name] for name in names])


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
    offset_m: Annotated[float | Mapping[str, float], ABOVE_ZERO] = 0.004,
    ease: Annotated[float | Sequence[float], ABOVE_ZERO] = 1.0,
    seams: bool = True,
    smooth_iters: NonNegativeInt = 2,
) -> tuple[Geometry, dict[str, Any]]:
    """Make fitted clothes from the body: copy an area of skin as panels with flat sewing patterns.

    Draft fitted panels from face regions, stable face IDs, or face `Selector` expressions with SLIM rest patterns.

    If the boundary pinches at a point, the error names the panel, body point ID and selected incident face IDs.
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
    scales = np.asarray(ease)
    if scales.shape not in ((), (2,)):
        message = "ease needs one scale or a pair of scales"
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
