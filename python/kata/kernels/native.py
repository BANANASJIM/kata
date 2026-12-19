"""Kata's own Rust: the one place the native module is called."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata import _kata

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from numpy.typing import ArrayLike, NDArray

type Mesh = Mapping[str, Any]
CHANNELS = ("color", "depth", "normal", "position")
MESH = ("positions", "indices", "polygon_sizes", "point_ids", "face_ids", "normals", "uvs", "joints", "weights")
SKELETON = ("names", "parents", "translations", "rotations", "scales", "inverse_binds")


def _attribute(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    # The native subdivision reader requires Majority for point sharpness.
    if spec.get("carry") == "keep_id":
        spec = {**spec, "carry": "majority"}
    values = np.asarray(spec["values"])
    return {**spec, "values": values.astype(np.int32)} if values.dtype == np.bool_ else spec


def _part(mesh: Mesh) -> Any:
    """The native mesh of a dict of its fields; morphs are displacement arrays by name."""
    morphs = {name: _kata.Morph(delta) for name, delta in mesh.get("morphs", {}).items()}
    attributes = {name: _attribute(spec) for name, spec in mesh.get("attributes", {}).items()}
    return _kata.Part(**{**mesh, "morphs": morphs, "attributes": attributes})


def _mesh(part: Any) -> dict[str, Any]:
    """The fields of a native mesh as a dict that `_part` takes back."""
    specs = part.attribute_specs
    return {name: getattr(part, name) for name in MESH} | {
        "morphs": {name: morph.positions for name, morph in part.morphs.items()},
        "attributes": {
            name: {"values": values} | {key: specs[name][key] for key in ("level", "carry", "edges")}
            for name, values in part.attributes.items()
        },
    }


def _skeleton(rig: Mapping[str, Any]) -> Any:
    """The native skeleton of a dict of its fields."""
    return _kata.Skeleton(**rig)


def _rig(skeleton: Any) -> dict[str, Any]:
    """The fields of a native skeleton as a dict that `_skeleton` takes back."""
    return {name: getattr(skeleton, name) for name in SKELETON}


def vertex_normals(positions: ArrayLike, triangles: ArrayLike) -> NDArray[np.float32]:
    """Smooth unit vertex normals (meshoptimizer), averaged across equal-position seams."""
    return _kata.kernel_vertex_normals(positions, triangles)


def position_remap(positions: ArrayLike) -> NDArray[np.uint32]:
    """Index of the first vertex with the same position as each vertex."""
    return _kata.kernel_position_remap(positions)


def flip_caps(positions: ArrayLike, triangles: ArrayLike) -> tuple[NDArray[np.uint32], dict[str, Any]]:
    """Open three-face interior caps by edge flips; returns updated triangles and raw flip report."""
    return _kata.kernel_flip_caps(positions, triangles)


def boundary_loops(positions: ArrayLike, triangles: ArrayLike) -> list[NDArray[np.uint32]]:
    """Closed loops of single-face edges after merging equal positions."""
    return _kata.kernel_boundary_loops(positions, triangles)


def intersecting_faces(
    a_positions: ArrayLike,
    a_triangles: ArrayLike,
    b_positions: ArrayLike | None = None,
    b_triangles: ArrayLike | None = None,
    *,
    touch: float | None = None,
) -> dict[str, NDArray[np.uint32]]:
    """Pairs of crossing and touching triangles within one mesh or between two meshes."""
    return _kata.kernel_intersecting_faces(a_positions, a_triangles, b_positions, b_triangles, touch=touch)


def ray_hits(  # noqa: PLR0913
    positions: ArrayLike,
    triangles: ArrayLike,
    origins: ArrayLike,
    directions: ArrayLike,
    *,
    subset: ArrayLike | None = None,
    all_hits: bool = False,
) -> dict[str, NDArray[Any]]:
    """Intersections of rays with triangles (or a selected subset of face indices)."""
    return _kata.kernel_ray_hits(positions, triangles, origins, directions, subset=subset, all_hits=all_hits)


def sheets(grids: Mapping[str, Any]) -> dict[str, Any]:
    """Triangulate named sample grids into raw arrays, morph deltas, regions and chart metadata."""
    return _kata.kernel_sheets(grids)


def soft_select(mesh: Mesh, selection: Mapping[str, Any]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Per-vertex `(weights, mirror_share)` in `[0, 1]` for a single-mesh sculpt selection."""
    return _kata.kernel_soft_select(_part(mesh), selection)


def sculpt_brush(
    mesh: Mesh,
    weights: ArrayLike,
    mirror_share: ArrayLike,
    brush: Mapping[str, Any],
    scale: float = 1.0,
) -> NDArray[np.float32]:
    """Per-vertex displacement of one sculpt brush over weighted vertices."""
    return _kata.kernel_sculpt_brush(_part(mesh), weights, mirror_share, brush, scale)


def displace_mesh(
    mesh: Mesh, deltas: ArrayLike, *, transport: str = "surface"
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply vertex displacements, transport normals and morphs, and move a soft rest shape when present."""
    part, report = _kata.kernel_displace_mesh(_part(mesh), deltas, transport=transport)
    return _mesh(part), report


def folds(
    before: Mesh,
    after: Mesh,
    *,
    min_area_ratio: float | None = None,
    squashed: float | None = None,
) -> dict[str, Any]:
    """Inverted and collapsed triangles between two same-topology meshes across rest and each morph."""
    return _kata.kernel_folds(_part(before), _part(after), min_area_ratio=min_area_ratio, squashed=squashed)


def deform_apply(
    mesh: Mesh,
    terms: Sequence[Mapping[str, Any]],
    *,
    rigid_faces: ArrayLike | None = None,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply resolved field terms to a kernel mesh, returning the updated mesh and report."""
    part, report = _kata.kernel_deform_apply(_part(mesh), terms, rigid_faces=rigid_faces, folds=folds, gap=gap)
    return _mesh(part), report


def deform_residual(  # noqa: PLR0913
    current: Mesh,
    before: Mesh,
    now: Mesh,
    terms: Sequence[Mapping[str, Any]],
    *,
    rigid_faces: ArrayLike | None = None,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply only the field residual that support following did not already give."""
    part, report = _kata.kernel_deform_residual(
        _part(current), _part(before), _part(now), terms, rigid_faces=rigid_faces, folds=folds, gap=gap
    )
    return _mesh(part), report


def deform_displace(
    mesh: Mesh,
    displacements: ArrayLike,
    *,
    transport: str = "surface",
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply per-vertex displacements to a kernel mesh with surface or vertex morph transport."""
    part, report = _kata.kernel_deform_displace(_part(mesh), displacements, transport=transport, folds=folds, gap=gap)
    return _mesh(part), report


def deform_points(
    points: ArrayLike,
    terms: Sequence[Mapping[str, Any]],
    *,
    mesh: Mesh | None = None,
    rigid_faces: ArrayLike | None = None,
) -> NDArray[np.float32]:
    """Evaluate where free or mesh-bound points move under resolved field terms."""
    return _kata.kernel_deform_points(
        points, terms, mesh=None if mesh is None else _part(mesh), rigid_faces=rigid_faces
    )


def deform_skeleton(
    rig: Mapping[str, Any],
    pairs: Sequence[tuple[Mesh, Mesh]],
    *,
    joints: Sequence[str] | None = None,
    tolerance: float = 1e-5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Move skeleton joints to follow skinned mesh changes and update inverse bind matrices."""
    moved, report = _kata.kernel_deform_skeleton(
        _skeleton(rig), [(_part(a), _part(b)) for a, b in pairs], joints=joints, tolerance=tolerance
    )
    return _rig(moved), report


def connect_bind(driven: Mesh, supports: Mapping[str, Mesh], spec: Mapping[str, Any]) -> dict[str, Any]:
    """Capture how `driven` sits on named supports; the result goes back to `connect_follow` as it is."""
    return _kata.kernel_connect_bind(_part(driven), {name: _part(mesh) for name, mesh in supports.items()}, spec)


def connect_follow(
    driven: Mesh, supports: Mapping[str, Mesh], binding: Mapping[str, Any], cover: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """`driven` where the supports now carry it, with the morphs it inherits from them."""
    part, report = _kata.kernel_connect_follow(
        _part(driven), {name: _part(mesh) for name, mesh in supports.items()}, binding, cover
    )
    return _mesh(part), report


def soft_material(material: Mapping[str, Any]) -> None:
    _kata.kernel_soft_material(material)


def soft_solve(settings: Mapping[str, Any], meshes: Mapping[str, Mesh]) -> Any:
    """Quasi-static equilibrium of soft and pinned bodies in contact, by Stark."""
    return _kata.kernel_soft_solve(dict(settings), {name: _part(mesh) for name, mesh in meshes.items()})


def render(
    scene: Mapping[str, Any],
    camera: Any = None,
    *,
    look: Mapping[str, Any] | None = None,
    size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Draw meshes with structured materials and images keyed by full slot paths."""
    meshes = {name: dict(mesh) for name, mesh in scene["meshes"].items()}
    return _kata.kernel_render(
        meshes,
        camera,
        look=look,
        materials=scene.get("materials") or None,
        images=scene.get("images") or None,
        size=size,
    )


def import_file(file: str | Path, *, mmd_unit_meters: float | None = None) -> dict[str, Any]:
    """Read an external 3D file (glTF/GLB, VRM, FBX, PMX) into plain mesh, rig, image and material dicts."""
    raw = _kata.kernel_import(file, mmd_unit_meters=mmd_unit_meters)
    return {
        "parts": {name: (_mesh(part), part.material) for name, part in raw["parts"].items()},
        "skeleton": None if raw["skeleton"] is None else _rig(raw["skeleton"]),
        "materials": raw["materials"],
        "images": raw["images"],
        "mapping": raw["mapping"],
        "drivers": raw["drivers"],
        "report": raw["report"],
    }


def export_glb(  # noqa: PLR0913
    parts: Mapping[str, Mesh],
    materials: Mapping[str, Mapping[str, Any]],
    images: Mapping[str, NDArray[np.uint8]],
    *,
    skeleton: Mapping[str, Any] | None = None,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
) -> tuple[bytes, list[dict[str, Any]]]:
    """Write plain meshes, materials, images and optional skeleton to standard metallic-roughness GLB bytes."""
    return _kata.kernel_export_glb(
        {name: _part(mesh) for name, mesh in parts.items()},
        materials,
        images,
        skeleton=_optional_skeleton(skeleton),
        mapping=mapping,
        drivers=drivers,
    )


def export_vrm(  # noqa: PLR0913
    parts: Mapping[str, Mesh],
    materials: Mapping[str, Mapping[str, Any]],
    mtoons: Mapping[str, Mapping[str, Any]],
    images: Mapping[str, NDArray[np.uint8]],
    meta: Mapping[str, Any],
    *,
    skeleton: Mapping[str, Any] | None = None,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    profile: str | Path = "vrm1",
) -> tuple[bytes, list[dict[str, Any]]]:
    """Write plain meshes, PBR materials, direct MToon dicts, images and skeleton to VRM 1.0 bytes."""
    return _kata.kernel_export_vrm(
        {name: _part(mesh) for name, mesh in parts.items()},
        materials,
        mtoons,
        images,
        meta,
        skeleton=_optional_skeleton(skeleton),
        mapping=mapping,
        drivers=drivers,
        profile=str(profile),
    )


def _optional_skeleton(rig: Mapping[str, Any] | None) -> _kata.Skeleton | None:
    return _skeleton(rig) if rig is not None and rig["names"] else None


def world_matrices(rig: Mapping[str, Any]) -> NDArray[np.float32]:
    return np.asarray(_kata.kernel_world(_optional_skeleton(rig)), np.float32).reshape(-1, 4, 4)


def joint_frames(
    rig: Mapping[str, Any] | None,
    joints: Mapping[str, Any] | None,
    transforms: Mapping[str, Any],
    targets: Sequence[Any],
) -> dict[str, Any]:
    return _kata.kernel_frames(_optional_skeleton(rig), joints, transforms, targets)


def coupling(rig: Mapping[str, Any], rules: Mapping[str, Any], controls: Mapping[str, Any]) -> dict[str, Any]:
    return _kata.kernel_coupling(_optional_skeleton(rig), rules, controls)


def append_chains(rig: Mapping[str, Any] | None, parent: int | None, chains: Sequence[Any]) -> dict[str, Any]:
    return _rig(_kata.kernel_chains(_optional_skeleton(rig), parent, chains))


def prune(rig: Mapping[str, Any], keep: Sequence[str]) -> dict[str, Any]:
    return _rig(_kata.kernel_prune(_optional_skeleton(rig), keep))


def refit(rig: Mapping[str, Any], shifts: ArrayLike) -> dict[str, Any]:
    return _rig(_kata.kernel_refit(_optional_skeleton(rig), np.asarray(shifts, dtype=np.float32).tolist()))


def retarget(
    point: Mapping[str, Any],
    source: Mapping[str, Any],
    target: Mapping[str, Any],
    names: Sequence[str],
    joints: Mapping[str, str] | None,
) -> dict[str, Any]:
    indices, weights = _kata.kernel_retarget(
        _optional_skeleton(source), _optional_skeleton(target), names, joints, point["skin_joint"], point["skin_weight"]
    )
    return {"skin_joint": indices, "skin_weight": weights}


def pose_skeleton(  # noqa: PLR0913
    rig: Mapping[str, Any],
    turns: Mapping[str, Any],
    transforms: Mapping[str, Any] | None,
    targets: Sequence[Any] | None,
    drivers: Mapping[str, Any],
    *,
    bake: bool,
) -> dict[str, Any]:
    return _rig(_kata.kernel_pose(_optional_skeleton(rig), turns, transforms, targets, drivers, bake))


def measure_rest(mesh: Mesh) -> dict[str, Any]:
    return _kata.kernel_measure_rest(_part(mesh))


def structure_align(
    skin: Mesh, layout: Mapping[str, Any], joints: Mapping[str, Any], meshes: Mapping[str, Mesh]
) -> tuple[dict[str, Mesh], dict[str, Any]]:
    moved, report = _kata.kernel_structure_align(_part(skin), layout, joints, {k: _part(v) for k, v in meshes.items()})
    return {k: _mesh(v) for k, v in moved.items()}, report


def body_proportion(
    layout: Mapping[str, Any],
    controls: Mapping[str, Any],
    meshes: Mapping[str, Mesh],
    skeleton: Mapping[str, Any] | None,
) -> tuple[dict[str, Mesh], dict[str, Any], dict[str, Any]]:
    moved, rig, report = _kata.kernel_body_proportion(
        layout, controls, {k: _part(v) for k, v in meshes.items()}, None if skeleton is None else _skeleton(skeleton)
    )
    joint = {} if rig is None else {"translation": rig.translations, "inverse_bind": rig.inverse_binds}
    return {k: _mesh(v) for k, v in moved.items()}, joint, report


def expression_bind(
    mesh: Mesh, iterations: int, controls: Mapping[str, Any]
) -> tuple[dict[str, NDArray[np.float32]], dict[str, float]]:
    return _kata.kernel_expression_bind(_part(mesh), iterations, controls)


def reversals(mesh: Mesh, positions: ArrayLike) -> list[tuple[int, float]]:
    return _kata.kernel_reversals(_part(mesh), _part({**mesh, "positions": positions}))


def layer_strip(driver: Mesh, rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    part, anchors = _kata.kernel_layer_strip(_part(driver), rows)
    return _mesh(part), anchors


def layer_seat(
    mesh: Mesh, driver: Mesh, settings: Mapping[str, Any], region: str | None
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    part, pins = _kata.kernel_layer_seat(_part(mesh), _part(driver), settings, region)
    return part.positions, pins


def layer_transfer(
    mesh: Mesh, driver: Mesh, *, keep_skin: bool, anchors: Sequence[Mapping[str, Any]] | None, region: str | None
) -> dict[str, Any]:
    return _mesh(_kata.kernel_layer_transfer(_part(mesh), _part(driver), keep_skin, anchors, region))


def pose_skin(mesh: Mesh, matrices: ArrayLike, morphs: Mapping[str, float], *, bake: bool) -> dict[str, Any]:
    return _mesh(_kata.kernel_pose_skin(_part(mesh), matrices, dict(morphs), bake))


def closest_points(mesh: Mesh, points: ArrayLike, faces: ArrayLike) -> dict[str, NDArray[Any]]:
    return _kata.kernel_closest_points(_part(mesh), points, faces)


def transfer_weights(mesh: Mesh, points: ArrayLike, faces: ArrayLike, limit: int) -> dict[str, Any]:
    return _kata.kernel_transfer_weights(_part(mesh), points, faces, limit)


def skin_compress(mesh: Mesh, limit: int) -> dict[str, Any]:
    return _kata.kernel_skin_compress(_part(mesh), limit)


def skin_fit(mesh: Mesh, frames: Sequence[Any], settings: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_skin_fit(_part(mesh), frames, settings)
    return _mesh(part), report


def skin_correctives(
    mesh: Mesh, matrices: ArrayLike, positions: ArrayLike, mask: ArrayLike | None
) -> NDArray[np.float32]:
    return _kata.kernel_skin_correctives(_part(mesh), matrices, positions, mask)


def skin_report(mesh: Mesh, positions: ArrayLike, reference: ArrayLike, faces: ArrayLike) -> dict[str, Any]:
    return _kata.kernel_skin_report(_part(mesh), positions, reference, faces)


def muscle_profile(mesh: Mesh, profile: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_muscle_profile(_part(mesh), profile)
    return _mesh(part), report


def muscle_shape(mesh: Mesh, shape: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_muscle_shape(_part(mesh), shape)
    return _mesh(part), report


def validate_cage(cage: Mesh) -> None:
    _kata.kernel_validate_cage(cage)


def cage_topology(cage: Mesh) -> dict[str, Any]:
    return _kata.kernel_cage_topology(cage)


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
surface_basis = _kata.kernel_surface_basis
surface_relief = _kata.kernel_surface_relief


def surface_section(mesh: Mesh, plane: Mapping[str, Any]) -> dict[str, Any]:
    return _kata.kernel_surface_section(_part(mesh), plane)


def subd_cage(rows: ArrayLike, *, closed: bool) -> Mesh:
    return _mesh(_kata.kernel_subd_cage(rows, closed))


def surface_loft_grid(patch: Mapping[str, Any]) -> Mesh:
    return _mesh(_kata.kernel_surface_loft_grid(patch))


def surface_patch(patch: Mapping[str, Any]) -> tuple[Mesh, dict[str, Any]]:
    part, report = _kata.kernel_surface_patch(patch)
    return _mesh(part), report


def subd_evaluate(cage: Mesh, level: int, *, derivatives: bool) -> tuple[Mesh, dict[str, Any]]:
    part, report = _kata.kernel_subd_evaluate(_part(cage), level, derivatives)
    return {**_mesh(part), "landmarks": part.landmarks}, report


def subd_fit(cage: Mesh, target: Mesh, settings: Mapping[str, Any] | None) -> tuple[Mesh, dict[str, Any]]:
    part, report = _kata.kernel_subd_fit(_part(cage), _part(target), settings)
    return _mesh(part), report


def subd_measure(cage: Mesh, target: Mesh, level: int, settings: Mapping[str, Any] | None) -> dict[str, Any]:
    return _kata.kernel_subd_measure(_part(cage), _part(target), level, settings)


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


def _panels(part: Any) -> dict[str, Any]:
    mesh = _mesh(part)
    for name, faces in part.regions.items():
        mask = np.zeros(len(mesh["indices"]), dtype=bool)
        mask[faces] = True
        mesh["attributes"][f"region/{name}"] = {"values": mask, "level": "face"}
    return mesh


def garment_assemble(pattern: Mapping[str, Any], *, weld_seams: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_garment_assemble(pattern, weld_seams)
    return _panels(part), report


def garment_prepare(
    pattern: Mapping[str, Any], ids: list[int], triangles: list[list[int]], moduli: Mapping[str, Any]
) -> dict[str, Any]:
    return _kata.kernel_garment_prepare(pattern, ids, triangles, moduli)


def garment_align(mesh: Mesh, pairs: Sequence[Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_garment_align(_part(mesh), pairs)
    return _mesh(part), report


def garment_fold(mesh: Mesh, folds: Mapping[str, Any], pinned: Sequence[int]) -> dict[str, Any]:
    return _mesh(_kata.kernel_garment_fold(_part(mesh), folds, pinned))


def garment_shell(mesh: Mesh, thickness_m: float) -> dict[str, Any]:
    return _panels(_kata.kernel_garment_shell(_part(mesh), thickness_m))


def garment_measure(
    mesh: Mesh,
    rest: Mesh,
    pattern: Mapping[str, Any] | None,
    contacts: Sequence[Mapping[str, Any]],
    colliders: Mapping[str, Mesh],
) -> dict[str, Any]:
    return _kata.kernel_garment_measure(
        _part(mesh), _part(rest), pattern, contacts, {k: _part(v) for k, v in colliders.items()}
    )


def garment_seam_anchors(
    mesh: Mesh, pattern: Mapping[str, Any], seam: str, at: Sequence[float]
) -> list[dict[str, Any]]:
    return _kata.kernel_garment_seam_anchors(_part(mesh), pattern, seam, at)


def _marked(part: Any) -> dict[str, Any]:
    return _mesh(part) | {"regions": part.regions, "landmarks": part.landmarks}


def _parts(parts: Mapping[str, Mesh]) -> dict[str, Any]:
    return {name: _part(mesh) for name, mesh in parts.items()}


def head_spec() -> dict[str, Any]:
    return _kata.kernel_head_spec()


def head_surface(design: Mapping[str, Any], *, derivatives: bool) -> tuple[Mesh, dict[str, Any]]:
    face, report = _kata.kernel_head_surface(design, derivatives)
    return _marked(face), report


def eye_rig(  # noqa: PLR0913, PLR0917
    face: Mesh,
    skeleton: Mesh | None,
    design: Mesh,
    keep_rims: Sequence[str],
    joints: Mapping[str, str],
    supports: Mapping[str, Mesh],
) -> tuple[Mesh, Mesh, dict[str, Any]]:
    part, rig, report = _kata.kernel_eye_rig(
        _part(face), _optional_skeleton(skeleton), design, keep_rims, dict(joints), _parts(supports)
    )
    return _marked(part), _rig(rig), report


def eye_layers(  # noqa: PLR0913, PLR0917
    face: Mesh, skeleton: Mesh, design: Mesh, selection: Mesh, joints: Mapping[str, str], supports: Mapping[str, Mesh]
) -> tuple[dict[str, Mesh], dict[str, Any]]:
    parts, report = _kata.kernel_eye_layers(
        _part(face), _skeleton(skeleton), design, selection, dict(joints), _parts(supports)
    )
    return {role: _marked(part) for role, part in parts.items()}, report


def face_measure(parts: Mapping[str, Mesh], skeleton: Mesh | None, mapping: Mesh, options: Mesh) -> dict[str, Any]:
    return _kata.kernel_face_measure(_parts(parts), _optional_skeleton(skeleton), mapping, options)


def anatomy_extract(
    parts: Mapping[str, Mesh], standard: Mesh, target: str, expressions: Mesh, hints: Mesh
) -> dict[str, Any]:
    return _kata.kernel_anatomy_extract(_parts(parts), standard, target, expressions, hints)


def annotate(
    parts: Mapping[str, Mesh], skeleton: Mesh | None, mapping: Mesh, source: str | None, *, rest: bool
) -> dict[str, Any]:
    out = _kata.kernel_annotate(_parts(parts), _optional_skeleton(skeleton), mapping, source, rest)
    out["parts"] = {path: _marked(part) for path, part in out["parts"].items()}
    if out["skeleton"] is not None:
        out["skeleton"] = _rig(out["skeleton"])
    return out


def _hair_mesh(part: _kata.Part) -> dict[str, Any]:
    mesh = _mesh(part)
    attributes = {
        name.removeprefix("_").lower(): {"level": "corner", "values": spec["values"]}
        for name, spec in mesh["attributes"].items()
    }
    for name, faces in part.regions.items():
        mask = np.zeros(len(mesh["indices"]), dtype=bool)
        mask[faces] = True
        attributes[f"region/{name}"] = {"level": "face", "values": mask}
    mesh["attributes"] = attributes
    return mesh


def hair_cards(
    group: Mapping[str, Any], rig: Mapping[str, Any] | None, chain_prefix: str
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    part, updated = _kata.kernel_hair_cards(group, _optional_skeleton(rig), chain_prefix)
    return _hair_mesh(part), _rig(updated) if updated is not None else None


def _style(fields: dict[str, Any]) -> dict[str, Any]:
    for name in ("material", "layer", "head", "fan"):
        del fields[name]
    return fields


def hair_style_resolve(style: Mapping[str, Any]) -> dict[str, Any]:
    return _style(_kata.kernel_hair_style_resolve(style))


def hair_style_edit(style: Mapping[str, Any], batch: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    updated, requested = _kata.kernel_hair_style_edit(style, batch)
    return _style(updated), requested


def hair_sheet_build(style: Mapping[str, Any], rig: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_hair_sheet_build(style, _optional_skeleton(rig))
    return _hair_mesh(part), report
