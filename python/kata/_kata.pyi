from collections.abc import ItemsView, Iterator, KeysView, Mapping, Sequence, ValuesView
from os import PathLike
from typing import Any, Literal, Self, final, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray
from typing_extensions import disjoint_base

__all__ = [
    "Camera",
    "Character",
    "Diff",
    "Edit",
    "KataError",
    "Morph",
    "Part",
    "Receipt",
    "Render",
    "Report",
    "Skeleton",
    "address",
    "anatomy",
    "annotate",
    "asset",
    "bake_rest_pose",
    "body_cover",
    "body_proportion",
    "cage_topology",
    "camera",
    "clearance",
    "cloth_motion",
    "compare",
    "connections",
    "crease",
    "curve_bind",
    "curve_fit",
    "curve_sample",
    "data",
    "deform",
    "deform_displace",
    "densify",
    "diff",
    "edit_connection",
    "evaluate",
    "explain",
    "export",
    "expression_bind",
    "expression_check",
    "eye_fit",
    "eye_gaze",
    "eye_layers",
    "eye_rig",
    "face_measure",
    "face_threshold",
    "feature_recipe",
    "frame",
    "freeform",
    "garment_drape",
    "garment_edit",
    "garment_fit",
    "garment_motion",
    "hair_cards",
    "hair_edit",
    "hair_layout",
    "hair_review",
    "head_surface",
    "layer_bind",
    "load",
    "load_shading",
    "muscle_attach",
    "muscle_profile",
    "muscle_shape",
    "note",
    "outline_normals",
    "patch_replace",
    "pick",
    "pole_move",
    "pose",
    "preview",
    "recipe",
    "render",
    "reroute",
    "resample",
    "resources",
    "review",
    "review_frame",
    "revise",
    "ring_insert",
    "ring_remove",
    "ring_resample",
    "roll_in",
    "set_follow",
    "sheet",
    "soft_body",
    "soft_solve",
    "spec",
    "subd_adapt",
    "subd_cage",
    "subd_evaluate",
    "subd_fair",
    "subd_fit",
    "subd_measure",
    "surface_basis",
    "surface_layer",
    "surface_loft",
    "surface_offset",
    "surface_panels",
    "surface_relief",
    "surface_section",
    "surface_settle",
    "surface_shell",
    "surface_sweep",
    "video",
    "world_matrices",
]

type _Anchor = tuple[int, tuple[float, float, float]]
type _Floats = NDArray[np.float32]
type _Attribute = ArrayLike | Mapping[str, Any]
type _Json = Any

@final
class Morph:
    def __new__(cls, positions: ArrayLike, normals: ArrayLike | None = None) -> Self: ...
    @property
    def positions(self) -> _Floats: ...
    @property
    def normals(self) -> _Floats | None: ...

@final
class Part:
    def __new__(
        cls,
        positions: ArrayLike,
        indices: ArrayLike,
        *,
        polygon_sizes: ArrayLike | None = None,
        point_ids: ArrayLike | None = None,
        face_ids: ArrayLike | None = None,
        normals: ArrayLike | None = None,
        uvs: ArrayLike | None = None,
        joints: ArrayLike | None = None,
        weights: ArrayLike | None = None,
        attributes: Mapping[str, _Attribute] | None = None,
        morphs: Mapping[str, Morph] | None = None,
        regions: Mapping[str, ArrayLike] | None = None,
        landmarks: Mapping[str, _Anchor] | None = None,
        material: str | None = None,
        layer: int | None = None,
        smooth_grazing: bool | None = None,
        recipe: Sequence[Mapping[str, Any]] | None = None,
    ) -> Self: ...
    def replace(
        self,
        *,
        positions: ArrayLike = ...,
        indices: ArrayLike = ...,
        polygon_sizes: ArrayLike | None = ...,
        point_ids: ArrayLike | None = ...,
        face_ids: ArrayLike | None = ...,
        normals: ArrayLike | None = ...,
        uvs: ArrayLike | None = ...,
        joints: ArrayLike | None = ...,
        weights: ArrayLike | None = ...,
        attributes: Mapping[str, _Attribute] | None = ...,
        morphs: Mapping[str, Morph] | None = ...,
        regions: Mapping[str, ArrayLike] | None = ...,
        landmarks: Mapping[str, _Anchor] | None = ...,
        material: str | None = ...,
        layer: int | None = ...,
        smooth_grazing: bool | None = ...,
        recipe: Sequence[Mapping[str, Any]] | None = ...,
    ) -> Part: ...
    @property
    def positions(self) -> _Floats: ...
    @property
    def indices(self) -> NDArray[np.uint32]: ...
    @property
    def polygon_sizes(self) -> NDArray[np.uint32] | None: ...
    @property
    def point_ids(self) -> NDArray[np.uint64]: ...
    @property
    def face_ids(self) -> NDArray[np.uint64]: ...
    @property
    def polygon_corners(self) -> NDArray[np.uint32]: ...
    @property
    def normals(self) -> _Floats | None: ...
    @property
    def uvs(self) -> _Floats | None: ...
    @property
    def joints(self) -> NDArray[np.uint16] | None: ...
    @property
    def weights(self) -> _Floats | None: ...
    @property
    def attributes(self) -> dict[str, _Floats | NDArray[np.int32]]: ...
    @property
    def attribute_specs(self) -> dict[str, dict[str, Any]]: ...
    @property
    def morphs(self) -> dict[str, Morph]: ...
    @property
    def regions(self) -> dict[str, NDArray[np.uint32]]: ...
    @property
    def landmarks(self) -> dict[str, _Anchor]: ...
    @property
    def material(self) -> str | None: ...
    @property
    def layer(self) -> int | None: ...
    @property
    def smooth_grazing(self) -> bool | None: ...
    @property
    def recipe(self) -> list[dict[str, Any]]: ...

@final
class Skeleton:
    def __new__(
        cls,
        names: list[str],
        parents: ArrayLike,
        translations: ArrayLike,
        rotations: ArrayLike,
        scales: ArrayLike,
        inverse_binds: ArrayLike,
    ) -> Self: ...
    def replace(
        self,
        *,
        names: list[str] = ...,
        parents: ArrayLike = ...,
        translations: ArrayLike = ...,
        rotations: ArrayLike = ...,
        scales: ArrayLike = ...,
        inverse_binds: ArrayLike = ...,
    ) -> Skeleton: ...
    @property
    def names(self) -> list[str]: ...
    @property
    def parents(self) -> NDArray[np.int32]: ...
    @property
    def translations(self) -> _Floats: ...
    @property
    def rotations(self) -> _Floats: ...
    @property
    def scales(self) -> _Floats: ...
    @property
    def inverse_binds(self) -> _Floats: ...

@disjoint_base
class Character:
    def __new__(cls) -> Self: ...
    def parts(self, prefix: str | None = None) -> list[str]: ...
    def part(self, path: str) -> Part: ...
    def with_part(self, path: str, part: Part) -> Character: ...
    def without_part(self, path: str) -> Character: ...
    def with_skeleton(self, skeleton: Skeleton | None, parts: dict[str, Part] | None = None) -> Character: ...
    def with_material(self, name: str, material: Mapping[str, Any]) -> Character: ...
    def without_material(self, name: str) -> Character: ...
    def with_image(self, name: str, data: bytes, mime_type: str) -> Character: ...
    def without_image(self, name: str) -> Character: ...
    @property
    def materials(self) -> dict[str, dict[str, Any]]: ...
    @property
    def images(self) -> dict[str, tuple[str, bytes]]: ...
    @property
    def skeleton(self) -> Skeleton | None: ...
    def with_relations(self, relations: Mapping[str, Any]) -> Character: ...
    @property
    def relations(self) -> dict[str, Any]: ...
    @property
    def mapping(self) -> dict[str, Any]: ...
    def with_mapping(self, mapping: Mapping[str, Any]) -> Character: ...
    @property
    def standard(self) -> int | None: ...
    def save(self, file: str | PathLike[str]) -> None: ...

@final
class Report:
    @property
    def warnings(self) -> list[str]: ...
    @property
    def defaults(self) -> list[str]: ...
    @property
    def losses(self) -> list[str]: ...

@final
class Render:
    @property
    def warnings(self) -> list[str]: ...
    @property
    def channels(self) -> dict[str, NDArray[Any]]: ...
    @property
    def color(self) -> NDArray[np.uint8]: ...
    @property
    def linear(self) -> NDArray[np.float32]: ...
    @property
    def depth(self) -> NDArray[np.float32]: ...
    @property
    def position(self) -> NDArray[np.float32]: ...
    @property
    def normal(self) -> NDArray[np.float32]: ...
    @property
    def id(self) -> NDArray[np.int32]: ...
    @property
    def present(self) -> NDArray[np.uint8]: ...
    @property
    def size(self) -> list[int]: ...
    @property
    def parts(self) -> list[str]: ...
    @property
    def summary(self) -> dict[str, Any]: ...
    @property
    def camera(self) -> Camera: ...
    def project(self, points: ArrayLike) -> _Floats: ...
    def png(self, channel: str) -> bytes: ...
    def save(self, file: str | PathLike[str], channel: str = "color") -> None: ...

@final
class Camera:
    @property
    def view(self) -> NDArray[np.float64]: ...
    @property
    def projection(self) -> NDArray[np.float64]: ...
    @property
    def matrix(self) -> NDArray[np.float64]: ...
    @property
    def position(self) -> list[float]: ...
    @property
    def look_at(self) -> list[float] | None: ...
    @property
    def direction(self) -> list[float]: ...
    @property
    def up(self) -> list[float]: ...
    @property
    def fov(self) -> float | None: ...
    @property
    def height(self) -> float | None: ...
    @property
    def offset(self) -> list[float]: ...
    @property
    def near(self) -> float | None: ...
    @property
    def far(self) -> float | None: ...
    @property
    def near_plane(self) -> list[float]: ...
    @property
    def aspect(self) -> float: ...
    @property
    def notes(self) -> list[str]: ...
    def replace(self, **fields: object) -> Camera: ...
    def to_dict(self) -> dict[str, Any]: ...

@final
class Diff:
    @property
    def created(self) -> list[str]: ...
    @property
    def changed(self) -> list[str]: ...
    @property
    def removed(self) -> list[str]: ...

class KataError(ValueError):
    code: str
    target: str | None
    expected: Any
    actual: Any
    suggestion: str | None

@final
class Receipt:
    @property
    def op(self) -> str: ...
    @property
    def diff(self) -> Diff: ...
    @property
    def defaults(self) -> list[str]: ...
    @property
    def losses(self) -> list[str]: ...
    @property
    def warnings(self) -> list[str]: ...
    @property
    def measures(self) -> dict[str, Any]: ...
    @property
    def extras(self) -> dict[str, Any]: ...
    def summary(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def keys(self) -> KeysView[str]: ...
    def get(self, key: str, default: _Json = None) -> _Json: ...
    def __getitem__(self, key: str, /) -> _Json: ...
    def __contains__(self, key: str, /) -> bool: ...
    def __iter__(self) -> Iterator[str]: ...
    def __len__(self) -> int: ...
    def items(self) -> ItemsView[str, _Json]: ...
    def values(self) -> ValuesView[_Json]: ...
    def __eq__(self, other: object, /) -> bool: ...

@final
class Edit(Character):
    @property
    def value(self) -> Character: ...
    @property
    def receipt(self) -> Receipt: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, index: Literal[0, -2], /) -> Character: ...
    @overload
    def __getitem__(self, index: Literal[1, -1], /) -> Receipt: ...
    def __iter__(self) -> Iterator[Any]: ...

def kernel_connect_bind(driven: Part, supports: Mapping[str, Part], spec: Mapping[str, Any]) -> dict[str, Any]: ...
def kernel_connect_follow(
    driven: Part, supports: Mapping[str, Part], binding: Mapping[str, Any], cover: Mapping[str, Any] | None = None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_vertex_normals(positions: ArrayLike, faces: ArrayLike) -> NDArray[np.float32]: ...
def kernel_hair_cards(
    group: Mapping[str, Any], skeleton: Skeleton | None, chain_prefix: str
) -> tuple[Part, Skeleton | None]: ...
def kernel_hair_style_resolve(style: Mapping[str, Any]) -> dict[str, Any]: ...
def kernel_hair_style_edit(style: Mapping[str, Any], batch: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]: ...
def kernel_hair_sheet_build(style: Mapping[str, Any], skeleton: Skeleton | None) -> tuple[Part, dict[str, Any]]: ...
def kernel_world(s: Skeleton | None) -> list[list[list[float]]]: ...
def kernel_head_spec() -> dict[str, Any]: ...
def kernel_head_surface(design: Mapping[str, Any], derivatives: bool) -> tuple[Part, dict[str, Any]]: ...
def kernel_eye_rig(
    face: Part,
    skeleton: Skeleton | None,
    design: Mapping[str, Any],
    keep_rims: Sequence[str],
    joints: Mapping[str, str],
    supports: Mapping[str, Part],
) -> tuple[Part, Skeleton, dict[str, Any]]: ...
def kernel_eye_layers(
    face: Part,
    skeleton: Skeleton,
    design: Mapping[str, Any],
    selection: Mapping[str, Any],
    joints: Mapping[str, str],
    supports: Mapping[str, Part],
) -> tuple[dict[str, Part], dict[str, Any]]: ...
def kernel_face_measure(
    parts: Mapping[str, Part], skeleton: Skeleton | None, mapping: Mapping[str, Any], options: Mapping[str, Any]
) -> dict[str, Any]: ...
def kernel_anatomy_extract(
    parts: Mapping[str, Part],
    standard: Mapping[str, Any],
    target: str,
    expressions: Mapping[str, Any],
    hints: Mapping[str, Any],
) -> dict[str, Any]: ...
def kernel_annotate(
    parts: Mapping[str, Part], skeleton: Skeleton | None, mapping: Mapping[str, Any], source: str | None, rest: bool
) -> dict[str, Any]: ...
def kernel_frames(
    s: Skeleton | None, joints: Mapping[str, Any] | None, transforms: Mapping[str, Any], targets: Sequence[Any]
) -> dict[str, Any]: ...
def kernel_coupling(s: Skeleton | None, rules: Mapping[str, Any], controls: Mapping[str, Any]) -> dict[str, Any]: ...
def kernel_chains(s: Skeleton | None, parent: int | None, chains: Sequence[Any]) -> Skeleton: ...
def kernel_prune(s: Skeleton | None, keep: Sequence[str]) -> Skeleton: ...
def kernel_refit(s: Skeleton | None, shifts: ArrayLike) -> Skeleton: ...
def kernel_retarget(
    source: Skeleton | None,
    target: Skeleton | None,
    names: Sequence[str],
    joints: Mapping[str, str] | None,
    indices: ArrayLike,
    weights: ArrayLike,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]: ...
def kernel_pose(
    s: Skeleton | None,
    turns: Mapping[str, Any],
    transforms: Mapping[str, Any] | None,
    targets: Sequence[Any] | None,
    drivers: Mapping[str, Any],
    bake: bool,
) -> Skeleton: ...
def kernel_position_remap(positions: ArrayLike) -> NDArray[np.uint32]: ...
def kernel_pose_skin(mesh: Part, matrices: ArrayLike, morphs: Mapping[str, float], bake: bool) -> Part: ...
def kernel_closest_points(mesh: Part, points: ArrayLike, faces: ArrayLike) -> dict[str, NDArray[Any]]: ...
def kernel_transfer_weights(mesh: Part, points: ArrayLike, faces: ArrayLike, limit: int) -> dict[str, Any]: ...
def kernel_skin_compress(mesh: Part, limit: int) -> dict[str, Any]: ...
def kernel_skin_fit(mesh: Part, frames: Sequence[Any], settings: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_skin_correctives(
    mesh: Part, matrices: ArrayLike, positions: ArrayLike, mask: ArrayLike | None
) -> NDArray[np.float32]: ...
def kernel_skin_report(mesh: Part, positions: ArrayLike, reference: ArrayLike, faces: ArrayLike) -> dict[str, Any]: ...
def kernel_flip_caps(positions: ArrayLike, faces: ArrayLike) -> tuple[NDArray[np.uint32], dict[str, Any]]: ...
def kernel_boundary_loops(positions: ArrayLike, faces: ArrayLike) -> list[NDArray[np.uint32]]: ...
def kernel_intersecting_faces(
    a_positions: ArrayLike,
    a_faces: ArrayLike,
    b_positions: ArrayLike | None = None,
    b_faces: ArrayLike | None = None,
    *,
    touch: float | None = None,
) -> dict[str, NDArray[np.uint32]]: ...
def kernel_ray_hits(
    positions: ArrayLike,
    faces: ArrayLike,
    origins: ArrayLike,
    directions: ArrayLike,
    *,
    subset: ArrayLike | None = None,
    all_hits: bool = False,
) -> dict[str, NDArray[Any]]: ...
def kernel_sheets(grids: Mapping[str, Any]) -> dict[str, Any]: ...
def kernel_soft_select(mesh: Part, selection: Mapping[str, Any]) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
def kernel_sculpt_brush(
    mesh: Part,
    weights: ArrayLike,
    mirror_share: ArrayLike,
    brush: Mapping[str, Any],
    scale: float = 1.0,
) -> NDArray[np.float32]: ...
def kernel_displace_mesh(
    mesh: Part, deltas: ArrayLike, *, transport: str = "surface"
) -> tuple[Part, dict[str, Any]]: ...
def kernel_folds(
    before: Part,
    after: Part,
    *,
    min_area_ratio: float | None = None,
    squashed: float | None = None,
) -> dict[str, Any]: ...
def kernel_deform_apply(
    mesh: Part,
    terms: Sequence[Mapping[str, Any]],
    *,
    rigid_faces: ArrayLike | None = None,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_deform_residual(
    current: Part,
    before: Part,
    now: Part,
    terms: Sequence[Mapping[str, Any]],
    *,
    rigid_faces: ArrayLike | None = None,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_deform_displace(
    mesh: Part,
    displacements: ArrayLike,
    *,
    transport: str = "surface",
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_deform_points(
    points: ArrayLike,
    terms: Sequence[Mapping[str, Any]],
    *,
    mesh: Part | None = None,
    rigid_faces: ArrayLike | None = None,
) -> NDArray[np.float32]: ...
def kernel_deform_skeleton(
    skeleton: Skeleton,
    pairs: Sequence[tuple[Part, Part]],
    *,
    joints: Sequence[str] | None = None,
    tolerance: float = 1e-5,
) -> tuple[Skeleton, dict[str, Any]]: ...
def kernel_measure_rest(mesh: Part) -> dict[str, Any]: ...
def kernel_muscle_profile(mesh: Part, profile: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_muscle_shape(mesh: Part, shape: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_structure_align(
    skin: Part, layout: Mapping[str, Any], joints: Mapping[str, Any], meshes: Mapping[str, Part]
) -> tuple[dict[str, Part], dict[str, Any]]: ...
def kernel_body_proportion(
    layout: Mapping[str, Any], controls: Mapping[str, Any], meshes: Mapping[str, Part], skeleton: Skeleton | None
) -> tuple[dict[str, Part], Skeleton | None, dict[str, Any]]: ...
def kernel_soft_material(material: Mapping[str, Any]) -> None: ...
def kernel_expression_bind(
    geometry: Part, iterations: int, controls: Mapping[str, Any]
) -> tuple[dict[str, NDArray[np.float32]], dict[str, float]]: ...
def kernel_reversals(before: Part, after: Part) -> list[tuple[int, float]]: ...
def kernel_validate_cage(cage: Mapping[str, Any]) -> None: ...
def kernel_cage_topology(cage: Mapping[str, Any]) -> dict[str, Any]: ...
def kernel_topology_edit(cage: Mapping[str, Any], name: str, params: Mapping[str, Any]) -> list[dict[str, Any]]: ...
def kernel_curve_bind_refine(
    cage: Mapping[str, Any], curve: Mapping[str, Any], spec: Mapping[str, Any]
) -> tuple[dict[str, Any] | None, dict[str, Any]]: ...
def kernel_curve_bind_fit(geometry: Part, spec: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_layer_strip(driver: Part, rows: Sequence[Mapping[str, Any]]) -> tuple[Part, list[dict[str, Any]]]: ...
def kernel_layer_seat(
    geometry: Part, driver: Part, settings: Mapping[str, Any], region: str | None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_layer_transfer(
    geometry: Part, driver: Part, keep_skin: bool, anchors: Sequence[Mapping[str, Any]] | None, region: str | None
) -> Part: ...
def kernel_curve_fit(
    points: ArrayLike, controls: Sequence[str], closed: bool, tangents: ArrayLike | None
) -> dict[str, Any]: ...
def kernel_curve_sample(
    curve: Mapping[str, Any],
    tolerance_m: float | None,
    count: int | None,
    t: Sequence[float] | None,
    s_m: Sequence[float] | None,
) -> dict[str, Any]: ...
def kernel_surface_basis(grid: Mapping[str, Any], points: ArrayLike) -> list[list[tuple[int, float]]]: ...
def kernel_surface_relief(features: Mapping[str, Any], points: ArrayLike) -> dict[str, list[float]]: ...
def kernel_surface_section(mesh: Part, plane: Mapping[str, Any]) -> dict[str, Any]: ...
def kernel_subd_cage(rows: ArrayLike, closed: bool) -> Part: ...
def kernel_surface_loft_grid(patch: Mapping[str, Any]) -> Part: ...
def kernel_surface_patch(patch: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_subd_evaluate(geometry: Part, level: int, derivatives: bool) -> tuple[Part, dict[str, Any]]: ...
def kernel_subd_fit(geometry: Part, target: Part, options: Mapping[str, Any] | None) -> tuple[Part, dict[str, Any]]: ...
def kernel_subd_measure(
    geometry: Part, target: Part, level: int, options: Mapping[str, Any] | None
) -> dict[str, Any]: ...
def kernel_subd_fair(geometry: Part, settings: Mapping[str, Any], level: int) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_panels(
    spec: Mapping[str, Any], body: Part | None = None, names: Sequence[str] | None = None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_offset(
    geometry: Part, distance_m: float, scale: str | None = None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_shell(
    geometry: Part,
    thickness_m: float,
    scale: str | None = None,
    rim: Sequence[Sequence[int]] | None = None,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_clearance(
    geometry: Part,
    surface: Part,
    wanted: Sequence[float],
    region: str | None = None,
    mask: Sequence[bool] | None = None,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_settle(
    geometry: Part, rest: Part, solve: Mapping[str, Any], colliders: Mapping[str, Part]
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_contact_review(
    geometry: Part, rest: Part, contacts: Sequence[Mapping[str, Any]], colliders: Mapping[str, Part]
) -> dict[str, Any]: ...
def kernel_soft_solve(settings: Mapping[str, Any], meshes: Mapping[str, Part]) -> dict[str, Any]: ...
def kernel_import(file: str | PathLike[str], *, mmd_unit_meters: float | None = None) -> dict[str, Any]: ...
def kernel_record_active() -> bool: ...
def kernel_record_began(op: str, inputs: list[dict[str, Part]], args: dict[str, Any]) -> int | None: ...
def kernel_record_ended(
    handle: int,
    output: dict[str, Part] | None,
    *,
    saved: bool,
    dry: bool,
    changed: list[str],
    warnings: list[str],
    png: bytes | None,
    error: str | None,
) -> None: ...
def kernel_record_note(
    text: str, *, detail: str | None, images: Sequence[str | PathLike[str]], ask: bool, done: bool
) -> None: ...
def kernel_export_glb(
    parts: Mapping[str, Part],
    materials: Mapping[str, Mapping[str, Any]],
    images: Mapping[str, NDArray[np.uint8]],
    *,
    skeleton: Skeleton | None = None,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
) -> tuple[bytes, list[dict[str, Any]]]: ...
def kernel_export_vrm(
    parts: Mapping[str, Part],
    materials: Mapping[str, Mapping[str, Any]],
    mtoons: Mapping[str, Mapping[str, Any]],
    images: Mapping[str, NDArray[np.uint8]],
    meta: Mapping[str, Any],
    *,
    skeleton: Skeleton | None = None,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    profile: str = "vrm1",
) -> tuple[bytes, list[dict[str, Any]]]: ...
def kernel_render(
    meshes: Mapping[str, Mapping[str, Any]],
    camera: Sequence[float] | Mapping[str, Any] | None = None,
    *,
    look: Mapping[str, Any] | None = None,
    materials: Mapping[str, Mapping[str, Any]] | None = None,
    images: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
) -> dict[str, Any]: ...
def _call(name: str, args: Mapping[str, Any], /) -> Any: ...
def kernel_garment_assemble(pattern: Mapping[str, Any], weld_seams: bool) -> tuple[Part, dict[str, Any]]: ...
def kernel_garment_align(mesh: Part, pairs: Sequence[Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_garment_fold(mesh: Part, folds: Mapping[str, Any], pinned: Sequence[int]) -> Part: ...
def kernel_garment_shell(mesh: Part, thickness_m: float) -> Part: ...
def kernel_garment_measure(
    mesh: Part,
    rest: Part,
    pattern: Mapping[str, Any] | None,
    contacts: Sequence[Mapping[str, Any]],
    colliders: Mapping[str, Part],
) -> dict[str, Any]: ...
def kernel_garment_seam_anchors(
    mesh: Part, pattern: Mapping[str, Any], seam: str, at: Sequence[float]
) -> list[dict[str, Any]]: ...

# Generated from kata.spec() by `pixi run stubs`; edit the contract, not below.

def spec(name: str | None = None) -> dict[str, Any]: ...
def resources(kind: str | None = None, *, index: str | PathLike[str] | None = None) -> dict[str, Any]: ...
def asset(
    character: Character,
    path: str,
    asset_id: str,
    version: int,
    *,
    source_path: str | None = None,
    replace: bool = False,
) -> Edit: ...
def data(name: str | None = None) -> dict[str, Any]: ...
def load(file: str | PathLike[str], *, mmd_unit_meters: float | None = None) -> tuple[Character, Report]: ...
def note(
    text: str,
    *,
    detail: str | None = None,
    images: Sequence[str | PathLike[str]] | None = None,
    ask: bool = False,
    done: bool = False,
) -> None: ...
def set_follow(
    character: Character, parts: Sequence[str], mode: str, *, primary: str | None = None, dry_run: bool | str = False
) -> Edit: ...
def connections(
    character: Character, path: str, *, details: bool = False, point_ids: Sequence[int] | None = None
) -> dict[str, Any]: ...
def edit_connection(
    character: Character, path: str, change: Mapping[str, Any], *, dry_run: bool | str = False
) -> Edit: ...
def annotate(character: Character, source: str | None = None, rest: bool = True) -> Edit: ...
def export(
    character: Character, profile: str, mapping: Mapping[str, Any] | None = None, meta: Mapping[str, Any] | None = None
) -> tuple[bytes, Receipt]: ...
def pose(character: Character, pose: Mapping[str, Any], mapping: Mapping[str, Any] | None = None) -> Edit: ...
def bake_rest_pose(character: Character, pose: Mapping[str, Any], mapping: Mapping[str, Any] | None = None) -> Edit: ...
def evaluate(character: Character) -> dict[str, NDArray[np.float32]]: ...
def world_matrices(character: Character) -> NDArray[np.float32]: ...
def diff(old: Character, new: Character) -> Diff: ...
def anatomy(
    character: Character,
    target: str = "head",
    parts: Sequence[str] | None = None,
    hints: Mapping[str, Any] | None = None,
    standard: Mapping[str, Any] | None = None,
) -> dict[str, Any]: ...
def soft_body(character: Character, path: str, material: Mapping[str, Any], *, reset: bool = False) -> Edit: ...
def soft_solve(character: Character, settings: Mapping[str, Any]) -> dict[str, Any]: ...
def body_proportion(
    character: Character,
    path: str,
    layout: Mapping[str, Any],
    controls: Mapping[str, Any] | None = None,
    *,
    regroup: bool = False,
    dry_run: bool | str = False,
) -> Edit: ...
def muscle_shape(character: Character, path: str, shape: Mapping[str, Any]) -> Edit: ...
def muscle_profile(
    character: Character, path: str, profile: Mapping[str, Any], *, keep: Mapping[str, Any] | None = None
) -> Edit: ...
def muscle_attach(character: Character, path: str, settings: Mapping[str, Any]) -> Edit: ...
def body_cover(character: Character, path: str, settings: Mapping[str, Any]) -> Edit: ...
def deform(
    character: Character,
    field: Mapping[str, Any] | None = None,
    controls: Mapping[str, float] | None = None,
    displacements: Mapping[str, ArrayLike] | None = None,
    transport: str | None = None,
    control_set: Mapping[str, Any] | None = None,
    mapping: Mapping[str, Any] | None = None,
    *,
    dry_run: bool | str = False,
) -> Edit: ...
def deform_displace(
    character: Character,
    points: ArrayLike,
    field: Mapping[str, Any] | None = None,
    controls: Mapping[str, float] | None = None,
    path: str | None = None,
    control_set: Mapping[str, Any] | None = None,
    mapping: Mapping[str, Any] | None = None,
) -> NDArray[np.float32]: ...
def expression_bind(character: Character, path: str, profile: Mapping[str, Any] | None = None) -> Edit: ...
def expression_check(
    character: Character, expressions: Mapping[str, Mapping[str, float]] | None = None
) -> dict[str, Any]: ...
def head_surface(character: Character, path: str, *, derivatives: bool = False, design: Mapping[str, Any]) -> Edit: ...
def eye_fit(
    upper: Sequence[Sequence[float]],
    lower: Sequence[Sequence[float]],
    *,
    iris: Sequence[float] | None = None,
    pupil: Sequence[float] | None = None,
    glints: Sequence[Sequence[float]] | None = None,
    profile: Mapping[str, Any] | None = None,
    prior: Mapping[str, Any] | None = None,
) -> dict[str, Any]: ...
def eye_rig(character: Character, *, face: str | None = None, design: Mapping[str, Any] | None = None) -> Edit: ...
def eye_gaze(
    character: Character,
    *,
    yaw: float = 0.0,
    pitch: float = 0.0,
    blink: float = 0.0,
    forward_axis: Sequence[float] = [0.0, 0.0, 1.0],
    target: Sequence[float] | None = None,
) -> dict[str, Any]: ...
def eye_layers(
    character: Character,
    *,
    prefix: str | None = None,
    face: str | None = None,
    design: Mapping[str, Any] | None = None,
    groups: Sequence[str] | None = None,
    materials: Mapping[str, str] | None = None,
) -> Edit: ...
def feature_recipe(character: Character, recipe: Mapping[str, Any]) -> Edit: ...
def face_measure(
    character: Character,
    expressions: Mapping[str, Mapping[str, float]] | None = None,
    rig: Mapping[str, Any] | None = None,
) -> dict[str, Any]: ...
def garment_fit(character: Character, path: str, fit: Mapping[str, Any]) -> Edit: ...
def garment_drape(character: Character, path: str, pattern: Mapping[str, Any]) -> Edit: ...
def garment_edit(character: Character, path: str, edit: Mapping[str, Any]) -> Edit: ...
def garment_motion(
    character: Character,
    path: str,
    body: str,
    poses: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
    *,
    layers: Sequence[str] | None = None,
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def cloth_motion(
    positions: ArrayLike,
    faces: ArrayLike,
    body_positions: ArrayLike,
    body_faces: ArrayLike,
    settings: Mapping[str, Any],
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def hair_cards(character: Character, path: str, group: Mapping[str, Any]) -> Edit: ...
def hair_layout(character: Character, path: str, style: Mapping[str, Any]) -> Edit: ...
def hair_edit(character: Character, path: str, batch: Mapping[str, Any]) -> Edit: ...
def hair_review(
    character: Character,
    path: str,
    reference: Character | None = None,
    *,
    mode: str = "color",
    views: Sequence[Camera | Render | Sequence[float] | Mapping[str, Any]] | None = None,
    recipe: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    features: Mapping[str, Sequence[str]] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
def freeform(
    character: Character,
    path: str,
    part: Part,
    *,
    source: Mapping[str, Any] | None = None,
    replace: bool = False,
    mapping: Sequence[int] | None = None,
    joint: str | None = None,
) -> Edit: ...
def recipe(character: Character, path: str | None = None) -> dict[str, Any]: ...
def revise(
    character: Character,
    path: str,
    step: str,
    params: Mapping[str, Any] | None = None,
    *,
    freeze: bool | Mapping[str, Any] | None = None,
    dry_run: bool | str | Mapping[str, Any] = False,
) -> Edit: ...
def layer_bind(character: Character, path: str, layer: Mapping[str, Any] | None = None) -> Edit: ...
def load_shading(manifest: str | PathLike[str] | Mapping[str, Any], source: str | None = None) -> dict[str, Any]: ...
def face_threshold(character: Character, path: str, *, settings: Mapping[str, Any] | None = None) -> Edit: ...
def outline_normals(character: Character, path: str, *, widths: Mapping[str, float] | None = None) -> Edit: ...
def curve_sample(
    curve: Mapping[str, Any],
    *,
    count: int | None = None,
    t: Sequence[float] | None = None,
    s_m: Sequence[float] | None = None,
    tolerance_m: float = 1e-06,
) -> dict[str, Any]: ...
def curve_fit(
    points: Sequence[Sequence[float]],
    controls: Sequence[str],
    *,
    tangents: Sequence[Sequence[float]] | None = None,
    closed: bool = False,
) -> dict[str, Any]: ...
def surface_basis(
    u: Sequence[float] | int,
    v: Sequence[float],
    points: Sequence[Sequence[float]],
    *,
    support: Sequence[float] | None = None,
) -> list[list[tuple[int, float]]]: ...
def surface_relief(features: Mapping[str, Any], points: Sequence[Sequence[float]]) -> dict[str, Any]: ...
def surface_loft(character: Character, path: str, patch: Mapping[str, Any]) -> Edit: ...
def surface_offset(character: Character, path: str, distance_m: float, *, scale: str | None = None) -> Edit: ...
def surface_shell(
    character: Character,
    path: str,
    thickness_m: float,
    *,
    scale: str | None = None,
    rim: Sequence[Sequence[int]] | None = None,
) -> Edit: ...
def surface_sweep(character: Character, path: str, patch: Mapping[str, Any]) -> Edit: ...
def surface_panels(character: Character, path: str, pattern: Mapping[str, Any]) -> Edit: ...
def surface_section(character: Character, path: str, plane: Mapping[str, Any]) -> dict[str, Any]: ...
def surface_settle(character: Character, path: str, settings: Mapping[str, Any]) -> Edit: ...
def subd_cage(rows: ArrayLike, *, closed: bool = False) -> Part: ...
def subd_evaluate(
    cage: Part, level: int | None = None, *, derivatives: bool = False
) -> tuple[Part, dict[str, Any]]: ...
def subd_fit(cage: Part, target: Part, settings: Mapping[str, Any] | None = None) -> tuple[Part, dict[str, Any]]: ...
def subd_fair(cage: Part, settings: Mapping[str, Any], *, level: int | None = None) -> tuple[Part, dict[str, Any]]: ...
def subd_measure(
    cage: Part, target: Part, settings: Mapping[str, Any] | None = None, *, level: int | None = None
) -> dict[str, Any]: ...
def clearance(
    character: Character, path: str, surface: str, clearance: float | ArrayLike, region: str | None = None
) -> Edit: ...
def curve_bind(
    character: Character,
    path: str,
    name: str,
    vertices: Sequence[int],
    curve: Mapping[str, Any],
    *,
    settings: Mapping[str, Any] | None = None,
) -> Edit: ...
def subd_adapt(
    cage: Part, target: Part, settings: Mapping[str, Any], trials: Mapping[str, Any]
) -> tuple[Part, dict[str, Any]]: ...
def cage_topology(cage: Part) -> dict[str, Any]: ...
def ring_insert(cage: Part, edit: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def ring_remove(cage: Part, edit: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def resample(cage: Part, edit: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def ring_resample(cage: Part, edit: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def densify(cage: Part, edit: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def reroute(cage: Part, edit: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def pole_move(cage: Part, edit: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def roll_in(cage: Part, edit: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def patch_replace(cage: Part, edit: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def surface_layer(cage: Part, edit: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def crease(cage: Part, edit: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def camera(
    *,
    position: Sequence[float] | None = None,
    look_at: Sequence[float] | None = None,
    direction: Sequence[float] | None = None,
    up: Sequence[float] | None = None,
    fov: float | None = None,
    height: float | None = None,
    offset: Sequence[float] | None = None,
    near: float | None = None,
    far: float | None = None,
    aspect: float | None = None,
    view: ArrayLike | None = None,
    projection: ArrayLike | None = None,
    matrix: ArrayLike | None = None,
    clip: str | None = None,
    orbit: Sequence[float] | None = None,
    crop: Sequence[float] | None = None,
) -> Camera: ...
def frame(
    character: Character | Sequence[Character],
    direction: Sequence[float] = [0, 0],
    *,
    part: str | None = None,
    bone: str | None = None,
    at: Sequence[float] | None = None,
    radius: float | None = None,
    fov: float | None = None,
    margin: float = 0.05,
    aspect: float = 1,
    mapping: Mapping[str, Any] | None = None,
) -> Camera: ...
def review(
    character: Character,
    reference: Character | None = None,
    *,
    views: Sequence[Camera | Render | Sequence[float] | Mapping[str, Any]] | None = None,
    recipe: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    layers: Mapping[str, Sequence[str]] | None = None,
    features: Mapping[str, Sequence[str]] | None = None,
    scale: float | None = None,
    hide: Sequence[str] | None = None,
    plan: Mapping[str, Any] | None = None,
    baseline: Character | None = None,
    panels: Sequence[str] | None = None,
    rows: Sequence[int] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
def compare(
    character: Character, reference: Character, *, plan: Mapping[str, Any], baseline: Character | None = None
) -> dict[str, Any]: ...
def review_frame(character: Character, view: int, *, plan: Mapping[str, Any], role: str = "candidate") -> Render: ...
def address(
    character: Character, path: str, anchor: Mapping[str, Any], *, level: int | None = None
) -> dict[str, Any]: ...
def pick(
    render: Render, pixels: Sequence[Sequence[int]] | None = None, *, rect: Sequence[int] | None = None
) -> dict[str, Any]: ...
def explain(
    render: Render,
    pixels: Sequence[Sequence[int]] | None = None,
    *,
    sample: Mapping[str, Any] | None = None,
    rect: Sequence[int] | None = None,
    mask: ArrayLike | None = None,
    behind: int = 3,
    delta: Sequence[float] | None = None,
) -> dict[str, Any]: ...
def preview(
    render: Render, character: Character, *, rect: Sequence[int] | None = None, mask: ArrayLike | None = None
) -> tuple[Render, dict[str, Any]]: ...
def render(
    character: Character,
    camera: Camera | Render | Sequence[float] | Mapping[str, Any] | None = None,
    *,
    recipe: Mapping[str, Any] | None = None,
    pose: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    mapping: Mapping[str, Any] | None = None,
    channels: Sequence[str] | None = None,
    lighting: str | Mapping[str, Any] | None = None,
    shading: str | Mapping[str, Any] | None = None,
) -> Render: ...
def sheet(
    pictures: Sequence[Render | ArrayLike],
    *,
    columns: int | None = None,
    labels: Sequence[str] | None = None,
    channel: str | None = None,
    out: str | PathLike[str] | None = None,
) -> tuple[NDArray[np.uint8], dict[str, Any]]: ...
def video(
    frames: Sequence[Render | ArrayLike],
    out: str | PathLike[str],
    *,
    fps: int | None = None,
    channel: str | None = None,
) -> dict[str, Any]: ...
