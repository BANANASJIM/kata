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
    "anatomy_basis",
    "anatomy_chain",
    "anatomy_estimate",
    "anatomy_follow",
    "anatomy_jacobian",
    "anatomy_overlay",
    "anatomy_register",
    "anatomy_standard",
    "anatomy_trace",
    "anatomy_warp",
    "annotate",
    "append_chains",
    "attach",
    "bake_rest_pose",
    "blend_weights",
    "body_cover",
    "body_proportion",
    "body_surface",
    "body_surface_spec",
    "boundary_loops",
    "cage_topology",
    "camera",
    "check",
    "chest_mount",
    "chest_profile",
    "clearance",
    "closest_points",
    "cloth_motion",
    "compare",
    "conform",
    "connections",
    "crease",
    "curve_bind",
    "curve_fit",
    "curve_sample",
    "default_poses",
    "default_recipe",
    "default_shading",
    "default_standard",
    "default_thresholds",
    "default_video",
    "deform",
    "deform_controls",
    "deform_displace",
    "densify",
    "diff",
    "edit_connection",
    "evaluate",
    "explain",
    "export",
    "export_preview",
    "expression_bind",
    "expression_check",
    "eye_fit",
    "eye_gaze",
    "eye_layers",
    "eye_rig",
    "face_compare",
    "face_gap",
    "face_measure",
    "face_rig",
    "face_sheet",
    "face_threshold",
    "feature_recipe",
    "follow",
    "frame",
    "freeform",
    "garment_drape",
    "garment_edit",
    "garment_fit",
    "garment_motion",
    "garment_review",
    "garment_shell",
    "hair_cards",
    "hair_edit",
    "hair_layout",
    "hair_review",
    "head_surface",
    "head_surface_spec",
    "intersecting_faces",
    "layer_bind",
    "layer_check",
    "light_sweep",
    "limit_weights",
    "load",
    "load_shading",
    "merge_weights",
    "muscle_attach",
    "muscle_profile",
    "muscle_shape",
    "note",
    "outline_normals",
    "pack_weights",
    "param_check",
    "param_fit",
    "param_generate",
    "param_spec",
    "param_tune",
    "part_path",
    "patch_replace",
    "pick",
    "pole_move",
    "pose",
    "pose_sweep",
    "pose_sweep_at",
    "preview",
    "profile",
    "prune_joints",
    "range_guide",
    "recipe",
    "relink_textures",
    "rename_joints",
    "render",
    "render_video",
    "reroute",
    "resample",
    "resources",
    "retarget",
    "review",
    "review_depth",
    "review_exposure",
    "review_frame",
    "review_head",
    "review_metrics",
    "review_overlay",
    "review_relief",
    "review_turnaround",
    "revise",
    "rig_pose",
    "rig_refit",
    "ring_insert",
    "ring_remove",
    "ring_resample",
    "roll_in",
    "sculpt",
    "sculpt_layers",
    "shading_normals",
    "shading_sheet",
    "sheets",
    "skin_compress",
    "skin_correctives",
    "skin_fit",
    "skin_paint",
    "skin_report",
    "snapshot",
    "soft_select",
    "sources",
    "spec",
    "strip",
    "structure_align",
    "structure_check",
    "subd_adapt",
    "subd_cage",
    "subd_evaluate",
    "subd_fair",
    "subd_fit",
    "subd_measure",
    "surface_basis",
    "surface_bending",
    "surface_blend",
    "surface_contours",
    "surface_coons",
    "surface_inspect",
    "surface_layer",
    "surface_loft",
    "surface_nearest",
    "surface_offset",
    "surface_panels",
    "surface_probe_order",
    "surface_rays",
    "surface_relief",
    "surface_response",
    "surface_review",
    "surface_section",
    "surface_settle",
    "surface_shell",
    "surface_spans",
    "surface_sweep",
    "surface_visibility",
    "tissue_drape",
    "tissue_drape_basis",
    "tissue_fit",
    "tissue_mesh",
    "tissue_solve",
    "transfer_weights",
    "triage",
    "verify",
    "vertex_normals",
    "weld",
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
        recipe: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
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
        recipe: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = ...,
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
    def recipe(self) -> Any: ...  # noqa: ANN401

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
    @property
    def texture_manifest(self) -> dict[str, Any]: ...
    @property
    def next(self) -> dict[str, Any] | None: ...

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

def _call(name: str, args: Mapping[str, Any], /) -> Any: ...  # noqa: ANN401

# Generated from kata.spec() by `pixi run stubs`; edit the contract, not below.

def spec(name: str | None = None) -> dict[str, Any]: ...
def resources(kind: str | None = None, *, index: str | PathLike[str] | None = None) -> dict[str, Any]: ...
def range_guide(character: Character, guide: Mapping[str, Any] | None = None) -> dict[str, Any]: ...
def review_depth(
    character: Character,
    reference: Character,
    *,
    camera: Camera | Render | Sequence[float] | Mapping[str, Any] | None = None,
    recipe: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    layers: Mapping[str, Sequence[str]] | None = None,
    scale: float | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
def review_overlay(
    character: Character,
    reference: Character,
    *,
    camera: Camera | Render | Sequence[float] | Mapping[str, Any] | None = None,
    recipe: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    layers: Mapping[str, Sequence[str]] | None = None,
    features: Mapping[str, Sequence[str]] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
def review_metrics(
    character: Character,
    reference: Character,
    *,
    views: Sequence[Camera | Render | Sequence[float] | Mapping[str, Any]] | None = None,
    recipe: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    layers: Mapping[str, Sequence[str]] | None = None,
    features: Mapping[str, Sequence[str]] | None = None,
    scale: float | None = None,
) -> dict[str, Any]: ...
def review_relief(
    character: Character,
    *,
    camera: Camera | Render | Sequence[float] | Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    hide: Sequence[str] | None = None,
) -> bytes: ...
def verify(
    old: Character,
    new: Character,
    expect: Mapping[str, Any],
    check: Mapping[str, Any] | None = None,
    control_set: Mapping[str, Any] | None = None,
    *,
    detail: bool = False,
) -> dict[str, Any]: ...
def load(file: str | PathLike[str], *, mmd_unit_meters: float | None = None) -> tuple[Character, Report]: ...
def snapshot(character: Character, model: str | None = None, *, keep: bool = False) -> None: ...
def note(
    text: str,
    *,
    detail: str | None = None,
    images: Sequence[str | PathLike[str]] | None = None,
    ask: bool = False,
    done: bool = False,
) -> None: ...
def connections(character: Character, path: str, *, details: bool = False) -> dict[str, Any]: ...
def edit_connection(
    character: Character, path: str, change: Mapping[str, Any], *, dry_run: bool | str = False
) -> Edit: ...
def annotate(character: Character, source: str | None = None, rest: bool = True) -> Edit: ...
def sources() -> dict[str, Any]: ...
def part_path(name: str) -> str: ...
def export(
    character: Character, profile: str, mapping: Mapping[str, Any] | None = None, meta: Mapping[str, Any] | None = None
) -> tuple[bytes, Receipt]: ...
def pose(character: Character, pose: Mapping[str, Any], mapping: Mapping[str, Any] | None = None) -> Edit: ...
def bake_rest_pose(character: Character, pose: Mapping[str, Any], mapping: Mapping[str, Any] | None = None) -> Edit: ...
def evaluate(character: Character) -> dict[str, NDArray[np.float32]]: ...
def world_matrices(character: Character) -> NDArray[np.float32]: ...
def diff(old: Character, new: Character) -> Diff: ...
def anatomy_standard() -> dict[str, Any]: ...
def anatomy(
    character: Character,
    target: str = "head",
    parts: Sequence[str] | None = None,
    hints: Mapping[str, Any] | None = None,
    standard: Mapping[str, Any] | None = None,
) -> dict[str, Any]: ...
def anatomy_overlay(
    character: Character,
    report: Mapping[str, Any],
    views: Sequence[Camera | Render | Sequence[float] | Mapping[str, Any]] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    standard: Mapping[str, Any] | None = None,
    *,
    recipe: Mapping[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
def body_surface_spec() -> dict[str, Any]: ...
def body_surface(character: Character, *, layers: Sequence[Mapping[str, float]] | None = None) -> Edit: ...
def anatomy_chain(
    chains: Sequence[Mapping[str, Any]], *, intervals: int, sides: int, support_m: float, probe_m: float
) -> dict[str, Any]: ...
def anatomy_register(
    character: Character, path: str, fit: Mapping[str, Any], *, values: Mapping[str, float] | None = None
) -> Edit: ...
def anatomy_warp(
    character: Character, path: str, fit: Mapping[str, Any], *, values: Mapping[str, float] | None = None
) -> Edit: ...
def anatomy_follow(
    character: Character,
    path: str,
    driver: str,
    step: str,
    *,
    values: Mapping[str, float] | None = None,
    falloff_m: Sequence[Sequence[Sequence[float]]] | None = None,
) -> Edit: ...
def anatomy_trace(character: Character, path: str, step: str) -> dict[str, Any]: ...
def anatomy_basis(
    fit: Mapping[str, Any], points: ArrayLike, controls: Sequence[str], *, values: Mapping[str, float] | None = None
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def anatomy_jacobian(
    fit: Mapping[str, Any], points: ArrayLike, controls: Sequence[str], *, values: Mapping[str, float] | None = None
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def anatomy_estimate(
    fit: Mapping[str, Any],
    points: ArrayLike,
    targets: ArrayLike,
    penalties: Mapping[str, float],
    *,
    values: Mapping[str, float] | None = None,
    directions: ArrayLike | None = None,
) -> dict[str, Any]: ...
def tissue_fit(character: Character, path: str, fit: Mapping[str, Any]) -> dict[str, Any]: ...
def tissue_mesh(character: Character, path: str, profile: Mapping[str, Any], settings: Mapping[str, Any]) -> Edit: ...
def tissue_solve(character: Character, path: str, system: Mapping[str, Any], load: Mapping[str, Any]) -> Edit: ...
def tissue_drape(character: Character, path: str, settings: Mapping[str, Any]) -> Edit: ...
def tissue_drape_basis(
    character: Character, path: str, settings: Mapping[str, Any], controls: Sequence[str]
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def structure_align(
    character: Character, layout: Mapping[str, Any], joints: Mapping[str, Sequence[float]], skin: str
) -> Edit: ...
def structure_check(
    character: Character,
    source: Character,
    layout: Mapping[str, Any],
    joints: Mapping[str, Sequence[float]],
    thresholds: Mapping[str, Any],
    skin: str,
) -> dict[str, Any]: ...
def body_proportion(
    character: Character, path: str, layout: Mapping[str, Any], controls: Mapping[str, Any] | None = None
) -> Edit: ...
def muscle_shape(character: Character, path: str, shape: Mapping[str, Any]) -> Edit: ...
def muscle_profile(character: Character, path: str, profile: Mapping[str, Any]) -> Edit: ...
def muscle_attach(character: Character, path: str, settings: Mapping[str, Any]) -> Edit: ...
def body_cover(character: Character, path: str, settings: Mapping[str, Any]) -> Edit: ...
def triage(
    character: Character,
    report: Mapping[str, Any],
    *,
    poses: Mapping[str, Any] | None = None,
    mapping: Mapping[str, Any] | None = None,
    views: Sequence[Camera | Render | Sequence[float] | Mapping[str, Any]] | None = None,
    top: int | None = None,
    backend: str | None = None,
) -> dict[str, Any]: ...
def conform(character: Character, profile: str, *, mapping: Mapping[str, Any] | None = None) -> dict[str, Any]: ...
def default_standard() -> dict[str, Any]: ...
def check(
    character: Character,
    poses: Mapping[str, Any] | None = None,
    mapping: Mapping[str, Any] | None = None,
    relations: Mapping[str, Any] | None = None,
    touch: float | None = None,
    baseline: Character | Mapping[str, Any] | None = None,
    *,
    top: int | None = None,
    detail: bool = False,
) -> dict[str, Any]: ...
def pose_sweep(
    character: Character,
    states: Sequence[Sequence[Mapping[str, Any]]],
    *,
    views: Sequence[Camera | Render | Sequence[float] | Mapping[str, Any]] | None = None,
    at: Sequence[float] | None = None,
    radius: float | None = None,
    expect: Sequence[Mapping[str, Any]] | None = None,
    intended: Sequence[Mapping[str, Any]] | None = None,
    parts: Sequence[str] | None = None,
    touch: float | None = None,
    top: int | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    mapping: Mapping[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
def pose_sweep_at(
    character: Character,
    states: Sequence[Sequence[Mapping[str, Any]]],
    camera: Camera | Render | Sequence[float] | Mapping[str, Any],
    rect: Sequence[int],
    *,
    layers: int | None = None,
    top: int | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    mapping: Mapping[str, Any] | None = None,
) -> dict[str, Any]: ...
def default_thresholds() -> dict[str, Any]: ...
def default_poses() -> dict[str, Any]: ...
def chest_mount(
    character: Character,
    path: str,
    skin: str,
    shape: str,
    footprint: Mapping[str, Any] | None = None,
    walls: Sequence[str] | None = None,
) -> Edit: ...
def chest_profile(character: Character, path: str, profile: Mapping[str, Any]) -> Edit: ...
def deform(
    character: Character,
    field: Mapping[str, Any] | None = None,
    controls: Mapping[str, float] | None = None,
    displacements: Mapping[str, ArrayLike] | None = None,
    transport: str | None = None,
    control_set: Mapping[str, Any] | None = None,
    mapping: Mapping[str, Any] | None = None,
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
def deform_controls() -> dict[str, Any]: ...
def expression_bind(character: Character, path: str, profile: Mapping[str, Any] | None = None) -> Edit: ...
def expression_check(
    character: Character, expressions: Mapping[str, Mapping[str, float]] | None = None
) -> dict[str, Any]: ...
def head_surface_spec() -> dict[str, Any]: ...
def head_surface(
    character: Character, path: str, *, derivatives: bool = False, design: Mapping[str, Any] | None = None
) -> Edit: ...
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
def feature_recipe(
    character: Character, recipe: Mapping[str, Any], *, guide: Mapping[str, Any] | None = None
) -> Edit: ...
def face_rig() -> dict[str, Any]: ...
def face_measure(
    character: Character,
    expressions: Mapping[str, Mapping[str, float]] | None = None,
    rig: Mapping[str, Any] | None = None,
) -> dict[str, Any]: ...
def face_sheet(
    character: Character,
    edits: Sequence[Mapping[str, float]] | None = None,
    *,
    rows: Sequence[str] | None = None,
    views: Sequence[Camera | Render | Sequence[float] | Mapping[str, Any]] | None = None,
    recipe: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    rig: Mapping[str, Any] | None = None,
    control_set: Mapping[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
def face_compare(
    character: Character,
    reference: Mapping[str, Sequence[float]],
    *,
    camera: Camera | Render | Sequence[float] | Mapping[str, Any] | None = None,
    expression: str | None = None,
    image: bytes | None = None,
    recipe: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    rig: Mapping[str, Any] | None = None,
) -> tuple[bytes | None, dict[str, Any]]: ...
def garment_shell(character: Character, path: str, shell: Mapping[str, Any]) -> Edit: ...
def garment_fit(character: Character, path: str, fit: Mapping[str, Any]) -> Edit: ...
def garment_drape(character: Character, path: str, pattern: Mapping[str, Any]) -> Edit: ...
def garment_edit(character: Character, path: str, edit: Mapping[str, Any]) -> Edit: ...
def garment_review(character: Character, path: str, review: Mapping[str, Any]) -> dict[str, Any]: ...
def review_exposure(
    character: Character,
    *,
    views: Sequence[Camera | Render | Sequence[float] | Mapping[str, Any]] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    rules: Mapping[str, Mapping[str, Any]] | None = None,
    poses: Sequence[Mapping[str, Any]] | None = None,
    hide: Sequence[str] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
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
    character: Character, path: str, part: Part, *, source: Mapping[str, Any] | None = None, joint: str | None = None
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
def sheets(grids: Mapping[str, Any]) -> Part: ...
def vertex_normals(positions: ArrayLike, faces: ArrayLike) -> NDArray[np.float32]: ...
def weld(part: Part) -> tuple[Part, NDArray[np.uint32], dict[str, Any]]: ...
def boundary_loops(positions: ArrayLike, faces: ArrayLike) -> list[NDArray[np.uint32]]: ...
def intersecting_faces(
    a_positions: ArrayLike,
    a_faces: ArrayLike,
    b_positions: ArrayLike | None = None,
    b_faces: ArrayLike | None = None,
    *,
    touch: float | None = None,
) -> dict[str, NDArray[np.uint32]]: ...
def param_spec(template: str | PathLike[str], character: Character | None = None) -> dict[str, Any]: ...
def param_generate(
    template: str | PathLike[str],
    params: Mapping[str, float] | None = None,
    *,
    detail: bool = True,
    poses: Sequence[Mapping[str, Any]] | None = None,
) -> Edit: ...
def param_fit(
    character: Character,
    template: str | PathLike[str],
    *,
    detail: bool = True,
    poses: Sequence[Mapping[str, Any]] | None = None,
) -> Edit: ...
def param_tune(
    character: Character,
    template: str | PathLike[str],
    params: Mapping[str, float] | None = None,
    *,
    delta: Mapping[str, float] | None = None,
    poses: Sequence[Mapping[str, Any]] | None = None,
) -> Edit: ...
def param_check(
    character: Character, template: str | PathLike[str], *, poses: Sequence[Mapping[str, Any]] | None = None
) -> dict[str, Any]: ...
def layer_check(
    character: Character, layers: Mapping[str, str], *, poses: Sequence[Mapping[str, Any]] | None = None
) -> dict[str, Any]: ...
def rig_pose(character: Character, controls: Mapping[str, Sequence[float]]) -> dict[str, Any]: ...
def append_chains(
    character: Character, parent: str | None, chains: Sequence[Sequence[tuple[str, ArrayLike]]]
) -> Edit: ...
def rig_refit(character: Character, anchors: Mapping[str, Mapping[str, Any]]) -> Edit: ...
def prune_joints(character: Character, keep: Sequence[str]) -> Edit: ...
def rename_joints(character: Character, names: Mapping[str, str]) -> Edit: ...
def retarget(character: Character, skeleton: Skeleton, joints: Mapping[str, str] | None = None) -> Edit: ...
def soft_select(character: Character, path: str, selection: Mapping[str, Any]) -> NDArray[np.float32]: ...
def sculpt_layers(character: Character, path: str) -> list[dict[str, Any]]: ...
def sculpt(
    character: Character,
    path: str,
    name: str,
    brush: Mapping[str, Any] | str | None = None,
    selection: Mapping[str, Any] | None = None,
    *,
    scale: float | None = None,
    enabled: bool | None = None,
    remove: bool = False,
) -> Edit: ...
def relink_textures(character: Character, manifest: Mapping[str, Any], root: str | PathLike[str]) -> Edit: ...
def default_shading() -> dict[str, Any]: ...
def load_shading(manifest: str | PathLike[str] | Mapping[str, Any], source: str | None = None) -> dict[str, Any]: ...
def face_threshold(character: Character, path: str, *, settings: Mapping[str, Any] | None = None) -> Edit: ...
def outline_normals(character: Character, path: str, *, widths: Mapping[str, float] | None = None) -> Edit: ...
def shading_normals(
    character: Character, path: str, *, face: str = "head.face", settings: Mapping[str, Any] | None = None
) -> Edit: ...
def light_sweep(
    character: Character,
    path: str,
    camera: Camera | Render | Sequence[float] | Mapping[str, Any],
    *,
    recipe: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    mapping: Mapping[str, Any] | None = None,
    settings: Mapping[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
def export_preview(
    character: Character,
    profile: str,
    camera: Camera | Render | Sequence[float] | Mapping[str, Any],
    *,
    recipe: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    mapping: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
def shading_sheet(
    character: Character,
    reference: Character,
    views: Sequence[Camera | Render | Sequence[float] | Mapping[str, Any]],
    *,
    variants: Mapping[str, Character] | None = None,
    recipe: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    mapping: Mapping[str, Any] | None = None,
    channel: str | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
def skin_report(
    character: Character, path: str, positions: ArrayLike, reference: ArrayLike, region: str | None = None
) -> dict[str, Any]: ...
def skin_compress(
    character: Character,
    path: str,
    poses: Sequence[Mapping[str, Any]],
    limit: int = 4,
    refit: Mapping[str, Any] | None = None,
) -> Edit: ...
def skin_paint(character: Character, path: str, rows: Sequence[Mapping[str, Any]]) -> Edit: ...
def skin_fit(
    character: Character,
    path: str,
    samples: Sequence[Mapping[str, Any]],
    joints: Sequence[str],
    prior_m: float,
    limit: int = 4,
    region: str | None = None,
    strain: Mapping[str, Any] | None = None,
) -> Edit: ...
def skin_correctives(
    character: Character, path: str, samples: Sequence[Mapping[str, Any]], mask: Sequence[float] | None = None
) -> Edit: ...
def merge_weights(joints: ArrayLike, weights: ArrayLike) -> tuple[NDArray[np.uint16], NDArray[np.float32]]: ...
def blend_weights(
    joints: ArrayLike, weights: ArrayLike, limit: int = 4
) -> dict[str, NDArray[np.uint16] | NDArray[np.float32]]: ...
def closest_points(
    character: Character | ArrayLike, path: str | ArrayLike, points: ArrayLike, region: str | None = None
) -> dict[str, NDArray[Any]]: ...
def transfer_weights(
    character: Character, path: str, points: ArrayLike, region: str | None = None
) -> dict[str, NDArray[np.uint16] | NDArray[np.float32]]: ...
def limit_weights(
    joints: ArrayLike, weights: ArrayLike, limit: int = 4
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]: ...
def pack_weights(dense: ArrayLike, limit: int = 4) -> tuple[NDArray[np.uint16], NDArray[np.float32]]: ...
def strip(rows: ArrayLike, v: ArrayLike) -> Part: ...
def profile(value: float | ArrayLike, count: int) -> NDArray[np.float32]: ...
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
def surface_coons(character: Character, path: str, patch: Mapping[str, Any]) -> Edit: ...
def surface_blend(character: Character, path: str, patch: Mapping[str, Any]) -> Edit: ...
def surface_inspect(character: Character, path: str) -> dict[str, Any]: ...
def surface_panels(character: Character, path: str, pattern: Mapping[str, Any]) -> Edit: ...
def surface_section(character: Character, path: str, plane: Mapping[str, Any]) -> dict[str, Any]: ...
def surface_rays(character: Character, path: str, rays: Mapping[str, Any]) -> dict[str, Any]: ...
def surface_nearest(
    character: Character,
    path: str,
    points: ArrayLike,
    *,
    region: str | None = None,
    normals: ArrayLike | None = None,
    min_cos: float | None = None,
) -> dict[str, Any]: ...
def surface_visibility(
    character: Character, path: str, faces: ArrayLike, barycentric: ArrayLike, views: Mapping[str, Any]
) -> tuple[NDArray[np.uint32], dict[str, Any]]: ...
def surface_response(
    character: Character,
    path: str,
    samples: Sequence[Mapping[str, Any]],
    motions: ArrayLike,
    *,
    query_motions: ArrayLike | None = None,
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def surface_bending(
    character: Character, path: str, motions: ArrayLike
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def surface_probe_order(candidates: ArrayLike, targets: ArrayLike, noise: ArrayLike, count: int) -> dict[str, Any]: ...
def surface_spans(character: Character, path: str, plane: Mapping[str, Any]) -> dict[str, Any]: ...
def surface_contours(character: Character, path: str, plane: Mapping[str, Any]) -> dict[str, Any]: ...
def surface_review(character: Character, path: str, review: Mapping[str, Any]) -> dict[str, Any]: ...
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
def attach(character: Character, path: str, surface: str, region: str | None = None) -> Edit: ...
def follow(character: Character, path: str, was: Character) -> Edit: ...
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
def review_turnaround(
    character: Character,
    turnaround: str | PathLike[str],
    *,
    views: Sequence[str] | None = None,
    cameras: Mapping[str, Camera | Render | Sequence[float] | Mapping[str, Any]] | None = None,
    backend: str | None = None,
    top: str | None = None,
    background: int | None = None,
    part_map: Mapping[str, Sequence[str]] | None = None,
    part: str | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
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
    guide: Mapping[str, Any] | None = None,
    plan: Mapping[str, Any] | None = None,
    baseline: Character | None = None,
    panels: Sequence[str] | None = None,
    rows: Sequence[int] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
def compare(
    character: Character, reference: Character, *, plan: Mapping[str, Any], baseline: Character | None = None
) -> dict[str, Any]: ...
def review_frame(character: Character, view: int, *, plan: Mapping[str, Any], role: str = "candidate") -> Render: ...
def face_gap(
    character: Character,
    reference: Character,
    *,
    baseline: Character | None = None,
    parts: Sequence[str] | None = None,
    hints: Mapping[str, Any] | None = None,
    largest: bool | None = None,
    panel: str | None = None,
    title: str | None = None,
    probes: Sequence[Sequence[float]] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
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
def review_head(
    character: Character
    | Sequence[
        Character
        | tuple[str, Character]
        | tuple[str, Character, Camera | Render | Sequence[float] | Mapping[str, Any]]
        | Mapping[str, Any]
    ],
    out: str | PathLike[str],
    *,
    orbit: Mapping[str, Any] | None = None,
    camera: Camera | Render | Sequence[float] | Mapping[str, Any] | None = None,
    recipe: Mapping[str, Any] | None = None,
    fps: int | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    mapping: Mapping[str, Any] | None = None,
    channel: str | None = None,
    label: bool | None = None,
    columns: int | None = None,
) -> dict[str, Any]: ...
def render_video(
    character: Character
    | Sequence[
        Character
        | tuple[str, Character]
        | tuple[str, Character, Camera | Render | Sequence[float] | Mapping[str, Any]]
        | Mapping[str, Any]
    ],
    sequence: Mapping[str, Any],
    out: str | PathLike[str],
    *,
    camera: Camera | Render | Sequence[float] | Mapping[str, Any] | None = None,
    recipe: Mapping[str, Any] | None = None,
    fps: int | None = None,
    size: Sequence[int] | None = None,
    backend: str | None = None,
    mapping: Mapping[str, Any] | None = None,
    channel: str | None = None,
    label: bool | None = None,
    columns: int | None = None,
) -> dict[str, Any]: ...
def default_video() -> dict[str, Any]: ...
def default_recipe() -> dict[str, Any]: ...
