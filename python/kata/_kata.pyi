from collections.abc import Mapping, Sequence
from os import PathLike
from typing import Any, Self, final

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "Character",
    "Diff",
    "Morph",
    "Part",
    "Render",
    "Report",
    "Skeleton",
    "anatomy",
    "anatomy_overlay",
    "anatomy_standard",
    "annotate",
    "append_chains",
    "attach",
    "bake_rest_pose",
    "blend_weights",
    "boundary_loops",
    "check",
    "clearance",
    "closest_points",
    "conform",
    "default_poses",
    "default_recipes",
    "default_standard",
    "default_thresholds",
    "default_video",
    "deform",
    "deform_controls",
    "deform_displace",
    "diff",
    "evaluate",
    "export",
    "face_compare",
    "face_controls",
    "face_displace",
    "face_edit",
    "face_measure",
    "face_sheet",
    "follow",
    "garment_shell",
    "hair_cards",
    "intersecting_faces",
    "limit_weights",
    "load",
    "merge_weights",
    "pack_weights",
    "part_path",
    "pose",
    "profile",
    "prune_joints",
    "rename_joints",
    "render",
    "render_video",
    "retarget",
    "sources",
    "spec",
    "strip",
    "transfer_weights",
    "verify",
    "vertex_normals",
    "weld",
    "world_matrices",
]

type _Anchor = tuple[int, tuple[float, float, float]]
type _Floats = NDArray[np.float32]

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
        normals: ArrayLike | None = None,
        uvs: ArrayLike | None = None,
        joints: ArrayLike | None = None,
        weights: ArrayLike | None = None,
        attributes: Mapping[str, ArrayLike] | None = None,
        morphs: Mapping[str, Morph] | None = None,
        regions: Mapping[str, ArrayLike] | None = None,
        landmarks: Mapping[str, _Anchor] | None = None,
        material: str | None = None,
        layer: int | None = None,
        source: Mapping[str, Any] | None = None,
    ) -> Self: ...
    def replace(
        self,
        *,
        positions: ArrayLike = ...,
        indices: ArrayLike = ...,
        normals: ArrayLike | None = ...,
        uvs: ArrayLike | None = ...,
        joints: ArrayLike | None = ...,
        weights: ArrayLike | None = ...,
        attributes: Mapping[str, ArrayLike] | None = ...,
        morphs: Mapping[str, Morph] | None = ...,
        regions: Mapping[str, ArrayLike] | None = ...,
        landmarks: Mapping[str, _Anchor] | None = ...,
        material: str | None = ...,
        layer: int | None = ...,
        source: Mapping[str, Any] | None = ...,
    ) -> Part: ...
    @property
    def positions(self) -> _Floats: ...
    @property
    def indices(self) -> NDArray[np.uint32]: ...
    @property
    def normals(self) -> _Floats | None: ...
    @property
    def uvs(self) -> _Floats | None: ...
    @property
    def joints(self) -> NDArray[np.uint16] | None: ...
    @property
    def weights(self) -> _Floats | None: ...
    @property
    def attributes(self) -> dict[str, _Floats]: ...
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
    def source(self) -> dict[str, Any] | None: ...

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

@final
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
    def defaults(self) -> list[str]: ...
    @property
    def losses(self) -> list[str]: ...

@final
class Render:
    @property
    def channels(self) -> dict[str, NDArray[Any]]: ...
    @property
    def size(self) -> list[int]: ...
    @property
    def parts(self) -> list[str]: ...
    @property
    def summary(self) -> dict[str, Any]: ...
    def project(self, points: ArrayLike) -> _Floats: ...
    def png(self, channel: str) -> bytes: ...

@final
class Diff:
    @property
    def created(self) -> list[str]: ...
    @property
    def changed(self) -> list[str]: ...
    @property
    def removed(self) -> list[str]: ...

def load(file: str | PathLike[str], *, mmd_unit_meters: float | None = None) -> tuple[Character, Report]: ...
def diff(old: Character, new: Character) -> Diff: ...
def verify(
    old: Character,
    new: Character,
    expect: Mapping[str, Any],
    check: Mapping[str, Any] | None = None,
) -> dict[str, Any]: ...
def export(
    character: Character,
    profile: str,
    mapping: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> tuple[bytes, list[dict[str, str]]]: ...
def spec() -> dict[str, Any]: ...
def check(
    character: Character,
    poses: Mapping[str, Any] | None = None,
    mapping: Mapping[str, Any] | None = None,
    relations: Mapping[str, Any] | None = None,
    touch: float | None = None,
    baseline: Mapping[str, Any] | None = None,
) -> dict[str, Any]: ...
def default_poses() -> dict[str, Any]: ...
def default_thresholds() -> dict[str, Any]: ...
def default_standard() -> dict[str, Any]: ...
def conform(
    character: Character,
    profile: str,
    *,
    mapping: Mapping[str, Any] | None = None,
) -> dict[str, Any]: ...
def default_recipes() -> dict[str, Any]: ...
def default_video() -> dict[str, Any]: ...
def pose(character: Character, pose: Mapping[str, Any], mapping: Mapping[str, Any] | None = None) -> Character: ...
def bake_rest_pose(
    character: Character, pose: Mapping[str, Any], mapping: Mapping[str, Any] | None = None
) -> Character: ...
def render(
    character: Character,
    recipe: str | Mapping[str, Any],
    *,
    pose: Mapping[str, Any] | None = None,
    part: str | None = None,
    at: tuple[float, float, float] | None = None,
    radius: float | None = None,
    isolate: bool | None = None,
    size: tuple[int, int] | None = None,
    crop: tuple[int, int, int, int] | None = None,
    backend: str | None = None,
    mapping: Mapping[str, Any] | None = None,
    channels: Sequence[str] | None = None,
) -> Render: ...
def render_video(
    character: Character
    | Sequence[Character | tuple[str, Character] | tuple[str, Character, str | Mapping[str, Any]] | Mapping[str, Any]],
    sequence: Mapping[str, Any],
    out: str | PathLike[str],
    *,
    recipe: str | Mapping[str, Any] | None = None,
    fps: int | None = None,
    size: tuple[int, int] | None = None,
    backend: str | None = None,
    mapping: Mapping[str, Any] | None = None,
    channel: str | None = None,
    label: bool | None = None,
    columns: int | None = None,
) -> dict[str, Any]: ...
def evaluate(character: Character) -> dict[str, _Floats]: ...
def world_matrices(character: Character) -> _Floats: ...
def intersecting_faces(
    a_positions: ArrayLike,
    a_faces: ArrayLike,
    b_positions: ArrayLike | None = None,
    b_faces: ArrayLike | None = None,
    *,
    touch: float | None = None,
) -> dict[str, NDArray[np.uint32]]: ...
def part_path(name: str) -> str: ...
def annotate(
    character: Character, source: str | None = None, rest: bool = True
) -> tuple[Character, dict[str, Any]]: ...
def sources() -> dict[str, Any]: ...
def prune_joints(character: Character, keep: list[str]) -> tuple[Character, dict[str, str | None]]: ...
def rename_joints(character: Character, names: dict[str, str]) -> Character: ...
def retarget(
    character: Character, skeleton: Skeleton, joints: dict[str, str] | None = None
) -> tuple[Character, dict[str, str | None]]: ...
def vertex_normals(positions: ArrayLike, faces: ArrayLike) -> _Floats: ...
def weld(part: Part) -> tuple[Part, NDArray[np.uint32], dict[str, Any]]: ...
def boundary_loops(positions: ArrayLike, faces: ArrayLike) -> list[NDArray[np.uint32]]: ...
def limit_weights(joints: ArrayLike, weights: ArrayLike, limit: int = 4) -> tuple[NDArray[np.uint16], _Floats]: ...
def pack_weights(dense: ArrayLike, limit: int = 4) -> tuple[NDArray[np.uint16], _Floats]: ...
def hair_cards(character: Character, path: str, group: Mapping[str, Any]) -> Character: ...
def garment_shell(character: Character, path: str, shell: Mapping[str, Any]) -> Character: ...
def append_chains(
    character: Character, parent: str, chains: Sequence[Sequence[tuple[str, ArrayLike]]]
) -> Character: ...
def profile(value: ArrayLike, count: int) -> _Floats: ...
def strip(rows: ArrayLike, v: ArrayLike) -> Part: ...
def merge_weights(joints: ArrayLike, weights: ArrayLike) -> tuple[NDArray[np.uint16], _Floats]: ...
def blend_weights(joints: ArrayLike, weights: ArrayLike, limit: int = 4) -> dict[str, NDArray[Any]]: ...
def closest_points(
    character: Character | ArrayLike, path: str | ArrayLike, points: ArrayLike, region: str | None = None
) -> dict[str, NDArray[Any]]: ...
def transfer_weights(
    character: Character, path: str, points: ArrayLike, region: str | None = None
) -> dict[str, NDArray[Any]]: ...
def face_controls() -> dict[str, Any]: ...
def face_edit(
    character: Character, edits: Mapping[str, float], rig: Mapping[str, Any] | None = None
) -> tuple[Character, dict[str, Any]]: ...
def face_displace(
    character: Character,
    edits: Mapping[str, float],
    points: ArrayLike,
    path: str | None = None,
    rig: Mapping[str, Any] | None = None,
) -> _Floats: ...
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
    views: Sequence[str | Mapping[str, Any]] | None = None,
    size: tuple[int, int] | Sequence[int] | None = None,
    backend: str | None = None,
    rig: Mapping[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
def face_compare(
    character: Character,
    reference: Mapping[str, Sequence[float]],
    *,
    view: str | Mapping[str, Any] | None = None,
    expression: str | None = None,
    image: bytes | None = None,
    size: tuple[int, int] | Sequence[int] | None = None,
    backend: str | None = None,
    rig: Mapping[str, Any] | None = None,
) -> tuple[bytes | None, dict[str, Any]]: ...
def deform_controls() -> dict[str, Any]: ...
def deform(
    character: Character,
    field: Mapping[str, Any] | None = None,
    controls: Mapping[str, float] | None = None,
    displacements: Mapping[str, ArrayLike] | None = None,
    transport: str | None = None,
    body: Mapping[str, Any] | None = None,
    mapping: Mapping[str, Any] | None = None,
) -> tuple[Character, dict[str, Any]]: ...
def deform_displace(
    character: Character,
    points: ArrayLike,
    field: Mapping[str, Any] | None = None,
    controls: Mapping[str, float] | None = None,
    path: str | None = None,
    body: Mapping[str, Any] | None = None,
    mapping: Mapping[str, Any] | None = None,
) -> _Floats: ...
def attach(
    character: Character, path: str, surface: str, region: str | None = None
) -> tuple[Character, dict[str, Any]]: ...
def follow(character: Character, path: str, was: Character) -> tuple[Character, dict[str, Any]]: ...
def clearance(
    character: Character, path: str, surface: str, clearance: float | ArrayLike, region: str | None = None
) -> tuple[Character, dict[str, Any]]: ...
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
    views: Sequence[str | Mapping[str, Any]] | None = None,
    size: tuple[int, int] | Sequence[int] | None = None,
    backend: str | None = None,
    standard: Mapping[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]: ...
