from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kata import _kata
from kata.kernels.native._runtime import ensure_runtime_dir
from kata.kernels.native.conversion import Mesh, _mesh, _optional_skeleton, _part, _rig

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import numpy as np
    from numpy.typing import ArrayLike, NDArray


def decode_image(data: bytes) -> NDArray[np.uint8] | NDArray[np.uint16]:
    """Decode PNG, JPEG, BMP or TGA bytes into a `uint8` or `uint16` pixel array."""
    return _kata.kernel_decode_image(data)


def encode_image(pixels: ArrayLike, fmt: str) -> bytes:
    """Encode a `uint8` or `uint16` pixel array into `'png'` or `'jpeg'` bytes."""
    return _kata.kernel_encode_image(pixels, fmt)


def clipped_points(positions: ArrayLike, elements: NDArray[Any], plane: NDArray[np.float32]) -> NDArray[np.float32]:
    """Points to frame after the display cut, including intersections along edges or triangles."""
    return _kata.kernel_clipped_points(positions, elements, plane.tolist())


def render(
    scene: Mapping[str, Any],
    camera: Any = None,
    *,
    look: Mapping[str, Any] | None = None,
    size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Draw meshes with structured materials and images keyed by full slot paths."""
    ensure_runtime_dir()
    meshes = {name: dict(mesh) for name, mesh in scene["meshes"].items()}
    return _kata.kernel_render(
        meshes,
        camera,
        look=look,
        materials=scene.get("materials") or None,
        images=scene.get("images") or None,
        size=size,
    )


def import_file(file: str | Path | bytes, *, mmd_unit_meters: float | None = None) -> dict[str, Any]:
    """Read an external 3D file (glTF/GLB, VRM, FBX, PMX) into plain mesh, rig, image and material dicts."""
    raw = _kata.kernel_import(file, mmd_unit_meters=mmd_unit_meters)
    return {
        "parts": {name: (_mesh(part), part.material) for name, part in raw["parts"].items()},
        "skeleton": None if raw["skeleton"] is None else _rig(raw["skeleton"]),
        "materials": raw["materials"],
        "images": raw["images"],
        "mapping": raw["mapping"],
        "first_person": raw["first_person"],
        "meta": raw["meta"],
        "look_at": raw["look_at"],
        "drivers": raw["drivers"],
        "spring_bones": raw["spring_bones"],
        "report": raw["report"],
    }


def profile_mtoon_ranges(profile: str | Path = "vrm1") -> dict[str, tuple[float | None, float | None]]:
    """Return canonical MToon clamp ranges from the built-in or file-based export profile."""
    return _kata.kernel_profile_mtoon_ranges(str(profile))


def export_glb(  # noqa: PLR0913
    parts: Mapping[str, Mesh],
    materials: Mapping[str, Mapping[str, Any]],
    images: Mapping[str, NDArray[np.uint8]],
    *,
    skeleton: Mapping[str, Any] | None = None,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
    shading_normals: str = "bake_to_normal",
) -> tuple[bytes, list[dict[str, Any]]]:
    """Write plain meshes, materials, images and optional skeleton to standard metallic-roughness GLB bytes."""
    return _kata.kernel_export_glb(
        {name: _part(mesh) for name, mesh in parts.items()},
        materials,
        images,
        skeleton=_optional_skeleton(skeleton),
        mapping=mapping,
        drivers=drivers,
        spring_bones=spring_bones,
        shading_normals=shading_normals,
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
    spring_bones: Mapping[str, Any] | None = None,
    profile: str | Path = "vrm1",
    normals: str = "transform",
    shading_normals: str = "bake_to_normal",
    gaze: Mapping[str, Any] | None = None,
    first_person: Mapping[str, str] | None = None,
    look_at_output_scale: float | None = None,
    preview: bool = False,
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
        spring_bones=spring_bones,
        profile=str(profile),
        normals=normals,
        shading_normals=shading_normals,
        gaze=gaze,
        first_person=first_person,
        look_at_output_scale=look_at_output_scale,
        preview=preview,
    )
