"""Reading external 3D formats (OpenUSD, glTF/GLB, VRM, FBX, PMX) as Kata values and a loss report.

External files produce plain values, not a Character. To bring them into a character, add them to a Library and
load them with a `load` step.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.core import packing
from kata.core.value import Data, Geometry, Image
from kata.io._anisotropy import follows_tangent
from kata.io._mtoon import extract_texture_transform, mtoon_to_structured
from kata.io.image import decode_image_bytes
from kata.kernels import native, usd
from kata.kernels.materialx.graph import roughness_axes

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.core.value import Value

_EPS = 1e-6
_RGBA_LEN = 4
_ALPHA_TEXTURE_MODES = frozenset({"MASK", "BLEND"})
_USD_EXTS = frozenset({".usd", ".usda", ".usdc", ".usdz"})


def _geometry(mesh: Mapping[str, Any], material: str | None, joints: list[str] | None) -> Geometry:
    whole: dict[str, Any] = {}
    if joints is not None and mesh.get("joints") is not None:
        whole["joints"] = joints
    if material is not None:
        whole["materials"] = [f"material/{material}"]
    geometry = packing.to_geometry(mesh, whole)
    if material is not None:
        geometry = geometry.replace(face={"material": np.zeros(len(geometry.face["size"]), dtype=np.uint16)})
    return geometry


def _binding(tex: Mapping[str, Any], *, scale: bool = False, subject: str, losses: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"image": f"image/{tex['image']}"}
    if tex.get("texCoord") is not None:
        out["texcoord"] = int(tex["texCoord"])
    if scale and tex.get("scale") is not None:
        out["scale"] = float(tex["scale"])
    if tex.get("sampler") is not None:
        out["sampler"] = dict(tex["sampler"])
    transform, tf_tc = extract_texture_transform(tex, subject=subject, losses=losses)
    if tf_tc is not None:
        out["texcoord"] = tf_tc
    if transform is not None:
        out["transform"] = transform
    allowed = {"image", "texCoord", "sampler", "extensions", *({"scale"} if scale else ())}
    for field, val in tex.items():
        if field not in allowed and val is not None:
            losses.append(f"{subject}: texture.{field}")
    return out


def _channel_binding(base_bind: Mapping[str, Any], component: str, raw_factor: Any) -> dict[str, Any]:
    bind: dict[str, Any] = {**base_bind, "component": component}
    if raw_factor is not None and abs(float(raw_factor) - 1.0) > _EPS:
        bind["factor"] = float(raw_factor)
    return bind


def _translate_base_color(
    pbr: Mapping[str, Any], open_pbr: dict[str, Any], subject: str, losses: list[str], *, textured_alpha: bool
) -> None:
    factor = pbr.get("baseColorFactor")
    base_tex = pbr.get("baseColorTexture")
    alpha = float(factor[3]) if factor is not None and len(factor) >= _RGBA_LEN else 1.0
    if alpha < 1.0 - _EPS:
        open_pbr["geometry_opacity"] = alpha
    if base_tex is not None:
        base_bind = _binding(base_tex, subject=subject, losses=losses)
        if textured_alpha:
            open_pbr["geometry_opacity"] = _channel_binding(base_bind, "a", alpha)
        if factor is not None:
            rgb = [float(c) for c in factor[:3]]
            if any(abs(c - 1.0) > _EPS for c in rgb):
                base_bind["factor"] = rgb
        open_pbr["base_color"] = base_bind
    elif factor is not None:
        open_pbr["base_color"] = [float(c) for c in factor[:3]]


def _translate_pbr(raw_mat: Mapping[str, Any], open_pbr: dict[str, Any], subject: str, losses: list[str]) -> None:
    pbr = raw_mat.get("pbrMetallicRoughness")
    if not isinstance(pbr, Mapping):
        return
    textured_alpha = raw_mat.get("alphaMode") in _ALPHA_TEXTURE_MODES
    _translate_base_color(pbr, open_pbr, subject, losses, textured_alpha=textured_alpha)
    mr_tex = pbr.get("metallicRoughnessTexture")
    if mr_tex is not None:
        mr_bind = _binding(mr_tex, subject=subject, losses=losses)
        open_pbr["specular_roughness"] = _channel_binding(mr_bind, "g", pbr.get("roughnessFactor"))
        open_pbr["base_metalness"] = _channel_binding(mr_bind, "b", pbr.get("metallicFactor"))
    else:
        if pbr.get("roughnessFactor") is not None:
            open_pbr["specular_roughness"] = float(pbr["roughnessFactor"])
        if pbr.get("metallicFactor") is not None:
            open_pbr["base_metalness"] = float(pbr["metallicFactor"])


def _translate_emission(raw_mat: Mapping[str, Any], open_pbr: dict[str, Any], subject: str, losses: list[str]) -> None:
    emissive_tex = raw_mat.get("emissiveTexture")
    factor = raw_mat.get("emissiveFactor")
    strength_ext = raw_mat.get("emissiveStrength")
    ext_strength = (
        float(strength_ext["emissiveStrength"])
        if isinstance(strength_ext, Mapping) and strength_ext.get("emissiveStrength") is not None
        else 1.0
    )
    if emissive_tex is not None:
        binding = _binding(emissive_tex, subject=subject, losses=losses)
        lum = float(max(factor)) if factor else 1.0
        if factor and lum > _EPS:
            tint = [float(c) / lum for c in factor[:3]]
            if any(abs(c - 1.0) > _EPS for c in tint):
                binding["factor"] = tint
        open_pbr["emission_color"] = binding
        open_pbr["emission_luminance"] = lum * ext_strength
    elif factor is not None and max(factor) > 0.0:
        lum = float(max(factor))
        open_pbr["emission_luminance"] = lum * ext_strength
        open_pbr["emission_color"] = [float(c) / lum for c in factor]


def _open_pbr_roughness(
    roughness: float, strength: float, source: tuple[float, float] | None = None
) -> tuple[float, float]:
    # MaterialX stores sqrt(alpha_y) and sqrt((alpha_x - alpha_y) / (1 - alpha_y)).
    # Before clipping, the axis product is roughness**4 and their ratio is 1 - anisotropy.
    y = roughness**2
    x = y + (1 - y) * strength**2
    # An external editor may have changed the standard fields but left the clipping metadata intact.
    if source is not None:
        sx, sy = roughness_axes(*source)
        if math.isclose(x, sx, rel_tol=_EPS) and math.isclose(y, sy, rel_tol=_EPS):
            return source
    return (x * y) ** 0.25, 1 - y / x if x else 0.0


def _roughness_source(extras: object, subject: str, losses: list[str]) -> tuple[float, float] | None:
    if not isinstance(extras, Mapping) or "kataRoughness" not in extras:
        return None
    match extras["kataRoughness"]:
        case [r, a] if all(isinstance(v, Real) and not isinstance(v, bool) for v in (r, a)):
            if 0 <= r <= 1 and 0 <= a <= 1:
                return float(r), float(a)
    losses.append(f"{subject}: dropped invalid extras.kataRoughness (expected two numbers in [0, 1])")
    return None


def _translate_anisotropy(
    raw_mat: Mapping[str, Any],
    open_pbr: dict[str, Any],
    subject: str,
    losses: list[str],
    images: Mapping[str, tuple[NDArray[np.uint8], str]] | None = None,
) -> None:
    aniso = raw_mat.get("anisotropy")
    if not isinstance(aniso, Mapping):
        aniso = {}
    source = _roughness_source(raw_mat.get("extras"), subject, losses)
    if not aniso and source is None:
        return
    strength = float(aniso.get("anisotropyStrength", 0.0))
    rotation = float(aniso.get("anisotropyRotation", 0.0))
    if rotation:
        open_pbr["geometry_tangent"] = [math.cos(rotation), math.sin(rotation), 0.0]
    aniso_tex = aniso.get("anisotropyTexture")
    roughness = open_pbr.get("specular_roughness", 1.0)
    if isinstance(aniso_tex, Mapping):
        open_pbr["specular_roughness_anisotropy"] = _channel_binding(
            _binding(aniso_tex, subject=subject, losses=losses), "b", strength
        )
        if images is not None and strength > _EPS and not follows_tangent(images[aniso_tex["image"]][0]):
            losses.append(f"{subject}: KHR_materials_anisotropy.anisotropyTexture RG tangent direction")
    elif isinstance(roughness, Mapping):
        open_pbr["specular_roughness_anisotropy"] = strength
    else:
        open_pbr["specular_roughness"], open_pbr["specular_roughness_anisotropy"] = _open_pbr_roughness(
            roughness, strength, source
        )


def _translate_draw(raw_mat: Mapping[str, Any], draw: dict[str, Any]) -> None:
    if raw_mat.get("alphaMode") is not None:
        draw["alpha_mode"] = str(raw_mat["alphaMode"]).lower()
    if raw_mat.get("alphaCutoff") is not None:
        draw["alpha_cutoff"] = float(raw_mat["alphaCutoff"])
    if raw_mat.get("doubleSided") is not None:
        draw["double_sided"] = bool(raw_mat["doubleSided"])


def _translate_material(
    name: str, raw_mat: Mapping[str, Any], images: Mapping[str, tuple[NDArray[np.uint8], str]], losses: list[str]
) -> dict[str, Any]:
    subject = f"material/{name}"
    open_pbr: dict[str, Any] = {}
    kata_toon: dict[str, Any] = {}
    draw: dict[str, Any] = {}

    _translate_pbr(raw_mat, open_pbr, subject, losses)
    if raw_mat.get("normalTexture") is not None:
        open_pbr["geometry_normal"] = _binding(raw_mat["normalTexture"], scale=True, subject=subject, losses=losses)
    if raw_mat.get("occlusionTexture") is not None:
        losses.append(f"{subject}: occlusionTexture")
    _translate_emission(raw_mat, open_pbr, subject, losses)
    _translate_anisotropy(raw_mat, open_pbr, subject, losses, images)
    _translate_draw(raw_mat, draw)

    mtoon = raw_mat.get("mtoon")
    if isinstance(mtoon, Mapping):
        toon_fields, draw_extra = mtoon_to_structured(mtoon, subject=f"{subject}.mtoon", losses=losses)
        kata_toon |= toon_fields
        draw |= draw_extra

    return {k: v for k, v in (("open_pbr", open_pbr), ("kata_toon", kata_toon), ("draw", draw)) if v}


_USD_POINT_COLS = (
    ("rest", "rest"),
    ("outline_normal", "outline_normal"),
    ("outline_width", "outline_width"),
    ("outline_z", "outline_z"),
    ("corner_sharpness", "corner_sharpness"),
    ("color", "point_color"),
    ("skin_joint", "skin_joints"),
    ("skin_weight", "skin_weights"),
)
_USD_CORNER_COLS = (
    ("normal", "normals"),
    ("shading_normal", "shading_normal"),
    ("tangent", "tangents"),
    ("flow", "flow"),
    ("color", "corner_color"),
)


def _usd_mesh_edges(part: Mapping[str, Any]) -> dict[str, Any]:
    crease_edges = part.get("crease_edges")
    crease_sharp = part.get("crease_sharpness")
    seam_edges = part.get("seam_edges")
    has_crease = crease_edges is not None and crease_sharp is not None and len(crease_edges) > 0
    has_seam = seam_edges is not None and len(seam_edges) > 0
    if not has_crease and not has_seam:
        return {}
    if has_crease and not has_seam:
        return {"point": crease_edges, "crease": crease_sharp}
    if has_seam and not has_crease and seam_edges is not None:
        return {"point": seam_edges, "seam": np.ones(len(seam_edges), dtype=bool)}
    if crease_edges is None or crease_sharp is None or seam_edges is None:
        return {}
    seam_keys = {(int(u), int(v)) if int(u) <= int(v) else (int(v), int(u)) for u, v in seam_edges}
    merged_pts: list[tuple[int, int]] = [(int(u), int(v)) for u, v in crease_edges]
    merged_crease: list[float] = [float(s) for s in crease_sharp]
    seen = {(u, v) if u <= v else (v, u) for u, v in merged_pts}
    merged_seam: list[bool] = [((u, v) if u <= v else (v, u)) in seam_keys for u, v in merged_pts]
    for u_raw, v_raw in seam_edges:
        u, v = int(u_raw), int(v_raw)
        key = (u, v) if u <= v else (v, u)
        if key not in seen:
            seen.add(key)
            merged_pts.append((u, v))
            merged_crease.append(0.0)
            merged_seam.append(True)
    return {
        "point": np.asarray(merged_pts, dtype=np.uint32),
        "crease": np.asarray(merged_crease, dtype=np.float32),
        "seam": np.asarray(merged_seam, dtype=bool),
    }


def _usd_geometry(part: Mapping[str, Any]) -> Geometry:
    points = part["points"]
    point_ids = part["point_ids"] if part["point_ids"] is not None else np.arange(len(points), dtype=np.uint64)
    whole: dict[str, Any] = (
        ({"joints": list(part["joints"])} if part.get("joints") is not None else {})
        | (
            {"materials": [f"material/{name}" if name else "" for name in part["material_names"]]}
            if part.get("material_names")
            else {}
        )
        | ({"deliver": bool(part["deliver"])} if part.get("deliver") is not None else {})
    )
    if part.get("kind") == "curves":
        point_cols: dict[str, Any] = (
            {"id": point_ids, "position": points}
            | {col: part[key] for col, key in _USD_POINT_COLS if part.get(key) is not None}
            | ({"curve_width": part["curve_width"]} if part.get("curve_width") is not None else {})
            | ({"curve_normal": part["curve_normal"]} if part.get("curve_normal") is not None else {})
            | dict(part.get("curve_attrs") or {})
            | {f"morph/{name}": deltas for name, deltas in (part.get("morphs") or {}).items()}
        )
        edge_cols: dict[str, Any] = (
            {"point": part["edge_points"]}
            | {f"region/{name}": mask for name, mask in (part.get("edge_regions") or {}).items()}
            | dict(part.get("edge_attrs") or {})
        )
        return Geometry(
            point=point_cols,
            corner={"point": np.empty(0, dtype=np.uint32)},
            face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
            edge=edge_cols,
            whole=whole,
        )

    face_counts = part["face_counts"]
    face_ids = part["face_ids"] if part["face_ids"] is not None else np.arange(len(face_counts), dtype=np.uint64)
    point_cols = (
        {"id": point_ids, "position": points}
        | {col: part[key] for col, key in _USD_POINT_COLS if part.get(key) is not None}
        | {f"morph/{name}": deltas for name, deltas in (part.get("morphs") or {}).items()}
    )
    corner_cols: dict[str, Any] = (
        {"point": part["face_indices"]}
        | {col: part[key] for col, key in _USD_CORNER_COLS if part.get(key) is not None}
        | dict(part.get("uvs") or {})
    )
    face_cols: dict[str, Any] = (
        {"id": face_ids, "size": face_counts}
        | ({"material": part["face_materials"]} if part.get("face_materials") is not None else {})
        | {f"region/{name}": mask for name, mask in (part.get("regions") or {}).items()}
    )
    edge_cols = _usd_mesh_edges(part)
    return Geometry(point=point_cols, corner=corner_cols, face=face_cols, edge=edge_cols, whole=whole)


def _read_usd(file: str | Path) -> tuple[dict[str, Value], dict[str, list[str]]]:
    raw = usd.read_stage(file)
    report: dict[str, list[str]] = {k: list(v) for k, v in raw["report"].items()}
    values: dict[str, Value] = {}
    if raw["skeleton"] is not None:
        rig = raw["skeleton"]
        values["skeleton"] = packing.to_skeleton(rig)
        for key in ("mapping", "drivers"):
            if key in rig:
                values[key] = Data(*rig[key])
        for slot, table in rig.get("pose_drivers", {}).items():
            values[slot] = Data(*table)
    for name, part in raw["parts"].items():
        values[f"part/{name}"] = _usd_geometry(part)
    for name, mat in raw["materials"].items():
        values[f"material/{name}"] = Data(mat)
    for name, (img_bytes, colorspace) in raw["textures"].items():
        space: Literal["srgb", "linear"] = "linear" if colorspace == "linear" else "srgb"
        try:
            values[f"image/{name}"] = decode_image_bytes(img_bytes, colorspace=space)
        except ValueError as err:
            report["losses"].append(f"image/{name}: failed to decode texture ({err})")
    return values, report


def read(file: str | Path, *, mmd_unit_meters: float | None = None) -> tuple[dict[str, Value], dict[str, list[str]]]:
    """Import a model file (OpenUSD, glTF/GLB, VRM, FBX, PMX) with bones, materials and textures, as `{name: Value}`.

    Keys are prefixed by kind: `part/<path>` (Geometry), `skeleton` (Skeleton), `material/<name>` (Data),
    `image/<name>` (Image), plus `mapping`, `drivers`, `spring_bones`, OpenUSD `pose_driver` slots under their
    original slot names, and VRM 1.0 `first_person`, `meta` and `look_at` (Data) when present. `meta.thumbnailImage`
    names an image slot.
    """
    if Path(file).suffix.lower() in _USD_EXTS:
        return _read_usd(file)
    return read_model(file, mmd_unit_meters=mmd_unit_meters)


def read_model(
    file: str | Path | bytes, *, mmd_unit_meters: float | None = None
) -> tuple[dict[str, Value], dict[str, list[str]]]:
    """Read a model from a file or from the bytes of an in-memory export."""
    raw = native.import_file(file, mmd_unit_meters=mmd_unit_meters)
    report: dict[str, list[str]] = {k: list(v) for k, v in raw["report"].items()}
    values: dict[str, Value] = {}
    joints: list[str] | None = None
    if raw["skeleton"] is not None:
        skeleton = packing.to_skeleton(raw["skeleton"])
        values["skeleton"] = skeleton
        joints = list(skeleton.names)
    values |= {f"part/{name}": _geometry(mesh, mat, joints) for name, (mesh, mat) in raw["parts"].items()}
    values |= {
        f"material/{name}": Data(_translate_material(name, material, raw["images"], report["losses"]))
        for name, material in raw["materials"].items()
    }
    values |= {f"image/{name}": Image(pixels, space) for name, (pixels, space) in raw["images"].items()}
    if raw["first_person"]:
        values["first_person"] = Data({f"part/{name}": mode for name, mode in raw["first_person"].items()})
    if (meta := raw["meta"]) is not None:
        if "thumbnailImage" in meta:
            meta["thumbnailImage"] = f"image/{meta['thumbnailImage']}"
        values["meta"] = Data(meta)
    for key in ("mapping", "drivers", "spring_bones", "look_at"):
        if raw[key] is not None:
            values[key] = Data(raw[key])
    return values, report
