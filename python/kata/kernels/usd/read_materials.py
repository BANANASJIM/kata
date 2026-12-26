"""OpenUSD `UsdShade` material and texture extraction (zero Kata types)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kata.kernels.usd.paths import escape_identifier

if TYPE_CHECKING:
    from kata.kernels.usd._pxr import PxrModules

_SAMPLER_INPUTS = ("uaddressmode", "vaddressmode", "filtertype")
_PREVIEW_WRAP_TO_MTLX = {"repeat": "periodic", "clamp": "clamp", "mirror": "mirror", "black": "constant"}
_INDEX_TO_COMPONENT = {0: "r", 1: "g", 2: "b", 3: "a"}
_COMPONENT_TO_INDEX = {"r": 0, "g": 1, "b": 2, "a": 3}
_NORMAL_INPUTS = frozenset({"geometry_normal", "geometry_coat_normal"})
_MTLX_VEC_WIDTHS = {"vector2": 2, "color3": 3, "vector3": 3, "color4": 4, "vector4": 4}
_COLORSPACE_LINEAR = frozenset({"lin_rec709", "raw", "linear", "lin_srgb", "acescg"})
_COLORSPACE_SRGB = frozenset({"srgb_texture", "srgb"})
_DRAW_TYPED_KEYS = ("alpha_mode", "alpha_cutoff", "blend_mode", "double_sided", "render_queue", "depth_write")
_DRAW_JSON_KEYS = ("stencil", "cast_shadow", "receive_shadow")
_MAPPED_PREVIEW_INPUTS = frozenset(
    {
        "diffuseColor",
        "roughness",
        "metallic",
        "opacity",
        "clearcoat",
        "clearcoatRoughness",
        "ior",
        "normal",
        "emissiveColor",
        "opacityThreshold",
    }
)
_RGB_LEN = 3
_EPS = 1e-6
_ZERO_SCALE_EPS = 1e-12
_ZERO_SCALE_READ_SENTINEL = 1e15


@dataclass(frozen=True, slots=True)
class _MatReadCtx:
    pxr: PxrModules
    collector: TextureCollector
    subject: str
    report: dict[str, list[str]]


def _to_plain_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return value
    if hasattr(value, "__len__"):
        return [float(x) for x in value]
    return value


def _map_colorspace(raw: str | None, *, default: str) -> str:
    if not raw:
        return default
    low = str(raw).strip().lower()
    if low in _COLORSPACE_SRGB:
        return "srgb"
    if low in _COLORSPACE_LINEAR:
        return "linear"
    return default


def _unique_name(raw: str, taken: set[str], fallback: str) -> str:
    base = raw or fallback
    name = base
    suffix = 2
    while name in taken:
        name = f"{base}_{suffix}"
        suffix += 1
    taken.add(name)
    return name


class TextureCollector:
    """Resolves and reads USD/USDZ texture assets once per resolved path."""

    def __init__(self, pxr: PxrModules, stage_dir: Path | None, report: dict[str, list[str]]) -> None:
        self._pxr = pxr
        self._stage_dir = stage_dir
        self._report = report
        self._resolver = pxr.ar.GetResolver()
        self._by_resolved: dict[str, str] = {}
        self._taken: set[str] = set()
        self.textures: dict[str, tuple[bytes, str]] = {}

    def _read_asset_bytes(self, asset_path: Any) -> tuple[str, bytes] | None:
        raw_path = str(getattr(asset_path, "path", "") or "")
        resolved_str = str(getattr(asset_path, "resolvedPath", "") or "")
        candidates: list[str] = []
        if resolved_str:
            candidates.append(resolved_str)
        if self._stage_dir is not None and raw_path and not Path(raw_path).is_absolute():
            candidates.append(str((self._stage_dir / raw_path).resolve()))
        if raw_path:
            candidates.append(raw_path)

        for cand in candidates:
            resolved = self._resolver.Resolve(cand)
            resolved_key = str(resolved) if resolved else cand
            asset = self._resolver.OpenAsset(resolved) if resolved else None
            if asset is not None:
                buf = asset.GetBuffer()
                if buf is not None:
                    return resolved_key, bytes(buf)
            disk = Path(resolved_key)
            if disk.is_file():
                return str(disk), disk.read_bytes()
        return None

    def collect(
        self,
        asset_path: Any,
        *,
        colorspace: str,
        preferred_name: str | None = None,
        subject: str,
    ) -> str | None:
        loaded = self._read_asset_bytes(asset_path)
        if loaded is None:
            raw_path = str(getattr(asset_path, "path", "") or asset_path)
            self._report["losses"].append(f"{subject}: could not read texture asset {raw_path!r}")
            return None
        resolved_key, raw_bytes = loaded
        if resolved_key in self._by_resolved:
            existing_name = self._by_resolved[resolved_key]
            prev_bytes, prev_space = self.textures[existing_name]
            if prev_space != colorspace:
                self.textures[existing_name] = (prev_bytes, "srgb")
                self._report["warnings"].append(
                    f"image {existing_name!r} is referenced as both srgb and linear; marked as srgb"
                )
            return existing_name

        raw_path = str(getattr(asset_path, "path", "") or "")
        stem = Path(raw_path).stem if raw_path else "texture"
        name = _unique_name(preferred_name or stem, self._taken, "texture")
        self._by_resolved[resolved_key] = name
        self.textures[name] = (raw_bytes, colorspace)
        return name


def _connected_shader(pxr: PxrModules, inp: Any) -> tuple[Any, str] | None:
    if not inp or not inp.HasConnectedSource():
        return None
    source_info = inp.GetConnectedSource()
    if not source_info:
        return None
    connectable, source_name, _ = source_info
    prim = connectable.GetPrim()
    if not prim or not prim.IsValid():
        return None
    return pxr.usd_shade.Shader(prim), str(source_name)


def _read_vec2_raw(shader: Any, name: str, default: tuple[float, float]) -> tuple[float, float]:
    inp = shader.GetInput(name)
    if not inp or not inp.GetAttr().HasAuthoredValue():
        return default
    raw = inp.Get()
    if hasattr(raw, "__len__") and len(raw) >= 2:  # noqa: PLR2004
        return (float(raw[0]), float(raw[1]))
    return default


def _read_float_raw(shader: Any, name: str, default: float = 0.0) -> float:
    inp = shader.GetInput(name)
    if not inp or not inp.GetAttr().HasAuthoredValue():
        return default
    return float(inp.Get())


def _usd_uv_transform_to_gltf(
    translation: tuple[float, float],
    scale: tuple[float, float],
    rot_rad: float,
) -> dict[str, Any] | None:
    tx, ty = translation
    su, sv = scale
    cos_r, sin_r = math.cos(rot_rad), math.sin(rot_rad)
    ou = tx - sv * sin_r
    ov = 1.0 - ty - sv * cos_r
    tf: dict[str, Any] = {}
    if abs(ou) > _EPS or abs(ov) > _EPS:
        tf["offset"] = [ou, ov]
    if abs(su - 1.0) > _EPS or abs(sv - 1.0) > _EPS:
        tf["scale"] = [su, sv]
    if abs(rot_rad) > _EPS:
        tf["rotation"] = rot_rad
    return tf or None


def _mtlx_scale_to_gltf(scale: float) -> float:
    if abs(scale) >= _ZERO_SCALE_READ_SENTINEL or abs(scale) <= _ZERO_SCALE_EPS:
        return 0.0
    return 1.0 / scale


def _read_mtlx_texcoord(pxr: PxrModules, img_shader: Any) -> tuple[int | None, dict[str, Any] | None]:
    conn = _connected_shader(pxr, img_shader.GetInput("texcoord"))
    if conn is None:
        return None, None
    uv_shader, _ = conn
    shader_id = str(uv_shader.GetIdAttr().Get() or "")
    transform: dict[str, Any] | None = None
    if shader_id == "ND_place2d_vector2":
        sm_x, sm_y = _read_vec2_raw(uv_shader, "scale", (1.0, 1.0))
        om_x, om_y = _read_vec2_raw(uv_shader, "offset", (0.0, 0.0))
        px, py = _read_vec2_raw(uv_shader, "pivot", (0.0, 0.0))
        rot_m_deg = _read_float_raw(uv_shader, "rotate", 0.0)
        su, sv = _mtlx_scale_to_gltf(sm_x), _mtlx_scale_to_gltf(sm_y)
        rot_rad = -math.radians(rot_m_deg)
        cos_r, sin_r = math.cos(rot_rad), math.sin(rot_rad)
        tx = px - om_x - (cos_r * su * px - sin_r * sv * py)
        ty = py - om_y - (sin_r * su * px + cos_r * sv * py)
        transform = _usd_uv_transform_to_gltf((tx, ty), (su, sv), rot_rad)
        nxt = _connected_shader(pxr, uv_shader.GetInput("texcoord"))
        if nxt is None:
            return None, transform
        uv_shader, _ = nxt
        shader_id = str(uv_shader.GetIdAttr().Get() or "")
    if shader_id != "ND_texcoord_vector2":
        return None, transform
    idx_inp = uv_shader.GetInput("index")
    val = idx_inp.Get() if idx_inp else None
    return (int(val) if val is not None else None), transform


def _step_mtlx_input(pxr: PxrModules, shader: Any, input_name: str) -> tuple[Any | None, str]:
    nxt = _connected_shader(pxr, shader.GetInput(input_name))
    if nxt is None:
        return None, str(shader.GetIdAttr().Get() or "")
    return nxt[0], str(nxt[0].GetIdAttr().Get() or "")


def _normalize_mtlx_factor(shader_id: str, raw_factor: Any) -> Any:
    base_type = shader_id.removeprefix("ND_multiply_").removesuffix("FA")
    width = _MTLX_VEC_WIDTHS.get(base_type)
    if width is not None:
        if isinstance(raw_factor, (int, float)) and not isinstance(raw_factor, bool):
            factor: Any = [float(raw_factor)] * width
        else:
            factor = raw_factor
        if isinstance(factor, list) and all(abs(c - 1.0) <= _EPS for c in factor):
            return None
        return factor
    is_scalar = isinstance(raw_factor, (int, float)) and not isinstance(raw_factor, bool)
    if is_scalar and abs(float(raw_factor) - 1.0) <= _EPS:
        return None
    return raw_factor


def _unwrap_mtlx_multiply(pxr: PxrModules, shader: Any, shader_id: str) -> tuple[Any, str, Any] | None:
    in1 = shader.GetInput("in1")
    in2 = shader.GetInput("in2")
    conn1 = _connected_shader(pxr, in1)
    conn2 = _connected_shader(pxr, in2)
    if (conn1 is None) == (conn2 is None):
        return None
    conn_shader, const_inp = (conn1[0], in2) if conn1 is not None else (conn2[0], in1)  # type: ignore[index]
    if not const_inp or not const_inp.GetAttr().HasAuthoredValue():
        return None
    factor = _normalize_mtlx_factor(shader_id, _to_plain_value(const_inp.Get()))
    return conn_shader, str(conn_shader.GetIdAttr().Get() or ""), factor


def _unwrap_mtlx_chain(
    pxr: PxrModules,
    inp: Any,
    *,
    key: str,
) -> tuple[Any | None, str, float | list[float] | None, str | None, Any]:
    conn = _connected_shader(pxr, inp)
    if conn is None:
        return None, "", None, None, None
    shader, _ = conn
    shader_id = str(shader.GetIdAttr().Get() or "")
    scale: float | list[float] | None = None
    component: str | None = None
    factor: Any = None

    if shader_id.startswith("ND_multiply_") and key not in _NORMAL_INPUTS:
        unwrapped = _unwrap_mtlx_multiply(pxr, shader, shader_id)
        if unwrapped is None:
            return None, shader_id, scale, component, factor
        shader, shader_id, factor = unwrapped

    if shader_id in ("ND_normalmap", "ND_normalmap_vector2"):
        scale_inp = shader.GetInput("scale")
        if scale_inp and scale_inp.GetAttr().HasAuthoredValue():
            raw_scale = scale_inp.Get()
            scale = [float(raw_scale[0]), float(raw_scale[1])] if hasattr(raw_scale, "__len__") else float(raw_scale)
        shader, shader_id = _step_mtlx_input(pxr, shader, "in")
        if shader is None:
            return None, shader_id, scale, component, factor

    if shader_id == "ND_extract_color4":
        idx_inp = shader.GetInput("index")
        if idx_inp and idx_inp.GetAttr().HasAuthoredValue():
            component = _INDEX_TO_COMPONENT.get(int(idx_inp.Get()))
        shader, shader_id = _step_mtlx_input(pxr, shader, "in")

    return shader, shader_id, scale, component, factor


def _read_mtlx_sampler(shader: Any) -> dict[str, str]:
    sampler: dict[str, str] = {}
    for prop in _SAMPLER_INPUTS:
        s_inp = shader.GetInput(prop)
        if s_inp and s_inp.GetAttr().HasAuthoredValue():
            sampler[prop] = str(s_inp.Get())
    return sampler


def _read_mtlx_texture(ctx: _MatReadCtx, inp: Any, key: str) -> dict[str, Any] | None:
    shader, shader_id, scale, component, factor = _unwrap_mtlx_chain(ctx.pxr, inp, key=key)
    if shader is None or not shader_id.startswith("ND_image"):
        label = shader_id or "unknown"
        ctx.report["losses"].append(f"{ctx.subject}.{key}: dropped unsupported MaterialX node {label!r}")
        return None
    file_inp = shader.GetInput("file")
    if not file_inp or not file_inp.GetAttr().HasAuthoredValue():
        ctx.report["losses"].append(f"{ctx.subject}.{key}: MaterialX image node missing 'file' asset")
        return None
    default_space = "srgb" if "color" in shader_id and component is None else "linear"
    colorspace = _map_colorspace(file_inp.GetAttr().GetColorSpace(), default=default_space)
    tex_name = ctx.collector.collect(file_inp.Get(), colorspace=colorspace, subject=f"{ctx.subject}.{key}")
    if tex_name is None:
        return None

    binding: dict[str, Any] = {"image": f"image/{tex_name}"}
    if component is not None:
        binding["component"] = component
    if scale is not None:
        binding["scale"] = scale
    if factor is not None:
        binding["factor"] = factor
    texcoord, transform = _read_mtlx_texcoord(ctx.pxr, shader)
    if texcoord is not None and texcoord != 0:
        binding["texcoord"] = texcoord
    if transform is not None:
        binding["transform"] = transform
    sampler = _read_mtlx_sampler(shader)
    if sampler:
        binding["sampler"] = sampler
    return binding


def _read_mtlx_open_pbr(ctx: _MatReadCtx, mat: Any) -> dict[str, Any] | None:
    conn = _connected_shader(ctx.pxr, mat.GetSurfaceOutput("mtlx"))
    if conn is None:
        return None
    shader, _ = conn
    shader_id = str(shader.GetIdAttr().Get() or "")
    if shader_id != "ND_open_pbr_surface_surfaceshader":
        ctx.report["losses"].append(f"{ctx.subject}: unsupported MaterialX surface shader {shader_id!r}")
        return None

    open_pbr: dict[str, Any] = {}
    for inp in shader.GetInputs():
        key = inp.GetBaseName()
        if inp.HasConnectedSource():
            binding = _read_mtlx_texture(ctx, inp, key)
            if binding is not None:
                open_pbr[key] = binding
        elif inp.GetAttr().HasAuthoredValue():
            open_pbr[key] = _to_plain_value(inp.Get())
    return open_pbr


def _read_preview_texcoord(pxr: PxrModules, tex_shader: Any) -> tuple[int | None, dict[str, Any] | None]:
    conn = _connected_shader(pxr, tex_shader.GetInput("st"))
    if conn is None:
        return None, None
    reader, _ = conn
    shader_id = str(reader.GetIdAttr().Get() or "")
    transform: dict[str, Any] | None = None
    if shader_id == "UsdTransform2d":
        tx, ty = _read_vec2_raw(reader, "translation", (0.0, 0.0))
        su, sv = _read_vec2_raw(reader, "scale", (1.0, 1.0))
        rot_rad = math.radians(_read_float_raw(reader, "rotation", 0.0))
        transform = _usd_uv_transform_to_gltf((tx, ty), (su, sv), rot_rad)
        nxt = _connected_shader(pxr, reader.GetInput("in"))
        if nxt is None:
            return None, transform
        reader, _ = nxt
    var_inp = reader.GetInput("varname")
    if not var_inp or not var_inp.GetAttr().HasAuthoredValue():
        return None, transform
    varname = str(var_inp.Get())
    if varname in ("st", "st0"):
        return 0, transform
    if varname.startswith("st") and varname[2:].isdigit():
        return int(varname[2:]), transform
    return None, transform


def _read_preview_sampler(tex_shader: Any) -> dict[str, str]:
    sampler: dict[str, str] = {}
    for usd_key, mtlx_key in (("wrapS", "uaddressmode"), ("wrapT", "vaddressmode")):
        w_inp = tex_shader.GetInput(usd_key)
        if w_inp and w_inp.GetAttr().HasAuthoredValue():
            mapped = _PREVIEW_WRAP_TO_MTLX.get(str(w_inp.Get()))
            if mapped:
                sampler[mtlx_key] = mapped
    return sampler


def _read_preview_scale(tex_shader: Any) -> tuple[float, float, float, float] | None:
    scale_inp = tex_shader.GetInput("scale")
    if not scale_inp or not scale_inp.GetAttr().HasAuthoredValue():
        return None
    raw_s = scale_inp.Get()
    if hasattr(raw_s, "__len__") and len(raw_s) >= _RGB_LEN:
        alpha = float(raw_s[3]) if len(raw_s) > _RGB_LEN else 1.0
        return (float(raw_s[0]), float(raw_s[1]), float(raw_s[2]), alpha)
    return None


def _read_preview_texture(
    ctx: _MatReadCtx,
    inp: Any,
    key: str,
    *,
    is_color: bool,
    want_component: bool,
) -> tuple[dict[str, Any], tuple[float, float, float, float] | None] | None:
    conn = _connected_shader(ctx.pxr, inp)
    if conn is None:
        ctx.report["losses"].append(f"{ctx.subject}.{key}: dropped unresolved shader connection")
        return None
    tex_shader, out_name = conn
    shader_id = str(tex_shader.GetIdAttr().Get() or "")
    if shader_id != "UsdUVTexture":
        ctx.report["losses"].append(f"{ctx.subject}.{key}: dropped unsupported connected shader {shader_id!r}")
        return None
    file_inp = tex_shader.GetInput("file")
    if not file_inp or not file_inp.GetAttr().HasAuthoredValue():
        ctx.report["losses"].append(f"{ctx.subject}.{key}: UsdUVTexture missing 'file' asset")
        return None
    cs_inp = tex_shader.GetInput("sourceColorSpace")
    cs_raw = str(cs_inp.Get()) if cs_inp and cs_inp.GetAttr().HasAuthoredValue() else ""
    colorspace = _map_colorspace(cs_raw, default="srgb" if is_color else "linear")
    tex_name = ctx.collector.collect(file_inp.Get(), colorspace=colorspace, subject=f"{ctx.subject}.{key}")
    if tex_name is None:
        return None

    binding: dict[str, Any] = {"image": f"image/{tex_name}"}
    if want_component and out_name in ("r", "g", "b", "a"):
        binding["component"] = out_name
    texcoord, transform = _read_preview_texcoord(ctx.pxr, tex_shader)
    if texcoord is not None and texcoord != 0:
        binding["texcoord"] = texcoord
    if transform is not None:
        binding["transform"] = transform
    sampler = _read_preview_sampler(tex_shader)
    if sampler:
        binding["sampler"] = sampler
    return binding, _read_preview_scale(tex_shader)


def _read_preview_scalars(ctx: _MatReadCtx, shader: Any, open_pbr: dict[str, Any]) -> None:
    scalar_map = (
        ("roughness", "specular_roughness"),
        ("metallic", "base_metalness"),
        ("opacity", "geometry_opacity"),
        ("clearcoat", "coat_weight"),
        ("clearcoatRoughness", "coat_roughness"),
    )
    for src, dst in scalar_map:
        inp = shader.GetInput(src)
        if not inp:
            continue
        if inp.HasConnectedSource():
            tex_res = _read_preview_texture(ctx, inp, dst, is_color=False, want_component=True)
            if tex_res is not None:
                binding, scale_vec = tex_res
                if scale_vec is not None:
                    ch_idx = _COMPONENT_TO_INDEX.get(str(binding.get("component") or "r"), 0)
                    ch_scale = scale_vec[ch_idx]
                    if abs(ch_scale - 1.0) > _EPS:
                        binding["factor"] = ch_scale
                open_pbr[dst] = binding
        elif inp.GetAttr().HasAuthoredValue():
            open_pbr[dst] = float(inp.Get())
    ior = shader.GetInput("ior")
    if ior and ior.GetAttr().HasAuthoredValue():
        open_pbr["specular_ior"] = float(ior.Get())


def _read_preview_emissive(ctx: _MatReadCtx, shader: Any, open_pbr: dict[str, Any]) -> None:
    emissive = shader.GetInput("emissiveColor")
    if not emissive:
        return
    if emissive.HasConnectedSource():
        tex_res = _read_preview_texture(ctx, emissive, "emission_color", is_color=True, want_component=False)
        if tex_res is not None:
            binding, scale_vec = tex_res
            rgb_scale = scale_vec[:3] if scale_vec is not None else (1.0, 1.0, 1.0)
            lum = float(max(rgb_scale))
            if scale_vec is not None and lum > _EPS:
                tint = [c / lum for c in rgb_scale]
                if any(abs(c - 1.0) > _EPS for c in tint):
                    binding["factor"] = tint
            open_pbr["emission_color"] = binding
            open_pbr["emission_luminance"] = lum
    elif emissive.GetAttr().HasAuthoredValue():
        vec = _to_plain_value(emissive.Get())
        lum = float(max(vec)) if vec else 0.0
        if lum > _EPS:
            open_pbr["emission_luminance"] = lum
            open_pbr["emission_color"] = [float(c) / lum for c in vec]


def _report_unmapped_preview_inputs(ctx: _MatReadCtx, shader: Any) -> None:
    for inp in shader.GetInputs():
        name = inp.GetBaseName()
        if name not in _MAPPED_PREVIEW_INPUTS and (inp.HasConnectedSource() or inp.GetAttr().HasAuthoredValue()):
            ctx.report["losses"].append(f"{ctx.subject}: dropped unmapped UsdPreviewSurface input {name!r}")


def _read_preview_surface(ctx: _MatReadCtx, mat: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    open_pbr: dict[str, Any] = {}
    draw: dict[str, Any] = {}
    conn = _connected_shader(ctx.pxr, mat.GetSurfaceOutput())
    if conn is None:
        return open_pbr, draw
    shader = conn[0]
    shader_id = str(shader.GetIdAttr().Get() or "")
    if shader_id != "UsdPreviewSurface":
        ctx.report["losses"].append(f"{ctx.subject}: unsupported surface shader {shader_id!r}")
        return open_pbr, draw
    ctx.report["defaults"].append(f"{ctx.subject}: converted UsdPreviewSurface to open_pbr")

    diff = shader.GetInput("diffuseColor")
    if diff and diff.HasConnectedSource():
        tex_res = _read_preview_texture(ctx, diff, "base_color", is_color=True, want_component=False)
        if tex_res is not None:
            binding, scale_vec = tex_res
            if scale_vec is not None and any(abs(c - 1.0) > _EPS for c in scale_vec[:3]):
                binding["factor"] = list(scale_vec[:3])
            open_pbr["base_color"] = binding
    elif diff and diff.GetAttr().HasAuthoredValue():
        open_pbr["base_color"] = _to_plain_value(diff.Get())

    _read_preview_scalars(ctx, shader, open_pbr)
    normal = shader.GetInput("normal")
    if normal and normal.HasConnectedSource():
        tex_res = _read_preview_texture(ctx, normal, "geometry_normal", is_color=False, want_component=False)
        if tex_res is not None:
            open_pbr["geometry_normal"] = tex_res[0]
    _read_preview_emissive(ctx, shader, open_pbr)
    _report_unmapped_preview_inputs(ctx, shader)

    threshold = shader.GetInput("opacityThreshold")
    if threshold and threshold.GetAttr().HasAuthoredValue() and float(threshold.Get()) > 0.0:
        draw["alpha_mode"] = "mask"
        draw["alpha_cutoff"] = float(threshold.Get())
    return open_pbr, draw


def _read_draw_attributes(prim: Any, subject: str, report: dict[str, list[str]]) -> dict[str, Any]:
    draw: dict[str, Any] = {}
    for key in _DRAW_TYPED_KEYS:
        attr = prim.GetAttribute(f"kata:draw:{key}")
        if attr and attr.HasAuthoredValue():
            val = attr.Get()
            if key in ("alpha_mode", "blend_mode"):
                draw[key] = str(val)
            elif key in ("double_sided", "depth_write"):
                draw[key] = bool(val)
            elif key == "render_queue":
                draw[key] = int(val)
            else:
                draw[key] = float(val)
    for key in _DRAW_JSON_KEYS:
        attr = prim.GetAttribute(f"kata:draw:{key}")
        if attr and attr.HasAuthoredValue():
            try:
                draw[key] = json.loads(str(attr.Get()))
            except json.JSONDecodeError as err:
                report["losses"].append(f"{subject}: dropped malformed JSON in kata:draw:{key} ({err.msg})")
    return draw


def _resolve_toon_textures(
    node: Any,
    prim: Any,
    collector: TextureCollector,
    subject: str,
    prefix: tuple[str, ...] = (),
) -> Any:
    if isinstance(node, Mapping):
        if isinstance(node.get("image"), str) and node["image"]:
            attr_path = ":".join(escape_identifier(seg) for seg in prefix)
            attr_name = f"kata:toon:{attr_path}:file" if attr_path else "kata:toon:file"
            attr = prim.GetAttribute(attr_name)
            updated = dict(node)
            if attr and attr.HasAuthoredValue():
                preferred = str(node["image"]).removeprefix("image/")
                colorspace = _map_colorspace(attr.GetColorSpace(), default="srgb")
                tex_name = collector.collect(
                    attr.Get(),
                    colorspace=colorspace,
                    preferred_name=preferred,
                    subject=f"{subject}.toon.{attr_path}",
                )
                if tex_name is not None:
                    updated["image"] = f"image/{tex_name}"
            return updated
        return {k: _resolve_toon_textures(v, prim, collector, subject, (*prefix, str(k))) for k, v in node.items()}
    if isinstance(node, list):
        return [
            _resolve_toon_textures(item, prim, collector, subject, (*prefix, str(i))) for i, item in enumerate(node)
        ]
    return node


def _read_toon_attributes(
    prim: Any,
    collector: TextureCollector,
    subject: str,
    report: dict[str, list[str]],
) -> dict[str, Any]:
    data_attr = prim.GetAttribute("kata:toon:data")
    if not data_attr or not data_attr.HasAuthoredValue():
        return {}
    try:
        raw = json.loads(str(data_attr.Get()))
    except json.JSONDecodeError as err:
        report["losses"].append(f"{subject}: dropped malformed JSON in kata:toon:data ({err.msg})")
        return {}
    if not isinstance(raw, dict):
        report["losses"].append(f"{subject}: dropped non-object JSON in kata:toon:data")
        return {}
    resolved = _resolve_toon_textures(raw, prim, collector, subject)
    return resolved if isinstance(resolved, dict) else {}


def read_material(
    pxr: PxrModules,
    mat_prim: Any,
    mat_name: str,
    collector: TextureCollector,
    report: dict[str, list[str]],
) -> dict[str, Any]:
    """Read a `UsdShade.Material` prim into a plain Kata material dict (`open_pbr`, `kata_toon`, `draw`)."""
    mat = pxr.usd_shade.Material(mat_prim)
    ctx = _MatReadCtx(pxr=pxr, collector=collector, subject=f"material/{mat_name}", report=report)

    open_pbr = _read_mtlx_open_pbr(ctx, mat)
    draw_preview: dict[str, Any] = {}
    if open_pbr is None:
        open_pbr, draw_preview = _read_preview_surface(ctx, mat)

    draw = draw_preview | _read_draw_attributes(mat_prim, ctx.subject, report)
    kata_toon = _read_toon_attributes(mat_prim, collector, ctx.subject, report)
    return {k: v for k, v in (("open_pbr", open_pbr), ("kata_toon", kata_toon), ("draw", draw)) if v}
