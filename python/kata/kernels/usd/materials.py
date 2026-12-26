from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from kata.kernels.usd._pxr import load_pxr
from kata.kernels.usd.paths import escape_identifier

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import TypeGuard

    from kata.kernels.usd._pxr import PxrModules

_NORMAL_INPUTS = frozenset({"geometry_normal", "geometry_coat_normal"})
_SAMPLER_INPUTS = ("uaddressmode", "vaddressmode", "filtertype")
_PREVIEW_WRAP = {"periodic": "repeat", "clamp": "clamp", "mirror": "mirror", "constant": "black"}
_COMPONENT_INDEX = {"r": 0, "g": 1, "b": 2, "a": 3, "x": 0, "y": 1, "z": 2, "w": 3}
_COMPONENT_CHANNEL = {"r": "r", "g": "g", "b": "b", "a": "a", "x": "r", "y": "g", "z": "b", "w": "a"}
_COLORSPACE_MTLX = {"srgb": "srgb_texture", "linear": "lin_rec709", "raw": "raw"}
_DRAW_JSON_KEYS = frozenset({"stencil", "cast_shadow", "receive_shadow"})
_VEC2_LEN = 2
_RGB_LEN = 3
_EPS = 1e-6
_ZERO_SCALE_EPS = 1e-12
_ZERO_SCALE_SENTINEL = 1e20
_DEFAULT_ALPHA_CUTOFF = 0.5
_DEFAULT_BASE_COLOR = (0.8, 0.8, 0.8)
_NORMAL_SCALE = (2.0, 2.0, 2.0, 1.0)
_NORMAL_BIAS = (-1.0, -1.0, -1.0, 0.0)


@dataclass(frozen=True, slots=True)
class MaterialResources:
    """Plain schema and resolved texture lookup tables passed into material authoring."""

    schema: Mapping[str, Mapping[str, Any]]
    texture_assets: Mapping[str, str]
    texture_spaces: Mapping[str, str]


@dataclass(slots=True)
class _MaterialContext:
    pxr: PxrModules
    stage: Any
    mat_path: str
    resources: MaterialResources
    mtlx_uv_nodes: dict[int, Any] = field(default_factory=dict)
    preview_uv_nodes: dict[int, Any] = field(default_factory=dict)


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _sdf_type(pxr: PxrModules, type_name: str) -> Any:
    mapping = {
        "float": pxr.sdf.ValueTypeNames.Float,
        "boolean": pxr.sdf.ValueTypeNames.Bool,
        "color3": pxr.sdf.ValueTypeNames.Color3f,
        "color4": pxr.sdf.ValueTypeNames.Color4f,
        "vector3": pxr.sdf.ValueTypeNames.Vector3f,
        "vector2": pxr.sdf.ValueTypeNames.Float2,
    }
    return mapping[type_name]


def _mtlx_color_space(
    binding: Mapping[str, Any],
    *,
    img_type: str,
    is_normal: bool,
    is_component: bool,
    slot_space: str,
) -> str:
    if is_normal:
        return "raw"
    explicit = binding.get("colorspace")
    if explicit:
        return _COLORSPACE_MTLX.get(str(explicit), str(explicit))
    if slot_space == "srgb":
        return "srgb_texture"
    if is_component or img_type not in ("color3", "color4"):
        return "raw"
    return _COLORSPACE_MTLX.get(slot_space, "raw")


def _preview_color_space(binding: Mapping[str, Any], *, is_normal: bool, slot_space: str) -> str:
    if is_normal:
        return "raw"
    explicit = binding.get("colorspace")
    if explicit:
        return "sRGB" if str(explicit) in ("srgb", "srgb_texture") else "raw"
    return "sRGB" if slot_space == "srgb" else "raw"


def _toon_color_space(binding: Mapping[str, Any], slot_space: str) -> str:
    explicit = binding.get("colorspace")
    if explicit:
        return _COLORSPACE_MTLX.get(str(explicit), str(explicit))
    return _COLORSPACE_MTLX.get(slot_space, "raw")


def _mtlx_texcoord_out(ctx: _MaterialContext, texcoord: int) -> Any:
    if texcoord not in ctx.mtlx_uv_nodes:
        uv_shader = ctx.pxr.usd_shade.Shader.Define(ctx.stage, f"{ctx.mat_path}/mtlx_uv_{texcoord}")
        uv_shader.CreateIdAttr("ND_texcoord_vector2")
        uv_shader.CreateInput("index", ctx.pxr.sdf.ValueTypeNames.Int).Set(texcoord)
        ctx.mtlx_uv_nodes[texcoord] = uv_shader.CreateOutput("out", ctx.pxr.sdf.ValueTypeNames.Float2)
    return ctx.mtlx_uv_nodes[texcoord]


def _preview_texcoord_out(ctx: _MaterialContext, texcoord: int) -> Any:
    if texcoord not in ctx.preview_uv_nodes:
        varname = "st" if texcoord == 0 else f"st{texcoord}"
        reader = ctx.pxr.usd_shade.Shader.Define(ctx.stage, f"{ctx.mat_path}/preview_uv_{varname}")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", ctx.pxr.sdf.ValueTypeNames.String).Set(varname)
        ctx.preview_uv_nodes[texcoord] = reader.CreateOutput("result", ctx.pxr.sdf.ValueTypeNames.Float2)
    return ctx.preview_uv_nodes[texcoord]


def _set_mtlx_scalar(pxr: PxrModules, shader: Any, key: str, inp_type: str, value: Any) -> None:
    inp = shader.CreateInput(key, _sdf_type(pxr, inp_type))
    if inp_type == "float":
        inp.Set(float(value))
    elif inp_type == "boolean":
        inp.Set(bool(value))
    elif inp_type in ("color3", "vector3"):
        inp.Set(pxr.gf.Vec3f(float(value[0]), float(value[1]), float(value[2])))


def _gltf_to_usd_uv_transform(transform: Mapping[str, Any]) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Convert glTF top-left `KHR_texture_transform` to OpenUSD bottom-left `(translation, scale, rotation_deg)`."""
    raw_offset = transform.get("offset", (0.0, 0.0))
    raw_scale = transform.get("scale", (1.0, 1.0))
    ou, ov = float(raw_offset[0]), float(raw_offset[1])
    su, sv = float(raw_scale[0]), float(raw_scale[1])
    rot_rad = float(transform.get("rotation", 0.0))
    cos_r, sin_r = math.cos(rot_rad), math.sin(rot_rad)
    tx = ou + sv * sin_r
    ty = 1.0 - ov - sv * cos_r
    return (tx, ty), (su, sv), math.degrees(rot_rad)


def _mtlx_inv_scale(scale: float) -> float:
    return 1.0 / scale if abs(scale) > _ZERO_SCALE_EPS else _ZERO_SCALE_SENTINEL


def _wire_mtlx_texcoord(
    ctx: _MaterialContext,
    img_shader: Any,
    safe_key: str,
    texcoord: int,
    transform: Any,
) -> None:
    pxr = ctx.pxr
    if isinstance(transform, Mapping) and transform:
        (tx, ty), (su, sv), rot_deg = _gltf_to_usd_uv_transform(transform)
        sm_u, sm_v = _mtlx_inv_scale(su), _mtlx_inv_scale(sv)
        om_u, om_v = -tx, -ty
        rot_m = -rot_deg
        has_scale = abs(sm_u - 1.0) > _EPS or abs(sm_v - 1.0) > _EPS
        has_rot = abs(rot_m) > _EPS
        has_offset = abs(om_u) > _EPS or abs(om_v) > _EPS
        if has_scale or has_rot or has_offset:
            place = pxr.usd_shade.Shader.Define(ctx.stage, f"{ctx.mat_path}/mtlx_place2d_{safe_key}")
            place.CreateIdAttr("ND_place2d_vector2")
            place.CreateInput("texcoord", pxr.sdf.ValueTypeNames.Float2).ConnectToSource(
                _mtlx_texcoord_out(ctx, texcoord)
            )
            if has_scale:
                place.CreateInput("scale", pxr.sdf.ValueTypeNames.Float2).Set(pxr.gf.Vec2f(sm_u, sm_v))
            if has_rot:
                place.CreateInput("rotate", pxr.sdf.ValueTypeNames.Float).Set(rot_m)
            if has_offset:
                place.CreateInput("offset", pxr.sdf.ValueTypeNames.Float2).Set(pxr.gf.Vec2f(om_u, om_v))
            uv_out = place.CreateOutput("out", pxr.sdf.ValueTypeNames.Float2)
            img_shader.CreateInput("texcoord", pxr.sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
            return
    if texcoord != 0:
        img_shader.CreateInput("texcoord", pxr.sdf.ValueTypeNames.Float2).ConnectToSource(
            _mtlx_texcoord_out(ctx, texcoord)
        )


def _wire_mtlx_image(
    ctx: _MaterialContext,
    key: str,
    img_type: str,
    binding: Mapping[str, Any],
    *,
    is_normal: bool,
) -> Any:
    pxr = ctx.pxr
    slot = str(binding["image"])
    asset_path = ctx.resources.texture_assets[slot]
    slot_space = ctx.resources.texture_spaces.get(slot, "srgb")
    safe_key = escape_identifier(key)
    img_shader = pxr.usd_shade.Shader.Define(ctx.stage, f"{ctx.mat_path}/mtlx_img_{safe_key}")
    img_shader.CreateIdAttr(f"ND_image_{img_type}")
    file_inp = img_shader.CreateInput("file", pxr.sdf.ValueTypeNames.Asset)
    file_inp.Set(pxr.sdf.AssetPath(asset_path))
    color_space = _mtlx_color_space(
        binding,
        img_type=img_type,
        is_normal=is_normal,
        is_component=binding.get("component") is not None,
        slot_space=slot_space,
    )
    file_inp.GetAttr().SetColorSpace(color_space)
    sampler = binding.get("sampler")
    if isinstance(sampler, Mapping):
        for prop in _SAMPLER_INPUTS:
            if prop in sampler:
                img_shader.CreateInput(prop, pxr.sdf.ValueTypeNames.String).Set(str(sampler[prop]))
    _wire_mtlx_texcoord(ctx, img_shader, safe_key, int(binding.get("texcoord", 0)), binding.get("transform"))
    return img_shader.CreateOutput("out", _sdf_type(pxr, img_type))


def _is_identity_factor(inp_type: str, factor: Any) -> bool:
    if inp_type == "float":
        return _is_number(factor) and abs(float(factor) - 1.0) <= _EPS
    if isinstance(factor, (list, tuple)):
        return all(abs(float(c) - 1.0) <= _EPS for c in factor)
    return False


def _wire_mtlx_texture(ctx: _MaterialContext, shader: Any, key: str, binding: Mapping[str, Any]) -> None:
    pxr = ctx.pxr
    inp_type = str(ctx.resources.schema[key]["type"])
    is_normal = key in _NORMAL_INPUTS
    component = binding.get("component")
    img_type = "vector3" if is_normal else ("color4" if component is not None else inp_type)
    safe_key = escape_identifier(key)
    leaf_out = _wire_mtlx_image(ctx, key, img_type, binding, is_normal=is_normal)

    if component is not None:
        ext_shader = pxr.usd_shade.Shader.Define(ctx.stage, f"{ctx.mat_path}/mtlx_ext_{safe_key}")
        ext_shader.CreateIdAttr("ND_extract_color4")
        ext_shader.CreateInput("in", pxr.sdf.ValueTypeNames.Color4f).ConnectToSource(leaf_out)
        ext_shader.CreateInput("index", pxr.sdf.ValueTypeNames.Int).Set(_COMPONENT_INDEX[str(component).lower()])
        leaf_out = ext_shader.CreateOutput("out", pxr.sdf.ValueTypeNames.Float)

    if is_normal:
        nm_shader = pxr.usd_shade.Shader.Define(ctx.stage, f"{ctx.mat_path}/mtlx_nm_{safe_key}")
        scale = binding.get("scale")
        if isinstance(scale, (list, tuple)) and len(scale) == _VEC2_LEN:
            nm_shader.CreateIdAttr("ND_normalmap_vector2")
            nm_shader.CreateInput("scale", pxr.sdf.ValueTypeNames.Float2).Set(
                pxr.gf.Vec2f(float(scale[0]), float(scale[1]))
            )
        else:
            nm_shader.CreateIdAttr("ND_normalmap")
            if scale is not None:
                nm_shader.CreateInput("scale", pxr.sdf.ValueTypeNames.Float).Set(float(scale))
        nm_shader.CreateInput("in", pxr.sdf.ValueTypeNames.Vector3f).ConnectToSource(leaf_out)
        leaf_out = nm_shader.CreateOutput("out", pxr.sdf.ValueTypeNames.Vector3f)

    factor = binding.get("factor")
    if factor is not None and not is_normal and not _is_identity_factor(inp_type, factor):
        mul_shader = pxr.usd_shade.Shader.Define(ctx.stage, f"{ctx.mat_path}/mtlx_mul_{safe_key}")
        mul_shader.CreateIdAttr(f"ND_multiply_{inp_type}")
        mul_shader.CreateInput("in1", _sdf_type(pxr, inp_type)).ConnectToSource(leaf_out)
        _set_mtlx_scalar(pxr, mul_shader, "in2", inp_type, factor)
        leaf_out = mul_shader.CreateOutput("out", _sdf_type(pxr, inp_type))

    shader.CreateInput(key, _sdf_type(pxr, inp_type)).ConnectToSource(leaf_out)


def _build_open_pbr_network(ctx: _MaterialContext, mat: Any, open_pbr: Mapping[str, Any]) -> None:
    pxr = ctx.pxr
    shader = pxr.usd_shade.Shader.Define(ctx.stage, f"{ctx.mat_path}/OpenPBRSurface")
    shader.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
    out_port = shader.CreateOutput("out", pxr.sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mtlx").ConnectToSource(out_port)
    for key, value in sorted(open_pbr.items()):
        if isinstance(value, Mapping):
            _wire_mtlx_texture(ctx, shader, key, value)
        else:
            _set_mtlx_scalar(pxr, shader, key, str(ctx.resources.schema[key]["type"]), value)


def _create_preview_texture(
    ctx: _MaterialContext,
    input_name: str,
    binding: Mapping[str, Any],
    *,
    is_normal: bool = False,
    scale_vec4: tuple[float, float, float, float] | None = None,
) -> Any:
    pxr = ctx.pxr
    slot = str(binding["image"])
    asset_path = ctx.resources.texture_assets[slot]
    slot_space = ctx.resources.texture_spaces.get(slot, "srgb")
    tex = pxr.usd_shade.Shader.Define(ctx.stage, f"{ctx.mat_path}/preview_tex_{escape_identifier(input_name)}")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", pxr.sdf.ValueTypeNames.Asset).Set(pxr.sdf.AssetPath(asset_path))
    texcoord = int(binding.get("texcoord", 0))
    st_out = _preview_texcoord_out(ctx, texcoord)
    transform = binding.get("transform")
    if isinstance(transform, Mapping) and transform:
        (tx, ty), (su, sv), rot_deg = _gltf_to_usd_uv_transform(transform)
        has_scale = abs(su - 1.0) > _EPS or abs(sv - 1.0) > _EPS
        has_rot = abs(rot_deg) > _EPS
        has_trans = abs(tx) > _EPS or abs(ty) > _EPS
        if has_scale or has_rot or has_trans:
            xf = pxr.usd_shade.Shader.Define(ctx.stage, f"{ctx.mat_path}/preview_xform_{escape_identifier(input_name)}")
            xf.CreateIdAttr("UsdTransform2d")
            xf.CreateInput("in", pxr.sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
            if has_scale:
                xf.CreateInput("scale", pxr.sdf.ValueTypeNames.Float2).Set(pxr.gf.Vec2f(su, sv))
            if has_rot:
                xf.CreateInput("rotation", pxr.sdf.ValueTypeNames.Float).Set(rot_deg)
            if has_trans:
                xf.CreateInput("translation", pxr.sdf.ValueTypeNames.Float2).Set(pxr.gf.Vec2f(tx, ty))
            st_out = xf.CreateOutput("result", pxr.sdf.ValueTypeNames.Float2)
    tex.CreateInput("st", pxr.sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
    tex.CreateInput("sourceColorSpace", pxr.sdf.ValueTypeNames.Token).Set(
        _preview_color_space(binding, is_normal=is_normal, slot_space=slot_space)
    )
    sampler = binding.get("sampler")
    if isinstance(sampler, Mapping):
        for mtlx_key, usd_key in (("uaddressmode", "wrapS"), ("vaddressmode", "wrapT")):
            if mtlx_key in sampler and str(sampler[mtlx_key]) in _PREVIEW_WRAP:
                tex.CreateInput(usd_key, pxr.sdf.ValueTypeNames.Token).Set(_PREVIEW_WRAP[str(sampler[mtlx_key])])
    if scale_vec4 is not None:
        tex.CreateInput("scale", pxr.sdf.ValueTypeNames.Float4).Set(pxr.gf.Vec4f(*scale_vec4))
    return tex


def _wire_preview_color(
    ctx: _MaterialContext,
    preview: Any,
    input_name: str,
    value: Any,
    *,
    multiplier: float = 1.0,
) -> None:
    pxr = ctx.pxr
    if isinstance(value, Mapping):
        raw_factor = value.get("factor")
        rgb = (
            (float(raw_factor[0]), float(raw_factor[1]), float(raw_factor[2]))
            if isinstance(raw_factor, (list, tuple)) and len(raw_factor) >= _RGB_LEN
            else (1.0, 1.0, 1.0)
        )
        scaled = (rgb[0] * multiplier, rgb[1] * multiplier, rgb[2] * multiplier)
        scale = (*scaled, 1.0) if any(abs(c - 1.0) > _EPS for c in scaled) else None
        tex = _create_preview_texture(ctx, input_name, value, scale_vec4=scale)
        rgb_out = tex.CreateOutput("rgb", pxr.sdf.ValueTypeNames.Float3)
        preview.CreateInput(input_name, pxr.sdf.ValueTypeNames.Color3f).ConnectToSource(rgb_out)
    elif value is not None:
        preview.CreateInput(input_name, pxr.sdf.ValueTypeNames.Color3f).Set(
            pxr.gf.Vec3f(float(value[0]) * multiplier, float(value[1]) * multiplier, float(value[2]) * multiplier)
        )


def _wire_preview_scalar(ctx: _MaterialContext, preview: Any, input_name: str, value: Any) -> None:
    pxr = ctx.pxr
    if isinstance(value, Mapping):
        raw_factor = value.get("factor")
        scale = (
            (float(raw_factor), float(raw_factor), float(raw_factor), float(raw_factor))
            if _is_number(raw_factor) and abs(float(raw_factor) - 1.0) > _EPS
            else None
        )
        tex = _create_preview_texture(ctx, input_name, value, scale_vec4=scale)
        ch = _COMPONENT_CHANNEL.get(str(value.get("component") or "r").lower(), "r")
        ch_out = tex.CreateOutput(ch, pxr.sdf.ValueTypeNames.Float)
        preview.CreateInput(input_name, pxr.sdf.ValueTypeNames.Float).ConnectToSource(ch_out)
    elif _is_number(value):
        preview.CreateInput(input_name, pxr.sdf.ValueTypeNames.Float).Set(float(value))


def _wire_preview_emissive(ctx: _MaterialContext, preview: Any, open_pbr: Mapping[str, Any]) -> None:
    if "emission_luminance" not in open_pbr and "emission_color" not in open_pbr:
        return
    lum_val = open_pbr.get("emission_luminance", 0.0)
    has_col = "emission_color" in open_pbr
    col_val = open_pbr.get("emission_color", [1.0, 1.0, 1.0])
    if isinstance(lum_val, Mapping):
        if has_col:
            _wire_preview_color(ctx, preview, "emissiveColor", col_val)
        else:
            tex = _create_preview_texture(ctx, "emissiveColor", lum_val)
            rgb_out = tex.CreateOutput("rgb", ctx.pxr.sdf.ValueTypeNames.Float3)
            preview.CreateInput("emissiveColor", ctx.pxr.sdf.ValueTypeNames.Color3f).ConnectToSource(rgb_out)
        return
    lum = float(lum_val)
    if lum > _EPS:
        _wire_preview_color(ctx, preview, "emissiveColor", col_val, multiplier=lum)


def _build_preview_network(
    ctx: _MaterialContext,
    mat: Any,
    open_pbr: Mapping[str, Any],
    draw: Mapping[str, Any],
) -> None:
    pxr = ctx.pxr
    preview = pxr.usd_shade.Shader.Define(ctx.stage, f"{ctx.mat_path}/PreviewSurface")
    preview.CreateIdAttr("UsdPreviewSurface")
    out_port = preview.CreateOutput("surface", pxr.sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(out_port)

    base_weight = open_pbr.get("base_weight", 1.0)
    weight_mult = float(base_weight) if _is_number(base_weight) else 1.0
    if "base_color" in open_pbr:
        _wire_preview_color(ctx, preview, "diffuseColor", open_pbr["base_color"], multiplier=weight_mult)
    elif abs(weight_mult - 1.0) > _EPS:
        _wire_preview_color(ctx, preview, "diffuseColor", _DEFAULT_BASE_COLOR, multiplier=weight_mult)

    scalar_pairs = (
        ("specular_roughness", "roughness"),
        ("base_metalness", "metallic"),
        ("geometry_opacity", "opacity"),
        ("coat_weight", "clearcoat"),
        ("coat_roughness", "clearcoatRoughness"),
    )
    for src, dst in scalar_pairs:
        if src in open_pbr:
            _wire_preview_scalar(ctx, preview, dst, open_pbr[src])

    ior = open_pbr.get("specular_ior")
    if _is_number(ior):
        preview.CreateInput("ior", pxr.sdf.ValueTypeNames.Float).Set(float(ior))

    normal = open_pbr.get("geometry_normal")
    if isinstance(normal, Mapping):
        tex = _create_preview_texture(ctx, "normal", normal, is_normal=True, scale_vec4=_NORMAL_SCALE)
        tex.CreateInput("bias", pxr.sdf.ValueTypeNames.Float4).Set(pxr.gf.Vec4f(*_NORMAL_BIAS))
        rgb_out = tex.CreateOutput("rgb", pxr.sdf.ValueTypeNames.Float3)
        preview.CreateInput("normal", pxr.sdf.ValueTypeNames.Normal3f).ConnectToSource(rgb_out)

    _wire_preview_emissive(ctx, preview, open_pbr)

    if draw.get("alpha_mode") == "mask":
        cutoff = float(draw.get("alpha_cutoff", _DEFAULT_ALPHA_CUTOFF))
        preview.CreateInput("opacityThreshold", pxr.sdf.ValueTypeNames.Float).Set(cutoff)


def _iter_toon_texture_refs(
    node: Any,
    prefix: tuple[str, ...] = (),
) -> Iterator[tuple[tuple[str, ...], Mapping[str, Any]]]:
    if isinstance(node, Mapping):
        if isinstance(node.get("image"), str) and node["image"]:
            yield prefix, node
            return
        for key in sorted(node):
            yield from _iter_toon_texture_refs(node[key], (*prefix, str(key)))
    elif isinstance(node, (list, tuple)):
        for idx, item in enumerate(node):
            yield from _iter_toon_texture_refs(item, (*prefix, str(idx)))


def _author_draw_attributes(pxr: PxrModules, prim: Any, draw: Mapping[str, Any]) -> None:
    typed_fields: dict[str, tuple[Any, Any]] = {
        "alpha_mode": (pxr.sdf.ValueTypeNames.Token, str),
        "alpha_cutoff": (pxr.sdf.ValueTypeNames.Float, float),
        "blend_mode": (pxr.sdf.ValueTypeNames.Token, str),
        "double_sided": (pxr.sdf.ValueTypeNames.Bool, bool),
        "render_queue": (pxr.sdf.ValueTypeNames.Int, int),
        "depth_write": (pxr.sdf.ValueTypeNames.Bool, bool),
    }
    for key in sorted(draw):
        val = draw[key]
        if key in typed_fields:
            sdf_type, cast = typed_fields[key]
            prim.CreateAttribute(f"kata:draw:{key}", sdf_type, custom=True).Set(cast(val))
        elif key in _DRAW_JSON_KEYS:
            encoded = json.dumps(val, sort_keys=True, separators=(",", ":"), allow_nan=False)
            prim.CreateAttribute(f"kata:draw:{key}", pxr.sdf.ValueTypeNames.String, custom=True).Set(encoded)


def _author_toon_attributes(ctx: _MaterialContext, prim: Any, kata_toon: Mapping[str, Any]) -> None:
    if not kata_toon:
        return
    pxr = ctx.pxr
    for segments, ref in _iter_toon_texture_refs(kata_toon):
        slot = str(ref["image"])
        asset_path = ctx.resources.texture_assets[slot]
        slot_space = ctx.resources.texture_spaces.get(slot, "srgb")
        attr_path = ":".join(escape_identifier(seg) for seg in segments)
        attr_name = f"kata:toon:{attr_path}:file" if attr_path else "kata:toon:file"
        attr = prim.CreateAttribute(attr_name, pxr.sdf.ValueTypeNames.Asset, custom=True)
        attr.Set(pxr.sdf.AssetPath(asset_path))
        attr.SetColorSpace(_toon_color_space(ref, slot_space))
    canonical = json.dumps(kata_toon, sort_keys=True, separators=(",", ":"), allow_nan=False)
    prim.CreateAttribute("kata:toon:data", pxr.sdf.ValueTypeNames.String, custom=True).Set(canonical)


def build_material(
    stage: Any,
    mat_path: str,
    material: Mapping[str, Any],
    resources: MaterialResources,
) -> Any:
    """Author a `UsdShade.Material` with `mtlx:surface`, `UsdPreviewSurface`, `kata:draw:*`, and `kata:toon:*`."""
    pxr = load_pxr()
    mat = pxr.usd_shade.Material.Define(stage, mat_path)
    ctx = _MaterialContext(pxr=pxr, stage=stage, mat_path=mat_path, resources=resources)
    open_pbr = material.get("open_pbr") or {}
    draw = material.get("draw") or {}
    kata_toon = material.get("kata_toon") or {}
    _build_open_pbr_network(ctx, mat, open_pbr)
    _build_preview_network(ctx, mat, open_pbr, draw)
    _author_draw_attributes(pxr, mat.GetPrim(), draw)
    _author_toon_attributes(ctx, mat.GetPrim(), kata_toon)
    return mat
