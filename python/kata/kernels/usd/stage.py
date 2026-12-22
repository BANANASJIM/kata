from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from kata.kernels.usd._pxr import load_pxr
from kata.kernels.usd.geometry import MeshBuildContext, build_curves, build_mesh
from kata.kernels.usd.materials import MaterialResources, build_material
from kata.kernels.usd.paths import ScopeNamer
from kata.kernels.usd.skeleton import build_skeleton

if TYPE_CHECKING:
    from collections.abc import Mapping

type UsdFormat = Literal["usd", "usda", "usdc", "usdz"]

_ROOT_NAME = "Character"
_ROOT_PATH = f"/{_ROOT_NAME}"


def _write_textures(root_dir: Path, textures: Mapping[str, bytes]) -> None:
    for rel_path, png_bytes in sorted(textures.items()):
        target = root_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(png_bytes)


def _populate_stage(stage: Any, scene: Mapping[str, Any]) -> bool:
    pxr = load_pxr()
    parts: Mapping[str, Mapping[str, Any]] = scene.get("parts") or {}
    materials: Mapping[str, Mapping[str, Any]] = scene.get("materials") or {}
    skeleton: Mapping[str, Any] | None = scene.get("skeleton")
    has_skeleton = skeleton is not None and len(skeleton.get("names") or ()) > 0
    has_morphs = any(bool(part.get("morphs")) for part in parts.values())

    root = (
        pxr.usd_skel.Root.Define(stage, _ROOT_PATH)
        if has_skeleton or has_morphs
        else pxr.usd_geom.Xform.Define(stage, _ROOT_PATH)
    )
    pxr.usd_geom.SetStageUpAxis(stage, pxr.usd_geom.Tokens.y)
    pxr.usd_geom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(root.GetPrim())
    pxr.usd.ModelAPI(root.GetPrim()).SetKind(pxr.kind.Tokens.component)

    skeleton_prim: Any | None = None
    old_to_new: list[int] | None = None
    reordered = False
    if has_skeleton and skeleton is not None:
        skeleton_prim, new_order, old_to_new = build_skeleton(stage, f"{_ROOT_PATH}/Skeleton", skeleton)
        reordered = new_order != list(range(len(new_order)))

    material_prims: dict[str, Any] = {}
    if materials:
        pxr.usd_geom.Scope.Define(stage, f"{_ROOT_PATH}/Materials")
        mat_namer = ScopeNamer(materials.keys(), fallback="material")
        resources = MaterialResources(
            schema=scene["open_pbr_schema"],
            texture_assets=scene.get("texture_assets") or {},
            texture_spaces=scene.get("texture_spaces") or {},
        )
        for mat_name in sorted(materials):
            mat_path = f"{_ROOT_PATH}/Materials/{mat_namer[mat_name]}"
            material_prims[mat_name] = build_material(stage, mat_path, materials[mat_name], resources)

    pxr.usd_geom.Scope.Define(stage, f"{_ROOT_PATH}/Geometry")
    part_namer = ScopeNamer(parts.keys(), fallback="mesh")
    mesh_ctx = MeshBuildContext(
        pxr=pxr,
        stage=stage,
        materials=material_prims,
        skeleton_prim=skeleton_prim,
        joint_old_to_new=old_to_new,
    )
    for part_name in sorted(parts):
        part = parts[part_name]
        prim_path = f"{_ROOT_PATH}/Geometry/{part_namer[part_name]}"
        if part.get("kind") == "curves":
            build_curves(mesh_ctx, prim_path, part)
        else:
            build_mesh(mesh_ctx, prim_path, part)

    return reordered


def export_stage(
    scene: Mapping[str, Any],
    *,
    fmt: UsdFormat,
    path: Path | None = None,
) -> tuple[bytes, bool]:
    """Build an OpenUSD stage from plain scene dicts and serialize to `.usdz`, `.usda`, `.usdc`, or `.usd`.

    Returns `(stage_bytes, skeleton_was_reordered)`.
    """
    pxr = load_pxr()
    textures: Mapping[str, bytes] = scene.get("textures") or {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        layer_ext = "usdc" if fmt == "usdz" else fmt
        scene_path = tmp_dir / f"scene.{layer_ext}"
        if fmt == "usdz" and textures:
            _write_textures(tmp_dir, textures)

        stage = pxr.usd.Stage.CreateNew(str(scene_path))
        reordered = _populate_stage(stage, scene)
        stage.GetRootLayer().Save()
        del stage

        if fmt == "usdz":
            usdz_path = tmp_dir / "package.usdz"
            ok = pxr.usd_utils.CreateNewUsdzPackage(pxr.sdf.AssetPath(str(scene_path)), str(usdz_path))
            if not ok:
                message = "UsdUtils.CreateNewUsdzPackage failed to create USDZ package"
                raise RuntimeError(message)
            data = usdz_path.read_bytes()
        else:
            data = scene_path.read_bytes()

    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if fmt != "usdz" and textures:
            _write_textures(path.parent, textures)
        path.write_bytes(data)

    return data, reordered
