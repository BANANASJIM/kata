from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class PxrModules:
    ar: Any
    usd: Any
    usd_geom: Any
    usd_shade: Any
    usd_skel: Any
    usd_utils: Any
    sdf: Any
    gf: Any
    vt: Any
    kind: Any


@functools.lru_cache(maxsize=1)
def load_pxr() -> PxrModules:
    """Lazily import OpenUSD (`pxr`) modules, raising an actionable ImportError if `usd-core` is missing."""
    try:
        from pxr import Ar, Gf, Kind, Sdf, Usd, UsdGeom, UsdShade, UsdSkel, UsdUtils, Vt  # noqa: PLC0415
    except ImportError as error:
        message = (
            "OpenUSD Python bindings ('pxr') are required for USD read/export; "
            "install 'usd-core' (for example `pixi add --pypi usd-core` or `pip install usd-core`)."
        )
        raise ImportError(message) from error
    return PxrModules(
        ar=Ar,
        usd=Usd,
        usd_geom=UsdGeom,
        usd_shade=UsdShade,
        usd_skel=UsdSkel,
        usd_utils=UsdUtils,
        sdf=Sdf,
        gf=Gf,
        vt=Vt,
        kind=Kind,
    )
