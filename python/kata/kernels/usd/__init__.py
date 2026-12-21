"""OpenUSD (`pxr`) adapter: the sole module in `kata` allowed to import `pxr`.

Accepts plain dictionaries and NumPy arrays (zero Kata types) and authors OpenUSD stages (`.usdz`, `.usda`, `.usdc`,
`.usd`) with `UsdGeom.Mesh`, `UsdSkel`, `UsdShade` (`outputs:mtlx:surface` + `UsdPreviewSurface`), and custom
`kata:draw:*` / `kata:toon:*` attributes.
"""

from kata.kernels.usd.paths import ScopeNamer, escape_identifier, is_valid_identifier
from kata.kernels.usd.read import read_stage
from kata.kernels.usd.skeleton import topological_joint_order
from kata.kernels.usd.stage import UsdFormat, export_stage

__all__ = [
    "ScopeNamer",
    "UsdFormat",
    "escape_identifier",
    "export_stage",
    "is_valid_identifier",
    "read_stage",
    "topological_joint_order",
]
