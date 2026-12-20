"""Lossy export of Kata values to GLB, VRM 1.0, MaterialX `.mtlx`, OpenUSD, and export preview transforms.

Export is never a recipe step and never mutates a Character. Non-delivered geometries (`whole["deliver"] is False`)
are skipped, and every dropped, converted, defaulted, or approximated item is recorded in the unified report.
"""

from kata.io.export.gltf import export_glb, export_vrm
from kata.io.export.mtlx import export_mtlx
from kata.io.export.preview import map_for_export
from kata.io.export.usd import export_usd

__all__ = ["export_glb", "export_mtlx", "export_usd", "export_vrm", "map_for_export"]
