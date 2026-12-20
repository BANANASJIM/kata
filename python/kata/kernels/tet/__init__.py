"""Volumetric tetrahedralization kernel adapter (Gmsh HXT 3D Delaunay, zero boundary modification)."""

from kata.kernels.tet._gmsh import backend_info, tetrahedralize

__all__ = ["backend_info", "tetrahedralize"]
