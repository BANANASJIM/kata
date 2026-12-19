"""Kata's own Rust: the one place the native module is called."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kata import _kata

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

type Mesh = Mapping[str, Any]
CHANNELS = ("color", "depth", "normal", "position")


def _part(mesh: Mesh) -> Any:
    """The native mesh of positions, triangles, and the optional polygon sizes and stable IDs."""
    return _kata.Part(**mesh)


def normals(positions: NDArray[Any], triangles: NDArray[Any]) -> NDArray[Any]:
    """The smooth unit normal of each point."""
    return _kata.kernel_normals(_kata.Part(positions, triangles))


def connect_bind(driven: Mesh, supports: Mapping[str, Mesh], spec: Mapping[str, Any]) -> dict[str, Any]:
    """Capture how `driven` sits on named supports; the result goes back to `connect_follow` as it is."""
    return _kata.kernel_connect_bind(_part(driven), {name: _part(mesh) for name, mesh in supports.items()}, spec)


def connect_follow(
    driven: Mesh, supports: Mapping[str, Mesh], binding: Mapping[str, Any]
) -> tuple[NDArray[Any], dict[str, Any]]:
    """Where the points of `driven` go, now that the supports are where they are."""
    part, report = _kata.kernel_connect_follow(
        _part(driven), {name: _part(mesh) for name, mesh in supports.items()}, binding
    )
    return part.positions, report


def soft_solve(settings: Mapping[str, Any], meshes: Mapping[str, Mesh]) -> Any:
    """Quasi-static equilibrium of soft and pinned bodies in contact, by Stark."""
    return _kata.kernel_soft_solve(dict(settings), {name: _part(mesh) for name, mesh in meshes.items()})


def render(meshes: Mapping[str, Mesh], camera: Any = None, size: tuple[int, int] | None = None) -> dict[str, Any]:
    """Draw meshes from a camera.

    Gives the channels `color`, `depth`, `normal`, `position` and `id` (row of `names`, triangle) as arrays, the
    camera as plain data, and the color picture as PNG bytes.
    """
    names = list(meshes)
    parts = {f"p{index:04}": _part(meshes[name]) for index, name in enumerate(names)}
    drawn = _kata.kernel_render(parts, camera, size=size, channels=[*CHANNELS, "id"])
    channels = {name: getattr(drawn, name) for name in (*CHANNELS, "id")}
    return {"names": names, "camera": drawn.camera.to_dict(), "png": drawn.png("color"), **channels}
