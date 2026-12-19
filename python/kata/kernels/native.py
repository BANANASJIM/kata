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


def render(
    scene: Mapping[str, Any],
    camera: Any = None,
    *,
    look: Mapping[str, Any] | None = None,
    size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Draw a plain scene (`meshes`, optional `materials` and `images`) straight through `kata-view`."""
    meshes = {name: dict(mesh) for name, mesh in scene["meshes"].items()}
    return _kata.kernel_render(
        meshes,
        camera,
        look=look,
        materials=scene.get("materials") or None,
        images=scene.get("images") or None,
        size=size,
    )
