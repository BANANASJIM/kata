"""Kata's own Rust: the one place the native module is called."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kata import _kata

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

type Mesh = Mapping[str, Any]


def _part(mesh: Mesh) -> Any:
    """The native mesh of positions, triangles, and the optional polygon sizes and stable IDs."""
    return _kata.Part(**mesh)


def normals(positions: NDArray[Any], triangles: NDArray[Any]) -> NDArray[Any]:
    """The smooth unit normal of each point."""
    return _kata.kernel_normals(_kata.Part(positions, triangles))  # type: ignore[no-any-return]


def bind(driven: Mesh, supports: Sequence[Mesh], patches: Sequence[Mapping[str, Any]]) -> Any:
    """Capture where chosen points of `driven` sit on each support; the result goes back to `follow` as it is."""
    return _kata.kernel_bind(_part(driven), [_part(support) for support in supports], list(patches))


def follow(driven: Mesh, supports: Sequence[Mesh], links: Any, fixed: Sequence[int] = ()) -> tuple[NDArray[Any], Any]:
    """Where the points of `driven` go, now that the supports are where they are."""
    return _kata.kernel_follow(_part(driven), [_part(support) for support in supports], links, list(fixed))  # type: ignore[no-any-return]


def soft_solve(settings: Mapping[str, Any], meshes: Mapping[str, Mesh]) -> Any:
    """Quasi-static equilibrium of soft and pinned bodies in contact, by Stark."""
    return _kata.kernel_soft_solve(dict(settings), {name: _part(mesh) for name, mesh in meshes.items()})


def render(meshes: Mapping[str, Mesh], camera: Any = None, **options: Any) -> Any:
    """Draw meshes from a camera; the result holds the channels by name and answers picks."""
    return _kata.kernel_render({name: _part(mesh) for name, mesh in meshes.items()}, camera, **options)
