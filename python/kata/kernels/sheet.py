"""Read named paths of a curve tree and shade only the rims they share."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native, normals
from kata.kernels.stroke.line import profile, unit

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet


type Array = np.ndarray[Any, Any]

_SHARED = 2


def _sequence(key: str) -> tuple[str, int, str]:
    row, _, index = key.rpartition("/")
    return row, int(index) if index.isdecimal() else -1, key


def paths(edge: Mapping[str, Array]) -> tuple[list[str], dict[str, Array]]:
    """A branch name selects the path from its root, including edges above the fork."""
    marks = {key.removeprefix("region/"): mask for key, mask in edge.items() if key.startswith("region/")}

    names = sorted((key[:-2] for key in marks if key.endswith("/T")), key=_sequence)
    if not names:
        message = "pairs='named' needs paths named like back/0/A, back/0/B and back/0/T"
        raise ValueError(message)
    links = edge["point"]
    parent = {int(v): i for i, v in enumerate(links[:, 1])}
    if len(parent) != len(links):
        message = "A rail can fork but cannot have two parents"
        raise ValueError(message)
    found = {}
    for name in names:
        for side in "ABT":
            key = f"{name}/{side}"
            if key not in marks:
                message = f"Missing {key}. Give both rims and the crest"
                raise ValueError(message)
            edges = np.flatnonzero(marks[key])
            leaves = set(links[edges, 1]) - set(links[edges, 0])
            path: list[int] = []
            if len(leaves) == 1:
                v = int(leaves.pop())
                while v in parent and len(path) <= len(parent):
                    path.append(parent[v])
                    v = int(links[path[-1], 0])
            if not path or len(path) > len(parent) or not set(edges).issubset(path):
                message = f"{key} must name a single directed path. Check its fork"
                raise ValueError(message)
            found[key] = np.array(path[::-1])
        if len({len(found[f"{name}/{side}"]) for side in "ABT"}) != 1:
            message = f"{name} needs equal numbers of stations on A, B and T, including shared edges"
            raise ValueError(message)
    return names, found


def strip_rows(edge: Mapping[str, Array]) -> dict[str, Array]:
    if not any(key.endswith("/T") for key in edge):
        return {}
    names, marks = paths(edge)
    links = edge["point"]

    def rows(path: Array) -> Array:
        return np.asarray(np.r_[links[path[0], 0], links[path, 1]])

    return {name: np.stack([rows(marks[f"{name}/{s}"]) for s in "ABT"]) for name in names}


def _one_line(links: Array) -> bool:
    return len(np.unique(links[:, 0])) == len(links) and len(np.unique(links)) == len(links) + 1


def _up_to_the_root(links: Array, parent: Mapping[int, int], edges: Array) -> set[int]:
    found = set(edges.tolist())
    for i in edges.tolist():
        above = parent.get(int(links[i, 0]))
        while above is not None and above not in found:
            found.add(above)
            above = parent.get(int(links[above, 0]))
    return found


def without(edge: Mapping[str, Array], names: AbstractSet[str]) -> tuple[Array, set[str]]:
    """Which edges stay when these strips and lines are taken out, and the region names that go with them.

    Strips that stay keep their paths up to the root. So does any other line, unless it lies on the strips that go.
    Checks no strip as a whole, so that one that does not loft can still be taken out.
    """
    links = edge["point"]
    marks = {key.removeprefix("region/"): np.flatnonzero(a) for key, a in edge.items() if key.startswith("region/")}
    strip_of = {f"{key[:-2]}/{s}": key[:-2] for key in marks if key.endswith("/T") for s in "ABT"}
    parent = {int(v): i for i, v in enumerate(links[:, 1])}
    rails = {key: _up_to_the_root(links, parent, marks[key]) for key in marks.keys() & strip_of.keys()}
    lines = {key: set(edges.tolist()) for key, edges in marks.items() if key not in rails}
    for name in names & marks.keys():
        users = {strip_of[key] for key, rail in rails.items() if key == name or lines.get(name, set()) & rail}
        if left := sorted(users - names):
            message = f"{name!r} is part of {', '.join(left)}. Take out or redraw a strip as a whole, by its own name"
            raise ValueError(message)
    gone = {key for key in marks if strip_of.get(key, key) in names}
    stay = [rail for key, rail in rails.items() if key not in gone]
    strips = set().union(*(rail for key, rail in rails.items() if key in gone))
    lost = strips.union(*(line for key, line in lines.items() if key in gone)).difference(*stay)
    for key, line in lines.items():
        if line and line <= strips:
            # The name of a shared edge means nothing once fewer than two strips share it.
            if sum(line <= rail for rail in stay) < _SHARED:
                gone.add(key)
        elif key not in gone and _one_line(links[sorted(line)]):
            lost -= line
    out = np.ones(len(links), dtype=bool)
    out[sorted(lost)] = False
    return out, gone


def expand(
    point: Mapping[str, Array], edge: Mapping[str, Array], paths: dict[str, Array]
) -> tuple[dict[str, Array], dict[str, Array]]:
    """The existing loft takes separate chains. Duplicate only at its input boundary."""
    rows = np.concatenate(list(paths.values()))
    group = np.repeat(np.arange(len(paths)), [len(path) for path in paths.values()])
    start = np.arange(len(rows)) + group
    pairs = np.column_stack([start, start + 1])
    indices = np.empty(len(rows) + len(paths), dtype=np.intp)
    indices[pairs] = edge["point"][rows]
    points = {k: a[indices] for k, a in point.items() if k != "id"}
    points["id"] = np.arange(len(indices), dtype=np.uint64)
    edges = {k: a[rows] for k, a in edge.items() if k != "point" and k.removeprefix("region/") not in paths}
    edges["point"] = pairs.astype(np.uint32)
    edges.update({f"region/{name}": group == i for i, name in enumerate(paths)})
    return points, edges


def _positions(path: Array, links: Array, positions: Array) -> Array:
    return positions[np.r_[links[path[0], 0], links[path, 1]]]


def seams(
    names: list[str], paths: dict[str, Array], links: Array, positions: Array, grooves: Mapping[str, Any]
) -> tuple[Array, dict[str, tuple[int, int, Array]]]:
    pos = positions.copy()
    result = {}
    starts = {paths[f"{name}/A"][0]: i for i, name in enumerate(names)}
    for i, name in enumerate(names):
        b = paths[f"{name}/B"]
        j = starts.get(b[0])
        if j is None:
            continue
        a = paths[f"{names[j]}/A"]
        if len(b) != len(a):
            message = f"{name}/B and {names[j]}/A need matching stations"
            raise ValueError(message)
        stop = int(np.count_nonzero(a == b))
        row, _, index = names[j].rpartition("/")
        key = f"{row}/edge/{index}"
        shared = np.r_[links[b[0], 0], links[b[:stop], 1]]
        result[key] = i, j, shared
        if key in grooves:
            values = np.atleast_1d(np.asarray(grooves[key], dtype=float))
            if not values.size or not np.isfinite(values).all() or np.any(values < 0):
                message = f"{key} needs a nonnegative depth or profile in metres"
                raise ValueError(message)
            # The line between two crests can run inside a convex surface. Orient each local
            # section with its own crest before averaging the two outward normals.
            outward = np.zeros_like(positions[shared])
            for label in (name, names[j]):
                left, right, crest = [_positions(paths[f"{label}/{s}"], links, positions) for s in "ABT"]
                chord = right - left
                middle = (left + right) / 2
                normal = unit(np.cross(np.gradient(middle, axis=0), chord))
                normal *= np.sign((normal * (crest - middle)).sum())
                outward += normal[: len(shared)]
            pos[shared] -= unit(outward) * profile(values, np.linspace(0, 1, len(shared)))[:, None]
    if missing := grooves.keys() - result.keys():
        message = f"Unknown shared edge {sorted(missing)}. Choose from {sorted(result)}"
        raise ValueError(message)
    return pos, result


def shade(  # noqa: PLR0913, PLR0917
    position: Array,
    corner: Mapping[str, Array],
    face: Mapping[str, Array],
    rails: Array,
    shared: dict[str, tuple[int, int, Array]],
    counts: list[int],
    samples: int | None,
) -> dict[str, Array]:
    """Match outer corners only on the two participants, keeping UVs and inner walls separate."""
    points = corner["point"]
    groups = np.arange(len(position))
    outer = np.repeat(face["region/outer"], face["size"])
    owner = np.repeat(face["curve_index"], face["size"])
    rims = [np.intersect1d(points[outer & (owner == k)], points[~outer & (owner == k)]) for k in range(len(counts))]
    blend = np.ones(len(position))
    for i, j, path in shared.values():
        at = np.linspace(0, counts[i] - 1, samples or counts[i])
        at = at[at <= len(path) - 1]
        line = np.column_stack([np.interp(at, np.arange(len(path)), col) for col in rails[path].T])
        sides = []
        for side in (i, j):
            ids = rims[side]
            distance = np.linalg.norm(line[:, None] - position[ids], axis=2)
            sides.append(ids[distance.argmin(axis=1)])
        left, right = sides
        same = np.isclose(position[left], position[right], rtol=0, atol=np.finfo(np.float32).eps).all(axis=1)
        groups[right[same]] = left[same]
        # Continue the common normal over the first open span as the rims separate.
        if len(path) < counts[i] and len(line) > 1 and same[-1]:
            advance = line[-1] - line[-2]
            pair = [
                ids[np.linalg.norm(position[ids] - line[-1] - advance, axis=1).argmin()] for ids in (rims[i], rims[j])
            ]
            a, b = pair
            if a not in left and b not in right:
                separation = np.linalg.norm(position[a] - position[b])
                blend[pair] = max(0, 1 - separation / np.linalg.norm(advance)) if np.any(advance) else 0
                groups[b] = a
    wanted = np.flatnonzero(outer)
    group = groups[points[wanted]]
    joined = group != points[wanted]
    mask = np.isin(group, group[joined])
    ids = wanted[mask]
    n = corner["normal"].copy()
    avg, valid = normals.smooth_group_normals(n[ids], group[mask], len(position))
    weight = blend[points[ids], None] * valid[group[mask], None]
    n[ids] = unit(n[ids] * (1 - weight) + avg[group[mask]] * weight)
    tangent = corner["tangent"].copy()
    tangent[ids, :3] = normals.orthogonalize_tangents(tangent[ids, :3], n[ids], np.array([0.0, 1.0, 0.0]))
    return {"normal": n, "tangent": tangent}


def exposed(
    names: list[str], starts: Array, mesh: tuple[Array, Array, Array], cover: tuple[Array, Array] | None
) -> list[str]:
    left, right, crest = starts.transpose(1, 0, 2)
    direction = unit(crest - (left + right) / 2)
    pos, tri, owners = mesh
    hits = native.ray_hits(pos, tri, crest, direction, all_hits=True)
    ray = hits["ray"]
    blocked = set(ray[owners[hits["triangle_row"]] != ray])
    if cover is not None:
        blocked.update(native.ray_hits(*cover, crest, direction)["ray"])
    return [name for i, name in enumerate(names) if i not in blocked]


def taper(point: dict[str, Array], lengths: list[int], shared: dict[str, tuple[int, int, Array]], start: float) -> None:
    """Close untapered guide ends gradually, without narrowing a drawn point twice."""
    data = point["position"]
    release = np.zeros(len(lengths), dtype=int)
    for i, j, path in shared.values():
        release[[i, j]] = np.maximum(release[[i, j]], len(path) - 1)
    offset = 0
    for i, size in enumerate(lengths):
        left, right, crest = data[offset : offset + 3 * size].reshape(3, size, 3)
        offset += 3 * size
        if np.array_equal(left[-1], right[-1]) or release[i] == size - 1:
            continue
        u = np.linspace(0, 1, size)
        begin = max(start, u[release[i]])
        f = np.clip((u - begin) / (1 - begin), 0, 1)[:, None]
        centre = (left + right) / 2
        for line in (left, right, crest):
            line[:] += (centre - line) * f**2 * (3 - 2 * f)
