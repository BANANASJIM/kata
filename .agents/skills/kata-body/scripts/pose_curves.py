"""Read a cage as curves on its own smooth surface. `curve.network` in the library rebuilds it from them.

Both walk the lines in the same order, so change the two together.
"""

from collections.abc import Iterator

from kata import Geometry
from kata.algorithms import surface, topology

Rows = list[int]
LONGEST = 48  # points of a support line


def _neighbours(cage: Geometry) -> tuple[list[set[int]], dict[tuple[int, int], set[int]]]:
    """The points beside each point, and for each edge those that share a face with it."""
    links: list[set[int]] = [set() for _ in cage.point["id"]]
    turned: dict[tuple[int, int], set[int]] = {}
    for f in cage.corner["point"].reshape(-1, 4).tolist():
        for k, i in enumerate(f):
            a, b = f[k - 1], f[(k + 1) % 4]
            links[i].update((a, b))
            turned.setdefault((i, a), set()).add(b)
            turned.setdefault((i, b), set()).add(a)
    return links, turned


def supports(cage: Geometry, covered: set[int]) -> Iterator[Rows]:
    """Lines straight on through regular quads, until every point is on one. Chosen by the quads, never by places."""
    links, turned = _neighbours(cage)

    def grow(a: int, b: int) -> Rows:
        path = [a, b]
        for _ in range(2):
            while len(path) < LONGEST:
                i, j = path[-2:]
                ahead = links[j] - turned[j, i] - {i}
                if len(ahead) != 1 or (k := next(iter(ahead))) in path:
                    break
                path.append(k)
            path.reverse()
        return path

    missing = set(range(len(links))) - covered
    while missing:
        i = min(missing)
        path = max((grow(i, j) for j in sorted(links[i])), key=lambda p: (len(missing.intersection(p)), len(p)))
        missing.difference_update(path)
        yield path


def paths(cage: Geometry, limit: Geometry) -> Iterator[tuple[str, Rows]]:
    """Every named line of the cage, then the support lines, as rows of `limit`, its surface at level 2."""
    covered: set[int] = set()
    for name, chain in topology.trace_loop(limit)["lines"].items():
        rows = list(chain["rows"][::2])
        if chain["closed"]:
            rows.append(rows[0])
        covered.update(rows)
        yield name, rows
    for i, rows in enumerate(supports(cage, covered)):
        yield f"support_{i:04d}", rows


def drawing(cage: Geometry) -> dict[str, dict[str, list[list[float]]]]:
    """Points on the smooth surface of the cage along each of its lines."""
    limit, _ = surface.subd_evaluate(cage, level=2)
    p = limit.point["position"]
    return {name: {"points": p[rows].tolist()} for name, rows in paths(cage, limit)}
