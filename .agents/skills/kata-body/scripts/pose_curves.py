"""Read a cage as curves on its own smooth surface, and rebuild it from them. Its code goes into your library."""

from collections.abc import Iterator

import numpy as np

from kata import Data, Geometry
from kata.algorithms import surface, topology

Rows = list[int]
LONGEST = 48  # points of a support line
STEPS = 180  # of conjugate gradients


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


def replay(cage: Geometry, guides: Data) -> Geometry:
    """The cage whose smooth surface runs through the curves of `drawing`, by least squares."""
    smooth, report = surface.subd_evaluate(cage, level=2, derivatives=True)
    ids = cage.point["id"]
    if not (np.array_equal(report["controls"], ids) and np.array_equal(smooth.point["id"][: len(ids)], ids)):
        message = "Use a continuous control cage, without duplicated seam rows."
        raise ValueError(message)
    lines = guides.value["curves"]
    count = np.zeros(len(smooth.point["id"]), int)
    goal = np.zeros((len(count), 3))
    for name, rows in paths(cage, smooth):
        points = np.asarray(lines[name]["points"])
        if points.shape != (len(rows), 3):
            message = f"{name} needs {len(rows)} ordered XYZ points"
            raise ValueError(message)
        np.add.at(count, rows, 1)
        np.add.at(goal, rows, points)
    take = count > 0
    jacobian = report["jacobian"]
    row = np.repeat(np.arange(len(count)), np.diff(jacobian["offsets"]))
    used = take[row]
    col = np.asarray(jacobian["indices"])[used]
    weight = np.asarray(jacobian["weights"], float)[used]
    line = (np.cumsum(take) - 1)[row[used]]

    def forth(p: np.ndarray) -> np.ndarray:
        return np.stack([np.bincount(line, weights=weight * x[col]) for x in p.T], 1)

    def back(q: np.ndarray) -> np.ndarray:
        return np.stack([np.bincount(col, weights=weight * x[line], minlength=len(ids)) for x in q.T], 1)

    x = cage.point["position"].astype(float)
    mass = np.bincount(col, weights=weight * weight)[:, None]
    rest = back(goal[take] / count[take, None] - forth(x))
    way = rest / mass
    norm = (rest * way).sum()
    for _ in range(STEPS):
        if abs(rest).max() < 1e-10:
            return cage.replace(point={"position": x.astype("f")})
        q = back(forth(way))
        step = norm / (way * q).sum()
        x += step * way
        rest -= step * q
        new = (rest * rest / mass).sum()
        way = rest / mass + (new / norm) * way
        norm = new
    message = "The curves did not settle into one surface. Check their point order."
    raise ValueError(message)
