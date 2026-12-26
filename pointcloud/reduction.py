"""Triangulate a unit elevation grid, optionally simplifying flat patches."""

from collections.abc import Sequence
from dataclasses import dataclass

from .spatial import Point, is_missing, unit_grid

Face = tuple[int, int, int]
_Grid = dict[tuple[int, int], int]


@dataclass(slots=True)
class Mesh:
    """Referenced samples and zero-based triangles, counterclockwise in XY."""

    vertices: list[Point]
    labels: list[int]
    faces: list[Face]


def _index_grid(points: Sequence[Point], labels: Sequence[int]) -> _Grid:
    if len(points) != len(labels):
        raise ValueError("points and labels must have the same length")
    grid = unit_grid(points)
    for i, label in enumerate(labels):
        if type(label) is not int or label not in range(6):
            raise ValueError(f"label {i} must be an integer from 0 to 5")
        # Exclude missing and historical non-surface classes without bridging holes.
        if label not in (1, 3):
            del grid[(int(points[i][0]), int(points[i][1]))]
        elif is_missing(points[i][2]):
            raise ValueError(f"missing height cannot form a surface at point {i}")
    return grid


# Eight perimeter samples of a 2 x 2 patch, counterclockwise from southwest.
_RING = ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def _flat_ring(
    x: int,
    y: int,
    center: int,
    grid: _Grid,
    points: Sequence[Point],
    labels: Sequence[int],
) -> list[int] | None:
    height, label = points[center][2], labels[center]
    ring = []
    for dx, dy in _RING:
        i = grid.get((x + dx, y + dy))
        if i is None or labels[i] != label or points[i][2] != height:
            return None
        ring.append(i)
    return ring


def build_mesh(
    points: Sequence[Point], labels: Sequence[int], *, reduce: bool = False
) -> Mesh:
    """Mesh complete unit squares using ground (1) and building (3) samples.

    A square may span classes or heights. By default its diagonal runs SW to NE.
    Reduction replaces four adjacent squares only when all nine samples have
    identical labels and heights. Every perimeter segment survives unchanged.

    Raise ValueError for malformed data, duplicate or nonintegral XY coordinates,
    or a grid without a single complete square.
    """
    if not isinstance(reduce, bool):
        raise TypeError("reduce must be a boolean")
    grid = _index_grid(points, labels)
    mesh = Mesh([], [], [])
    indices = [-1] * len(points)
    # A cell is identified by its southwest sample, even on sparse grids.
    covered = bytearray(len(points)) if reduce else None

    def vertex(i: int) -> int:
        index = indices[i]
        if index == -1:
            index = indices[i] = len(mesh.vertices)
            mesh.vertices.append(tuple(points[i]))
            mesh.labels.append(labels[i])
        return index

    # Sorting fixes both the greedy patch selection and the output order.
    for x, y in sorted(grid):
        a = grid[x, y]
        if covered is not None and covered[a]:
            continue
        b = grid.get((x + 1, y))
        c = grid.get((x + 1, y + 1))
        d = grid.get((x, y + 1))
        if b is None or c is None or d is None:
            continue

        if covered is not None and not (covered[b] or covered[c] or covered[d]):
            ring = _flat_ring(x, y, c, grid, points, labels)
            if ring is not None:
                # Only the other three cell origins can be visited later.
                covered[b] = covered[c] = covered[d] = 1
                sw, s, se, e, ne, n, nw, w = map(vertex, ring)
                # Four corner triangles and the central diamond split S to N.
                mesh.faces.extend(
                    (
                        (sw, s, w),
                        (s, se, e),
                        (e, ne, n),
                        (n, nw, w),
                        (s, e, n),
                        (s, n, w),
                    )
                )
                continue

        sw, se, ne, nw = map(vertex, (a, b, c, d))
        mesh.faces.extend(((sw, se, ne), (sw, ne, nw)))

    if not mesh.faces:
        raise ValueError("no complete unit cells with ground or building samples")
    return mesh
