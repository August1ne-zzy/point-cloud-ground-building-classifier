"""Ground and building classification for the city and plain coursework grids."""

from collections import deque
from collections.abc import Iterator, Sequence

from .spatial import GridIndex, Point, is_missing, relative_height, signed_angle

_UNLABELED = -1
_MISSING = 0
_GROUND = 1
_BUILDING = 3


def _initialize(points: Sequence[Point]) -> tuple[list[int], float]:
    labels = [_UNLABELED] * len(points)
    votes = [0] * 301
    for i, (_, _, z) in enumerate(points):
        if is_missing(z):
            labels[i] = _MISSING
        elif -10 <= z <= 20:
            votes[round(z * 10) + 100] += 1

    # The first maximum also selects bin zero (-10) if nobody voted.
    reference = votes.index(max(votes)) / 10.0 - 10
    return labels, reference


def _seeds(
    points: Sequence[Point], labels: list[int], reference: float
) -> Iterator[int]:
    """Yield one seed at a time as propagation updates labels in place."""
    best = 10000.0
    seed = None
    for i, (_, _, z) in enumerate(points):
        if labels[i] == _UNLABELED:
            distance = abs(z - reference)
            if distance < best:
                seed, best = i, distance
    if seed is None:
        raise ValueError(
            f"No initial seed has a height less than 10000 units from {reference}"
        )
    yield seed

    # Only disconnected inputs reach this sort. Stable ties preserve input order.
    candidates = [
        i
        for i, (_, _, z) in enumerate(points)
        if labels[i] == _UNLABELED and abs(z - reference) < 4
    ]
    candidates.sort(key=lambda i: abs(points[i][2] - reference))
    for i in candidates:
        if labels[i] == _UNLABELED:
            yield i


def _neighbor_label(
    mode: str, label: int, center: Point, neighbor: Point, opposite: Point | None
) -> int:
    delta = -relative_height(center, neighbor)
    if mode == "plain":
        building = delta >= (1.3 if label == _GROUND else -0.95)
    else:
        min_delta, angle_limit = (6, 42) if label == _GROUND else (-6, -45)
        building = (
            delta >= min_delta
            or -signed_angle(neighbor, center, opposite) > angle_limit
        )
    return _BUILDING if building else _GROUND


def _spread(
    points: Sequence[Point], grid: GridIndex, labels: list[int], seed: int, mode: str
) -> int:
    """Label one connected component and return the number of new labels."""
    labels[seed] = _GROUND
    count = 1
    ground = deque([seed])
    buildings: deque[int] = deque()
    while ground or buildings:
        # Finish each FIFO, including additions, before switching to the other.
        queue = ground if ground else buildings
        while queue:
            i = queue.popleft()
            center = points[i]
            neighbors = grid.neighbors(center)
            for direction, j in enumerate(neighbors):
                if j is None or labels[j] != _UNLABELED:
                    continue
                # Right/left and up/down are adjacent pairs. A missing-height
                # point still supplies its raw geometry if the cell exists.
                k = neighbors[direction ^ 1]
                opposite = points[k] if mode == "city" and k is not None else None
                labels[j] = _neighbor_label(
                    mode, labels[i], center, points[j], opposite
                )
                target = ground if labels[j] == _GROUND else buildings
                target.append(j)
                count += 1
    return count


def classify(points: Sequence[Point], mode: str = "city") -> list[int]:
    """Return labels in input order (0 missing, 1 ground, 3 building).

    Points must have finite XYZ values and unique (int(x), int(y)) keys.
    Raise ValueError for invalid input or if propagation cannot label every
    non-missing point. The input sequence is read only.
    """
    if mode not in ("city", "plain"):
        raise ValueError("Mode must be 'city' or 'plain'")
    if len(points) == 0:
        raise ValueError("Cannot classify an empty point sequence")

    grid = GridIndex(points)
    labels, reference = _initialize(points)
    remaining = labels.count(_UNLABELED)
    if remaining == 0:
        raise ValueError("All points have missing heights")

    for seed in _seeds(points, labels, reference):
        remaining -= _spread(points, grid, labels, seed, mode)
        if remaining == 0:
            return labels
    raise ValueError(
        f"Cannot reseed {remaining} unlabeled point(s). "
        f"No remaining height is less than 4 units from {reference}"
    )
