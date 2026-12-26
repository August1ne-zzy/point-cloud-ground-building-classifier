"""Experimental, opt-in completion of missing heights on a classified grid."""

from collections.abc import Sequence
from math import isfinite
from statistics import mean

from .spatial import Point, is_missing, unit_grid

_OFFSETS = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)


def _grid_index(
    points: Sequence[Point], labels: Sequence[int]
) -> dict[tuple[int, int], int]:
    for rows in (points, labels):
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
            raise TypeError("points and labels must be non-text sequences")
    if len(points) != len(labels):
        raise ValueError("points and labels must have the same length")

    index = unit_grid(points)
    for i, (point, label) in enumerate(zip(points, labels, strict=True)):
        if type(label) is not int or label not in (0, 1, 3):
            raise ValueError(f"labels[{i}] must be an integer in {{0, 1, 3}}")
        if (label == 0) != is_missing(point[2]):
            raise ValueError(f"labels[{i}] disagrees with the missing-height sentinel")
    return index


def complete_missing(
    points: Sequence[Point],
    labels: Sequence[int],
    *,
    min_neighbors: int = 3,
) -> tuple[list[Point], list[int]]:
    """Return new lists in input order after one synchronous eight-neighbor pass.

    Only existing missing rows (0) may change. Ground (1) or building (3)
    must win a strict majority of the valid neighbors and reach min_neighbors
    votes. Use only the winning heights. A mean in the missing range leaves
    the original row missing.

    Raise TypeError unless points and labels are non-text sequences. Raise
    ValueError for an invalid threshold (integer 1 through 8), unequal lengths,
    invalid triples, non-finite values, fractional or duplicate XY, or invalid
    labels. Label 0 must match abs(z + 9999.99) <= 1e-3 both ways.
    """
    if type(min_neighbors) is not int or not 1 <= min_neighbors <= 8:
        raise ValueError("min_neighbors must be an integer from 1 to 8")

    index = _grid_index(points, labels)
    filled_points = [tuple(point) for point in points]
    filled_labels = list(labels)

    # Read exclusively from the original rows so a fill cannot cast a vote.
    for (x, y), i in index.items():
        if labels[i] != 0:
            continue
        heights: dict[int, list[float]] = {1: [], 3: []}
        for dx, dy in _OFFSETS:
            j = index.get((x + dx, y + dy))
            if j is not None and labels[j] != 0:
                heights[labels[j]].append(points[j][2])

        ground, building = len(heights[1]), len(heights[3])
        if ground == building or max(ground, building) < min_neighbors:
            continue
        winner = 1 if ground > building else 3
        # A direct sum can overflow even when the mean is finite.
        z = float(mean(heights[winner]))
        if isfinite(z) and not is_missing(z):
            filled_points[i] = (points[i][0], points[i][1], z)
            filled_labels[i] = winner

    return filled_points, filled_labels
