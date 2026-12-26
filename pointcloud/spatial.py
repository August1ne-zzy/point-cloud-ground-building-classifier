"""Four-neighbor lookup and geometry for the original elevation grid."""

from collections.abc import Sequence
from math import atan2, degrees, hypot
from sys import float_info

Point = tuple[float, float, float]


def is_missing(z: float) -> bool:
    """Original sentinel and absolute tolerance, shared by all processing stages."""
    return abs(z + 9999.99) <= 1e-3


def finite_xyz(point: object) -> bool:
    """Check for three finite Python numbers without overflowing on huge ints."""
    return (
        isinstance(point, (list, tuple))
        and len(point) == 3
        and all(
            type(v) in (int, float) and -float_info.max <= v <= float_info.max
            for v in point
        )
    )


def unit_grid(points: Sequence[Point]) -> dict[tuple[int, int], int]:
    """Build an exact integer index for completion and triangulation."""
    lookup = {}
    for i, point in enumerate(points):
        if not finite_xyz(point):
            raise ValueError(f"point {i} must contain three finite XYZ numbers")
        x, y, _ = point
        key = (int(x), int(y))
        if key != (x, y):
            raise ValueError(f"point {i} must have integer XY coordinates")
        if key in lookup:
            raise ValueError(f"duplicate XY coordinates {key} at point {i}")
        lookup[key] = i
    return lookup


class GridIndex:
    """Map each truncated XY cell to one input position. Keep XYZ unchanged."""

    def __init__(self, points: Sequence[Point]) -> None:
        self._by_xy: dict[tuple[int, int], int] = {}
        for i, point in enumerate(points):
            if not finite_xyz(point):
                raise ValueError(
                    f"Point {i + 1} must have three numeric, finite XYZ coordinates"
                )
            x, y, _ = point
            key = int(x), int(y)
            if key in self._by_xy:
                first = self._by_xy[key]
                raise ValueError(
                    f"Duplicate grid cell {key} at points {first + 1} and {i + 1}"
                )
            self._by_xy[key] = i

    def neighbors(self, point: Point) -> tuple[int | None, ...]:
        """Return input positions in right, left, up, down order."""
        x, y = int(point[0]), int(point[1])
        get = self._by_xy.get
        return (
            get((x + 1, y)),
            get((x - 1, y)),
            get((x, y + 1)),
            get((x, y - 1)),
        )


def relative_height(first: Point, second: Point) -> float:
    """Signed height of the first point relative to the second (legacy dis)."""
    return first[2] - second[2]


def signed_angle(
    first: Point | None, center: Point | None, opposite: Point | None
) -> float:
    """Legacy degree(first, center, opposite), before the city rule negates it."""
    if first is None or center is None or opposite is None:
        return 0.0

    d1 = hypot(first[0] - center[0], first[1] - center[1])
    d2 = hypot(opposite[0] - center[0], opposite[1] - center[1])
    if d1 < 1e-12 or d2 < 1e-12:
        return 0.0

    m1 = relative_height(first, center) / d1
    m2 = relative_height(opposite, center) / d2
    return degrees(atan2(m2 - m1, 1.0 + m1 * m2))
