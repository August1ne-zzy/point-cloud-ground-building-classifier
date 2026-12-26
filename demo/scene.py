"""Fixed, fictional elevation grids. No real coordinates or third-party assets."""

from collections.abc import Sequence
from math import sqrt
from pathlib import Path

from pointcloud.classifier import classify
from pointcloud.completion import complete_missing
from pointcloud.io import read_points
from pointcloud.reduction import Mesh, build_mesh
from pointcloud.spatial import Point, is_missing

# Inclusive footprints in the local XY grid. A low podium distinguishes the rules.
_BLOCKS = (
    (4, 5, 12, 11, 6),
    (8, 5, 12, 11, 10),
    (17, 4, 26, 10, 5),
    (18, 4, 21, 8, 8),
    (31, 5, 43, 10, 1.1),
    (48, 4, 57, 12, 8),
    (52, 6, 56, 11, 12),
    (62, 4, 68, 11, 5),
    (4, 17, 15, 25, 8),
    (4, 22, 10, 30, 8),
    (6, 20, 9, 24, 11),
    (4, 35, 11, 43, 14),
    (5, 36, 10, 41, 16),
    (15, 37, 20, 46, 10),
    (25, 41, 36, 47, 6),
    (25, 41, 29, 48, 9),
    (41, 40, 47, 46, 12),
    (42, 41, 46, 45, 17),
    (51, 38, 59, 49, 6),
    (53, 39, 58, 44, 11),
    (63, 40, 68, 49, 15),
    (53, 19, 62, 30, 13),
    (54, 20, 61, 29, 21),
    (65, 21, 69, 31, 5),
)
_HOLES = {
    (7, 7),
    (7, 8),
    (8, 8),
    (9, 8),
    (36, 26),
    (16, 16),
    (17, 16),
    (16, 17),
    (49, 32),
    (63, 15),
    (24, 49),
    (4, 50),
}


def district() -> list[Point]:
    """A domed roof, low podium, stepped roofs, open areas and missing samples."""
    points = []
    for y in range(55):
        for x in range(73):
            height = round(0.035 * max(0, x - 47), 3)
            for x0, y0, x1, y1, top in _BLOCKS:
                if x0 <= x <= x1 and y0 <= y <= y1:
                    height = float(top)
            radius = ((x - 34) / 14) ** 2 + ((y - 26) / 10) ** 2
            if radius <= 1.0:
                height = round(6 + 8 * sqrt(1 - radius), 3)
            if (x, y) in _HOLES:
                height = -9999.99
            points.append((float(x), float(y), height))
    return points


def sample() -> list[Point]:
    path = Path(__file__).resolve().parents[1] / "examples" / "synthetic-grid.dat"
    return read_points(path)


def _triangles(mesh: Mesh, index: dict[tuple[float, float], int]) -> dict:
    """Use original sample IDs in the viewer, even after vertex removal."""
    ids = [index[x, y] for x, y, _ in mesh.vertices]
    return {
        "vertices": len(ids),
        "triangles": [ids[i] for face in mesh.faces for i in face],
    }


def scene(points: Sequence[Point], width: int) -> dict:
    """Compute all displayed states with the actual Python pipeline."""
    index = {(x, y): i for i, (x, y, _) in enumerate(points)}
    if len(points) % width or any(
        index.get((i % width, i // width)) != i for i in range(len(points))
    ):
        raise ValueError("demo requires a complete, row-major grid starting at zero")
    variants = {}
    for mode in ("city", "plain"):
        labels = classify(points, mode)
        filled, corrected = complete_missing(points, labels)
        for key, coords, classes in (
            (mode, points, labels),
            (mode + "Filled", filled, corrected),
        ):
            variants[key] = {
                "labels": classes,
                "z": [None if is_missing(z) else z for _, _, z in coords],
                "full": _triangles(build_mesh(coords, classes), index),
                "reduced": _triangles(build_mesh(coords, classes, reduce=True), index),
            }
    return {"width": width, "height": len(points) // width, "variants": variants}
