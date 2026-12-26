"""Recreate the two-row experiment with the package's plain classifier."""

from pointcloud.classifier import classify
from pointcloud.spatial import Point

METHODS = ("none", "four", "eight", "bridge")


def grid(width: int, method: str) -> list[Point]:
    """Only B changes. Larger widths extend the flat region on the right."""
    if method not in METHODS or not 4 <= width <= 244:
        raise ValueError("Choose a listed method and a width from 4 to 244.")
    z = [22.0] * (width * 2)
    z[0] = z[width] = z[width + 1] = 20.0
    if method == "none":
        z[1] = -9999.99
    elif method == "bridge":
        z[1] = 20.75
    else:
        neighbors = [0, 2, width + 1]
        if method == "eight":
            neighbors.extend([width, width + 2])
        z[1] = sum(z[i] for i in neighbors) / len(neighbors)
    return [(float(i % width), float(i // width), h) for i, h in enumerate(z)]


def compare(width: int, method: str) -> tuple[list[int], list[int]]:
    """Compare known points only. The former hole has no reference label."""
    baseline = classify(grid(width, "none"), "plain")
    labels = classify(grid(width, method), "plain")
    changed = [i for i, label in enumerate(labels) if i != 1 and label != baseline[i]]
    return labels, changed


if __name__ == "__main__":
    for method in METHODS:
        result, changes = compare(4, method)
        names = ", ".join(chr(65 + i) for i in changes) or "-"
        print(f"{method:>6}: {result}   {len(changes)}/7 changed ({names})")
