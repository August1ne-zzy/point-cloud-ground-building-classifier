"""Read grid records and publish complete outputs without touching the source."""

import os
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
from typing import TextIO

from .spatial import Point, is_missing


def _rows(path: Path, *, labeled: bool) -> Iterator[tuple[Point, int | None]]:
    # Per-line decoding gives the exact source line even for invalid UTF-8.
    count = 0
    with path.open("rb") as source:
        for count, raw in enumerate(source, start=1):
            location = f"{path.name}:{count}"
            try:
                text = raw.decode("utf-8-sig" if count == 1 else "utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{location}: invalid UTF-8") from exc
            parts = text.split()
            if not parts:
                raise ValueError(f"{location}: blank row")
            if labeled and len(parts) != 4:
                raise ValueError(f"{location}: expected four fields (x y z label)")
            if len(parts) < 3:
                raise ValueError(f"{location}: expected at least three fields (x y z)")
            try:
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
            except ValueError as exc:
                raise ValueError(f"{location}: expected numeric XYZ fields") from exc
            if not (isfinite(x) and isfinite(y) and isfinite(z)):
                raise ValueError(f"{location}: XYZ must be finite")
            label = None
            if labeled:
                try:
                    label = int(parts[3])
                except ValueError as exc:
                    raise ValueError(f"{location}: expected an integer label") from exc
                if label not in range(6):
                    raise ValueError(
                        f"{location}: unknown label {label} (expected 0..5)"
                    )
                if (label == 0) != is_missing(z):
                    raise ValueError(
                        f"{location}: label 0 must match missing height -9999.99"
                    )
            yield (x, y, z), label
    if not count:
        raise ValueError(f"{path.name}: empty input")


def read_points(path: str | Path) -> list[Point]:
    """Read only XYZ. Some historic inputs already contain a fourth column."""
    return [point for point, _ in _rows(Path(path), labeled=False)]


def read_labeled(path: str | Path) -> tuple[list[Point], list[int]]:
    """Read the four-column interchange format in file order."""
    points: list[Point] = []
    labels: list[int] = []
    for point, label in _rows(Path(path), labeled=True):
        assert label is not None
        points.append(point)
        labels.append(label)
    return points, labels


def write_labeled(
    stream: TextIO, points: Sequence[Point], labels: Sequence[int]
) -> None:
    """Preserve legacy float text, input order and two trailing spaces."""
    if len(points) != len(labels):
        raise ValueError("points and labels must have the same length")
    stream.writelines(
        f"{x} {y} {z} {label}  \n"
        for (x, y, z), label in zip(points, labels, strict=True)
    )


@contextmanager
def output_path(
    source: Path, destination: Path, *, force: bool = False
) -> Iterator[Path]:
    """Stage beside the target so failed processing cannot truncate a prior result."""
    if not source.is_file():
        raise ValueError(f"input is not a regular file: {source}")
    if source.resolve() == destination.resolve() or (
        destination.exists() and source.samefile(destination)
    ):
        raise ValueError("input and output must be different files")
    if destination.is_symlink():
        raise ValueError("refusing to replace an output symlink")
    if destination.exists():
        if not destination.is_file():
            raise ValueError(f"output is not a regular file: {destination}")
        if not force:
            raise ValueError(
                f"output already exists: {destination} (use --force to replace it)"
            )
    if not destination.parent.is_dir():
        raise ValueError(f"output directory does not exist: {destination.parent}")

    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".pointcloud-"
    ) as staging:
        staged = Path(staging) / destination.name
        yield staged
        if not staged.is_file() or staged.stat().st_size == 0:
            raise ValueError("no output produced")
        if force:
            os.replace(staged, destination)
        else:
            # Link is atomic and, unlike replace(), never wins a race by overwriting.
            os.link(staged, destination)
