"""Inspect the synthetic district or export a reproducible, labeled grid."""

import argparse
from pathlib import Path

from pointcloud.io import output_path, write_labeled

from .scene import district, scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="new labeled city grid (.txt)")
    args = parser.parse_args()
    points = district()
    models = scene(points, 73)["variants"]
    for name, model in models.items():
        labels = model["labels"]
        full = len(model["full"]["triangles"]) // 3
        reduced = len(model["reduced"]["triangles"]) // 3
        print(
            f"{name:>12} | {labels.count(1)} ground | {labels.count(3)} building | "
            f"{labels.count(0):2} missing | {full} faces ({reduced} reduced)"
        )
    if args.export:
        if args.export.suffix.lower() != ".txt":
            parser.error("choose a new .txt file")
        try:
            with output_path(Path(__file__), args.export) as dest:
                with dest.open("w", encoding="utf-8") as stream:
                    write_labeled(stream, points, models["city"]["labels"])
        except (OSError, ValueError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
