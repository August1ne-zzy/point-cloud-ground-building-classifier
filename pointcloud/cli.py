"""Command-line adapters. Domain code never reads sys.argv or exits."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .classifier import classify
from .io import output_path, read_labeled, read_points, write_labeled

_COMMANDS = {
    "classify": "Label an XYZ grid (0 missing, 1 ground, 3 building)",
    "plot": "Plot a labeled file in plan view (requires Matplotlib)",
    "fill": "Experimentally fill supported missing points in a labeled file",
    "evaluate": "Compare raw predictions with an independent labeled grid",
    "mesh": "Export a labeled unit grid as a VRML 2.0 surface",
    "preview": "Render a 3D view of a labeled unit grid (requires Matplotlib)",
}


def _arguments(
    parser: argparse.ArgumentParser, command: str, mode: str | None = None
) -> None:
    parser.set_defaults(command=command)
    parser.add_argument(
        "input",
        type=Path,
        help="UTF-8 XYZ file" if command == "classify" else "UTF-8 XYZ + label file",
    )
    if command == "evaluate":
        parser.add_argument(
            "reference",
            type=Path,
            help="independent ground truth with identical XYZ (no output file)",
        )
        return
    suffix = {"mesh": ".wrl", "plot": ".png", "preview": ".png"}.get(command)
    parser.set_defaults(suffix=suffix)
    parser.add_argument(
        "output", type=Path, help=f"destination {suffix or 'text'} file"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing result, never the input",
    )
    if command == "classify":
        if mode:
            parser.set_defaults(mode=mode)
        else:
            parser.add_argument(
                "--mode",
                choices=("city", "plain"),
                default="city",
                help="classification rules (default: city)",
            )
    if command == "fill":
        parser.add_argument(
            "--min-neighbors",
            type=int,
            default=3,
            choices=range(1, 9),
            help="minimum votes for the majority class (default: 3)",
        )
    if command in ("mesh", "preview"):
        parser.add_argument(
            "--reduce", action="store_true", help="simplify flat, single-class patches"
        )


def _run(args: argparse.Namespace, dest: Path) -> str:
    if args.command == "classify":
        points = read_points(args.input)
        labels = classify(points, args.mode)
        summary = (
            f"{args.mode}: {len(points)} points, {labels.count(1)} ground, "
            f"{labels.count(3)} building, {labels.count(0)} missing"
        )
    elif args.command == "fill":
        from .completion import complete_missing

        points, labels = read_labeled(args.input)
        missing = labels.count(0)
        points, labels = complete_missing(
            points, labels, min_neighbors=args.min_neighbors
        )
        remaining = labels.count(0)
        summary = f"experimental fill: {missing - remaining} filled, {remaining} still missing"
    elif args.command == "plot":
        from .plotting import plot_labels

        points, labels = read_labeled(args.input)
        plot_labels(points, labels, dest)
        return f"plan view: {len(points)} points"
    elif args.command in ("mesh", "preview"):
        from .model import render_preview, write_vrml
        from .reduction import build_mesh

        points, labels = read_labeled(args.input)
        if any(label not in (0, 1, 3) for label in labels):
            raise ValueError("model input accepts only labels 0, 1 and 3")
        mesh = build_mesh(points, labels, reduce=args.reduce)
        if args.command == "mesh":
            with dest.open("w", encoding="utf-8", newline="\n") as stream:
                write_vrml(mesh, stream)
        else:
            render_preview(mesh, dest)
        return f"{len(mesh.vertices)} vertices, {len(mesh.faces)} faces"
    else:
        raise ValueError(f"unknown command: {args.command}")
    with dest.open("w", encoding="utf-8") as stream:
        write_labeled(stream, points, labels)
    return summary


def main(
    argv: Sequence[str] | None = None,
    *,
    command: str | None = None,
    mode: str | None = None,
) -> int:
    """Run the package CLI, or a single command for a historical script."""
    if command:
        parser = argparse.ArgumentParser(description=_COMMANDS[command])
        _arguments(parser, command, mode)
    else:
        parser = argparse.ArgumentParser(
            prog="python -m pointcloud",
            description="Classify and inspect an elevation grid.",
        )
        commands = parser.add_subparsers(dest="command", required=True)
        for name, description in _COMMANDS.items():
            _arguments(
                commands.add_parser(name, help=description, description=description),
                name,
            )
    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate":
            from .evaluation import evaluate

            if args.input.samefile(args.reference):
                raise ValueError(
                    "supply an independent reference, not the prediction file"
                )
            metrics = evaluate(*read_labeled(args.input), *read_labeled(args.reference))
            print(json.dumps(metrics, indent=2, allow_nan=False))
            return 0
        if args.suffix and args.output.suffix.lower() != args.suffix:
            raise ValueError(f"{args.command} output must end in {args.suffix}")
        with output_path(args.input, args.output, force=args.force) as dest:
            summary = _run(args, dest)
    except (OSError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{summary}\nsaved in: {args.output}")
    return 0
