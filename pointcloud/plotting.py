"""Headless, equal-axis plan view. Matplotlib is an optional dependency."""

from collections.abc import Sequence
from math import isfinite
from pathlib import Path

from .spatial import Point

# River, tree and unclassified can occur in historical labeled files.
_STYLES = {
    1: ("Ground", "#208979", "o"),
    3: ("Building", "#e37b27", "s"),
    0: ("Missing", "#344f67", "x"),
    2: ("River", "#377cd2", "D"),
    4: ("Tree", "#66822e", "^"),
    5: ("Unclassified", "#8550a7", "+"),
}


def plot_labels(points: Sequence[Point], labels: Sequence[int], path: Path) -> None:
    """Draw all supplied labels, even for a single point or a zero-width extent."""
    if path.suffix.lower() != ".png":
        raise ValueError("plan view output must end in .png")
    if not points or len(points) != len(labels):
        raise ValueError("expected one label for each point in a nonempty grid")
    groups: dict[int, tuple[list[float], list[float]]] = {k: ([], []) for k in _STYLES}
    for (x, y, _), label in zip(points, labels, strict=True):
        if label not in groups:
            raise ValueError(f"unknown label {label}")
        if not (isfinite(x) and isfinite(y)):
            raise ValueError("plan view needs finite XY coordinates")
        groups[label][0].append(x)
        groups[label][1].append(y)
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator
    except ImportError as exc:
        raise ImportError(
            "plan view requires Matplotlib (install requirements.txt)"
        ) from exc

    ink, muted = "#183349", "#506679"
    fig = Figure(figsize=(12, 8), dpi=140, facecolor="#f7f9fb")
    try:
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_axes((0.10, 0.12, 0.61, 0.69), facecolor="white")
        ax.set_aspect("equal", adjustable="box")
        ax.set_axisbelow(True)
        ax.grid(color="#dfe7ec", linewidth=0.65)
        ax.spines[:].set_color("#c6d4dc")
        ax.tick_params(colors=muted, length=0, pad=8, labelsize=10)
        for axis, title in ((ax.xaxis, "X"), (ax.yaxis, "Y")):
            axis.set_major_locator(MaxNLocator(7, integer=True))
            axis.set_label_text(title, color=ink, size=11, weight="bold")
            axis.labelpad = 8
        ax.ticklabel_format(style="plain", useOffset=False)
        # Scale glyphs without scaling the canvas in proportion to map extent.
        size = min(440, max(0.5, 62_000 / len(points)))
        row = 0
        for label, (name, color, marker) in _STYLES.items():
            xs, ys = groups[label]
            if not xs:
                continue
            cross = marker in ("x", "+")
            ax.scatter(
                xs,
                ys,
                s=size,
                marker=marker,
                color=color,
                linewidths=1.6 if cross else 0,
            )
            top = 0.743 - row * 0.090
            fig.add_artist(
                Line2D(
                    [0.764],
                    [top],
                    transform=fig.transFigure,
                    marker=marker,
                    markersize=10,
                    color=color,
                )
            )
            fig.text(0.785, top, name, color=ink, va="center", fontsize=11)
            fig.text(
                0.959,
                top,
                f"{len(xs):,}",
                color=ink,
                va="center",
                ha="right",
                fontsize=11,
                weight="bold",
            )
            row += 1
        ax.margins(0.085 if len(points) < 100 else 0.025)
        fig.text(
            0.045,
            0.91,
            "Ground and building labels",
            color=ink,
            fontsize=21,
            weight="bold",
        )
        fig.text(
            0.046,
            0.872,
            f"{len(points):,} points    /    Plan view    /    Equal axis scales",
            color=muted,
            fontsize=11,
        )
        fig.text(0.754, 0.812, "CLASS", color=muted, fontsize=9, weight="bold")
        fig.text(
            0.959, 0.812, "POINTS", color=muted, fontsize=9, weight="bold", ha="right"
        )
        canvas.print_png(path)
    finally:
        fig.clear()
