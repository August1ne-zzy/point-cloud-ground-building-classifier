"""Standalone VRML97 export and optional orthographic preview of a height mesh.

This AI-assisted reconstruction is independent of the original coursework.
"""

from __future__ import annotations

import math
from itertools import chain
from typing import TYPE_CHECKING

from .spatial import Point, finite_xyz

if TYPE_CHECKING:
    from pathlib import Path
    from typing import TextIO

    from .reduction import Mesh

_Face = tuple[int, int, int]

# One material per face class, shared by the scene and the preview.
_PALETTE = (
    ("Ground", (0.29, 0.65, 0.58)),
    ("Building", (1.00, 0.61, 0.26)),
    ("Mixed edge", (0.77, 0.36, 0.23)),
)
_YAW = math.radians(34)
_PITCH = math.radians(36)
_SUN = (-0.36, -0.48, 0.80)  # Unit vector towards the light, in source XYZ.
_PREVIEW_LIMIT = 100_000


def _offset(point: Point, origin: Point) -> Point:
    # An int minus a float can lose a one-cell difference at a large
    # translation. Both horizontal components are exact integers by contract.
    x, y, z = point
    x0, y0, z0 = origin
    if type(z) is not type(z0) and z == int(z) and z0 == int(z0):
        z, z0 = int(z), int(z0)
    return int(x) - int(x0), int(y) - int(y0), z - z0


def _check_mesh(mesh: Mesh) -> tuple[Point, Point]:
    """Validate before writing the first byte. Return lower corner and spans."""
    vertices = mesh.vertices
    if not vertices or not mesh.faces:
        raise ValueError("model requires vertices and at least one triangle")
    if len(mesh.labels) != len(vertices):
        raise ValueError("expected one label per vertex")

    seen = set()
    for i, point in enumerate(vertices):
        if not finite_xyz(point):
            raise ValueError(f"vertex {i} must contain three finite coordinates")
        x, y, _ = point
        if int(x) != x or int(y) != y or (x, y) in seen:
            raise ValueError(f"vertex {i} must have a unique integer XY position")
        seen.add((x, y))
        if type(mesh.labels[i]) is not int or mesh.labels[i] not in (1, 3):
            raise ValueError(f"vertex {i} must have label 1 or 3")
    del seen

    low = tuple(min(p[k] for p in vertices) for k in range(3))
    high = tuple(max(p[k] for p in vertices) for k in range(3))
    span = _offset(high, low)
    # SFVec3f stores single-precision floats. Protect unit XY spacing and
    # leave room for the camera outside the model's bounding sphere.
    if max(span[:2]) > 2**24 or span[2] > 1e38:
        raise ValueError(
            "local extent too large for VRML coordinates; use a smaller tile"
        )

    for i, face in enumerate(mesh.faces):
        if (
            not isinstance(face, (list, tuple))
            or len(face) != 3
            or any(type(j) is not int or not 0 <= j < len(vertices) for j in face)
        ):
            raise ValueError(f"face {i} must reference three valid vertex indices")
        a, b, c = (vertices[j] for j in face)
        u, v = _offset(b, a), _offset(c, a)
        if u[0] * v[1] <= u[1] * v[0]:
            raise ValueError(
                f"face {i} must be counterclockwise and nondegenerate in XY"
            )
    return low, span


def _color(mesh: Mesh, face: _Face) -> int:
    a, b, c = face
    label = mesh.labels[a]
    if label == mesh.labels[b] == mesh.labels[c]:
        return 0 if label == 1 else 1
    return 2


def _normal(mesh: Mesh, face: _Face) -> Point:
    a, b, c = (mesh.vertices[i] for i in face)
    u, v = _offset(b, a), _offset(c, a)
    x = u[1] * v[2] - u[2] * v[1]
    y = u[2] * v[0] - u[0] * v[2]
    z = u[0] * v[1] - u[1] * v[0]
    length = math.hypot(x, y, z)
    return x / length, y / length, z / length


def _numbers(*values: float) -> str:
    return " ".join(format(v, ".9g") for v in values)


def _views(span: Point) -> str:
    """Fit the bounding sphere within a 45 degree vertical field of view."""
    x, y, z = span[0] / 2, span[2] / 2, -span[1] / 2
    distance = 1.5 * math.hypot(*span)
    horizontal = distance * math.cos(_PITCH)
    eye = _numbers(
        x + horizontal * math.sin(_YAW),
        y + distance * math.sin(_PITCH),
        z + horizontal * math.cos(_YAW),
    )
    # Compose yaw about +Y with downward pitch about local X. VRML uses
    # axis-angle, so normalize the vector part of the product quaternion.
    a, b = _YAW / 2, _PITCH / 2
    axis = (
        -math.cos(a) * math.sin(b),
        math.sin(a) * math.cos(b),
        math.sin(a) * math.sin(b),
    )
    angle = 2 * math.acos(math.cos(a) * math.cos(b))
    rotation = _numbers(*(v / math.sin(angle / 2) for v in axis), angle)
    return f"""Viewpoint {{
  description "Oblique (source +Z up)"
  position {eye}
  orientation {rotation}
}}
Viewpoint {{
  description "Plan (source +X right, +Y up)"
  position {_numbers(x, y + distance, z)}
  orientation 1 0 0 -1.57079633
}}
"""


def write_vrml(mesh: Mesh, stream: TextIO) -> None:
    """Stream a self-contained VRML 2.0 scene. The caller owns the text stream."""
    origin, span = _check_mesh(mesh)
    write = stream.write
    write("#VRML V2.0 utf8\n")
    write(f"# Source origin XYZ: {origin[0]} {origin[1]} {origin[2]}\n")
    write("# Local XYZ = (X - X0, Z - Z0, Y0 - Y); source +Z is elevation.\n")
    write("# Materials: Ground, Building, MixedEdge (ground/building transition).\n")
    write('WorldInfo { title "Classified elevation mesh" }\n')
    write("Background { skyColor [ 0.96 0.97 0.98 ] }\n")
    write('NavigationInfo { type [ "EXAMINE" "ANY" ] headlight FALSE }\n')
    sx, sy, sz = _SUN
    write(
        f"DirectionalLight {{ direction {_numbers(-sx, -sz, sy)} "
        "intensity 0.7 ambientIntensity 1 }\n"
    )
    write(_views(span))

    # Some importers attach per-face colors and normals to points. Use
    # material groups and derive flat normals from the winding instead.
    # Three bounded passes avoid storing a second copy of the face list.
    defined = False
    for index, (name, rgb) in enumerate(_PALETTE):
        faces = (f for f in mesh.faces if _color(mesh, f) == index)
        first = next(faces, None)
        if first is None:
            continue
        group = name.title().replace(" ", "")
        write(f"DEF {group} Shape {{\n")
        write("  appearance Appearance { material Material {\n")
        write(f"    diffuseColor {_numbers(*rgb)}\n    ambientIntensity 0.45\n")
        write("  } }\n  geometry IndexedFaceSet {\n")
        write("    ccw TRUE\n    solid FALSE\n    creaseAngle 0\n")
        if not defined:
            write("    coord DEF MeshVertices Coordinate { point [\n")
            for point in mesh.vertices:
                x, y, z = _offset(point, origin)
                write(f"      {_numbers(x, z, -y)}\n")
            write("    ] }\n")
            defined = True
        else:
            write("    coord USE MeshVertices\n")
        write("    coordIndex [\n")
        for a, b, c in chain((first,), faces):
            write(f"      {a} {b} {c} -1\n")
        write("    ]\n  }\n}\n")


def _project(x: float, y: float, z: float) -> Point:
    """Return screen X, screen Y and horizontal depth towards the viewer."""
    right = x * math.cos(_YAW) + y * math.sin(_YAW)
    depth = x * math.sin(_YAW) - y * math.cos(_YAW)
    return right, z * math.cos(_PITCH) - depth * math.sin(_PITCH), depth


def _draw_surface(ax, mesh: Mesh, origin: Point) -> None:
    from matplotlib.collections import PolyCollection

    projected = [_project(*_offset(p, origin)) for p in mesh.vertices]
    # A height field has one Z per XY. Use plan distance for painter order
    # so a tall roof behind a lower slope doesn't jump in front of it.
    order = sorted(mesh.faces, key=lambda face: sum(projected[i][2] for i in face))
    triangles, colors = [], []
    for face in order:
        triangles.append([projected[i][:2] for i in face])
        _, rgb = _PALETTE[_color(mesh, face)]
        cosine = sum(n * s for n, s in zip(_normal(mesh, face), _SUN))
        light = 0.49 + 0.63 * max(0.0, cosine)
        colors.append(tuple(min(1.0, channel * light) for channel in rgb))
    ax.add_collection(
        PolyCollection(triangles, facecolors=colors, edgecolors="face", linewidths=0.35)
    )
    ax.set_aspect("equal")
    ax.margins(0.025)
    ax.autoscale_view()
    ax.set_axis_off()


def _annotate(fig, mesh: Mesh, span: Point) -> None:
    from matplotlib.patches import FancyArrowPatch, Rectangle

    ink, muted = "#183349", "#506679"
    fig.text(0.045, 0.91, "Elevation mesh", color=ink, fontsize=21, weight="bold")
    fig.text(
        0.046,
        0.872,
        f"{len(mesh.vertices):,} vertices    /    {len(mesh.faces):,} triangles",
        color=muted,
        fontsize=11,
    )
    for x, (name, rgb) in zip((0.61, 0.73, 0.85), _PALETTE):
        fig.add_artist(Rectangle((x, 0.907), 0.014, 0.021, color=rgb))
        fig.text(x + 0.021, 0.91, name, fontsize=11, color=ink)

    # Draw the same projected basis as the surface, correcting for the
    # figure's 3:2 aspect ratio. Axis names refer to the input coordinates.
    for i, label in enumerate(("+X", "+Y", "+Z")):
        dx, dy, _ = _project(i == 0, i == 1, i == 2)
        x, y = 0.092, 0.085
        fig.add_artist(
            FancyArrowPatch(
                (x, y),
                (x + 0.043 * dx, y + 0.0645 * dy),
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.4,
                color=ink,
            )
        )
        fig.text(
            x + 0.057 * dx,
            y + 0.0855 * dy,
            label,
            ha="center",
            va="center",
            color=ink,
            fontsize=10,
            weight="bold",
        )
    fig.text(
        0.19, 0.061, "Orthographic    /    Equal axis scales", fontsize=11, color=muted
    )
    fig.text(
        0.955,
        0.061,
        f"X span {span[0]:g}    Y span {span[1]:g}    Z span {span[2]:g}",
        ha="right",
        color=ink,
        fontsize=11,
    )


def render_preview(mesh: Mesh, path: Path) -> None:
    """Render a PNG without importing pyplot or changing the global backend."""
    if path.suffix.lower() != ".png":
        raise ValueError("preview path must end in .png")
    if max(len(mesh.vertices), len(mesh.faces)) > _PREVIEW_LIMIT:
        raise ValueError(
            f"preview limited to {_PREVIEW_LIMIT:,} vertices and triangles each; "
            "reduce the mesh, choose a smaller tile or export VRML only"
        )
    origin, span = _check_mesh(mesh)
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ImportError(
            "PNG preview requires the optional Matplotlib dependency"
        ) from exc

    fig = Figure(figsize=(12, 8), dpi=140, facecolor="#f7f9fb")
    try:
        canvas = FigureCanvasAgg(fig)
        _draw_surface(fig.add_axes((0.045, 0.135, 0.91, 0.71)), mesh, origin)
        _annotate(fig, mesh, span)
        canvas.print_png(path)
    finally:
        fig.clear()
