"""Check exported geometry and materials, with optional VTK and Agg readback."""

import importlib.util
import io
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

from pointcloud.model import render_preview, write_vrml

_MATERIALS = {
    "Ground": (0.29, 0.65, 0.58),
    "Building": (1.0, 0.61, 0.26),
    "MixedEdge": (0.77, 0.36, 0.23),
}


class Fixture(NamedTuple):
    vertices: list
    labels: list
    faces: list


def _strip():
    # Two adjacent cells, with one all-ground and one all-building triangle.
    return Fixture(
        [
            (10**12 + i % 3, -(10**12) + i // 3, -11 + z)
            for i, z in enumerate([0, 0, 2.25, 0, 1.75, 2.5])
        ],
        [1, 1, 3, 1, 3, 3],
        [(0, 1, 3), (1, 4, 3), (1, 2, 4), (2, 5, 4)],
    )


def _town():
    """A generated 56 x 42 rolling surface with five raised rectangles."""
    vertices, labels, faces = [], [], []
    blocks = [
        (5, 7, 6, 13, 6),
        (17, 14, 8, 8, 13),
        (28, 5, 11, 7, 4),
        (38, 26, 10, 8, 9),
        (11, 29, 15, 6, 5),
    ]
    for y in range(42):
        for x in range(56):
            z = 0.085 * y - 0.025 * x + math.sin(x * 0.3) + 0.65 * math.cos(y * 0.4)
            label = 1
            for u, v, w, h, t in blocks:
                if u <= x < u + w and v <= y < v + h:
                    label, z = 3, t + 0.085 * v
            i = len(vertices)
            vertices.append((x - 9123456789, y + 8123456789, z - 11))
            labels.append(label)
            if x and y:
                a = i - 57
                faces.extend([(a, a + 1, i), (a, i, i - 1)])
    return Fixture(vertices, labels, faces)


def _scene(mesh):
    stream = io.StringIO()
    write_vrml(mesh, stream)
    return stream.getvalue()


def _array(scene, name, width=3, cast=float):
    """Parse a VRML numeric field and reject partial tuples."""
    (field,) = re.findall(rf"\b{name}\s*\[([^\]]*)\]", scene)
    values = map(cast, field.replace(",", " ").split())
    return list(zip(*[values] * width, strict=True))


def _expected_groups(mesh):
    groups = {}
    for face in mesh.faces:
        labels = {mesh.labels[i] for i in face}
        name = (
            "Ground" if labels == {1} else "Building" if labels == {3} else "MixedEdge"
        )
        groups.setdefault(name, []).append(face)
    return groups


class VrmlTests(unittest.TestCase):
    def _check_groups(self, scene, mesh):
        expected = _expected_groups(mesh)
        parts = re.split(r"\bDEF\s+(\w+)\s+Shape\s*\{", scene)
        names, shapes = parts[1::2], parts[2::2]
        self.assertCountEqual(names, expected.keys())
        self.assertEqual(scene.count("IndexedFaceSet"), len(expected))
        self.assertEqual(scene.count("Coordinate {"), 1)
        self.assertNotRegex(scene, r"\b(?:color|colorIndex|normal|normalIndex)\b")
        for i, (name, shape) in enumerate(zip(names, shapes, strict=True)):
            self.assertIn("geometry IndexedFaceSet", shape)
            self.assertIn("ccw TRUE", shape)
            self.assertIn("solid FALSE", shape)
            self.assertRegex(shape, r"\bcreaseAngle\s+0\s")
            if i == 0:
                self.assertIn("coord DEF MeshVertices Coordinate", shape)
            else:
                self.assertIn("coord USE MeshVertices", shape)
            self.assertIn("material Material", shape)
            rgb = re.search(r"diffuseColor (.*)", shape)[1]
            self.assertEqual(tuple(map(float, rgb.split())), _MATERIALS[name])
            self.assertEqual(
                _array(shape, "coordIndex", 4, int),
                [(*f, -1) for f in expected[name]],
            )

    def test_indexed_geometry_and_palette(self):
        mesh = _strip()
        scene = _scene(mesh)
        self.assertTrue(scene.startswith("#VRML V2.0 utf8\n"))
        self.assertNotRegex(scene, r"\b(Inline|url|Script)\b")
        self._check_groups(scene, mesh)
        self.assertIn("# Source origin XYZ: 1000000000000 -1000000000000 -11\n", scene)
        points = _array(scene, "point")
        self.assertEqual(
            points,
            [
                (0, 0, 0),
                (1, 0, 0),
                (2, 2.25, 0),
                (0, 0, -1),
                (1, 1.75, -1),
                (2, 2.5, -1),
            ],
        )
        # The viewer derives flat normals from these ordered edges. Compare
        # with the analytic plane gradients of the four source triangles.
        slopes = [(0, 0), (1.75, 1.75), (2.25, 1.75), (0.75, 0.25)]
        for (a, b, c), (dx, dy) in zip(mesh.faces, slopes, strict=True):
            u = [v - w for v, w in zip(points[b], points[a])]
            v = [s - t for s, t in zip(points[c], points[a])]
            cross = (
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            )
            self.assertEqual(cross, (-dx, 1, dy))
            n = tuple(q / math.hypot(*cross) for q in cross)
            self.assertAlmostEqual(math.hypot(*n), 1)
            self.assertGreater(n[1], 0)
            for edge in (u, v):
                self.assertAlmostEqual(sum(v * w for v, w in zip(edge, n)), 0)

    def test_skip_empty_materials_and_define_points_before_use(self):
        for labels in ([3] * 6, [1, 3, 1, 3, 1, 3], [1, 3, 3, 3, 3, 3]):
            with self.subTest(labels=labels):
                mesh = _strip()._replace(labels=labels)
                self._check_groups(_scene(mesh), mesh)

    def test_both_views_look_at_center(self):
        scene = _scene(_strip())
        views = re.findall(r"Viewpoint\s*\{([^}]*)\}", scene)
        self.assertEqual(len(views), 2)
        center = (1, 1.25, -0.5)
        for view in views:
            eye = tuple(map(float, re.search(r"position (.*)", view)[1].split()))
            x, y, z, angle = map(float, re.search(r"orientation (.*)", view)[1].split())
            self.assertAlmostEqual(math.hypot(x, y, z), 1)
            # Rodrigues' rotation formula applied to the default viewing ray -Z.
            s, c = math.sin(angle), math.cos(angle)
            ray = (
                -y * s - x * z * (1 - c),
                x * s - y * z * (1 - c),
                -c - z * z * (1 - c),
            )
            distance = math.dist(eye, center)
            self.assertGreater(distance * math.sin(math.pi / 8), math.hypot(*center))
            for start, direction, target in zip(eye, ray, center):
                self.assertAlmostEqual(start + distance * direction, target)

    def test_large_translation_preserves_unit_spacing(self):
        x = 10**18
        mesh = Fixture(
            [(float(x), 0, 1e10), (x + 1, 0, 1e10 + 5), (x, 1, 1e10 - 0.25)],
            [1, 1, 1],
            [(0, 1, 2)],
        )
        self.assertEqual(
            _array(_scene(mesh), "point"), [(0, 0.25, 0), (1, 5.25, 0), (0, 0, -1)]
        )
        mesh.vertices[:] = [(0, 0, float(x)), (1, 0, x + 1), (0, 1, x)]
        self.assertEqual(_array(_scene(mesh), "point")[1], (1, 1, 0))

    def test_separate_patches_stay_disconnected(self):
        vertices = [
            (x + dx, dy, 0)
            for x in (0, 20)
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))
        ]
        faces = [(0, 1, 3), (0, 3, 2), (4, 5, 7), (4, 7, 6)]
        mesh = Fixture(vertices, [1] * 8, faces)
        scene = _scene(mesh)
        self._check_groups(scene, mesh)
        self.assertEqual(_array(scene, "point"), [(x, 0, -y) for x, y, _ in vertices])

    @unittest.skipUnless(importlib.util.find_spec("vtkmodules"), "VTK is optional")
    def test_vtk_uses_materials_and_shared_points(self):
        importlib.import_module("vtkmodules.vtkRenderingOpenGL2")
        from vtkmodules.vtkIOImport import vtkVRMLImporter
        from vtkmodules.vtkRenderingCore import vtkRenderWindow

        mesh = _strip()
        scene = _scene(mesh)
        points = _array(scene, "point")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "strip.wrl"
        path.write_text(scene, encoding="utf-8")
        window = vtkRenderWindow()
        window.OffScreenRenderingOn()
        self.addCleanup(window.Finalize)
        reader = vtkVRMLImporter()
        reader.SetRenderWindow(window)
        reader.SetFileName(str(path))
        reader.Update()
        actors = reader.GetRenderer().GetActors()
        actors.InitTraversal()
        expected = _expected_groups(mesh)
        self.assertEqual(actors.GetNumberOfItems(), len(expected))
        addresses = set()
        for _ in range(actors.GetNumberOfItems()):
            actor = actors.GetNextActor()
            mapper = actor.GetMapper()
            poly = mapper.GetInput()
            self.assertFalse(mapper.GetScalarVisibility())
            self.assertIsNone(poly.GetPointData().GetNormals())
            addresses.add(poly.GetPoints().GetAddressAsString("vtkPoints"))
            self.assertEqual(
                [poly.GetPoint(i) for i in range(poly.GetNumberOfPoints())], points
            )
            rgb = actor.GetProperty().GetDiffuseColor()
            (name,) = (k for k, v in _MATERIALS.items() if math.dist(rgb, v) < 1e-6)
            faces = expected.pop(name)
            self.assertEqual(poly.GetNumberOfCells(), len(faces))
            for i, face in enumerate(faces):
                cell = poly.GetCell(i)
                self.assertEqual(cell.GetNumberOfPoints(), 3)
                self.assertEqual(tuple(cell.GetPointId(j) for j in range(3)), face)
        self.assertEqual(len(addresses), 1)
        self.assertFalse(expected)

    def test_writes_incrementally(self):
        class Sink:
            calls = longest = 0

            def write(self, chunk):
                self.calls += 1
                self.longest = max(self.longest, len(chunk))
                return len(chunk)

        sink = Sink()
        mesh = _town()
        write_vrml(mesh, sink)
        self.assertGreater(sink.calls, len(mesh.faces))
        self.assertLess(sink.longest, 1024)

    def test_invalid_mesh_fails_before_writing(self):
        mesh = _strip()
        variants = [
            mesh._replace(vertices=[]),
            mesh._replace(faces=[]),
            mesh._replace(labels=[1]),
            *(
                mesh._replace(labels=[v] + mesh.labels[1:])
                for v in (0, 2, 4, True, 1.0)
            ),
            *(
                mesh._replace(faces=[mesh.faces[0], f])
                for f in (
                    (-1, 1, 3),
                    (0, 1, 6),
                    (0, 3, 1),
                    (0, 1, 2),
                    (0, 1, 1),
                    (0, 1),
                    (0, 1.0, 3),
                    (False, 1, 3),
                    None,
                )
            ),
            *(
                mesh._replace(vertices=[p] + mesh.vertices[1:])
                for p in (
                    mesh.vertices[1],
                    (0.5, 0, 1),
                    (math.nan, 0, 0),
                    (0, math.inf, 0),
                    (0, 0, -math.inf),
                    (0, 0, 10**400),
                    (0, 0),
                    None,
                    (0, 0, 0),
                    (10**12, -(10**12), 1e39),
                )
            ),
        ]
        for invalid in variants:
            with self.subTest(mesh=invalid):
                stream = io.StringIO()
                with self.assertRaises(ValueError):
                    write_vrml(invalid, stream)
                self.assertEqual(stream.getvalue(), "")


class PreviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)

    def test_budget_and_suffix_checked_before_drawing(self):
        mesh = _strip()
        with self.assertRaisesRegex(ValueError, r"\.png"):
            render_preview(mesh, self.output / "bad.jpg")
        with self.assertRaisesRegex(ValueError, "smaller tile"):
            render_preview(
                mesh._replace(faces=mesh.faces * 25001), self.output / "big.png"
            )
        self.assertFalse(any(self.output.iterdir()))

    def test_no_matplotlib_needed_for_vrml(self):
        modules = {"matplotlib": None, "matplotlib.backends.backend_agg": None}
        with patch.dict(sys.modules, modules):
            self.assertIn("IndexedFaceSet", _scene(_strip()))
            with self.assertRaisesRegex(ImportError, "Matplotlib"):
                render_preview(_strip(), self.output / "missing.png")

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib"), "Matplotlib is optional"
    )
    def test_real_png_contains_lit_surface_and_roofs(self):
        from matplotlib.image import imread

        path = self.output / "town.png"
        render_preview(_town(), path)
        self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        pixels = imread(path)
        h, w = pixels.shape[:2]
        self.assertEqual((w, h), (1680, 1120))
        # Exclude legend and caption. Look for terrain, roof and shaded edge.
        r, g, b = pixels[h // 6 : -h // 6, :, :3].transpose(2, 0, 1)
        self.assertTrue((g > 1.5 * r).any())
        self.assertTrue(((r > 0.9) & (g > 0.4) & (b < 0.4)).any())
        self.assertTrue(((r > 0.3) & (g < 0.4) & (b < 0.3)).any())

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib"), "Matplotlib is optional"
    )
    def test_failed_write_releases_figure(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        with patch.object(
            FigureCanvasAgg, "print_png", autospec=True, side_effect=OSError
        ) as save:
            with self.assertRaises(OSError):
                render_preview(_strip(), self.output / "failed.png")
            self.assertEqual(save.call_args.args[0].figure.axes, [])
