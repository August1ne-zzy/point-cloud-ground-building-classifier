"""Geometry and input contracts for the unit-grid mesher."""

import math
import unittest

from pointcloud.reduction import Mesh, build_mesh


def flat(size, height=0):
    return [(x, y, height) for y in range(size) for x in range(size)]


def footprint(samples):
    """Count complete cells and collect their exposed CCW sides in source XYZ."""
    cells = {
        (x, y)
        for x, y in samples
        if {(x + 1, y), (x, y + 1), (x + 1, y + 1)} <= samples.keys()
    }
    boundary = set()
    for x, y in cells:
        sw, se = samples[x, y], samples[x + 1, y]
        nw, ne = samples[x, y + 1], samples[x + 1, y + 1]
        if (x, y - 1) not in cells:
            boundary.add((sw, se))
        if (x + 1, y) not in cells:
            boundary.add((se, ne))
        if (x, y + 1) not in cells:
            boundary.add((ne, nw))
        if (x - 1, y) not in cells:
            boundary.add((nw, sw))
    return len(cells), boundary


def transition_faces(mesh):
    """Preserve the exact triangles spanning a label or height change."""
    return {
        tuple(mesh.vertices[i] for i in face)
        for face in mesh.faces
        if len({(mesh.labels[i], mesh.vertices[i][2]) for i in face}) > 1
    }


class ReductionTests(unittest.TestCase):
    def check_pair(self, points, labels):
        full = build_mesh(points, labels)
        reduced = build_mesh(points, labels, reduce=True)
        samples = {p[:2]: p for p, label in zip(points, labels) if label in (1, 3)}
        source = dict(zip(points, labels))
        area, boundary = footprint(samples)
        self.assertEqual(len(full.faces), 2 * area)

        for mesh in (full, reduced):
            self.assertIsInstance(mesh, Mesh)
            self.assertEqual(len(mesh.labels), len(mesh.vertices))
            self.assertEqual(len(set(mesh.vertices)), len(mesh.vertices))
            self.assertEqual(mesh.labels, [source[p] for p in mesh.vertices])
            self.assertLessEqual(set(mesh.labels), {1, 3})
            used = {i for face in mesh.faces for i in face}
            self.assertEqual(used, set(range(len(mesh.vertices))))

            twice_area = 0
            directed = set()
            for face in mesh.faces:
                a, b, c = (mesh.vertices[i] for i in face)
                normal_z = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                self.assertGreater(normal_z, 0)
                twice_area += normal_z
                for edge in ((a, b), (b, c), (c, a)):
                    self.assertNotIn(edge, directed)
                    directed.add(edge)
            self.assertEqual(twice_area, 2 * area)
            # Internal edges must pair exactly, including at patch joins.
            exposed = {(a, b) for a, b in directed if (b, a) not in directed}
            self.assertEqual(exposed, boundary)

        self.assertEqual(transition_faces(full), transition_faces(reduced))
        self.assertLessEqual(set(reduced.vertices), set(full.vertices))
        removed = set(full.vertices) - set(reduced.vertices)
        self.assertEqual(len(full.faces) - len(reduced.faces), 2 * len(removed))
        for x, y, z in removed:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    self.assertEqual(source[x + dx, y + dy, z], source[x, y, z])
        return full, reduced

    def test_large_flat_grid(self):
        points = flat(129, -2.5)
        full, reduced = self.check_pair(points, [1] * len(points))
        self.assertEqual((len(full.vertices), len(full.faces)), (16641, 32768))
        self.assertEqual((len(reduced.vertices), len(reduced.faces)), (12545, 24576))

    def test_roof_on_ground(self):
        points = [
            (x, y, 10 if 2 <= x <= 4 and 2 <= y <= 4 else 0) for x, y, _ in flat(7)
        ]
        labels = [3 if z else 1 for x, y, z in points]
        full, reduced = self.check_pair(points, labels)
        self.assertEqual(set(full.vertices) - set(reduced.vertices), {(3, 3, 10)})
        self.assertEqual((len(full.faces), len(reduced.faces)), (72, 70))

    def test_slope_and_diagonal(self):
        points = [(x, y, x - 2.5 * y) for x, y, _ in flat(8)]
        full, reduced = self.check_pair(points, [1] * len(points))
        self.assertEqual(full, reduced)
        first = [tuple(full.vertices[i][:2] for i in f) for f in full.faces[:2]]
        self.assertEqual(first, [((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))])

    def test_every_patch_sample_must_match_exactly(self):
        for i in range(9):
            with self.subTest(changed=i):
                points = flat(3, 1.0)
                labels = [1] * 9
                labels[i] = 3
                full, reduced = self.check_pair(points, labels)
                self.assertEqual(full, reduced)
                points[i] = (*points[i][:2], math.nextafter(1.0, 2.0))
                full, reduced = self.check_pair(points, [3] * 9)
                self.assertEqual(full, reduced)

    def test_hole_and_notched_edge(self):
        points = flat(9)
        labels = [0 if (x, y) in {(4, 4), (0, 1)} else 1 for x, y, _ in points]
        full, reduced = self.check_pair(points, labels)
        self.assertEqual(len(full.faces), 2 * (64 - 4 - 2))
        valid = [p for p, label in zip(points, labels) if label]
        self.assertEqual((full, reduced), self.check_pair(valid, [1] * len(valid)))

    def test_staggered_patches_and_permutation(self):
        # The two candidates at (0, 1) and (1, 0) share one cell.
        points = flat(4)[1:]
        labels = [1] * len(points)
        before = points.copy(), labels.copy()
        full, reduced = self.check_pair(points, labels)
        self.assertEqual((points, labels), before)
        self.assertEqual(len(full.faces) - len(reduced.faces), 2)
        self.assertEqual((full, reduced), self.check_pair(points[::-1], labels[::-1]))

    def test_sparse_negative_coordinates_and_isolated_samples(self):
        points = [
            (float(x + offset), float(y - 5), z)
            for offset in (-(10**9), 10**9)
            for x, y, z in flat(3)
        ] + [(1, 1, 3)]
        labels = [1] * 9 + [3] * 10
        full, reduced = self.check_pair(points, labels)
        self.assertEqual((len(full.vertices), len(full.faces)), (18, 16))
        self.assertEqual((len(reduced.vertices), len(reduced.faces)), (16, 12))
        self.assertEqual((full, reduced), self.check_pair(points[::-1], labels[::-1]))

    def test_class_boundary_and_step_within_one_class(self):
        points = [(x, y, -2 if x < 3 else 6) for x, y, _ in flat(10)]
        labels = [1 if y < 6 else 3 for x, y, z in points]
        full, reduced = self.check_pair(points, labels)
        self.assertLess(len(reduced.faces), len(full.faces))
        for x, y, _ in set(full.vertices) - set(reduced.vertices):
            self.assertNotIn(x, (2, 3))
            self.assertNotIn(y, (5, 6))

    def test_excluded_labels_do_not_fill_a_hole(self):
        points = flat(5)
        for excluded in (0, 2, 4, 5):
            with self.subTest(label=excluded):
                labels = [1] * len(points)
                labels[12] = excluded
                full, reduced = self.check_pair(points, labels)
                self.assertEqual(len(full.faces), 24)
                self.assertNotIn((2, 2, 0), reduced.vertices)

    def test_no_complete_unit_square(self):
        cases = (
            ([], []),
            (flat(2)[:3], [1] * 3),
            (flat(2), [1, 0, 3, 3]),
            (flat(2), [0] * 4),
            ([(2 * x, 2 * y, z) for x, y, z in flat(2)], [3] * 4),
        )
        for points, labels in cases:
            for reduce in (False, True):
                with (
                    self.subTest(points=points, labels=labels, reduce=reduce),
                    self.assertRaisesRegex(ValueError, "no complete unit cells"),
                ):
                    build_mesh(points, labels, reduce=reduce)

    def test_bad_records_rejected_even_when_excluded(self):
        invalid = (
            (0.5, 2, 0),
            (2, -1.5, 0),
            (math.inf, 2, 0),
            (2, math.nan, 0),
            (2, 2, -math.inf),
            (2, 2, math.nan),
            (2, 2, "0"),
            (True, 2, 0),
            (2, 2),
            (2, 2, 0, 1),
        )
        for point in invalid:
            with (
                self.subTest(point=point),
                self.assertRaisesRegex(ValueError, "point 4"),
            ):
                build_mesh([*flat(2), point], [1, 1, 1, 1, 0])
        for first, last in ((1, 0), (0, 3), (1, 1)):
            with self.assertRaisesRegex(ValueError, "duplicate XY"):
                build_mesh([*flat(2), (0.0, 0.0, 15)], [first, 1, 1, 1, last])

    def test_missing_height_cannot_form_a_surface(self):
        points = flat(2)
        points[0] = (0, 0, -9999.99)
        with self.assertRaisesRegex(ValueError, "missing height"):
            build_mesh(points, [1, 1, 1, 3])

    def test_bad_labels_and_option(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            build_mesh(flat(2), [1] * 3)
        for label in (True, 3.0, "3", None, -1, 6):
            with (
                self.subTest(label=label),
                self.assertRaisesRegex(ValueError, "label 3"),
            ):
                build_mesh(flat(2), [1, 1, 1, label])
        with self.assertRaisesRegex(TypeError, "boolean"):
            build_mesh(flat(2), [1] * 4, reduce="False")


if __name__ == "__main__":
    unittest.main()
