"""Unit checks for grid lookup and signed geometry."""

import math
import unittest

from pointcloud.spatial import GridIndex, relative_height, signed_angle


class GridIndexTests(unittest.TestCase):
    def test_truncate_toward_zero_and_preserve_neighbor_order(self):
        points = (
            (1.8, -0.2, 0),
            (0.1, -1.9, 0),
            (-0.7, -0.8, 0),
            (-0.3, 1.7, -9999.99),
            (-1.2, 0.2, 0),
        )
        grid = GridIndex(points)
        self.assertEqual(grid.neighbors(points[2]), (0, 4, 3, 1))
        self.assertEqual(grid.neighbors(points[0]), (None, 2, None, None))

    def test_separate_indexes_can_be_interleaved(self):
        center = (0, 0, 0)
        horizontal = GridIndex([center, (1, 0, 2)])
        vertical = GridIndex([(0, -1, 5), center])
        self.assertEqual(horizontal.neighbors(center), (1, None, None, None))
        self.assertEqual(vertical.neighbors(center), (None, None, None, 0))
        self.assertEqual(horizontal.neighbors(center), (1, None, None, None))

    def test_report_both_positions_for_colliding_cells(self):
        with self.assertRaisesRegex(ValueError, r"\(0, -1\).*1 and 3"):
            GridIndex([(-0.4, -1.8, 2), (1, 1, 0), (0.9, -1.1, -9999.99)])


class GeometryTests(unittest.TestCase):
    def test_height_is_first_minus_second(self):
        a, b = (0, 0, -0.5), (1, 0, 2.25)
        self.assertEqual(relative_height(a, b), -2.75)
        self.assertEqual(relative_height(b, a), 2.75)

    def test_signed_angle_uses_both_horizontal_coordinates(self):
        center = (0, 0, 1)
        a, b = (0.3, 0.4, 1.5), (-1, 0, 1)
        self.assertAlmostEqual(signed_angle(a, center, b), -45)
        self.assertAlmostEqual(signed_angle(b, center, a), 45)

    def test_atan2_preserves_right_and_obtuse_angles(self):
        center = (0, 0, 0)
        self.assertAlmostEqual(signed_angle((1, 0, 1), center, (-1, 0, -1)), -90)
        obtuse = signed_angle((1, 0, 2), center, (-1, 0, -2))
        self.assertAlmostEqual(obtuse, -126.86989764584402)

    def test_absent_points_and_short_distances_return_zero(self):
        a, center, b = (1, 0, 1), (0, 0, 0), (-1, 0, 0)
        tiny = (math.nextafter(1e-12, 0.0), 0, 1)
        for triple in (
            (None, center, b),
            (a, None, b),
            (a, center, None),
            (tiny, center, b),
            (a, center, tiny),
        ):
            with self.subTest(triple=triple):
                self.assertEqual(signed_angle(*triple), 0)
        self.assertAlmostEqual(signed_angle((1e-12, 0, 1e-12), center, b), -45)
