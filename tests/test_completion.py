"""Synthetic checks for optional completion, independent of classification."""

import math
import sys
import unittest

from pointcloud.completion import complete_missing

MISSING = -9999.99


class CompletionTests(unittest.TestCase):
    def test_negative_grid_corner_includes_diagonal_and_keeps_inputs(self):
        points = [(-2, -1, 3), (-2, -2, MISSING), (-1, -2, 5), (-1, -1, 7)]
        labels = [1, 0, 1, 1]
        original = points.copy(), labels.copy()
        filled, classes = complete_missing(points, labels)
        self.assertEqual(filled, [points[0], (-2, -2, 5.0), points[2], points[3]])
        self.assertEqual(classes, [1, 1, 1, 1])
        self.assertIsNot(filled, points)
        self.assertIsNot(classes, labels)
        self.assertEqual((points, labels), original)

    def test_only_the_majority_votes_contribute_to_the_mean(self):
        points = [
            (0, 0, MISSING),
            (-1, 0, 10),
            (1, -1, 11),
            (0, 1, 15),
            (1, 0, -50),
            (0, -1, -80),
        ]
        for winner, other in ((1, 3), (3, 1)):
            with self.subTest(winner=winner):
                labels = [0, winner, winner, winner, other, other]
                filled, classes = complete_missing(points, labels)
                self.assertEqual(filled, [(0, 0, 12.0), *points[1:]])
                self.assertEqual(classes, [winner, *labels[1:]])
                self.assertEqual(
                    complete_missing(points, labels, min_neighbors=4), (points, labels)
                )

    def test_default_requires_three_winning_votes(self):
        points = [(0, 0, MISSING), (-1, 0, 2), (1, 0, 3), (0, 1, 30)]
        labels = [0, 1, 1, 3]
        self.assertEqual(complete_missing(points, labels), (points, labels))
        filled, classes = complete_missing(points, labels, min_neighbors=2)
        self.assertEqual(filled[0], (0, 0, 2.5))
        self.assertEqual(classes[0], 1)

    def test_tie_with_enough_votes_on_both_sides_stays_missing(self):
        points = [(0, 0, MISSING), (0, -1, 2), (0, 1, 8)]
        labels = [0, 3, 1]
        self.assertEqual(
            complete_missing(points, labels, min_neighbors=1), (points, labels)
        )

    def test_eight_neighbors_and_maximum_threshold(self):
        ring = [(x, y, x + y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]
        points = [(0, 0, MISSING), *ring]
        filled, classes = complete_missing(points, [0] + [3] * 8, min_neighbors=8)
        self.assertEqual(filled, [(0, 0, 0.0), *ring])
        self.assertEqual(classes, [3] * 9)

    def test_empty_all_missing_and_isolated(self):
        self.assertEqual(complete_missing((), ()), ([], []))
        points = [(x, y, MISSING) for x in range(3) for y in range(3)]
        labels = [0] * len(points)
        self.assertEqual(complete_missing(points, labels), (points, labels))
        points = [(0, 0, MISSING), (-2, 0, 8), (0, 2, 4), (3, -1, 6)]
        labels = [0, 1, 1, 1]
        self.assertEqual(
            complete_missing(points, labels, min_neighbors=1), (points, labels)
        )

    def test_only_original_neighbors_vote_in_any_input_order(self):
        rows = [((0, 0, 4), 3), ((1, 0, MISSING), 0), ((2, 0, MISSING), 0)]
        expected = [((0, 0, 4), 3), ((1, 0, 4.0), 3), ((2, 0, MISSING), 0)]
        for order in ((0, 1, 2), (2, 1, 0), (1, 0, 2)):
            with self.subTest(order=order):
                points, labels = zip(*(rows[i] for i in order))
                result = complete_missing(points, labels, min_neighbors=1)
                self.assertEqual(list(zip(*result)), [expected[i] for i in order])

    def test_finite_mean_despite_overflowing_sum(self):
        high = sys.float_info.max
        points = [(0, 0, MISSING), (1, 0, high), (0, 1, high), (1, 1, high)]
        filled, classes = complete_missing(points, [0, 1, 1, 1])
        self.assertEqual(filled[0], (0, 0, high))
        self.assertEqual(classes[0], 1)

    def test_mean_in_sentinel_band_preserves_original_missing_height(self):
        points = [(0, 0, MISSING + 0.0005), (1, 0, MISSING - 1), (0, 1, MISSING + 1)]
        labels = [0, 3, 3]
        self.assertEqual(
            complete_missing(points, labels, min_neighbors=2), (points, labels)
        )

    def test_large_float_coordinates_do_not_duplicate_votes(self):
        x = float(2**53)
        points = [(x, 0, MISSING), (x, 1, 7.0)]
        labels = [0, 1]
        self.assertEqual(
            complete_missing(points, labels, min_neighbors=2), (points, labels)
        )


class ValidationTests(unittest.TestCase):
    def test_invalid_thresholds(self):
        for value in (0, -1, 9, 3.0, True, False, "3", None):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "min_neighbors"),
            ):
                complete_missing([], [], min_neighbors=value)

    def test_invalid_containers_and_lengths(self):
        for points, labels in ((None, []), ([], ""), ([], iter(()))):
            with (
                self.subTest(points=points, labels=labels),
                self.assertRaises(TypeError),
            ):
                complete_missing(points, labels)
        with self.assertRaisesRegex(ValueError, "length"):
            complete_missing([(0, 0, 1)], [])

    def test_invalid_point_data(self):
        for point in ((0, 1), (0, 1, 2, 3), None, (True, 0, 1), (0, 0, "1")):
            with self.subTest(point=point), self.assertRaises(ValueError):
                complete_missing([point], [1])
        for bad in (math.nan, math.inf, -math.inf, 10**400):
            for axis in range(3):
                point = [0, 0, 1]
                point[axis] = bad
                with (
                    self.subTest(axis=axis, bad=bad),
                    self.assertRaisesRegex(ValueError, "finite"),
                ):
                    complete_missing([tuple(point)], [1])

    def test_fractional_or_duplicate_coordinates(self):
        for point in ((-0.5, 1, 1), (0, 0.2, 1)):
            with (
                self.subTest(point=point),
                self.assertRaisesRegex(ValueError, "integer"),
            ):
                complete_missing([point], [1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            complete_missing([(0.0, -1.0, MISSING), (0, -1, 5)], [0, 3])

    def test_invalid_labels(self):
        for label in (-1, 2, 4, 5, True, 1.0, "3", None):
            with (
                self.subTest(label=label),
                self.assertRaisesRegex(ValueError, "labels"),
            ):
                complete_missing([(0, 0, 3)], [label])

    def test_sentinel_tolerance_and_label_must_agree_both_ways(self):
        for sign in (-1, 1):
            inside = MISSING + sign * 0.0009
            outside = MISSING + sign * 0.0011
            points = [(0, 0, inside), (1, 0, outside)]
            self.assertEqual(complete_missing(points, [0, 1]), (points, [0, 1]))
            for labels in ([0, 0], [1, 1], [3, 1]):
                with (
                    self.subTest(sign=sign, labels=labels),
                    self.assertRaisesRegex(ValueError, "sentinel"),
                ):
                    complete_missing(points, labels)


if __name__ == "__main__":
    unittest.main()
