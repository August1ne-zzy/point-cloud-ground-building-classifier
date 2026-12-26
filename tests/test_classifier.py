"""Regression cases for the two reachable coursework classification paths."""

import contextlib
import io
import math
import subprocess
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path

from pointcloud.classifier import _initialize, classify

ROOT = Path(__file__).resolve().parents[1]


def line(*heights):
    return [(i, 0, z) for i, z in enumerate(heights)]


class SeedTests(unittest.TestCase):
    def test_histogram_edges_rounding_and_ties(self):
        for heights, reference in (
            ((20, -10), -10),
            ((-10, 20, 20), 20),
            ((-10.01, -10.01, 0, 20.01, 20.01), 0),
            ((0.05,), 0),
            ((0.15,), 0.2),
            ((-0.15,), -0.2),
            ((21, 25), -10),
        ):
            with self.subTest(heights=heights):
                self.assertAlmostEqual(_initialize(line(*heights))[1], reference)

    def test_first_input_wins_equal_initial_distances(self):
        # Neither point votes. Both are 31 from the fallback reference of -10.
        self.assertEqual(classify(line(21, -41)), [1, 1])
        self.assertEqual(classify(line(-41, 21)), [1, 3])

    def test_initial_seed_distance_has_a_strict_upper_bound(self):
        self.assertEqual(classify(line(math.nextafter(9990, 0))), [1])
        for z in (9990, -10010, 20000):
            with self.subTest(z=z), self.assertRaisesRegex(ValueError, "initial seed"):
                classify(line(z))

    def test_reseed_is_strictly_within_four_and_skips_missing(self):
        self.assertEqual(classify(line(0, -9999.99, math.nextafter(4, 0))), [1, 0, 1])
        for z in (4, -4, 21):
            with self.subTest(z=z), self.assertRaisesRegex(ValueError, "reseed"):
                classify(line(0, 0, -9999.99, z))

    def test_reseed_uses_original_reference_arithmetic(self):
        # 4.1 - (101 / 10.0 - 10) is 4.0, whereas 4.1 - 0.1 is slightly less.
        with self.assertRaisesRegex(ValueError, "reseed"):
            classify(line(0.1, 0.1, -9999.99, 4.1))
        self.assertEqual(classify(line(0.1, 0.1, -9999.99, 4.0999)), [1, 1, 0, 1])

    def test_reseed_prefers_nearest_then_input_order_and_skips_labeled(self):
        prefix = [(0, 0, 0), (0, 1, 0)]
        points = prefix + [(4, 0, 2), (5, 0, -1), (8, 0, 2), (9, 0, -2)]
        self.assertEqual(classify(points, "plain"), [1, 1, 3, 1, 1, 1])
        points[-2:] = reversed(points[-2:])
        self.assertEqual(classify(points, "plain"), [1, 1, 3, 1, 1, 3])


class RuleTests(unittest.TestCase):
    def test_city_ground_height_inclusive_and_missing_opposite_zero(self):
        self.assertEqual(classify(line(0, 5.999)), [1, 1])
        self.assertEqual(classify(line(0, 6)), [1, 3])

    def test_city_ground_angle_is_signed_and_strict(self):
        # tan(42 degrees) with a flat opposite gives exactly 42 on the test grid.
        self.assertEqual(classify(line(0, 0, 0.9004040442978399)), [1, 1, 1])
        for axis in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = axis
            points = [(0, 0, 0), (x, y, 1), (-x, -y, 0)]
            with self.subTest(axis=axis):
                self.assertEqual(classify(points), [1, 3, 1])
                self.assertEqual(classify(points, "plain"), [1, 1, 1])

    def test_city_angle_uses_raw_xy_and_missing_opposite_height(self):
        points = [(0.95, 0, 0), (1.05, 0, 0.5), (-1, 0, 0)]
        self.assertEqual(classify(points), [1, 3, 1])
        points = [(0, 0, 0), (1, 0, 0), (-1, 0, -9999.99)]
        self.assertEqual(classify(points), [1, 3, 0])
        self.assertEqual(classify(points, "plain"), [1, 1, 0])

    def test_city_building_height_and_angle_use_or(self):
        self.assertEqual(classify(line(0, 7.5, 8, 2)), [1, 3, 3, 3])
        self.assertEqual(classify(line(0, 7.5, 8, 1.999)), [1, 3, 3, 1])
        # At z=8 the two slopes are -7 and -0.75, giving exactly -45 degrees.
        self.assertEqual(classify(line(0, 7.25, 8, 1)), [1, 3, 3, 1])
        self.assertEqual(classify(line(0, 7.24, 8, 1)), [1, 3, 3, 3])
        self.assertEqual(classify(line(0, 7, 0)), [1, 3, 3])

    def test_plain_height_only_inclusive_thresholds(self):
        self.assertEqual(classify(line(0, 1.2999), "plain"), [1, 1])
        self.assertEqual(classify(line(0, 1.3), "plain"), [1, 3])
        self.assertEqual(classify(line(0, 2, 1.05), "plain"), [1, 3, 3])
        self.assertEqual(classify(line(0, 2, 1.0499), "plain"), [1, 3, 1])

    def test_missing_tolerance_on_both_sides(self):
        points = [
            (0, 0, 0),
            (1, 0, -9999.98900001),
            (-1, 0, -9999.99099999),
            (0, 1, -9999.98899999),
            (0, -1, -9999.99100001),
        ]
        self.assertEqual(classify(points, "plain"), [1, 0, 0, 1, 1])


class PropagationTests(unittest.TestCase):
    def test_ground_queue_drains_before_earlier_building(self):
        # Right is queued first as building. Up is ground and claims the corner.
        city = [(0, 0, 0), (1, 0, 6), (0, 1, 0), (1, 1, 1)]
        plain = [(0, 0, 0), (1, 0, 2), (0, 1, 1), (1, 1, 1.5)]
        self.assertEqual(classify(city), [1, 3, 1, 1])
        self.assertEqual(classify(plain, "plain"), [1, 3, 1, 1])

    def test_right_precedes_up_even_if_input_order_is_reversed(self):
        # Two ground parents would assign different labels to the corner.
        points = [(0, 0, 0), (0, 1, 1), (1, 0, 0), (1, 1, 1.5)]
        self.assertEqual(classify(points, "plain"), [1, 1, 1, 3])

    def test_buildings_drain_before_returning_to_new_ground(self):
        # Building 1 queues ground 2 and building 3. Point 3 must claim 4
        # before point 2 gets a turn. Point 5 requires that next ground pass.
        points = [
            (0, 0, 0),
            (1, 0, 3),
            (2, 0, 1),
            (1, 1, 2.9),
            (2, 1, 2.1),
            (3, 0, 1.5),
        ]
        self.assertEqual(classify(points, "plain"), [1, 3, 1, 3, 3, 1])

    def test_original_seven_by_seven_fixture_in_input_order(self):
        sample = ROOT / "examples" / "synthetic-grid.dat"
        rows = sample.read_text(encoding="utf-8").splitlines()
        points = [tuple(map(float, row.split())) for row in rows]
        expected = [3 if 2 <= x <= 4 and 2 <= y <= 4 else 1 for x, y, _ in points]
        self.assertEqual((expected.count(1), expected.count(3)), (40, 9))
        for mode in ("city", "plain"):
            with self.subTest(mode=mode):
                self.assertEqual(classify(points, mode), expected)


class ContractTests(unittest.TestCase):
    def test_invalid_modes(self):
        for mode in ("CITY", "plain ", "", None):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "Mode"):
                classify(line(0), mode)

    def test_invalid_inputs(self):
        for points, message in (
            ([], "empty"),
            (line(-9999.99, -9999.9891), "missing"),
            ([(1, 0, 0), (1, 0, 0)], "Duplicate"),
            ([(1, 0)], "three"),
            ([(1, 0, "x")], "numeric"),
            ([(0, False, 1)], "numeric"),
            ([(0, 1, 10**400)], "finite"),
        ):
            with (
                self.subTest(points=points),
                self.assertRaisesRegex(ValueError, message),
            ):
                classify(points)

    def test_non_finite_xyz(self):
        for bad in (math.nan, math.inf, -math.inf):
            for axis in range(3):
                point = [1, 0, 0]
                point[axis] = bad
                with (
                    self.subTest(point=point),
                    self.assertRaisesRegex(ValueError, "finite"),
                ):
                    classify([(0, 0, 0), tuple(point)])

    def test_reentrant_calls_do_not_share_state_or_modify_input(self):
        outer = line(0, 2, 3)
        nested = []

        class Interleaved(Sequence):
            def __len__(self):
                return len(outer)

            def __getitem__(self, key):
                if key == 1 and not nested:
                    nested.append(classify(line(0, 2), "plain"))
                return outer[key]

        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(classify(Interleaved()), [1, 1, 3])
            self.assertEqual(classify(outer, "plain"), [1, 3, 3])
        self.assertEqual(nested, [[1, 3]])
        self.assertEqual(outer, line(0, 2, 3))
        self.assertEqual(stdout.getvalue(), "")

    def test_import_and_run_without_site_packages_or_cli(self):
        code = (
            "from pointcloud.classifier import classify\n"
            "import sys\n"
            "assert classify(((0, 0, 0),)) == [1]\n"
            "assert 'matplotlib' not in sys.modules\n"
            "sys.stdout.write('done')\n"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-c", code],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((result.stdout, result.stderr), ("done", ""))
