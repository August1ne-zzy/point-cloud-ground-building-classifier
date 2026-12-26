"""Known confusion matrices test the arithmetic only."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from pointcloud.cli import main
from pointcloud.evaluation import evaluate


class EvaluationTests(unittest.TestCase):
    def test_metrics_join_by_coordinates_not_order(self):
        points = [(x, -1, 0) for x in range(6)] + [(6, -1, -9999.99)]
        truth = [1, 1, 1, 3, 3, 3, 0]
        pred = [1, 1, 3, 3, 1, 1, 0]
        actual = evaluate(points, pred, points[::-1], truth[::-1])
        self.assertEqual(actual["evaluated"], 6)
        self.assertEqual(actual["excluded_missing"], 1)
        self.assertEqual(actual["rows_reference_columns_prediction"], [[2, 1], [2, 1]])
        self.assertEqual(actual["accuracy"], 0.5)
        self.assertAlmostEqual(actual["classes"]["building"]["f1"], 0.4)
        self.assertEqual(actual["classes"]["ground"]["precision"], 0.5)
        self.assertAlmostEqual(actual["classes"]["ground"]["recall"], 2 / 3)

    def test_undefined_class_rates_and_zero_true_positives(self):
        p = [(0, 0, 2)]
        absent = evaluate(p, [1], p, [1])["classes"]["building"]
        self.assertEqual(
            absent, {"support": 0, "precision": None, "recall": None, "f1": None}
        )
        missed = evaluate(p, [1], p, [3])["classes"]["building"]
        self.assertEqual(
            missed, {"support": 1, "precision": None, "recall": 0, "f1": 0}
        )

    def test_reject_invalid_grids_and_labels(self):
        valid = [(0, 0, 0)]
        missing = [(0, 0, -9999.99)]
        for args in (
            (valid, [1], valid, []),
            (valid * 2, [1, 1], valid, [1]),
            (valid, [1], [(1, 0, 0)], [1]),
            (valid, [1], [(0, 0, 1)], [1]),
            (valid, [3], valid, [2]),
            (valid, [True], valid, [1]),
            (missing, [1], missing, [0]),
            (missing, [0], missing, [0]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                evaluate(*args)

    def test_cli_json_and_self_comparison_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = (Path(folder) / name for name in ("a", "b"))
            a.write_text("0 0 1 1\n", encoding="utf-8")
            b.write_text("0 0 1 3\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["evaluate", str(a), str(b)]), 0)
            self.assertEqual(json.loads(output.getvalue())["accuracy"], 0)
            with contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertEqual(main(["evaluate", str(a), str(a)]), 1)
            self.assertIn("independent reference", error.getvalue())
