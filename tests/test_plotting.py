"""Display variants, historical classes and small-footprint regression tests."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pointcloud.plotting import plot_labels


class PlanTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "map.png"

    def test_invalid_arguments_do_not_write_a_plot(self):
        for points, labels in (
            ([], []),
            ([(0, 0, 0)], []),
            ([(0, 0, 1)], [7]),
            ([(float("nan"), 0, 0)], [1]),
        ):
            with self.subTest(points=points), self.assertRaises(ValueError):
                plot_labels(points, labels, self.path)
        with self.assertRaisesRegex(ValueError, "png"):
            plot_labels([(0, 0, 3)], [1], self.path.with_suffix(".svg"))
        self.assertFalse(self.path.exists())

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib"), "Matplotlib is optional"
    )
    def test_plot_contains_missing_historic_labels_and_zero_extent(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        seen = []
        save = FigureCanvasAgg.print_png

        def inspect(canvas, path):
            ax = canvas.figure.axes[0]
            seen.append(
                (
                    [text.get_text() for text in canvas.figure.texts],
                    ax.get_aspect(),
                    len(ax.collections),
                )
            )
            return save(canvas, path)

        points = [(0, i, -9999.99 if i == 0 else 2) for i in range(6)]
        with patch.object(FigureCanvasAgg, "print_png", inspect):
            plot_labels(points, list(range(6)), self.path)
            plot_labels([(0, 0, -9999.99)], [0], self.path)
        self.assertTrue(self.path.is_file())
        self.assertTrue(
            {"Ground", "Building", "Missing", "Tree", "River", "Unclassified"}.issubset(
                seen[0][0]
            )
        )
        self.assertEqual(seen[0][1:], (1, 6))
        self.assertIn("Missing", seen[1][0])
        self.assertEqual(seen[1][1:], (1, 1))
