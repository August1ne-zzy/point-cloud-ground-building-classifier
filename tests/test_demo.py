"""Executable examples used by the Japanese walkthrough."""

import unittest

from demo.queue import compare, grid
from demo.scene import district, scene


class QueueExampleTests(unittest.TestCase):
    def test_initial_label_propagation(self):
        labels, changed = compare(4, "none")
        self.assertEqual(labels, [1, 0, 3, 3, 1, 1, 3, 3])
        self.assertEqual(changed, [])

    def test_threshold_crossing(self):
        self.assertAlmostEqual(grid(4, "four")[1][2], 62 / 3)
        self.assertAlmostEqual(grid(4, "eight")[1][2], 20.8)
        self.assertEqual(compare(4, "four")[1], [])
        for method in ("bridge", "eight"):
            self.assertEqual(compare(4, method), ([1] * 8, [2, 3, 6, 7]))

    def test_elongated_plateau(self):
        self.assertEqual(compare(244, "four")[1], [])
        self.assertEqual(len(compare(244, "eight")[1]), 484)

    def test_invalid_demo_settings(self):
        for width, method in ((3, "none"), (245, "eight"), (4, "other")):
            with self.assertRaises(ValueError):
                grid(width, method)


class DistrictTests(unittest.TestCase):
    def test_mesh_and_completion(self):
        models = scene(district(), 73)["variants"]
        counts = {
            "city": (2453, 1550, 12, 7700, 6882),
            "cityFilled": (2459, 1555, 1, 7768, 6944),
            "plain": (2536, 1467, 12, 7700, 6880),
            "plainFilled": (2543, 1472, 0, 7776, 6942),
        }
        for name, expected in counts.items():
            with self.subTest(name=name):
                data = models[name]
                labels = data["labels"]
                observed = tuple(labels.count(i) for i in (1, 3, 0)) + tuple(
                    len(data[k]["triangles"]) // 3 for k in ("full", "reduced")
                )
                self.assertEqual(observed, expected)
                self.assertEqual(len(labels), 4015)
                self.assertTrue(all(
                    data["z"][i] is not None for i in data["full"]["triangles"]
                ))
        for key in ("city", "plain"):
            initial = models[key]["labels"]
            filled = models[key + "Filled"]["labels"]
            self.assertTrue(all(not label or label == filled[i]
                                for i, label in enumerate(initial)))
