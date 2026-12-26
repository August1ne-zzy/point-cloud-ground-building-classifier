"""File format, diagnostics and publishing tests for the shared adapters."""

import io
import os
import tempfile
import unittest
from pathlib import Path

from pointcloud.io import output_path, read_labeled, read_points, write_labeled


class FileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.src = self.dir / "入力 grid.dat"
        self.dst = self.dir / "結果.txt"
        self.src.write_bytes(b"0 0 0\n")

    def test_xyz_accepts_bom_tabs_and_ignores_existing_labels(self):
        self.src.write_text(
            "\ufeff -0.25\t1.5 23.2 4\n2  1  -9999.99 extra\n", encoding="utf-8"
        )
        self.assertEqual(read_points(self.src), [(-0.25, 1.5, 23.2), (2, 1, -9999.99)])

    def test_xyz_names_the_bad_source_row(self):
        for record, problem in [
            (b" \t", "blank"),
            (b"1 2", "three fields"),
            (b"1 nope 3", "numeric"),
            (b"1 2 inf", "finite"),
            (b"NaN 0 -1", "finite"),
            (b"1 2 3\xff", "UTF-8"),
        ]:
            with self.subTest(record=record):
                self.src.write_bytes(b"1 2 3\n" + record + b"\n")
                with self.assertRaisesRegex(ValueError, f"grid.dat:2: .*{problem}"):
                    read_points(self.src)

    def test_empty_file(self):
        self.src.write_bytes(b"")
        for read in (read_points, read_labeled):
            with self.assertRaisesRegex(ValueError, "empty"):
                read(self.src)

    def test_labeled_is_strict_about_shape_and_labels(self):
        for row in (
            "1 2 3",
            "1 2 3 1 1",
            "1 2 3 1.0",
            "1 2 3 8",
            "1 2 3 0",
            "1 2 -9999.99 3",
        ):
            with self.subTest(row=row):
                self.src.write_text(row, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "grid.dat:1:"):
                    read_labeled(self.src)

    def test_labeled_roundtrip_including_historic_display_classes(self):
        points = [(float(i), -0.0, 0.25 if i else -9999.99) for i in range(6)]
        labels = list(range(6))
        with self.dst.open("w", encoding="utf-8") as stream:
            write_labeled(stream, points, labels)
        self.assertEqual(read_labeled(self.dst), (points, labels))
        self.assertTrue(
            self.dst.read_text(encoding="utf-8").startswith("0.0 -0.0 -9999.99 0  \n")
        )
        with self.assertRaises(ValueError):
            write_labeled(io.StringIO(), points, labels[1:])

    def test_never_overwrite_source_even_through_a_hardlink(self):
        os.link(self.src, self.dst)
        for name in self.src, self.dst:
            with (
                self.assertRaisesRegex(ValueError, "different files"),
                output_path(self.src, name, force=True),
            ):
                self.fail("did not reject a path alias")
        self.assertEqual(self.src.read_bytes(), b"0 0 0\n")

    def test_failure_preserves_existing_file_and_cleans_staging(self):
        self.dst.write_bytes(b"previous result")
        with (
            self.assertRaisesRegex(RuntimeError, "simulated"),
            output_path(self.src, self.dst, force=True) as tmp,
        ):
            tmp.write_bytes(b"partial")
            raise RuntimeError("simulated late error")
        self.assertEqual(self.dst.read_bytes(), b"previous result")
        self.assertCountEqual(self.dir.iterdir(), [self.src, self.dst])

    def test_destination_created_during_processing_is_protected(self):
        with self.assertRaises(FileExistsError), output_path(self.src, self.dst) as tmp:
            tmp.write_bytes(b"candidate")
            self.dst.write_bytes(b"another process")
        self.assertEqual(self.dst.read_bytes(), b"another process")

    def test_reject_empty_result_or_invalid_directory(self):
        with (
            self.assertRaisesRegex(ValueError, "no output"),
            output_path(self.src, self.dst) as tmp,
        ):
            tmp.touch()
        self.assertFalse(self.dst.exists())
        for destination in (self.dir, self.dir / "not-created" / "output"):
            with self.assertRaises(ValueError), output_path(self.src, destination):
                self.fail("invalid destination")
