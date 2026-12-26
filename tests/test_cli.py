"""Exercise installed-free entry points and failure paths through real subprocesses."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pointcloud.io import read_labeled

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "synthetic-grid.dat"
HAS_PLOT = importlib.util.find_spec("matplotlib") is not None


class CommandTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.source = self.dir / "入力 01.dat"
        self.output = self.dir / "分類 result.txt"
        self.source.write_bytes(SAMPLE.read_bytes())

    def invoke(self, *args, code=0, optional=False, cwd=ROOT):
        env = {**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"}
        flags = [] if optional else ["-S"]
        result = subprocess.run(
            [sys.executable, "-B", *flags, *map(str, args)],
            env=env,
            cwd=cwd,
            timeout=45,
            capture_output=True,
            check=False,
            encoding="utf-8",
        )
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.returncode, code, result.stderr or result.stdout)
        if code:
            self.assertTrue(result.stderr.strip())
        return result

    def module(self, *args, **kwargs):
        return self.invoke("-m", "pointcloud", *args, **kwargs)

    def test_scripts_can_be_imported_without_data_or_third_party_modules(self):
        result = self.invoke(
            "-c",
            "import Ground_detect_city, Ground_detect_plain, display, pointcloud.__main__, "
            "pointcloud.plotting, pointcloud.model, sys\n"
            "assert 'matplotlib' not in sys.modules",
        )
        self.assertEqual((result.stdout, result.stderr), ("", ""))

    def test_legacy_and_module_cli_preserve_row_order_and_float_format(self):
        self.source.write_bytes(b" 0 0 0 4\n 1 0 1.3 1\n")
        for mode, last in (("city", 1), ("plain", 3)):
            legacy = self.dir / (mode + ".txt")
            self.invoke(
                ROOT / f"Ground_detect_{mode}.py", self.source, legacy, cwd=self.dir
            )
            self.module("classify", self.source, self.output, "--mode", mode, "--force")
            self.assertEqual(legacy.read_bytes(), self.output.read_bytes())
            self.assertEqual(
                legacy.read_text(encoding="utf-8"),
                f"0.0 0.0 0.0 1  \n1.0 0.0 1.3 {last}  \n",
            )

    def test_usage_and_parameter_errors(self):
        for args in [
            (),
            ("classify",),
            ("classify", "in", "out", "--mode", "other"),
            ("fill", "in", "out", "--min-neighbors", "9"),
        ]:
            with self.subTest(args=args):
                self.assertIn("usage:", self.module(*args, code=2).stderr.lower())
        for script in ("Ground_detect_city.py", "Ground_detect_plain.py", "display.py"):
            self.invoke(script, code=2)

    def test_old_retry_and_false_success_paths_fail_promptly(self):
        for script in ("Ground_detect_city.py", "Ground_detect_plain.py"):
            self.invoke(script, self.dir / "absent", self.output, code=1)
            for raw, reason in (
                (b"", "empty"),
                (b"0 0 -9999.99\n", "missing"),
                (b"0 0 0\nbad\n", ":2:"),
                (b"0.1 0 0\n-0.3 0 1\n", "Duplicate"),
                (b"0 0 0\n2 0 4\n", "reseed"),
            ):
                with self.subTest(script=script, raw=raw):
                    self.source.write_bytes(raw)
                    result = self.invoke(script, self.source, self.output, code=1)
                    self.assertIn(reason, result.stderr)
                    self.assertFalse(self.output.exists())

    def test_source_and_previous_results_are_protected(self):
        self.module("classify", self.source, self.source, "--force", code=1)
        self.assertEqual(self.source.read_bytes(), SAMPLE.read_bytes())
        self.output.write_bytes(b"previous")
        self.module("classify", self.source, self.output, code=1)
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.source.write_bytes(b"malformed")
        self.module("classify", self.source, self.output, "--force", code=1)
        self.assertEqual(self.output.read_bytes(), b"previous")

    def test_end_to_end_fill_only_changes_supported_missing_rows(self):
        self.source.write_text(
            "".join(
                f"{x} {y} {-9999.99 if (x, y) == (1, 1) else 2}\n"
                for x in range(3)
                for y in range(3)
            ),
            encoding="utf-8",
        )
        self.module("classify", self.source, self.output, "--mode", "plain")
        before = self.output.read_bytes()
        filled = self.dir / "filled.txt"
        self.module("fill", self.output, filled)
        self.assertEqual(self.output.read_bytes(), before)
        self.assertEqual(read_labeled(self.output)[1], [1] * 4 + [0] + [1] * 4)
        pts, labels = read_labeled(filled)
        self.assertEqual(pts[4], (1, 1, 2))
        self.assertEqual(labels, [1] * 9)
        model = self.dir / "filled.wrl"
        self.module("mesh", self.output, model, code=1)
        self.assertFalse(model.exists())
        self.module("mesh", filled, model)
        self.assertIn("IndexedFaceSet", model.read_text(encoding="utf-8"))

    def test_full_and_reduced_export_without_matplotlib(self):
        self.module("classify", self.source, self.output)
        for flag, totals in (
            ([], "49 vertices, 72 faces"),
            (["--reduce"], "48 vertices, 70 faces"),
        ):
            dest = self.dir / f"grid{len(flag)}.wrl"
            result = self.module("mesh", self.output, dest, *flag)
            self.assertIn(totals, result.stdout)
            self.assertTrue(dest.read_bytes().startswith(b"#VRML V2.0 utf8\n"))
        self.module("mesh", self.output, self.dir / "model.txt", code=1)
        self.source.write_bytes(b"0 0 1 2\n")
        self.module("mesh", self.source, self.dir / "river.wrl", code=1)

    def test_optional_plot_errors_are_actionable(self):
        self.module("classify", self.source, self.output)
        dest = self.dir / "test.png"
        for cmd in ("plot", "preview"):
            result = self.module(cmd, self.output, dest, code=1)
            self.assertIn("Matplotlib", result.stderr)
            self.assertFalse(dest.exists())

    @unittest.skipUnless(HAS_PLOT, "Matplotlib is optional")
    def test_plot_and_preview_create_real_png_images(self):
        from matplotlib.image import imread

        self.module("classify", self.source, self.output)
        for command in (("display.py",), ("-m", "pointcloud", "preview")):
            dest = self.dir / f"image{len(command)}.png"
            self.invoke(*command, self.output, dest, optional=True)
            image = imread(dest)
            self.assertEqual(image.shape[:2], (1120, 1680))
            self.assertGreater(float(image[:, :, :3].std()), 0.04)
