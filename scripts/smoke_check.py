"""Check both historical CLI names against a fixed synthetic expectation."""

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    sample = ROOT / "examples" / "synthetic-grid.dat"
    expected = {}
    for line in sample.read_text(encoding="utf-8").splitlines():
        x, y, z = map(float, line.split())
        expected[(x, y)] = (z, 3 if 2 <= x <= 4 and 2 <= y <= 4 else 1)
    if len(expected) != 49:
        raise RuntimeError("Synthetic fixture must contain 49 unique points")

    with tempfile.TemporaryDirectory(prefix="point-cloud-smoke-") as directory:
        for name in ("Ground_detect_city.py", "Ground_detect_plain.py"):
            output = Path(directory) / (Path(name).stem + ".txt")
            result = subprocess.run(
                [sys.executable, str(ROOT / name), str(sample), str(output)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if result.returncode:
                raise RuntimeError(f"{name} failed: {result.stdout}\n{result.stderr}")
            rows = [
                line.split() for line in output.read_text(encoding="utf-8").splitlines()
            ]
            if len(rows) != 49 or any(len(row) != 4 for row in rows):
                raise RuntimeError(f"{name}: unexpected output shape")
            actual = {}
            for row in rows:
                x, y, z = map(float, row[:3])
                key = (x, y)
                if key in actual:
                    raise RuntimeError(f"{name}: duplicate point {key}")
                actual[key] = (z, int(row[3]))
            if list(actual) != list(expected):
                raise RuntimeError(f"{name}: point order changed")
            if actual != expected:
                raise RuntimeError(
                    f"{name}: labels or coordinates differ from synthetic expectation"
                )
            print(f"PASS {name}: 49 points, 40 ground, 9 building")
    print("Synthetic smoke check passed; this is not an accuracy benchmark.")


if __name__ == "__main__":
    main()
