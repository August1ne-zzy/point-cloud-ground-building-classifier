# Synthetic runnable example

This generated 7 × 7 grid contains 49 points at integer XY coordinates. Heights are zero except for the central 3 × 3 block, whose height is 10.

It contains no original coursework measurements or personal data.

## Quick check

From the repository root:

```bash
python scripts/smoke_check.py
```

Both classifiers are expected to preserve all coordinates and heights, label 40 points as ground (`1`), and label the 9 central points as building (`3`). The checker uses temporary output files and requires no third-party packages.

This only checks a deliberately simple fixture. It does not establish accuracy on real terrain or reproduce the coursework result images.

## Manual run

```bash
python Ground_detect_city.py examples/synthetic-grid.dat classified.txt
python Ground_detect_plain.py examples/synthetic-grid.dat classified-plain.txt
```

To plot an output, first install the optional dependency in your own environment:

```bash
python -m pip install -r requirements.txt
python display.py classified.txt result.png
```

The plotting command uses the same CLI as the classifier. Run the separate plotting tests with python -m unittest tests.test_plotting after installing Matplotlib.
