# Point Cloud Ground / Building Classifier

近傍点の高さと傾きを用いて、格子状の標高データを地面・建物に分類する大学のチーム課題です。

A Python coursework team project for rule-based ground and building classification of gridded elevation data. The repository contains classification scripts, a visualization script, and example result images.

## Approach

1. Read whitespace-separated `x y z` records.
2. Mark the missing-height sentinel `-9999.99` with label `0`.
3. Build an integer XY lookup for four-neighbor access.
4. Estimate a reference elevation using a height histogram.
5. Propagate labels through queues using relative-height and, in the city variant, angle thresholds.
6. Export `x y z label` records for inspection and plotting.

This is a hand-written rule-based method, rather than a trained machine-learning model.

## Files

| File | Purpose |
| --- | --- |
| `Ground_detect_city.py` | Classification using city-area thresholds |
| `Ground_detect_plain.py` | Classification using plain-area thresholds |
| `display.py` | Plot labeled points with Matplotlib |
| `test_data/` | Example output images; the original elevation inputs are not included |
| `readme.txt` | Original Japanese usage notes |
| `examples/` | Generated runnable grid and instructions |
| `scripts/smoke_check.py` | Standard-library check of both classifiers |
| `requirements.txt` | Optional plotting dependency |
| `.github/workflows/smoke.yml` | Automated synthetic check |

## Quick start: no external dataset needed

```bash
python scripts/smoke_check.py
```

The included [synthetic 7 × 7 grid](examples/synthetic-grid.dat) runs through both original classifiers. Expected output is 40 ground points and 9 building points. The check uses only Python's standard library and verifies every coordinate, height, and label. It has been run locally with Python 3.12; GitHub Actions runs the same check on pushes and pull requests.

This is a smoke check on generated data, not a measured accuracy result. See [example instructions](examples/README.md) for manual commands and optional plotting.

## Usage

Use Python 3. The classifiers use the standard library; the plotting script additionally requires Matplotlib in your own Python environment.

Supply a compatible input dataset and an output filename:

```bash
python Ground_detect_city.py input.dat classified.txt
# Or select the plain-area variant:
python Ground_detect_plain.py input.dat classified.txt
python display.py classified.txt result.png
```

Input rows must contain at least three numeric columns:

```text
x y z
```

Output rows contain four columns:

```text
x y z label
```

The format examples describe columns, not literal header rows.

## Labels and limitations

- `0`: missing-height input
- `1`: ground
- `3`: building
- The code also defines river (`2`) and tree (`4`) paths, but the current main flow seeds ground points. These classes are not demonstrated as a complete four-class classifier.
- The method assumes grid-like coordinates; XY values are converted to integers for neighbor lookup. Arbitrary unstructured point clouds require preprocessing.
- Thresholds and the reference-elevation histogram range are dataset-specific. Classification accuracy and generalization have not been quantitatively established here.
- Command-line arguments and malformed inputs are not comprehensively validated.
- The plotting script reports label `0` as unknown; it does not plot missing-height points as a separate category.

## Result examples

Existing coursework outputs are shown below. They illustrate the output appearance; they are not accuracy benchmarks.

![Classification output 53394620](test_data/53394620_p1.png)

![Classification output 53394621](test_data/53394621_p1.png)

The full original input files are omitted because of file size and coursework restrictions. Consequently, this repository alone does not reproduce the original figures.

## Coursework attribution

The source retains team and contributor annotations from the original coursework. This repository should be read as a team coursework artifact; the presence of a file does not imply sole authorship of every function.

## Possible next improvements

- Validate arguments and fail clearly on invalid input.
- Separate reusable classification functions from command-line execution.
- Add labeled evaluation data and report measured results.
