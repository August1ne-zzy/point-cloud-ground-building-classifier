"""Two-class evaluation against independently annotated XYZ samples."""

from collections.abc import Sequence

from .spatial import Point, is_missing, unit_grid


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def evaluate(
    points: Sequence[Point],
    predicted: Sequence[int],
    reference_points: Sequence[Point],
    reference: Sequence[int],
) -> dict:
    """Join complete unit grids by XY and compare raw predictions, never imputed data.

    Reject changed heights or a changed set of coordinates. Exclude paired
    missing heights. The caller must establish the provenance of the reference.
    """
    if len(points) != len(predicted) or len(reference_points) != len(reference):
        raise ValueError("each XYZ row needs exactly one label")
    observed = unit_grid(points)
    truth = unit_grid(reference_points)
    if observed.keys() != truth.keys():
        raise ValueError("prediction and reference XY sets must be identical")
    matrix = [[0, 0], [0, 0]]
    missing = 0
    for xy, i in observed.items():
        j = truth[xy]
        if points[i][2] != reference_points[j][2]:
            raise ValueError(f"different heights at {xy}")
        expected, actual = reference[j], predicted[i]
        if type(expected) is not int or type(actual) is not int:
            raise ValueError(f"expected integer labels at {xy}")
        if is_missing(points[i][2]):
            if expected != 0 or actual != 0:
                raise ValueError(f"missing height must use label 0 at {xy}")
            missing += 1
            continue
        if actual not in (1, 3) or expected not in (1, 3):
            raise ValueError(f"expected ground (1) or building (3) at {xy}")
        matrix[int(expected == 3)][int(actual == 3)] += 1

    count = len(points) - missing
    if not count:
        raise ValueError("no valid observations to evaluate")
    classes = {}
    for i, name in enumerate(("ground", "building")):
        tp, fn, fp = matrix[i][i], matrix[i][1 - i], matrix[1 - i][i]
        classes[name] = {
            "support": tp + fn,
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        }
    return {
        "evaluated": count,
        "excluded_missing": missing,
        "label_order": [1, 3],
        "rows_reference_columns_prediction": matrix,
        "accuracy": (matrix[0][0] + matrix[1][1]) / count,
        "classes": classes,
    }
