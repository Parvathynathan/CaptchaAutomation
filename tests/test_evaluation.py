import pytest

from app.services.coordinate_service import Box
from app.services.evaluation import (
    EvaluationBox,
    ScoredEvaluationBox,
    evaluate_predictions,
    evaluate_threshold_grid,
    intersection_over_union,
)


def test_iou_and_one_to_one_matching_report_duplicate_false_positive():
    target = EvaluationBox("image", "bicycle", Box(0, 0, 10, 10))
    predictions = [
        ScoredEvaluationBox("image", "bicycle", Box(1, 1, 11, 11), 0.9),
        ScoredEvaluationBox("image", "bicycle", Box(0, 0, 9, 9), 0.8),
    ]

    assert intersection_over_union(target.bbox, predictions[0].bbox) == pytest.approx(81 / 119)
    result = evaluate_predictions([target], predictions, iou_threshold=0.5)

    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 0
    assert result["precision"] == 0.5
    assert result["recall"] == 1
    assert len(result["false_positive_items"]) == 1


def test_threshold_grid_compares_configurations_without_changing_candidates():
    target = EvaluationBox("image", "bicycle", Box(0, 0, 10, 10))
    candidates = [
        ScoredEvaluationBox("image", "bicycle", Box(0, 0, 10, 10), 0.4),
    ]

    result = evaluate_threshold_grid([target], candidates, [0.1], [0.3, 0.5])

    assert result[0]["metrics"]["recall"] == 1
    assert result[1]["metrics"]["recall"] == 0
    assert result[0]["metrics"]["map_50_95"] == 1


def test_evaluation_rejects_empty_ground_truth_and_invalid_thresholds():
    prediction = ScoredEvaluationBox("image", "bicycle", Box(0, 0, 1, 1), 0.5)
    with pytest.raises(ValueError, match="at least one"):
        evaluate_predictions([], [prediction])
    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_threshold_grid([], [], [1.1], [0.5])
