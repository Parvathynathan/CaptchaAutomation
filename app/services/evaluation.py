from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean

from app.services.coordinate_service import Box


@dataclass(frozen=True)
class EvaluationBox:
    image_id: str
    label: str
    bbox: Box


@dataclass(frozen=True)
class ScoredEvaluationBox(EvaluationBox):
    confidence: float


def intersection_over_union(first: Box, second: Box) -> float:
    intersection_width = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    intersection_height = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    intersection = intersection_width * intersection_height
    first_area = (first.x2 - first.x1) * (first.y2 - first.y1)
    second_area = (second.x2 - second.x1) * (second.y2 - second.y1)
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def evaluate_predictions(
    ground_truth: list[EvaluationBox],
    predictions: list[ScoredEvaluationBox],
    *,
    iou_threshold: float = 0.5,
) -> dict:
    _validate_threshold(iou_threshold, "IoU threshold")
    if not ground_truth:
        raise ValueError("Evaluation requires at least one ground-truth box")
    _validate_boxes(ground_truth, predictions)

    classes = sorted(
        {item.label.strip().casefold() for item in ground_truth}
        | {item.label.strip().casefold() for item in predictions}
    )
    class_ap = []
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    false_positive_items = []
    false_negative_items = []

    for label in classes:
        class_ground_truth = [
            item for item in ground_truth if item.label.strip().casefold() == label
        ]
        class_predictions = sorted(
            (item for item in predictions if item.label.strip().casefold() == label),
            key=lambda item: item.confidence,
            reverse=True,
        )
        matched_ground_truth: set[int] = set()
        prediction_matches = []

        for prediction in class_predictions:
            best_index = None
            best_iou = 0.0
            for index, target in enumerate(class_ground_truth):
                if index in matched_ground_truth or target.image_id != prediction.image_id:
                    continue
                overlap = intersection_over_union(prediction.bbox, target.bbox)
                if overlap > best_iou:
                    best_iou = overlap
                    best_index = index

            if best_index is not None and best_iou >= iou_threshold:
                matched_ground_truth.add(best_index)
                prediction_matches.append(True)
                true_positives += 1
            else:
                prediction_matches.append(False)
                false_positives += 1
                false_positive_items.append(_box_details(prediction, prediction.confidence))

        false_negatives += len(class_ground_truth) - len(matched_ground_truth)
        false_negative_items.extend(
            _box_details(target)
            for index, target in enumerate(class_ground_truth)
            if index not in matched_ground_truth
        )
        if class_ground_truth:
            class_ap.append(_average_precision(prediction_matches, len(class_ground_truth)))

    precision = true_positives / (true_positives + false_positives) if (
        true_positives + false_positives
    ) else 0.0
    recall = true_positives / (true_positives + false_negatives) if (
        true_positives + false_negatives
    ) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    map_50_95 = []
    for threshold_step in range(50, 100, 5):
        threshold_ap = _class_average_precision(
            ground_truth,
            predictions,
            threshold_step / 100,
        )
        if threshold_ap is not None:
            map_50_95.append(threshold_ap)

    return {
        "iou_threshold": iou_threshold,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ap_at_iou_threshold": mean(class_ap) if class_ap else 0.0,
        "ap50": _class_average_precision(ground_truth, predictions, 0.5),
        "map_50_95": mean(map_50_95) if map_50_95 else None,
        "false_positive_items": false_positive_items,
        "false_negative_items": false_negative_items,
    }


def evaluate_threshold_grid(
    ground_truth: list[EvaluationBox],
    candidates: list[ScoredEvaluationBox],
    box_thresholds: list[float],
    confidence_thresholds: list[float],
    *,
    iou_threshold: float = 0.5,
) -> list[dict]:
    if not box_thresholds or not confidence_thresholds:
        raise ValueError("At least one box and confidence threshold are required")
    for threshold in box_thresholds:
        _validate_threshold(threshold, "Box threshold")
    for threshold in confidence_thresholds:
        _validate_threshold(threshold, "Confidence threshold")
    _validate_boxes(ground_truth, candidates)

    results = []
    for box_threshold in box_thresholds:
        for confidence_threshold in confidence_thresholds:
            effective_threshold = max(box_threshold, confidence_threshold)
            selected = [
                candidate for candidate in candidates
                if candidate.confidence >= effective_threshold
            ]
            metrics = evaluate_predictions(
                ground_truth,
                selected,
                iou_threshold=iou_threshold,
            )
            results.append({
                "box_threshold": box_threshold,
                "confidence_threshold": confidence_threshold,
                "effective_threshold": effective_threshold,
                "metrics": metrics,
            })
    return results


def _class_average_precision(
    ground_truth: list[EvaluationBox],
    predictions: list[ScoredEvaluationBox],
    iou_threshold: float,
) -> float | None:
    labels = sorted({item.label.strip().casefold() for item in ground_truth})
    if not labels:
        return None
    values = []
    for label in labels:
        class_ground_truth = [
            item for item in ground_truth if item.label.strip().casefold() == label
        ]
        class_predictions = sorted(
            (item for item in predictions if item.label.strip().casefold() == label),
            key=lambda item: item.confidence,
            reverse=True,
        )
        matched: set[int] = set()
        matches = []
        for prediction in class_predictions:
            overlaps = [
                (intersection_over_union(prediction.bbox, target.bbox), index)
                for index, target in enumerate(class_ground_truth)
                if index not in matched and target.image_id == prediction.image_id
            ]
            best_iou, best_index = max(overlaps, default=(0.0, -1))
            if best_index >= 0 and best_iou >= iou_threshold:
                matched.add(best_index)
                matches.append(True)
            else:
                matches.append(False)
        values.append(_average_precision(matches, len(class_ground_truth)))
    return mean(values)


def _average_precision(matches: list[bool], ground_truth_count: int) -> float:
    if ground_truth_count == 0:
        return 0.0
    true_positives = 0
    false_positives = 0
    points = []
    for matched in matches:
        true_positives += int(matched)
        false_positives += int(not matched)
        recall = true_positives / ground_truth_count
        precision = true_positives / (true_positives + false_positives)
        points.append((recall, precision))
    interpolated = [
        max((precision for recall, precision in points if recall >= target_recall), default=0.0)
        for target_recall in (step / 100 for step in range(101))
    ]
    return mean(interpolated)


def _validate_boxes(
    ground_truth: list[EvaluationBox],
    predictions: list[ScoredEvaluationBox],
) -> None:
    for item in [*ground_truth, *predictions]:
        values = (item.bbox.x1, item.bbox.y1, item.bbox.x2, item.bbox.y2)
        if not item.image_id or not item.label.strip():
            raise ValueError("Every evaluation box requires an image ID and label")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Bounding box coordinates must be finite")
        if not (item.bbox.x1 < item.bbox.x2 and item.bbox.y1 < item.bbox.y2):
            raise ValueError("Bounding boxes must have positive area")
        if isinstance(item, ScoredEvaluationBox) and (
            not math.isfinite(item.confidence) or not 0 <= item.confidence <= 1
        ):
            raise ValueError("Prediction confidence must be finite and between 0 and 1")


def _validate_threshold(value: float, name: str) -> None:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")


def _box_details(item: EvaluationBox, confidence: float | None = None) -> dict:
    result = {
        "image_id": item.image_id,
        "label": item.label,
        "bbox": [item.bbox.x1, item.bbox.y1, item.bbox.x2, item.bbox.y2],
    }
    if confidence is not None:
        result["confidence"] = confidence
    return result
