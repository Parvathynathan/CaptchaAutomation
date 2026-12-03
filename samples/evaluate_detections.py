import argparse
import asyncio
import json
from pathlib import Path

from app.core.config import get_settings
from app.services.coordinate_service import Box, validate_box
from app.services.evaluation import EvaluationBox, ScoredEvaluationBox, evaluate_threshold_grid
from app.services.vision_service import VisionService
from app.utils.image_utils import decode_image


def _load_dataset(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        samples = payload
    elif "samples" in payload:
        samples = payload["samples"]
    else:
        samples = [payload]
    normalized = []
    for item in samples:
        instruction = item.get("instruction") or item.get("expected_label")
        if not instruction:
            raise ValueError("Each evaluation sample requires an instruction")
        boxes = item.get("ground_truth")
        if boxes is None and "expected_bbox" in item:
            boxes = [{"bbox": item["expected_bbox"], "label": instruction}]
        if not isinstance(boxes, list) or not boxes:
            raise ValueError("Each evaluation sample requires a non-empty ground_truth list")
        normalized.append({**item, "instruction": instruction, "ground_truth": boxes})
    return normalized


async def _run(args: argparse.Namespace) -> list[dict]:
    dataset_path = args.dataset.resolve()
    samples = _load_dataset(dataset_path)
    box_thresholds = args.box_thresholds
    confidence_thresholds = args.confidence_thresholds
    settings = get_settings().model_copy(update={
        "grounding_dino_box_threshold": min(box_thresholds),
        "vision_confidence_threshold": min(confidence_thresholds),
    })
    service = VisionService(settings)
    ground_truth = []
    candidates = []

    for index, sample in enumerate(samples):
        image_path = (dataset_path.parent / sample["image"]).resolve()
        image_id = str(sample.get("id") or f"{index}:{image_path.name}")
        decoded = decode_image(image_path.read_bytes(), settings.max_image_pixels)
        for target in sample["ground_truth"]:
            raw_box = target["bbox"]
            if not isinstance(raw_box, list) or len(raw_box) != 4:
                raise ValueError("Ground-truth bbox must be [x1, y1, x2, y2]")
            box = validate_box(Box(*(float(value) for value in raw_box)), decoded.width, decoded.height)
            ground_truth.append(EvaluationBox(
                image_id=image_id,
                label=target.get("label", sample["instruction"]),
                bbox=box,
            ))
        result = await service.detect(decoded, sample["instruction"])
        candidates.extend(
            ScoredEvaluationBox(
                image_id=image_id,
                label=sample["instruction"],
                confidence=candidate.confidence,
                bbox=Box(
                    candidate.bbox.x1,
                    candidate.bbox.y1,
                    candidate.bbox.x2,
                    candidate.bbox.y2,
                ),
            )
            for candidate in result.candidates
        )

    return evaluate_threshold_grid(
        ground_truth,
        candidates,
        box_thresholds,
        confidence_thresholds,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate detection thresholds on a labeled dataset.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).with_name("ground_truth.json"),
        help="JSON dataset manifest; relative image paths resolve from the manifest directory.",
    )
    parser.add_argument("--box-thresholds", nargs="+", type=float, default=[0.1, 0.25])
    parser.add_argument("--confidence-thresholds", nargs="+", type=float, default=[0.3, 0.5])
    args = parser.parse_args()
    print(json.dumps(asyncio.run(_run(args)), indent=2))


if __name__ == "__main__":
    main()
