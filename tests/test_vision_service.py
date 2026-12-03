import asyncio

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.services.vision_service import VisionService, VisionUnavailableError
from app.utils.image_utils import decode_image


def test_grounding_dino_uses_box_threshold_and_preserves_candidates(png_bytes):
    settings = Settings(
        grounding_dino_box_threshold=0.25,
        vision_confidence_threshold=0.5,
    )
    service = VisionService(settings)
    calls = []

    def fake_pipeline(image, *, candidate_labels, threshold):
        calls.append((candidate_labels, threshold))
        return [
            {"label": "blue square", "score": 0.9, "box": {
                "xmin": -2, "ymin": 5, "xmax": 11, "ymax": 20,
            }},
            {"label": "blue square", "score": 0.4, "box": {
                "xmin": 20, "ymin": 20, "xmax": 30, "ymax": 30,
            }},
            {"label": "malformed", "score": 0.8, "box": {
                "xmin": 1, "ymin": 1, "xmax": 2,
            }},
            {"label": "outside", "score": 0.8, "box": {
                "xmin": -20, "ymin": 1, "xmax": -10, "ymax": 2,
            }},
        ]

    service._pipeline = fake_pipeline
    service._model_name = "test-model"
    result = asyncio.run(service.detect(
        decode_image(png_bytes, max_pixels=1_000_000),
        "blue square",
    ))

    assert calls == [(["blue square"], 0.25)]
    assert len(result.candidates) == 2
    assert len(result.detections) == 1
    assert (
        result.candidates[0].bbox.x1,
        result.candidates[0].bbox.y1,
        result.candidates[0].bbox.x2,
        result.candidates[0].bbox.y2,
    ) == (0, 5, 11, 20)
    assert result.inference_duration_ms >= 0
    assert result.box_threshold == 0.25
    assert result.confidence_threshold == 0.5


def test_empty_grounding_dino_predictions_return_no_detections(png_bytes):
    service = VisionService(Settings())
    service._pipeline = lambda *args, **kwargs: []
    service._model_name = "test-model"

    result = asyncio.run(service.detect(
        decode_image(png_bytes, max_pixels=1_000_000),
        "bicycle",
    ))

    assert result.candidates == []
    assert result.detections == []


def test_unexpected_grounding_dino_output_is_reported(png_bytes):
    service = VisionService(Settings())
    service._pipeline = lambda *args, **kwargs: None
    service._model_name = "test-model"
    image = decode_image(png_bytes, max_pixels=1_000_000)

    with pytest.raises(VisionUnavailableError, match="invalid detection output"):
        asyncio.run(service.detect(image, "blue square"))


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan")])
def test_invalid_box_threshold_is_rejected(value):
    with pytest.raises(ValidationError):
        Settings(grounding_dino_box_threshold=value)
