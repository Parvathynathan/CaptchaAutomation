from fastapi.testclient import TestClient

from app.api.dependencies import get_vision_service
from app.main import app
from app.services.vision_service import VisionUnavailableError


def test_analysis_returns_typed_detections(png_bytes, api_client):
    class FakeVision:
        async def detect(self, image, instruction):
            from app.schemas.responses import BoundingBox, Detection, DetectionCandidate
            from app.services.vision_service import VisionResult

            detection = Detection(
                label=instruction,
                confidence=0.91,
                bbox=BoundingBox(x1=180, y1=90, x2=300, y2=210),
                description_verified=False,
            )
            candidate = DetectionCandidate(
                label=instruction,
                confidence=0.91,
                bbox=detection.bbox,
            )
            return VisionResult(
                detections=[detection],
                candidates=[candidate],
                model_name="test-model",
                inference_duration_ms=10,
                box_threshold=0.1,
                confidence_threshold=0.5,
            )

    app.dependency_overrides[get_vision_service] = lambda: FakeVision()
    try:
        response = api_client.post(
            "/v1/analyze",
            data={"instruction": "blue square", "request_id": "test-1"},
            files={"image": ("scene.png", png_bytes, "image/png")},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["request_id"] == "test-1"
        assert body["diagnostics"]["inference_duration_ms"] == 10
        assert body["diagnostics"]["model_candidate_count"] == 1
        assert body["diagnostics"]["returned_detection_count"] == 1
        assert body["detections"][0]["bbox"] == {
            "x1": 180,
            "y1": 90,
            "x2": 300,
            "y2": 210,
            "coordinate_space": "image_pixels",
        }
        assert body["detections"][0]["normalized_bbox"] == {
            "x1": 0.375,
            "y1": 0.3,
            "x2": 0.625,
            "y2": 0.7,
            "coordinate_space": "normalized_image",
        }
    finally:
        app.dependency_overrides.clear()


def test_analysis_returns_structured_error_for_unavailable_model(png_bytes, api_client):
    class UnavailableVision:
        async def detect(self, image, instruction):
            raise VisionUnavailableError("Vision backend is not configured")

    app.dependency_overrides[get_vision_service] = lambda: UnavailableVision()
    response = api_client.post(
        "/v1/analyze",
        data={"instruction": "blue square"},
        files={"image": ("scene.png", png_bytes, "image/png")},
    )
    try:
        assert response.status_code == 503
        assert response.json()["error"]["message"]
    finally:
        app.dependency_overrides.clear()


def test_models_endpoint_does_not_expose_filesystem_paths(api_client):
    response = api_client.get("/v1/models")
    assert response.status_code == 200
    assert "filesystem" not in response.text.lower()
