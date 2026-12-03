import asyncio

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_ocr_service
from app.main import app
from app.services.ocr_service import OCRService
from app.utils.image_utils import InvalidImageError, decode_image


def test_rejects_invalid_image(png_bytes):
    with pytest.raises(InvalidImageError):
        decode_image(b"not an image", max_pixels=1_000_000)


def test_ocr_service_returns_text_regions(png_bytes, monkeypatch):
    decoded = decode_image(png_bytes, max_pixels=1_000_000)

    class FakeOCR:
        def ocr(self, image, cls=True):
            return [[
                [[[10, 10], [50, 10], [50, 30], [10, 30]], ("hello", 0.97)],
            ]]

    service = OCRService()
    service._engine = FakeOCR()
    monkeypatch.setattr(service, "_image_array", lambda image: image.image)
    result = asyncio.run(service.extract(decoded))
    assert result.text == "hello"
    assert result.regions[0].bbox == [10, 10, 50, 30]
    assert result.regions[0].confidence == pytest.approx(0.97)


def test_ocr_api_returns_structured_result(png_bytes, api_client):
    class FakeOCR:
        async def extract(self, image):
            from app.schemas.responses import OCRRegion, OCRResult

            return OCRResult(
                text="hello",
                regions=[OCRRegion(text="hello", confidence=0.9, bbox=[1, 1, 20, 10])],
                image_width=image.width,
                image_height=image.height,
                engine="fake",
            )

    app.dependency_overrides[get_ocr_service] = lambda: FakeOCR()
    try:
        response = api_client.post("/v1/ocr", files={"image": ("sample.png", png_bytes, "image/png")})
        assert response.status_code == 200
        assert response.json()["text"] == "hello"
        assert response.json()["regions"][0]["bbox"] == [1, 1, 20, 10]
    finally:
        app.dependency_overrides.clear()


def test_ocr_api_rejects_bad_image(png_bytes, api_client):
    response = api_client.post("/v1/ocr", files={"image": ("bad.png", b"broken", "image/png")})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "http_error"
