from io import BytesIO

import pytest
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import app


@pytest.fixture
def png_bytes():
    image = Image.new("RGB", (480, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((40, 90, 160, 210), fill="#f97316")
    draw.rectangle((180, 90, 300, 210), fill="#2563eb")
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


@pytest.fixture
def api_client():
    app.dependency_overrides[get_settings] = lambda: Settings(api_keys="unit-test-key")
    with TestClient(app) as test_client:
        test_client.headers.update({"X-API-Key": "unit-test-key"})
        yield test_client
    app.dependency_overrides.clear()
