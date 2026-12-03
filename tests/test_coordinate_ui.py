import asyncio
from pathlib import Path
import threading

import pytest
from PIL import Image

from coordinate_ui import image_to_canvas_point
from app.schemas.responses import BoundingBox
from playwright_preview import PlaywrightCursorPreview, image_point_to_viewport


def test_image_to_canvas_point_preserves_aspect_ratio_and_centering():
    assert image_to_canvas_point(50, 25, 100, 50, 300, 200) == (150, 100)


def test_image_to_canvas_point_rejects_invalid_dimensions_or_coordinates():
    with pytest.raises(ValueError, match="dimensions must be positive"):
        image_to_canvas_point(0, 0, 0, 10, 100, 100)
    with pytest.raises(ValueError, match="within image bounds"):
        image_to_canvas_point(101, 0, 100, 50, 300, 200)


def test_playwright_image_point_maps_to_scaled_browser_coordinates():
    assert image_point_to_viewport(
        50,
        25,
        image_width=100,
        image_height=50,
        left=20,
        top=30,
        displayed_width=200,
        displayed_height=100,
    ) == (120, 80)


def test_playwright_image_point_rejects_out_of_bounds_coordinates():
    with pytest.raises(ValueError, match="within image bounds"):
        image_point_to_viewport(
            101,
            0,
            image_width=100,
            image_height=50,
            left=0,
            top=0,
            displayed_width=100,
            displayed_height=50,
        )


def test_playwright_preview_moves_pointer_to_detection_center(tmp_path: Path):
    playwright = pytest.importorskip("playwright")
    from playwright.async_api import async_playwright

    async def chromium_exists() -> bool:
        async with async_playwright() as runtime:
            return Path(runtime.chromium.executable_path).exists()

    if not asyncio.run(chromium_exists()):
        pytest.skip("Playwright Chromium browser is not installed")

    image_path = tmp_path / "coordinate-preview.png"
    Image.new("RGB", (100, 50), "white").save(image_path)
    statuses = []
    status_event = threading.Event()

    def record_status(value: str) -> None:
        statuses.append(value)
        if value.startswith("All 2 coordinates visited"):
            status_event.set()

    preview = PlaywrightCursorPreview(
        record_status,
        headless=True,
        delay_seconds=0.01,
    )
    preview.start(
        image_path,
        100,
        50,
        [
            ("first", BoundingBox(x1=40, y1=10, x2=60, y2=30)),
            ("last", BoundingBox(x1=0, y1=0, x2=20, y2=10)),
        ],
    )
    try:
        assert status_event.wait(timeout=20)
        assert any(
            status.startswith("All 2 coordinates visited")
            for status in statuses
        )
        indication_statuses = [
            status for status in statuses if status.startswith("Indication ")
        ]
        assert indication_statuses == [
            "Indication 1/2: first at x=50.0, y=20.0 image px.",
            "Indication 2/2: last at x=10.0, y=5.0 image px.",
        ]
    finally:
        preview.stop()
        if preview._thread is not None:
            preview._thread.join(timeout=10)
