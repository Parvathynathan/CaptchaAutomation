from __future__ import annotations

import asyncio
import base64
import io
import math
import threading
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image

from app.schemas.responses import BoundingBox


def image_point_to_viewport(
    x: float,
    y: float,
    *,
    image_width: int,
    image_height: int,
    left: float,
    top: float,
    displayed_width: float,
    displayed_height: float,
) -> tuple[float, float]:
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")
    if displayed_width <= 0 or displayed_height <= 0:
        raise ValueError("Displayed image dimensions must be positive.")
    if not all(math.isfinite(value) for value in (x, y, left, top, displayed_width, displayed_height)):
        raise ValueError("Coordinates and displayed dimensions must be finite.")
    if not (0 <= x <= image_width and 0 <= y <= image_height):
        raise ValueError("Image coordinates must be within image bounds.")
    return (
        left + x * displayed_width / image_width,
        top + y * displayed_height / image_height,
    )


class PlaywrightCursorPreview:
    """Move a visible Playwright pointer over a local, image-only preview."""

    def __init__(
        self,
        on_status: Callable[[str], None],
        *,
        headless: bool = False,
        delay_seconds: float = 3,
    ):
        if delay_seconds < 0 or not math.isfinite(delay_seconds):
            raise ValueError("The indication delay must be a finite non-negative value.")
        self._on_status = on_status
        self._headless = headless
        self._delay_seconds = delay_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(
        self,
        image_path: Path,
        image_width: int,
        image_height: int,
        targets: Sequence[tuple[str, BoundingBox]],
    ) -> None:
        if self.running:
            raise RuntimeError("The Playwright preview is already running.")
        if not targets:
            raise ValueError("At least one detection coordinate is required.")
        if image_width <= 0 or image_height <= 0:
            raise ValueError("Image dimensions must be positive.")
        for _, target in targets:
            if not (
                0 <= target.x1 < target.x2 <= image_width
                and 0 <= target.y1 < target.y2 <= image_height
            ):
                raise ValueError("Detection box must be within image bounds.")

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            args=(image_path, image_width, image_height, tuple(targets)),
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def _run(
        self,
        image_path: Path,
        image_width: int,
        image_height: int,
        targets: Sequence[tuple[str, BoundingBox]],
    ) -> None:
        try:
            asyncio.run(
                self._show_preview(
                    image_path,
                    image_width,
                    image_height,
                    targets,
                )
            )
        except Exception as exc:
            self._on_status(f"Playwright preview failed: {exc}")

    async def _show_preview(
        self,
        image_path: Path,
        image_width: int,
        image_height: int,
        targets: Sequence[tuple[str, BoundingBox]],
    ) -> None:
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Install Playwright with `pip install -r requirements-demo.txt` "
                "and run `python -m playwright install chromium`."
            ) from exc

        with Image.open(image_path) as source:
            image = source.convert("RGB")
            if image.size != (image_width, image_height):
                raise ValueError(
                    "The selected image changed after analysis; analyze it again."
                )
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")

        image_data = base64.b64encode(buffer.getvalue()).decode("ascii")
        html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Local detection cursor preview</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: center;
      overflow: hidden;
      background: #171a21;
      color: #f9fafb;
      font: 16px system-ui, sans-serif;
    }}
    main {{ text-align: center; padding: 18px; }}
    .stage {{ position: relative; display: inline-block; line-height: 0; }}
    img {{ display: block; max-width: 92vw; max-height: 82vh; width: auto; height: auto; }}
    #box {{ position: absolute; border: 3px solid #22c55e; pointer-events: none; }}
    #marker {{
      position: absolute;
      width: 20px;
      height: 20px;
      border: 3px solid #ef4444;
      border-radius: 50%;
      transform: translate(-50%, -50%);
      pointer-events: none;
    }}
    p {{ line-height: 1.4; margin: 0 0 12px; }}
  </style>
</head>
<body>
  <main>
    <p>Local detection preview. The pointer moves here only; no clicks are sent.</p>
    <div class="stage">
      <img id="image" alt="Selected image" src="data:image/png;base64,{image_data}">
      <div id="box"></div>
      <div id="marker"></div>
    </div>
  </main>
</body>
</html>"""

        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=self._headless)
            try:
                page = await browser.new_page(
                    viewport={"width": 1200, "height": 850}
                )
                page.on("close", lambda: self._stop_event.set())
                browser.on("disconnected", self._stop_event.set)
                await page.set_content(html, wait_until="load")
                image = page.locator("#image")
                await image.evaluate("(element) => element.decode()")
                visited_count = 0
                for index, (label, target) in enumerate(targets, start=1):
                    if self._stop_event.is_set():
                        break
                    center_x = (target.x1 + target.x2) / 2
                    center_y = (target.y1 + target.y2) / 2
                    position = await image.evaluate(
                        """(element, point) => {
                          const rect = element.getBoundingClientRect();
                          const scaleX = rect.width / element.naturalWidth;
                          const scaleY = rect.height / element.naturalHeight;
                          const x = rect.left + point.x * scaleX;
                          const y = rect.top + point.y * scaleY;
                          const box = document.querySelector("#box");
                          box.style.left = `${point.x1 * scaleX}px`;
                          box.style.top = `${point.y1 * scaleY}px`;
                          box.style.width = `${(point.x2 - point.x1) * scaleX}px`;
                          box.style.height = `${(point.y2 - point.y1) * scaleY}px`;
                          const marker = document.querySelector("#marker");
                          marker.style.left = `${point.x * scaleX}px`;
                          marker.style.top = `${point.y * scaleY}px`;
                          return {x, y};
                        }""",
                        {
                            "x": center_x,
                            "y": center_y,
                            "x1": target.x1,
                            "y1": target.y1,
                            "x2": target.x2,
                            "y2": target.y2,
                        },
                    )
                    await page.mouse.move(position["x"], position["y"], steps=12)
                    visited_count += 1
                    self._on_status(
                        f"Indication {index}/{len(targets)}: {label} at "
                        f"x={center_x:.1f}, y={center_y:.1f} image px."
                    )
                    if index < len(targets):
                        await asyncio.to_thread(
                            self._stop_event.wait,
                            self._delay_seconds,
                        )
                if visited_count == len(targets):
                    self._on_status(
                        f"All {len(targets)} coordinates visited from first to last. "
                        "No clicks were sent."
                    )
                else:
                    self._on_status(
                        f"Sequence stopped after {visited_count}/{len(targets)} "
                        "coordinates. No clicks were sent."
                    )
                await asyncio.to_thread(self._stop_event.wait)
            finally:
                await browser.close()
                self._on_status("Playwright preview closed.")
