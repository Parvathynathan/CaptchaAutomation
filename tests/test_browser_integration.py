import asyncio
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from app.main import app
from app.services.browser_service import BrowserService


def test_local_demo_playwright_interaction():
    pytest.importorskip("playwright")
    from playwright.async_api import async_playwright

    if not Path(asyncio.run(_chromium_path(async_playwright))).exists():
        pytest.skip("Playwright Chromium browser is not installed")

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        import httpx

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.2).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.1)
        else:
            pytest.fail("Local API did not start for Playwright integration test")

        async def interact():
            service = BrowserService(f"http://127.0.0.1:{port}")
            await service.start()
            try:
                targets = await service.inspect_targets()
                assert {target["target_id"] for target in targets} == {"blue-square"}
                assert await service.click_target("blue-square") == "Blue square selected"
            finally:
                await service.close()

        asyncio.run(interact())
    finally:
        server.should_exit = True
        thread.join(timeout=5)


async def _chromium_path(async_playwright):
    async with async_playwright() as playwright:
        return playwright.chromium.executable_path
