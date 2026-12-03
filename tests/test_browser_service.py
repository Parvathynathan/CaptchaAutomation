import pytest

from app.services.browser_service import BrowserService, BrowserServiceError


def test_browser_service_rejects_external_origin():
    with pytest.raises(ValueError, match="loopback"):
        BrowserService("https://example.com")


def test_browser_service_rejects_non_allowlisted_target():
    service = BrowserService()

    async def run():
        with pytest.raises(BrowserServiceError, match="not allowlisted"):
            await service.click_target("arbitrary")

    import asyncio

    asyncio.run(run())
