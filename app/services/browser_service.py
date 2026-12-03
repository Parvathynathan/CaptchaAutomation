from urllib.parse import urlparse

from app.core.config import get_settings


class BrowserServiceError(RuntimeError):
    pass


class BrowserService:
    """Playwright access restricted to the project's local demo and fixed test targets."""

    TARGETS = {"blue-square": "#blue-square"}

    def __init__(self, base_url: str | None = None, timeout_ms: int = 5000):
        base_url = base_url or get_settings().demo_base_url
        if timeout_ms <= 0:
            raise ValueError("Browser timeout must be positive")
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Browser demo must use a loopback HTTP origin")
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment or parsed.username:
            raise ValueError("Browser demo base URL must be a bare local origin")
        self.demo_url = base_url.rstrip("/") + "/demo"
        self.timeout_ms = timeout_ms
        self._playwright = None
        self._browser = None
        self._page = None

    async def start(self) -> None:
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise BrowserServiceError("Install the optional Playwright package and browser binaries") from exc
        self._playwright = await async_playwright().start()
        try:
            self._browser = await self._playwright.chromium.launch(headless=True)
            self._page = await self._browser.new_page()
            self._page.set_default_timeout(self.timeout_ms)
            await self._page.goto(self.demo_url, wait_until="domcontentloaded")
            if urlparse(self._page.url).hostname not in {"127.0.0.1", "localhost", "::1"}:
                raise BrowserServiceError("Navigation left the local demo origin")
        except Exception:
            await self.close()
            raise

    async def close(self) -> None:
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None
        self._page = None

    def _require_page(self):
        if self._page is None:
            raise BrowserServiceError("Browser service has not been started")
        return self._page

    async def screenshot(self) -> bytes:
        return await self._require_page().screenshot(type="png")

    async def inspect_targets(self) -> list[dict]:
        page = self._require_page()
        output = []
        for target_id, selector in self.TARGETS.items():
            locator = page.locator(selector)
            bounds = await locator.bounding_box()
            if bounds is not None:
                output.append({"target_id": target_id, "bbox": bounds})
        return output

    async def click_target(self, target_id: str) -> str:
        selector = self.TARGETS.get(target_id)
        if selector is None:
            raise BrowserServiceError("Target is not allowlisted")
        page = self._require_page()
        await page.locator(selector).click()
        status = page.locator("#result")
        await status.get_by_text("Blue square selected", exact=True).wait_for()
        return await status.inner_text()
