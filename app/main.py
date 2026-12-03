import logging
from contextlib import asynccontextmanager
from time import monotonic
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from app.api.routes_analysis import router as analysis_router
from app.api.routes_health import router as health_router
from app.api.routes_models import router as models_router
from app.api.routes_ocr import router as ocr_router
from demo.app import router as demo_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.ocr_service import OCRService
from app.services.vision_service import VisionService


logger = logging.getLogger(__name__)


class RequestLimitMiddleware:
    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                too_large = int(content_length) > self.max_bytes
            except ValueError:
                too_large = True
            if too_large:
                await JSONResponse(
                    status_code=413,
                    content={"error": {"code": "request_too_large", "message": "Request exceeds configured size limit"}},
                )(scope, receive, send)
                return

        body = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            body.extend(message.get("body", b""))
            if len(body) > self.max_bytes:
                await JSONResponse(
                    status_code=413,
                    content={"error": {"code": "request_too_large", "message": "Request exceeds configured size limit"}},
                )(scope, receive, send)
                return
            more_body = message.get("more_body", False)
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        await self.app(scope, replay, send)


class RateLimitMiddleware:
    def __init__(self, app, limit: int, window_seconds: int):
        self.app = app
        self.limit = limit
        self.window = window_seconds
        self.requests: dict[str, list[float]] = {}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or self.limit <= 0:
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        key = client[0] if client else "unknown"
        now = monotonic()
        recent = [at for at in self.requests.get(key, []) if now - at < self.window]
        if len(recent) >= self.limit:
            await JSONResponse(
                status_code=429,
                content={"error": {"code": "rate_limited", "message": "Too many requests"}},
                headers={"Retry-After": str(self.window)},
            )(scope, receive, send)
            self.requests[key] = recent
            return
        recent.append(now)
        self.requests[key] = recent
        await self.app(scope, receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.ocr_service = OCRService(
        settings.ocr_confidence_threshold,
        settings.request_timeout_seconds,
    )
    app.state.vision_service = VisionService(settings)
    yield


settings = get_settings()
configure_logging(settings.log_level)
app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
app.state.ocr_service = OCRService(settings.ocr_confidence_threshold, settings.request_timeout_seconds)
app.state.vision_service = VisionService(settings)
app.add_middleware(RequestLimitMiddleware, max_bytes=settings.max_request_bytes)
app.add_middleware(
    RateLimitMiddleware,
    limit=settings.rate_limit_requests,
    window_seconds=settings.rate_limit_window_seconds,
)
app.include_router(health_router)
app.include_router(models_router)
app.include_router(ocr_router)
app.include_router(analysis_router)
app.include_router(demo_router)


@app.get("/")
async def root() -> dict:
    return {"name": settings.app_name, "version": settings.app_version, "docs": "/docs", "health": "/health"}


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc):
    code = "http_error"
    if exc.status_code == 401:
        code = "authentication_failed"
    elif exc.status_code == 413:
        code = "request_too_large"
    elif exc.status_code == 429:
        code = "rate_limited"
    return JSONResponse(
        status_code=exc.status_code,
        headers=exc.headers,
        content={
            "error": {
                "code": code,
                "message": exc.detail if isinstance(exc.detail, str) else "Request could not be completed",
                "request_id": request.headers.get("x-request-id") or str(uuid4()),
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "validation_error",
                "message": "Request validation failed",
                "details": jsonable_encoder(exc.errors()),
                "request_id": request.headers.get("x-request-id") or str(uuid4()),
            }
        },
    )


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.exception("Unhandled request error", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "internal_error",
                "message": "An unexpected server error occurred",
                "request_id": request.headers.get("x-request-id") or str(uuid4()),
            }
        },
    )

