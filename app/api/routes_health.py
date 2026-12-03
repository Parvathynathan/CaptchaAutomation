from fastapi import APIRouter, Request

from app.core.config import get_settings
from app.schemas.responses import HealthResponse


router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings = get_settings()
    ocr_loaded = request.app.state.ocr_service.loaded
    vision_loaded = request.app.state.vision_service.available
    engines = []
    if ocr_loaded:
        engines.append("PaddleOCR")
    if vision_loaded:
        engines.append(settings.vision_backend)
    return HealthResponse(
        status="ok",
        model_loading_status="loaded" if engines else "not_initialized",
        available_inference_engines=engines,
        version=settings.app_version,
    )
