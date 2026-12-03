from fastapi import Depends, Header, Request

from app.core.config import Settings, get_settings
from app.core.security import validate_api_key
from app.services.ocr_service import OCRService
from app.services.vision_service import VisionService


def get_ocr_service(request: Request) -> OCRService:
    return request.app.state.ocr_service


def get_vision_service(request: Request) -> VisionService:
    return request.app.state.vision_service


def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> None:
    validate_api_key(x_api_key, settings, request)
