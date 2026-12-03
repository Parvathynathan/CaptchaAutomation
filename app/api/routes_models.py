from pathlib import Path, PureWindowsPath

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import require_api_key
from app.core.config import get_settings
from app.schemas.responses import ModelsResponse

router = APIRouter(prefix="/v1", tags=["models"], dependencies=[Depends(require_api_key)])


@router.get("/models", response_model=ModelsResponse)
async def models(request: Request) -> ModelsResponse:
    settings = get_settings()
    backend = settings.vision_backend
    configured_id = settings.grounding_dino_model_id if backend == "grounding-dino" else settings.qwen_model_id
    if configured_id and (Path(configured_id).is_absolute() or PureWindowsPath(configured_id).is_absolute()):
        configured_id = "configured-local-model"
    available = []
    if request.app.state.ocr_service.loaded:
        available.append("PaddleOCR")
    if request.app.state.vision_service.available:
        available.append(backend)
    return ModelsResponse(
        configured_backend=backend,
        available_engines=available,
        model_identifiers={
            "ocr": "PaddleOCR",
            "vision": configured_id or None,
        },
        capabilities=["ocr", "text_guided_object_detection", "image_coordinate_boxes"],
    )
