import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.api.dependencies import get_ocr_service, require_api_key
from app.core.config import Settings, get_settings
from app.schemas.responses import OCRResult
from app.services.ocr_service import OCRService, OCRUnavailableError
from app.utils.validation import read_valid_image

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["ocr"], dependencies=[Depends(require_api_key)])


@router.post("/ocr", response_model=OCRResult)
async def ocr(
    image: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    service: OCRService = Depends(get_ocr_service),
) -> OCRResult:
    _, decoded = await read_valid_image(image, settings)
    try:
        return await service.extract(decoded)
    except OCRUnavailableError as exc:
        logger.error("OCR request failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
