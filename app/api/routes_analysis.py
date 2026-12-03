import logging
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.api.dependencies import get_ocr_service, get_vision_service, require_api_key
from app.core.config import Settings, get_settings
from app.schemas.responses import AnalysisDiagnostics, AnalysisResponse, BoundingBox
from app.services.coordinate_service import Box, to_normalized
from app.services.ocr_service import OCRService, OCRUnavailableError
from app.services.vision_service import VisionService, VisionUnavailableError
from app.utils.validation import read_valid_image

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["analysis"], dependencies=[Depends(require_api_key)])


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze(
    instruction: str = Form(..., min_length=1, max_length=4000),
    image: UploadFile = File(...),
    request_id: str | None = Form(default=None, max_length=128),
    include_ocr: bool = Form(default=False),
    settings: Settings = Depends(get_settings),
    vision: VisionService = Depends(get_vision_service),
    ocr_service: OCRService = Depends(get_ocr_service),
) -> AnalysisResponse:
    _, decoded = await read_valid_image(image, settings)
    try:
        vision_result = await vision.detect(decoded, instruction)
        ocr_result = await ocr_service.extract(decoded) if include_ocr else None
    except VisionUnavailableError as exc:
        logger.error("Vision request failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except OCRUnavailableError as exc:
        logger.error("Requested OCR failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    normalized_detections = []
    for detection in vision_result.detections:
        normalized = to_normalized(
            Box(detection.bbox.x1, detection.bbox.y1, detection.bbox.x2, detection.bbox.y2),
            decoded.width,
            decoded.height,
        )
        normalized_detections.append(
            detection.model_copy(
                update={
                    "normalized_bbox": BoundingBox(
                        x1=normalized.x1,
                        y1=normalized.y1,
                        x2=normalized.x2,
                        y2=normalized.y2,
                        coordinate_space="normalized_image",
                    )
                }
            )
        )
    return AnalysisResponse(
        request_id=request_id or str(uuid4()),
        instruction=instruction,
        status="completed",
        detections=normalized_detections,
        diagnostics=AnalysisDiagnostics(
            inference_duration_ms=vision_result.inference_duration_ms,
            model_candidate_count=len(vision_result.candidates),
            returned_detection_count=len(vision_result.detections),
            box_threshold=vision_result.box_threshold,
            confidence_threshold=vision_result.confidence_threshold,
            candidates=vision_result.candidates,
        ),
        ocr=ocr_result,
        image_width=decoded.width,
        image_height=decoded.height,
        model_name=vision_result.model_name,
    )
