import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class OCRRegion(BaseModel):
    text: str
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    bbox: list[float] = Field(min_length=4, max_length=4)
    coordinate_space: str = "image_pixels"

    @field_validator("bbox")
    @classmethod
    def finite_bbox(cls, bbox: list[float]) -> list[float]:
        if not all(math.isfinite(value) for value in bbox):
            raise ValueError("Bounding box coordinates must be finite")
        return bbox


class OCRResult(BaseModel):
    text: str
    regions: list[OCRRegion]
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    engine: str

    @model_validator(mode="after")
    def validate_regions(self):
        for region in self.regions:
            x1, y1, x2, y2 = region.bbox
            if not (0 <= x1 < x2 <= self.image_width and 0 <= y1 < y2 <= self.image_height):
                raise ValueError("OCR bounding box must be within image bounds")
        return self


class BoundingBox(BaseModel):
    x1: float = Field(allow_inf_nan=False)
    y1: float = Field(allow_inf_nan=False)
    x2: float = Field(allow_inf_nan=False)
    y2: float = Field(allow_inf_nan=False)
    coordinate_space: Literal["image_pixels", "normalized_image"] = "image_pixels"

    @model_validator(mode="after")
    def validate_area(self):
        if not (self.x1 < self.x2 and self.y1 < self.y2):
            raise ValueError("Bounding box must have positive area")
        if self.coordinate_space == "normalized_image" and not (
            0 <= self.x1 < self.x2 <= 1 and 0 <= self.y1 < self.y2 <= 1
        ):
            raise ValueError("Normalized bounding boxes must be within 0 and 1")
        return self


class Detection(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    bbox: BoundingBox
    normalized_bbox: BoundingBox | None = None
    description_verified: bool = False


class DetectionCandidate(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    bbox: BoundingBox


class AnalysisDiagnostics(BaseModel):
    inference_duration_ms: float = Field(ge=0, allow_inf_nan=False)
    model_candidate_count: int = Field(ge=0)
    returned_detection_count: int = Field(ge=0)
    box_threshold: float | None = Field(default=None, ge=0, le=1)
    confidence_threshold: float = Field(ge=0, le=1)
    candidates: list[DetectionCandidate]


class AnalysisResponse(BaseModel):
    request_id: str
    instruction: str
    status: str
    detections: list[Detection]
    diagnostics: AnalysisDiagnostics
    ocr: OCRResult | None = None
    image_width: int
    image_height: int
    model_name: str

    @model_validator(mode="after")
    def validate_detections(self):
        if self.diagnostics.model_candidate_count != len(self.diagnostics.candidates):
            raise ValueError("Diagnostic candidate count must match candidates")
        if self.diagnostics.returned_detection_count != len(self.detections):
            raise ValueError("Diagnostic detection count must match detections")
        for candidate in self.diagnostics.candidates:
            box = candidate.bbox
            if box.coordinate_space != "image_pixels" or not (
                0 <= box.x1 < box.x2 <= self.image_width
                and 0 <= box.y1 < box.y2 <= self.image_height
            ):
                raise ValueError("Candidate bounding box must be within original-image pixel bounds")
        for detection in self.detections:
            box = detection.bbox
            if box.coordinate_space != "image_pixels" or not (
                0 <= box.x1 < box.x2 <= self.image_width
                and 0 <= box.y1 < box.y2 <= self.image_height
            ):
                raise ValueError("Detection bounding box must be within original-image pixel bounds")
            normalized = detection.normalized_bbox
            if normalized is None or normalized.coordinate_space != "normalized_image":
                raise ValueError("Each detection must include normalized image coordinates")
        return self


class ModelsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    configured_backend: str
    available_engines: list[str]
    model_identifiers: dict[str, str | None]
    capabilities: list[str]


class HealthResponse(BaseModel):
    status: str
    model_loading_status: str
    available_inference_engines: list[str]
    version: str
