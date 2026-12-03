from pydantic import BaseModel, Field


class AnalysisRequestBase(BaseModel):
    instruction: str = Field(min_length=1, max_length=4000)
    request_id: str | None = Field(default=None, max_length=128)
    include_ocr: bool = False

