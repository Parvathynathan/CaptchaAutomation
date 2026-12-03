from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Visual Automation Inference API"
    app_version: str = "0.1.0"
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"

    api_keys: str = ""
    max_request_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    rate_limit_requests: int = Field(default=60, gt=0)
    rate_limit_window_seconds: int = Field(default=60, gt=0)
    request_timeout_seconds: int = Field(default=30, gt=0)

    ocr_confidence_threshold: float = Field(default=0.5, ge=0, le=1)
    vision_confidence_threshold: float = Field(default=0.5, ge=0, le=1)
    grounding_dino_box_threshold: float = Field(default=0.1, ge=0, le=1)
    vision_backend: Literal["grounding-dino", "qwen2.5-vl", "qwen3-vl"] = "grounding-dino"
    grounding_dino_model_id: str = ""
    qwen_model_id: str = ""
    demo_base_url: str = "http://127.0.0.1:8000"
    max_image_pixels: int = Field(default=25_000_000, gt=0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def configured_api_keys(self) -> tuple[str, ...]:
        return tuple(key.strip() for key in self.api_keys.split(",") if key.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
