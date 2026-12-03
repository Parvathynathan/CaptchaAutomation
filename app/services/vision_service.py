
import asyncio
import json
import logging
import math
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Any

from app.core.config import Settings
from app.schemas.responses import (
    BoundingBox,
    Detection,
    DetectionCandidate,
)
from app.services.coordinate_service import Box, clip_box
from app.utils.image_utils import DecodedImage

logger = logging.getLogger(__name__)


class VisionUnavailableError(RuntimeError):
    """Raised when the vision model is unavailable or inference fails."""


@dataclass(frozen=True)
class VisionResult:
    detections: list[Detection]
    candidates: list[DetectionCandidate]
    model_name: str
    inference_duration_ms: float
    box_threshold: float | None
    confidence_threshold: float


class VisionService:
    """
    Lazy-loading vision service supporting Grounding DINO and Qwen VL.

    Models are initialized on demand. Inference is serialized because
    concurrent access to a single model can cause resource contention.
    """

    def __init__(self, settings: Settings):
        self.settings = settings

        self._pipeline: Any = None
        self._processor: Any = None
        self._model: Any = None

        self._model_name = ""
        self._init_error: str | None = None

        self._lock = Lock()
        self._inference_lock = Lock()

    @property
    def available(self) -> bool:
        """Return whether model initialization has succeeded."""
        return self._pipeline is not None

    def _load(self):
        """Initialize the configured model once, when first required."""
        if self._pipeline is not None:
            return self._pipeline

        if self._init_error:
            raise VisionUnavailableError(self._init_error)

        with self._lock:
            if self._pipeline is not None:
                return self._pipeline

            if self._init_error:
                raise VisionUnavailableError(self._init_error)

            backend = self.settings.vision_backend.strip().lower()

            try:
                if backend == "grounding-dino":
                    self._load_grounding_dino()

                elif backend in {"qwen2.5-vl", "qwen3-vl"}:
                    self._load_qwen(backend)

                else:
                    raise VisionUnavailableError(
                        f"Unsupported vision backend: {backend}"
                    )

            except VisionUnavailableError as exc:
                self._init_error = str(exc)
                raise

            except ImportError as exc:
                self._init_error = (
                    "Install compatible Transformers and PyTorch dependencies "
                    "for the configured vision backend."
                )
                raise VisionUnavailableError(self._init_error) from exc

            except Exception as exc:
                self._init_error = "Vision model initialization failed."
                logger.exception("Vision model initialization failed")
                raise VisionUnavailableError(self._init_error) from exc

        return self._pipeline

    def _load_grounding_dino(self) -> None:
        model_id = self.settings.grounding_dino_model_id.strip()

        if not model_id:
            raise VisionUnavailableError(
                "Set GROUNDING_DINO_MODEL_ID in the environment."
            )

        from transformers import pipeline

        self._pipeline = pipeline(
            task="zero-shot-object-detection",
            model=model_id,
            device=self._get_device(),
        )
        self._model_name = model_id

        logger.info(
            "Grounding DINO initialized model=%s device=%s",
            model_id,
            self._get_device(),
        )

    def _load_qwen(self, backend: str) -> None:
        model_id = self.settings.qwen_model_id.strip()

        if not model_id:
            raise VisionUnavailableError(
                f"Set QWEN_MODEL_ID to enable {backend}."
            )

        from transformers import AutoProcessor

        if backend == "qwen2.5-vl":
            from transformers import (
                Qwen2_5_VLForConditionalGeneration as QwenModel,
            )
        else:
            from transformers import (
                Qwen3VLForConditionalGeneration as QwenModel,
            )

        self._processor = AutoProcessor.from_pretrained(model_id)

        device = self._get_device()
        self._model = QwenModel.from_pretrained(model_id)

        if device >= 0:
            self._model = self._model.to(f"cuda:{device}")

        self._model.eval()

        self._model_name = model_id
        self._pipeline = "qwen"

        logger.info(
            "Qwen vision model initialized model=%s device=%s",
            model_id,
            device,
        )

    async def detect(
        self,
        image: DecodedImage,
        instruction: str,
    ) -> VisionResult:
        """Run synchronous model inference without blocking the event loop."""
        if not instruction or not instruction.strip():
            raise ValueError("Instruction must not be empty.")

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    self._detect_sync,
                    image,
                    instruction.strip(),
                ),
                timeout=self.settings.request_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            # Cancelling the await does not terminate an already-running
            # thread. The inference lock prevents simultaneous model use.
            raise VisionUnavailableError(
                "Vision inference timed out."
            ) from exc

    def _detect_sync(
        self,
        image: DecodedImage,
        instruction: str,
    ) -> VisionResult:
        started = monotonic()
        pipeline = self._load()

        if pipeline == "qwen":
            with self._inference_lock:
                candidates = self._detect_qwen(image, instruction)

            box_threshold = None

        else:
            try:
                with self._inference_lock:
                    predictions = pipeline(
                        image.image,
                        candidate_labels=[instruction],
                        threshold=self.settings.grounding_dino_box_threshold,
                    )
            except Exception as exc:
                logger.exception("Grounding DINO inference failed")
                raise VisionUnavailableError(
                    "Grounding DINO inference failed."
                ) from exc

            if not isinstance(predictions, list):
                raise VisionUnavailableError(
                    "Grounding DINO returned invalid detection output."
                )

            candidates = self._parse_grounding_dino_candidates(
                predictions,
                image,
                instruction,
            )
            box_threshold = self.settings.grounding_dino_box_threshold

        confidence_threshold = float(
            self.settings.vision_confidence_threshold
        )

        if (
            not math.isfinite(confidence_threshold)
            or not 0.0 <= confidence_threshold <= 1.0
        ):
            raise VisionUnavailableError(
                "VISION_CONFIDENCE_THRESHOLD must be between 0 and 1."
            )

        detections = self._filter_candidates(
            candidates,
            confidence_threshold,
        )

        result = VisionResult(
            detections=detections,
            candidates=candidates,
            model_name=self._model_name,
            inference_duration_ms=(monotonic() - started) * 1000,
            box_threshold=box_threshold,
            confidence_threshold=confidence_threshold,
        )

        logger.info(
            "Vision inference completed model=%s duration_ms=%.1f "
            "candidates=%d returned=%d confidence_threshold=%.3f",
            result.model_name,
            result.inference_duration_ms,
            len(result.candidates),
            len(result.detections),
            result.confidence_threshold,
        )

        return result

    @staticmethod
    def _filter_candidates(
        candidates: list[DetectionCandidate],
        confidence_threshold: float,
    ) -> list[Detection]:
        """Apply the application's confidence threshold."""
        return [
            Detection(
                label=candidate.label,
                confidence=candidate.confidence,
                bbox=candidate.bbox,
                description_verified=False,
            )
            for candidate in candidates
            if candidate.confidence >= confidence_threshold
        ]

    @staticmethod
    def _parse_grounding_dino_candidates(
        predictions: list[dict],
        image: DecodedImage,
        instruction: str,
    ) -> list[DetectionCandidate]:
        candidates: list[DetectionCandidate] = []

        for item in predictions:
            try:
                score = float(item["score"])
                box = item["box"]

                if not isinstance(box, dict):
                    raise ValueError("Bounding box must be an object.")

                coordinates = Box(
                    float(box["xmin"]),
                    float(box["ymin"]),
                    float(box["xmax"]),
                    float(box["ymax"]),
                )

                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError(
                        "Confidence must be finite and between 0 and 1."
                    )

                if not all(
                    math.isfinite(value)
                    for value in (
                        coordinates.x1,
                        coordinates.y1,
                        coordinates.x2,
                        coordinates.y2,
                    )
                ):
                    raise ValueError("Bounding box coordinates must be finite.")

                clipped = clip_box(
                    coordinates,
                    image.width,
                    image.height,
                )

                if clipped is None:
                    logger.debug(
                        "Skipping invalid or zero-area Grounding DINO box."
                    )
                    continue

                candidates.append(
                    DetectionCandidate(
                        label=str(item.get("label") or instruction)[:256],
                        confidence=score,
                        bbox=BoundingBox(
                            x1=clipped.x1,
                            y1=clipped.y1,
                            x2=clipped.x2,
                            y2=clipped.y2,
                        ),
                    )
                )

            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                logger.warning(
                    "Ignoring malformed Grounding DINO detection: %s",
                    exc,
                )

        return candidates

    def _detect_qwen(
        self,
        image: DecodedImage,
        instruction: str,
    ) -> list[DetectionCandidate]:
        """Parse structured bounding-box predictions from a Qwen VL model."""
        prompt = (
            "Identify visible objects matching the description. "
            "Return only JSON in this shape: "
            '{"detections":[{"label":"...","confidence":0.0,'
            '"bbox":[x1,y1,x2,y2]}]}. '
            "Coordinates must be normalized between 0 and 1, ordered "
            "x1,y1,x2,y2. Return an empty array if no matching objects "
            "are visible. "
            f"Description: {instruction}"
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image.image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        try:
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )

            device = getattr(self._model, "device", None)
            if device is not None:
                inputs = inputs.to(device)

            with self._model_generation_context():
                generated = self._model.generate(
                    **inputs,
                    max_new_tokens=512,
                )

            prompt_length = inputs["input_ids"].shape[-1]

            text = self._processor.batch_decode(
                generated[:, prompt_length:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            payload = json.loads(text)
            items = payload["detections"]

            if not isinstance(items, list):
                raise ValueError("detections must be a list")

        except Exception as exc:
            logger.exception("Qwen structured output could not be decoded")
            raise VisionUnavailableError(
                "Qwen returned invalid structured detection output."
            ) from exc

        candidates: list[DetectionCandidate] = []

        for item in items:
            try:
                if not isinstance(item, dict):
                    raise ValueError("Each detection must be an object.")

                coordinates = item["bbox"]

                if not isinstance(coordinates, (list, tuple)):
                    raise ValueError("bbox must be a coordinate list.")

                if len(coordinates) != 4:
                    raise ValueError("bbox must have four coordinates.")

                x1, y1, x2, y2 = (
                    float(value) for value in coordinates
                )
                confidence = float(item["confidence"])

                if not all(
                    math.isfinite(value)
                    for value in (x1, y1, x2, y2, confidence)
                ):
                    raise ValueError(
                        "Coordinates and confidence must be finite."
                    )

                if not 0.0 <= confidence <= 1.0:
                    raise ValueError(
                        "Confidence must be between 0 and 1."
                    )

                # Reject malformed normalized coordinates instead of
                # silently converting arbitrary pixel values.
                if not (
                    0.0 <= x1 <= 1.0
                    and 0.0 <= y1 <= 1.0
                    and 0.0 <= x2 <= 1.0
                    and 0.0 <= y2 <= 1.0
                ):
                    raise ValueError(
                        "Qwen coordinates must be normalized between 0 and 1."
                    )

                clipped = clip_box(
                    Box(
                        x1 * image.width,
                        y1 * image.height,
                        x2 * image.width,
                        y2 * image.height,
                    ),
                    image.width,
                    image.height,
                )

                if clipped is None:
                    logger.debug("Skipping invalid or zero-area Qwen box.")
                    continue

                candidates.append(
                    DetectionCandidate(
                        label=str(item.get("label") or instruction)[:256],
                        confidence=confidence,
                        bbox=BoundingBox(
                            x1=clipped.x1,
                            y1=clipped.y1,
                            x2=clipped.x2,
                            y2=clipped.y2,
                        ),
                    )
                )

            except (
                KeyError,
                TypeError,
                ValueError,
                OverflowError,
            ) as exc:
                logger.warning("Ignoring malformed Qwen detection: %s", exc)

        return candidates

    def _model_generation_context(self):
        """Return a no-gradient context when PyTorch is available."""
        try:
            import torch
            return torch.inference_mode()
        except ImportError:
            from contextlib import nullcontext
            return nullcontext()

    @staticmethod
    def _get_device() -> int:
        """Use CUDA when available; otherwise use CPU."""
        try:
            import torch
        except ImportError:
            return -1

        return 0 if torch.cuda.is_available() else -1
