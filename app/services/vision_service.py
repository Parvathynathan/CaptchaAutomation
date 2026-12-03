import asyncio
import json
import logging
import math
from threading import Lock

from app.core.config import Settings
from app.schemas.responses import BoundingBox, Detection
from app.utils.image_utils import DecodedImage

logger = logging.getLogger(__name__)


class VisionUnavailableError(RuntimeError):
    pass


class VisionService:
    """Lazy model facade; initialized once and never downloads arbitrary client models."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._pipeline = None
        self._model_name = ""
        self._lock = Lock()
        self._inference_lock = Lock()
        self._init_error: str | None = None

    @property
    def available(self) -> bool:
        return self._pipeline is not None

    def _load(self):
        if self._pipeline is not None:
            return self._pipeline
        if self._init_error:
            raise VisionUnavailableError(self._init_error)
        with self._lock:
            if self._pipeline is not None:
                return self._pipeline
            if self._init_error:
                raise VisionUnavailableError(self._init_error)
            backend = self.settings.vision_backend.lower()
            if backend == "grounding-dino":
                model_id = self.settings.grounding_dino_model_id.strip()
                if not model_id:
                    self._init_error = (
                        "Set GROUNDING_DINO_MODEL_ID and install the optional vision dependencies"
                    )
                    raise VisionUnavailableError(self._init_error)
                try:
                    from transformers import pipeline
                    device = self._get_device()
                    self._pipeline = pipeline(
                        task="zero-shot-object-detection",
                        model=model_id,
                        device=device,
                    )
                    self._model_name = model_id
                except ImportError as exc:
                    self._init_error = (
                        "Transformers and a compatible PyTorch installation are required for Grounding DINO"
                    )
                    raise VisionUnavailableError(self._init_error) from exc
                except Exception as exc:
                    self._init_error = "Grounding DINO initialization failed"
                    logger.exception("Grounding DINO initialization failed")
                    raise VisionUnavailableError(self._init_error) from exc
            elif backend in {"qwen2.5-vl", "qwen3-vl"}:
                model_id = self.settings.qwen_model_id.strip()
                if not model_id:
                    self._init_error = f"Set QWEN_MODEL_ID to enable {backend}"
                    raise VisionUnavailableError(self._init_error)
                try:
                    from transformers import AutoProcessor
                    if backend == "qwen2.5-vl":
                        from transformers import Qwen2_5_VLForConditionalGeneration as QwenModel
                    else:
                        from transformers import Qwen3VLForConditionalGeneration as QwenModel
                    self._processor = AutoProcessor.from_pretrained(model_id)
                    self._model = QwenModel.from_pretrained(model_id)
                    device = self._get_device()
                    if device >= 0:
                        self._model = self._model.to(f"cuda:{device}")
                    self._model_name = model_id
                    self._pipeline = "qwen"
                except ImportError as exc:
                    self._init_error = (
                        "Install a compatible Transformers and PyTorch version for the selected Qwen model"
                    )
                    raise VisionUnavailableError(self._init_error) from exc
                except Exception as exc:
                    self._init_error = "Qwen model initialization failed"
                    logger.exception("Qwen model initialization failed")
                    raise VisionUnavailableError(self._init_error) from exc
            else:
                self._init_error = f"Unsupported vision backend: {backend}"
                raise VisionUnavailableError(self._init_error)
        return self._pipeline

    async def detect(self, image: DecodedImage, instruction: str) -> tuple[list[Detection], str]:
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._detect_sync, image, instruction),
                timeout=self.settings.request_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise VisionUnavailableError("Vision inference timed out") from exc

    def _detect_sync(self, image: DecodedImage, instruction: str) -> tuple[list[Detection], str]:
        pipeline = self._load()
        if pipeline == "qwen":
            return self._detect_qwen(image, instruction)
        try:
            with self._inference_lock:
                predictions = pipeline(image.image, candidate_labels=[instruction])
        except Exception as exc:
            logger.exception("Vision inference failed")
            raise VisionUnavailableError("Vision inference failed") from exc

        detections: list[Detection] = []
        for item in predictions:
            try:
                score = float(item.get("score", 0))
            except (AttributeError, TypeError, ValueError):
                logger.warning("Ignoring malformed detection without a confidence score")
                continue
            if not math.isfinite(score) or score < self.settings.vision_confidence_threshold or score > 1:
                continue
            box = item.get("box", {})
            try:
                x1, y1 = float(box["xmin"]), float(box["ymin"])
                x2, y2 = float(box["xmax"]), float(box["ymax"])
            except (KeyError, TypeError, ValueError):
                logger.warning("Ignoring malformed detection without a bounding box")
                continue
            if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
                logger.warning("Ignoring out-of-bounds model detection")
                continue
            detections.append(
                Detection(
                    label=str(item.get("label", instruction)),
                    confidence=max(0.0, min(1.0, score)),
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    description_verified=True,
                )
            )
        return detections, self._model_name

    def _detect_qwen(self, image: DecodedImage, instruction: str) -> tuple[list[Detection], str]:
        prompt = (
            "Identify instances matching the user's visual description. Return only JSON in this exact "
            'shape: {"detections":[{"label":"...","confidence":0.0,"bbox":[x1,y1,x2,y2]}]}. '
            "Coordinates must be normalized from 0 to 1 in image space, ordered x1,y1,x2,y2. "
            "If uncertain or absent, return an empty detections array. Do not provide actions. "
            f"Description: {instruction}"
        )
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image.image},
            {"type": "text", "text": prompt},
        ]}]
        try:
            with self._inference_lock:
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
                generated = self._model.generate(**inputs, max_new_tokens=512)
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
            raise VisionUnavailableError("Qwen returned invalid structured detection output") from exc

        detections = []
        for item in items:
            try:
                coordinates = item["bbox"]
                if len(coordinates) != 4:
                    raise ValueError("bbox must have four coordinates")
                x1, y1, x2, y2 = (float(value) for value in coordinates)
                confidence = float(item["confidence"])
                if not all(math.isfinite(value) for value in (x1, y1, x2, y2, confidence)):
                    raise ValueError("coordinates and confidence must be finite")
                if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1 and 0 <= confidence <= 1):
                    raise ValueError("Qwen returned out-of-bounds coordinates or confidence")
                if confidence < self.settings.vision_confidence_threshold:
                    continue
                detections.append(
                    Detection(
                        label=str(item["label"])[:256],
                        confidence=confidence,
                        bbox=BoundingBox(
                            x1=x1 * image.width,
                            y1=y1 * image.height,
                            x2=x2 * image.width,
                            y2=y2 * image.height,
                        ),
                        description_verified=False,
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Ignoring malformed Qwen detection: %s", exc)
        return detections, self._model_name

    def _get_device(self) -> int:
        try:
            import torch
        except ImportError:
            return -1
        return 0 if torch.cuda.is_available() else -1
