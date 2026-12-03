import asyncio
import logging
import math
from threading import Lock

from app.schemas.responses import OCRRegion, OCRResult
from app.utils.image_utils import DecodedImage

logger = logging.getLogger(__name__)


class OCRUnavailableError(RuntimeError):
    pass


class OCRService:
    def __init__(self, confidence_threshold: float = 0.5, timeout_seconds: int = 30):
        self.confidence_threshold = confidence_threshold
        self.timeout_seconds = timeout_seconds
        self._engine = None
        self._lock = Lock()
        self._inference_lock = Lock()

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    def _get_engine(self):
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    try:
                        from paddleocr import PaddleOCR
                    except ImportError as exc:
                        raise OCRUnavailableError(
                            "PaddleOCR is unavailable; install the optional OCR dependencies"
                        ) from exc
                    try:
                        self._engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
                    except Exception as exc:
                        logger.exception("PaddleOCR initialization failed")
                        raise OCRUnavailableError("PaddleOCR initialization failed") from exc
        return self._engine

    async def extract(self, image: DecodedImage) -> OCRResult:
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._extract_sync, image),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise OCRUnavailableError("OCR inference timed out") from exc

    def _extract_sync(self, image: DecodedImage) -> OCRResult:
        engine = self._get_engine()
        try:
            with self._inference_lock:
                results = engine.ocr(self._image_array(image), cls=True)
        except Exception as exc:
            logger.exception("PaddleOCR inference failed")
            raise OCRUnavailableError("OCR inference failed") from exc

        regions: list[OCRRegion] = []
        for line in results or []:
            if not isinstance(line, (list, tuple)):
                continue
            for entry in line:
                try:
                    if not entry or len(entry) < 2:
                        continue
                    points, recognition = entry[0], entry[1]
                    if not recognition or len(recognition) < 2:
                        continue
                    text, confidence = str(recognition[0]).strip(), float(recognition[1])
                    if not text or not math.isfinite(confidence) or not (
                        self.confidence_threshold <= confidence <= 1
                    ):
                        continue
                    xs = [float(point[0]) for point in points]
                    ys = [float(point[1]) for point in points]
                    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                except (IndexError, TypeError, ValueError):
                    logger.warning("Ignoring malformed OCR result")
                    continue
                if not all(math.isfinite(value) for value in (x1, y1, x2, y2)) or not (
                    0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height
                ):
                    logger.warning("Ignoring malformed or out-of-bounds OCR region")
                    continue
                regions.append(
                    OCRRegion(
                        text=text,
                        confidence=max(0.0, min(1.0, confidence)),
                        bbox=[x1, y1, x2, y2],
                    )
                )
        regions.sort(key=lambda region: (region.bbox[1], region.bbox[0]))
        return OCRResult(
            text="\n".join(region.text for region in regions),
            regions=regions,
            image_width=image.width,
            image_height=image.height,
            engine="PaddleOCR",
        )

    @staticmethod
    def _image_array(image: DecodedImage):
        import numpy as np

        return np.asarray(image.image)
